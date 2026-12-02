"""Đọc, làm sạch và gắn cờ dữ liệu ViGoEmotions."""
from __future__ import annotations

import ast
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

NUM_LABELS = 28
NEUTRAL = 27

# Tiền tố id -> nền tảng. Suy luận từ id, chưa được tác giả xác nhận.
SOURCE_MAP = {"tik": "tiktok", "you": "youtube", "x": "x", "red": "reddit", "thr": "threads", "": "facebook_vsmec"}
SOURCE_GROUP = {"facebook_vsmec": "facebook", "tiktok": "tiktok", "youtube": "youtube",
                "x": "other", "reddit": "other", "threads": "other"}

MENTION_RE = re.compile(r"@\S+")
REPEAT_LETTER_RE = re.compile(r"([^\W\d_])\1{2,}", re.UNICODE)     # cườiiii -> cười
REPEAT_PUNCT_RE = re.compile(r"([^\w\s])\1{2,}", re.UNICODE)       # :)))) -> :))
WORD_CHAR_RE = re.compile(r"[^\W\d_]", re.UNICODE)


def source_of(sample_id) -> str:
    prefix = re.sub(r"\d+", "", str(sample_id))
    return SOURCE_MAP.get(prefix, "unknown")


def load_raw(raw_dir: str | Path) -> tuple[pd.DataFrame, dict[int, str]]:
    raw_dir = Path(raw_dir)
    frames = []
    for split, fname in [("train", "train.csv"), ("val", "val.csv"), ("test", "test.csv")]:
        df = pd.read_csv(raw_dir / fname)
        df["split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text"].astype(str)
    df["labels"] = df["labels"].apply(ast.literal_eval)
    label_names = {int(k): v for k, v in json.loads((raw_dir / "label_dict.json").read_text()).items()}
    return df, label_names


def load_teencode(path: str | Path) -> dict[str, str]:
    mapping = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) == 2 and parts[0].strip():
            mapping[parts[0].strip().lower()] = parts[1].strip()
    return mapping


def basic_clean(text: str) -> str:
    """Bước làm sạch chung, không phụ thuộc mô hình."""
    text = unicodedata.normalize("NFC", text)
    text = MENTION_RE.sub("@user", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_p1(text: str, teencode: dict[str, str]) -> str:
    """P1 (giống S1 của bài): giữ emoji, rút gọn ký tự lặp, chuẩn hóa teencode bằng từ điển."""
    text = REPEAT_LETTER_RE.sub(r"\1", text)
    text = REPEAT_PUNCT_RE.sub(r"\1\1", text)
    tokens = []
    for tok in text.split():
        key = tok.lower()
        tokens.append(teencode.get(key, tok))
    return " ".join(tokens)


def add_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["n_labels"] = df["labels"].apply(len)
    df["source"] = df["id"].apply(source_of)
    df["source_group"] = df["source"].map(SOURCE_GROUP)
    df["has_mention"] = df["text"].str.contains("@")
    df["flag_neutral_plus"] = df["labels"].apply(lambda ls: NEUTRAL in ls and len(ls) > 1)
    stripped = df["text"].apply(lambda t: MENTION_RE.sub(" ", t))
    df["n_word_chars"] = stripped.apply(lambda t: len(WORD_CHAR_RE.findall(t)))
    df["flag_tag_only"] = df["has_mention"] & (df["n_word_chars"] < 3)
    norm = df["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    df["flag_dup"] = norm.duplicated(keep=False)
    return df


def to_matrix(label_lists, n_labels: int = NUM_LABELS) -> np.ndarray:
    y = np.zeros((len(label_lists), n_labels), dtype=np.int8)
    for i, ls in enumerate(label_lists):
        y[i, list(ls)] = 1
    return y
