"""Giai đoạn 1: làm sạch, gắn cờ nhãn nhiễu, tạo các cách chia tập.

Chạy từ thư mục Project:  python scripts/prepare_data.py
Đầu ra: data/processed/all.csv, data/splits/*.txt, data/README.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from viemo.data import add_flags, basic_clean, load_raw, load_teencode, normalize_p1  # noqa: E402

SEED = 42
RAW = ROOT / "data" / "raw" / "ViGoEmotions"
OUT = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)

    df, label_names = load_raw(RAW)
    df = add_flags(df)
    teencode = load_teencode(RAW / "resources" / "teencode4.txt")
    df["text_clean"] = df["text"].apply(basic_clean)
    df["text_p1"] = df["text_clean"].apply(lambda t: normalize_p1(t, teencode))

    # Câu trùng nằm ở cả train và test: bỏ bản trong train để test giữ nguyên như bài gốc.
    norm = df["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    test_texts = set(norm[df.split == "test"])
    df["drop_leak"] = (df.split != "test") & norm.isin(test_texts)

    # Chia chuẩn (đã bỏ câu rò rỉ khỏi train/val)
    for split in ["train", "val", "test"]:
        ids = df[(df.split == split) & ~df.drop_leak]["id"].astype(str)
        (SPLITS / f"standard_{split}.txt").write_text("\n".join(ids))

    # Chia theo nền tảng
    usable = df[~df.drop_leak]
    fb_train = usable[(usable.split == "train") & (usable.source_group == "facebook")]
    fb_val = usable[(usable.split == "val") & (usable.source_group == "facebook")]
    mix_train = usable[usable.split == "train"].sample(n=len(fb_train), random_state=SEED)
    (SPLITS / "platform_fb_train.txt").write_text("\n".join(fb_train.id.astype(str)))
    (SPLITS / "platform_fb_val.txt").write_text("\n".join(fb_val.id.astype(str)))
    (SPLITS / "platform_mix_train.txt").write_text("\n".join(mix_train.id.astype(str)))

    df["labels"] = df["labels"].apply(lambda ls: "[" + ",".join(map(str, ls)) + "]")
    df.to_csv(OUT / "all.csv", index=False)

    # data/README.md với thống kê
    lines = ["# Dữ liệu đã xử lý (tự sinh bởi scripts/prepare_data.py)", "",
             "Nguồn: GitHub ricardo-tran/ViGoEmotions. **Không phân phối lại.**", "",
             "| Mục | Giá trị |", "|---|---|",
             f"| Tổng số câu | {len(df)} |",
             f"| Câu train/val trùng với test (đã bỏ khỏi train/val) | {int(df.drop_leak.sum())} |",
             f"| neutral đi kèm nhãn khác | {int(df.flag_neutral_plus.sum())} |",
             f"| Câu chỉ có tag, gần như không có chữ | {int(df.flag_tag_only.sum())} |",
             f"| Câu có @ (đã thay bằng @user) | {int(df.has_mention.sum())} |",
             f"| Nhóm câu trùng nội dung (tính cả bản gốc) | {int(df.flag_dup.sum())} |",
             f"| Train FB / Val FB / Train trộn | {len(fb_train)} / {len(fb_val)} / {len(mix_train)} |", "",
             "## Số câu theo nền tảng và tập", "", pd.crosstab(df.source, df.split).to_markdown(), ""]
    (ROOT / "data" / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
