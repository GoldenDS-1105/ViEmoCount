"""E3: phân loại cảm xúc đa nhãn bằng LLM (mặc định Qwen2.5-7B-Instruct), zero-shot hoặc few-shot.

Prompt dùng đúng định nghĩa 28 nhãn tiếng Việt trong hướng dẫn gán nhãn của tác giả
(data/raw/ViGoEmotions/resources/llm_guideline_official.md). LLM trả về danh sách nhãn dạng JSON.

Chạy trên Kaggle (GPU T4 x2), từ thư mục Project:
    # thử prompt trên 100 câu trước
    python scripts/run_llm.py --mode zero --limit 100 --run_name E3a_try100
    # chạy đủ test
    python scripts/run_llm.py --mode zero --run_name E3a_qwen_zero
    python scripts/run_llm.py --mode few  --run_name E3b_qwen_few

Đầu ra (cùng chỗ với các lần chạy khác, scripts/summarize_runs.py đọc được):
    results/runs/<run_name>/metrics.json      độ đo, tỉ lệ trả sai định dạng, thời gian mỗi câu
    results/runs/<run_name>/probs_test.npy    dự đoán 0/1 (LLM không cho xác suất)
    results/runs/<run_name>/outputs.jsonl     id, câu trả lời gốc của LLM, nhãn đọc được
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from viemo.data import NUM_LABELS, to_matrix  # noqa: E402
from viemo import metrics as M  # noqa: E402

RAW = ROOT / "data" / "raw" / "ViGoEmotions"
GROUPS = ["facebook", "tiktok", "youtube", "other"]
LIST_RE = re.compile(r"\[[^\[\]]*\]", re.S)


# ----------------------------------------------------------------------------- dữ liệu và prompt
def load_frame() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "processed" / "all.csv", dtype={"id": str}, keep_default_na=False)
    df["labels"] = df["labels"].apply(lambda s: [int(x) for x in s.strip("[]").split(",") if x != ""])
    return df.set_index("id", drop=False)


def read_ids(name: str) -> list[str]:
    return [x for x in (ROOT / "data" / "splits" / f"{name}.txt").read_text().split("\n") if x]


def label_names() -> list[str]:
    d = json.loads((RAW / "label_dict.json").read_text())
    return [d[str(i)] for i in range(NUM_LABELS)]


def system_prompt() -> str:
    """Phần tiếng Việt của hướng dẫn gán nhãn (định nghĩa 28 nhãn + quy tắc), bỏ dòng mời gán ở cuối."""
    text = (RAW / "resources" / "llm_guideline_official.md").read_text(encoding="utf-8")
    part = text.split("Annotate the following text:")[0]
    part = part.replace("## Prompt for multi-labels annotation", "").strip()
    return (part + "\n\nTrả lời DUY NHẤT một danh sách JSON các nhãn tiếng Anh, ví dụ: "
            '["joy", "love"]. Không giải thích.')


def user_msg(text: str) -> str:
    return f"Bình luận: {text}"


def pick_shots(train: pd.DataFrame, names: list[str], n_per_label: int, seed: int, text_col: str):
    """Mỗi nhãn lấy n câu ngắn trong train có nhãn đó (ưu tiên câu ≤ 2 nhãn), để ví dụ phủ đủ 28 nhãn."""
    rng = random.Random(seed)
    short = train[train[text_col].str.split().str.len().between(3, 30)]
    used, shots = set(), []
    for j in range(NUM_LABELS):
        pool = [i for i, ls in zip(short.index, short["labels"]) if j in ls and len(ls) <= 2 and i not in used]
        rng.shuffle(pool)
        for i in pool[:n_per_label]:
            used.add(i)
            shots.append((short.at[i, text_col], [names[k] for k in short.at[i, "labels"]]))
    rng.shuffle(shots)
    return shots


def build_messages(text: str, sys_prompt: str, shots) -> list[dict]:
    msgs = [{"role": "system", "content": sys_prompt}]
    for t, labs in shots:
        msgs.append({"role": "user", "content": user_msg(t)})
        msgs.append({"role": "assistant", "content": json.dumps(labs, ensure_ascii=False)})
    msgs.append({"role": "user", "content": user_msg(text)})
    return msgs


def parse_labels(raw: str, names: list[str]) -> tuple[list[int], bool]:
    """Đọc danh sách nhãn từ câu trả lời. Trả về (chỉ số nhãn, có đúng định dạng không)."""
    lookup = {n.lower(): i for i, n in enumerate(names)}
    m = LIST_RE.search(raw)
    ok = m is not None
    items = []
    if m:
        try:
            items = [str(x) for x in json.loads(m.group(0))]
        except json.JSONDecodeError:
            items = re.findall(r"[A-Za-z]+", m.group(0))
            ok = False
    else:
        items = re.findall(r"[A-Za-z]+", raw)  # vớt nhãn nếu LLM không trả list
    idx = sorted({lookup[x.strip().lower()] for x in items if x.strip().lower() in lookup})
    return idx, ok and len(idx) > 0


# ----------------------------------------------------------------------------- LLM
def load_llm(name: str, load_4bit: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"device_map": "auto"}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    else:
        kw["dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    model.eval()
    return tok, model


def generate(tok, model, prompts: list[str], max_new_tokens: int) -> list[str]:
    import torch
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--mode", default="zero", choices=["zero", "few"])
    ap.add_argument("--shots_per_label", type=int, default=1, help="few-shot: số ví dụ mỗi nhãn (28 nhãn)")
    ap.add_argument("--text_col", default="text_clean", choices=["text", "text_clean", "text_p1"])
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--load_4bit", action="store_true", help="nạp 4-bit (cần bitsandbytes) nếu thiếu bộ nhớ")
    ap.add_argument("--limit", type=int, default=0, help=">0: chỉ chạy N câu test đầu (thử prompt)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run_name", default="")
    args = ap.parse_args()

    names = label_names()
    df = load_frame()
    test = df.loc[read_ids("standard_test")]
    if args.limit:
        test = test.head(args.limit)
    shots = pick_shots(df.loc[read_ids("standard_train")], names, args.shots_per_label, args.seed, args.text_col) \
        if args.mode == "few" else []
    sys_prompt = system_prompt()
    short = args.model.rstrip("/").split("/")[-1].lower()
    run_dir = ROOT / "results" / "runs" / (args.run_name or f"llm_{short}_{args.mode}" +
                                           (f"_limit{args.limit}" if args.limit else ""))
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(test)} câu test, {len(shots)} ví dụ few-shot -> {run_dir.relative_to(ROOT)}", flush=True)

    tok, model = load_llm(args.model, args.load_4bit)
    prompts = [tok.apply_chat_template(build_messages(t, sys_prompt, shots), tokenize=False, add_generation_prompt=True)
               for t in test[args.text_col].astype(str)]
    print(f"độ dài prompt (token) ví dụ: {len(tok(prompts[0])['input_ids'])}", flush=True)

    t0, raws = time.time(), []
    for i in range(0, len(prompts), args.batch_size):
        raws += generate(tok, model, prompts[i:i + args.batch_size], args.max_new_tokens)
        if (i // args.batch_size) % 10 == 0:
            el = time.time() - t0
            print(f"  {len(raws)}/{len(prompts)} câu, {el / len(raws):.2f} giây/câu", flush=True)
    sec_per = (time.time() - t0) / max(1, len(prompts))

    parsed = [parse_labels(r, names) for r in raws]
    pred = np.zeros((len(test), NUM_LABELS), dtype=np.int8)
    for k, (idx, _) in enumerate(parsed):
        pred[k, idx] = 1
    y = to_matrix(test["labels"])
    res = {"LLM_pred": {**M.core_scores(y, pred), **M.cardinality_scores(y, pred),
                        "by_gold_count": M.by_gold_count(y, pred),
                        "per_label_f1": M.per_label_f1(y, pred).round(2).tolist()},
           "format_ok_pct": float(np.mean([ok for _, ok in parsed]) * 100),
           "empty_pred_pct": float((pred.sum(1) == 0).mean() * 100),
           "sec_per_sentence": round(sec_per, 3)}
    by_platform = {}
    for g in GROUPS:
        mask = (test["source_group"] == g).to_numpy()
        if mask.sum():
            by_platform[g] = {"n": int(mask.sum()), "LLM_pred": {**M.core_scores(y[mask], pred[mask]),
                                                                  **M.cardinality_scores(y[mask], pred[mask])}}
    res["by_platform"] = by_platform
    res["_config"] = {**vars(args), "n_shots": len(shots), "system_prompt": sys_prompt}
    res["label_names"] = names

    np.save(run_dir / "probs_test.npy", pred.astype(np.float32))
    (run_dir / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    with open(run_dir / "outputs.jsonl", "w", encoding="utf-8") as f:
        for sid, r, (idx, ok) in zip(test["id"], raws, parsed):
            f.write(json.dumps({"id": sid, "raw": r, "labels": [names[i] for i in idx], "format_ok": ok},
                               ensure_ascii=False) + "\n")
    r = res["LLM_pred"]
    print(f"\nXONG {run_dir.name}: macro-F1 {r['macro_f1']:.2f}, micro-F1 {r['micro_f1']:.2f}, "
          f"số nhãn đoán TB {r['mean_pred_labels']:.2f}, đúng định dạng {res['format_ok_pct']:.1f}%, "
          f"{sec_per:.2f} giây/câu", flush=True)


if __name__ == "__main__":
    main()
