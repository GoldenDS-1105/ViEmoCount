"""Tổng hợp mọi lần chạy trong results/runs thành một bảng so sánh, kèm bootstrap so với một mốc.

Chạy từ thư mục Project, sau khi giải nén kết quả Kaggle vào results/runs/:
    python scripts/summarize_runs.py                                  # mốc mặc định: E0c_visobert_paper
    python scripts/summarize_runs.py --ref tfidf_lr_cw-balanced       # đổi mốc

Đầu ra:
    results/comparison.csv   một dòng cho mỗi (lần chạy, cách chọn ngưỡng)
    results/comparison.md    bảng gọn để dán vào báo cáo
    results/bootstrap.json   chênh lệch macro-F1 so với mốc, khoảng tin cậy 95% theo từng seed
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from viemo.data import to_matrix  # noqa: E402
from viemo import metrics as M  # noqa: E402

RUNS = ROOT / "results" / "runs"
STRATS = {"T0_fixed_0.5": "ngưỡng 0,5", "T2_per_label": "ngưỡng riêng", "T4_count_topk": "đầu đếm top-k",
          "LLM_pred": "LLM sinh nhãn"}


def seed_dirs(run: Path) -> dict[str, Path]:
    """Lần chạy transformer có seed<k>/; TF-IDF chỉ có một metrics.json ở ngay thư mục chạy."""
    seeds = {p.name: p for p in sorted(run.glob("seed*")) if (p / "metrics.json").exists()}
    if not seeds and (run / "metrics.json").exists():
        seeds = {"single": run}
    return seeds


def load_test_labels() -> np.ndarray:
    df = pd.read_csv(ROOT / "data" / "processed" / "all.csv", dtype={"id": str}, keep_default_na=False)
    df["labels"] = df["labels"].apply(lambda s: [int(x) for x in s.strip("[]").split(",") if x != ""])
    df = df.set_index("id")
    ids = [x for x in (ROOT / "data" / "splits" / "standard_test.txt").read_text().split("\n") if x]
    return to_matrix(df.loc[ids, "labels"])


def mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def collect() -> pd.DataFrame:
    rows = []
    for run in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        seeds = seed_dirs(run)
        if not seeds:
            continue
        mets = {s: json.loads((p / "metrics.json").read_text()) for s, p in seeds.items()}
        for strat, label in STRATS.items():
            if not all(strat in m for m in mets.values()):
                continue
            r = {"run": run.name, "threshold": label, "n_seeds": len(mets)}
            for key in ["macro_f1", "weighted_f1", "micro_f1", "mean_pred_labels", "count_exact_pct",
                        "count_fewer_pct", "count_more_pct"]:
                r[key], r[key + "_std"] = mean_std([m[strat][key] for m in mets.values()])
            for bucket in ["1", "2", "3", "4-5"]:
                vals = [next((b["mean_pred_labels"] for b in m[strat].get("by_gold_count", [])
                              if b["gold_count"] == bucket), None) for m in mets.values()]
                r[f"pred_labels_gold{bucket}"], _ = mean_std(vals)
            for g in ["facebook", "tiktok", "youtube"]:
                vals = [m.get("by_platform", {}).get(g, {}).get(strat, {}).get("macro_f1") for m in mets.values()]
                r[f"f1_{g}"], _ = mean_std(vals)
            rows.append(r)
    return pd.DataFrame(rows)


def bootstrap(ref: str, y: np.ndarray, n: int) -> dict:
    """So từng lần chạy với mốc, ghép theo seed (seed42 với seed42...), ở ngưỡng 0,5 và ngưỡng riêng."""
    ref_dir = RUNS / ref
    if not ref_dir.exists():
        return {}
    ref_seeds = seed_dirs(ref_dir)
    out = {}
    for run in sorted(p for p in RUNS.iterdir() if p.is_dir() and p.name != ref):
        seeds = seed_dirs(run)
        if not seeds:
            continue
        res = {}
        for strat in ["T0_fixed_0.5", "T2_per_label"]:
            per_seed = []
            for s, p in seeds.items():
                rp = ref_seeds.get(s) or ref_seeds.get("single") or next(iter(ref_seeds.values()))
                pa, pb = np.load(rp / "probs_test.npy"), np.load(p / "probs_test.npy")
                if len(pa) != len(y) or len(pb) != len(y):
                    continue  # lần chạy thử với --limit, không so được
                if strat == "T0_fixed_0.5":
                    ta = tb = 0.5  # với LLM, probs_test.npy là dự đoán 0/1 nên ngưỡng 0,5 giữ nguyên
                else:
                    ma = json.loads((rp / "metrics.json").read_text())
                    mb = json.loads((p / "metrics.json").read_text())
                    if "_thresholds" not in ma or "_thresholds" not in mb:
                        continue
                    ta, tb = ma["_thresholds"]["per_label"], mb["_thresholds"]["per_label"]
                d = M.bootstrap_diff(y, M.binarize(pa, ta), M.binarize(pb, tb), n=n)
                per_seed.append({"seed": s, **d})
            if not per_seed:
                continue
            res[strat] = {"mean_diff": float(np.mean([d["mean_diff"] for d in per_seed])),
                          "all_seeds_ci_above_0": all(d["ci_low"] > 0 for d in per_seed),
                          "all_seeds_ci_below_0": all(d["ci_high"] < 0 for d in per_seed),
                          "per_seed": per_seed}
        if res:
            out[run.name] = res
    return out


def fmt(m, s):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return ""
    return f"{m:.2f}" if not s else f"{m:.2f} ± {s:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="E0c_visobert_paper", help="lần chạy làm mốc cho bootstrap")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    df = collect()
    if df.empty:
        print("Chưa có lần chạy nào trong results/runs"); return
    df.round(3).to_csv(ROOT / "results" / "comparison.csv", index=False)

    y = load_test_labels()
    boot = bootstrap(args.ref, y, args.n_boot)
    (ROOT / "results" / "bootstrap.json").write_text(json.dumps({"ref": args.ref, "runs": boot}, indent=1))

    view = pd.DataFrame({
        "Lần chạy": df["run"], "Ngưỡng": df["threshold"], "Seed": df["n_seeds"],
        "Macro-F1": [fmt(m, s) for m, s in zip(df["macro_f1"], df["macro_f1_std"])],
        "Số nhãn đoán TB": df["mean_pred_labels"].round(2),
        "Đoán đúng số nhãn %": df["count_exact_pct"].round(1),
        "Câu 1 nhãn → đoán": df["pred_labels_gold1"].round(2),
        "Câu 4–5 nhãn → đoán": df["pred_labels_gold4-5"].round(2),
        "F1 FB": df["f1_facebook"].round(1), "F1 TikTok": df["f1_tiktok"].round(1),
        "F1 YouTube": df["f1_youtube"].round(1),
    })
    diff = []
    for run, th in zip(df["run"], df["threshold"]):
        key = {"ngưỡng 0,5": "T0_fixed_0.5", "ngưỡng riêng": "T2_per_label", "LLM sinh nhãn": "T0_fixed_0.5"}.get(th)
        b = boot.get(run, {}).get(key) if key else None
        if not b:
            diff.append("mốc" if run == args.ref and key else "")
            continue
        mark = " ↑" if b["all_seeds_ci_above_0"] else (" ↓" if b["all_seeds_ci_below_0"] else "")
        diff.append(f"{b['mean_diff']:+.2f}{mark}")
    view[f"Chênh so với {args.ref}"] = diff
    md = view.fillna("").to_markdown(index=False)
    note = ("\n\n↑ / ↓: khoảng tin cậy 95% bootstrap của chênh lệch nằm hẳn trên / dưới 0 ở **mọi** seed. "
            "F1 theo nền tảng tính trên test gốc. Mốc bài gốc: ViSoBERT 61,50 macro-F1 (ngưỡng 0,5, 1 lần chạy).\n")
    (ROOT / "results" / "comparison.md").write_text(md + note, encoding="utf-8")
    print(md + note)


if __name__ == "__main__":
    main()
