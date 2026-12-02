"""EDA: thống kê và hình cho báo cáo sơ bộ.

Chạy từ thư mục Project:  python scripts/eda.py
Đầu ra: reports/figures/*.png, results/eda.json
"""
from __future__ import annotations

import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from viemo.data import NUM_LABELS, load_raw, to_matrix  # noqa: E402

FIG = ROOT / "reports" / "figures"


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "processed" / "all.csv", dtype={"id": str})
    df["labels"] = df["labels"].apply(lambda s: [int(x) for x in s.strip("[]").split(",") if x != ""])
    _, ln = load_raw(ROOT / "data" / "raw" / "ViGoEmotions")
    names = [ln[i] for i in range(NUM_LABELS)]
    Y = to_matrix(df["labels"])
    freq = Y.sum(0)
    out = {}

    # 1. Phân bố nhãn
    order = np.argsort(-freq)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar([names[i] for i in order], freq[order], color="#4C72B0")
    ax.set_ylabel("Số câu"); ax.set_title("Số câu mang từng cảm xúc (20.664 câu, đa nhãn)")
    plt.xticks(rotation=70, ha="right"); plt.tight_layout(); fig.savefig(FIG / "01_label_distribution.png", dpi=150)
    out["label_freq"] = {names[i]: int(freq[i]) for i in order}

    # 2. Đồng xuất hiện (chuẩn hóa: P(cột | hàng))
    co = Y.T.astype(int) @ Y.astype(int)
    cond = co / np.maximum(np.diag(co)[:, None], 1)
    np.fill_diagonal(cond, np.nan)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cond[np.ix_(order, order)], cmap="Blues", vmin=0, vmax=0.4)
    ax.set_xticks(range(NUM_LABELS)); ax.set_xticklabels([names[i] for i in order], rotation=90, fontsize=7)
    ax.set_yticks(range(NUM_LABELS)); ax.set_yticklabels([names[i] for i in order], fontsize=7)
    ax.set_title("P(nhãn cột | nhãn hàng)"); fig.colorbar(im, fraction=0.046)
    plt.tight_layout(); fig.savefig(FIG / "02_cooccurrence.png", dpi=150)
    pairs = Counter(tuple(sorted((names[a], names[b]))) for ls in df["labels"] for a, b in itertools.combinations(ls, 2))
    out["top_pairs"] = [[a, b, n] for (a, b), n in pairs.most_common(15)]
    out["top_conditional"] = sorted(
        [[names[i], names[j], round(float(cond[i, j]), 3)] for i in range(NUM_LABELS) for j in range(NUM_LABELS)
         if i != j and freq[i] >= 300], key=lambda r: -r[2])[:10]

    # 3. Số nhãn mỗi câu theo nền tảng
    df["n_labels"] = df["labels"].apply(len)
    out["n_labels_by_source"] = df.groupby("source_group")["n_labels"].mean().round(2).to_dict()
    out["n_labels_dist"] = df["n_labels"].value_counts().sort_index().to_dict()
    df["n_words"] = df["text_clean"].str.split().str.len()
    out["words_by_source_median"] = df.groupby("source_group")["n_words"].median().to_dict()

    # 4. Phân bố nhãn theo nền tảng (tỉ lệ %)
    share = {}
    for g, d in df.groupby("source_group"):
        share[g] = (to_matrix(d["labels"]).mean(0) * 100).round(1)
    share_df = pd.DataFrame(share, index=names)
    out["label_share_by_source_pct"] = share_df.to_dict()
    top_shift = (share_df.max(1) - share_df.min(1)).sort_values(ascending=False).head(8)
    out["largest_label_shift_across_sources_pct_points"] = top_shift.round(1).to_dict()
    fig, ax = plt.subplots(figsize=(10, 4))
    share_df.loc[[names[i] for i in order]].plot(kind="bar", ax=ax, width=0.8)
    ax.set_ylabel("% câu trong nền tảng"); ax.set_title("Tỉ lệ từng cảm xúc theo nền tảng")
    plt.xticks(rotation=70, ha="right", fontsize=8); plt.tight_layout(); fig.savefig(FIG / "03_label_share_by_source.png", dpi=150)

    # 5. Câu trùng nội dung có nhãn khác nhau không
    norm = df["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    dup_groups = df[norm.duplicated(keep=False)].groupby(norm)["labels"].apply(lambda s: len({tuple(sorted(x)) for x in s}))
    out["dup_groups"] = int(len(dup_groups)); out["dup_groups_conflicting_labels"] = int((dup_groups > 1).sum())

    # 6. Nhãn nhiễu
    out["flags"] = {k: int(df[k].sum()) for k in ["flag_neutral_plus", "flag_tag_only", "has_mention"]}
    out["neutral_plus_top_partners"] = Counter(
        names[l] for ls in df.loc[df.flag_neutral_plus, "labels"] for l in ls if l != 27).most_common(6)

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "eda.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "label_share_by_source_pct"}, ensure_ascii=False, indent=1,
                     default=str))


if __name__ == "__main__":
    main()
