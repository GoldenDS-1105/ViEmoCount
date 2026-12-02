"""Vẽ hình kết quả sơ bộ từ results/preliminary_tfidf.json và xác suất đã lưu.

Chạy từ thư mục Project:  python scripts/plot_results.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
FIG = ROOT / "reports" / "figures"


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    R = json.loads((ROOT / "results" / "preliminary_tfidf.json").read_text())
    names = R["label_names"]
    res = R["standard_cw-balanced"]

    # 04: số nhãn đoán so với số nhãn thật, theo nhóm số nhãn thật
    fig, ax = plt.subplots(figsize=(7, 4))
    strategies = [("T0_fixed_0.5", "Ngưỡng 0,5"), ("T2_per_label", "Ngưỡng riêng từng nhãn")]
    width = 0.35
    groups = [r["gold_count"] for r in res["T0_fixed_0.5"]["by_gold_count"]]
    x = np.arange(len(groups))
    for k, (s, label) in enumerate(strategies):
        vals = [r["mean_pred_labels"] for r in res[s]["by_gold_count"]]
        ax.bar(x + (k - 0.5) * width, vals, width, label=label)
    gold_mid = [1, 2, 3, 4.1]
    ax.plot(x, gold_mid, "k--", marker="o", label="Số nhãn thật")
    ax.set_xticks(x); ax.set_xticklabels([f"{g} nhãn" for g in groups])
    ax.set_ylabel("Số nhãn dự đoán trung bình"); ax.set_title("TF-IDF + LR: mô hình đoán bao nhiêu nhãn?")
    ax.legend(); plt.tight_layout(); fig.savefig(FIG / "04_pred_vs_gold_count.png", dpi=150)

    # 05: ngưỡng tối ưu từng nhãn so với tần suất nhãn
    eda = json.loads((ROOT / "results" / "eda.json").read_text())
    freq = np.array([eda["label_freq"][n] for n in names])
    thr = np.array(res["_thresholds"]["per_label"])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(freq, thr)
    for n, f, t in zip(names, freq, thr):
        ax.annotate(n, (f, t), fontsize=7, xytext=(3, 2), textcoords="offset points")
    ax.axhline(0.5, color="grey", ls="--"); ax.set_xlabel("Số câu mang nhãn"); ax.set_ylabel("Ngưỡng tối ưu trên dev")
    ax.set_title("Ngưỡng tối ưu khác nhau giữa các nhãn"); plt.tight_layout(); fig.savefig(FIG / "05_threshold_vs_freq.png", dpi=150)

    # 06: F1 từng nhãn, 0,5 so với ngưỡng riêng
    f0 = np.array(res["T0_fixed_0.5"]["per_label_f1"]); f2 = np.array(res["T2_per_label"]["per_label_f1"])
    order = np.argsort(-f2)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(np.arange(28) - 0.2, f0[order], 0.4, label="Ngưỡng 0,5")
    ax.bar(np.arange(28) + 0.2, f2[order], 0.4, label="Ngưỡng riêng")
    ax.set_xticks(range(28)); ax.set_xticklabels([names[i] for i in order], rotation=70, ha="right", fontsize=8)
    ax.set_ylabel("F1 (%)"); ax.set_title("F1 từng nhãn trên test, TF-IDF + LR"); ax.legend()
    plt.tight_layout(); fig.savefig(FIG / "06_per_label_f1.png", dpi=150)

    # 07: chuyển nền tảng
    P = R["platform"]
    keys = ["test_facebook", "test_tiktok", "test_youtube", "test_other"]
    fb = [P["fb"][k]["T2_per_label"]["macro_f1"] for k in keys]
    mix = [P["mix"][k]["T2_per_label"]["macro_f1"] for k in keys]
    ns = [P["fb"][k]["n"] for k in keys]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(keys))
    ax.bar(x - 0.2, fb, 0.4, label="Train chỉ Facebook")
    ax.bar(x + 0.2, mix, 0.4, label="Train trộn (cùng cỡ)")
    ax.set_xticks(x); ax.set_xticklabels([f"{k.split('_')[1]}\n(n={n})" for k, n in zip(keys, ns)])
    ax.set_ylabel("Macro-F1 (%)"); ax.set_title("TF-IDF + LR: đổi nền tảng"); ax.legend()
    plt.tight_layout(); fig.savefig(FIG / "07_platform.png", dpi=150)
    print("ok")


if __name__ == "__main__":
    main()
