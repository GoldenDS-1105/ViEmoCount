"""Thí nghiệm sơ bộ trên CPU với TF-IDF + Logistic Regression (one-vs-rest).

E0a: baseline, chọn C và class_weight trên dev (ngưỡng 0,5).
E1a: các cách chọn ngưỡng (0,5 / một ngưỡng chung / ngưỡng riêng từng nhãn / + luật ít nhất 1 nhãn).
E2 : chuyển nền tảng (train Facebook so với train trộn cùng cỡ).

Chạy từ thư mục Project:  python scripts/run_tfidf.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from viemo.data import NUM_LABELS, load_raw, to_matrix  # noqa: E402
from viemo import metrics as M  # noqa: E402

SEED = 42
RUNS = ROOT / "results" / "runs"
TEXT_COL = "text_p1"


def read_ids(name: str) -> list[str]:
    return (ROOT / "data" / "splits" / f"{name}.txt").read_text().split("\n")


def featurizer():
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True,
                           token_pattern=r"(?u)\S+")
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=True,
                           max_features=300_000)
    return word, char


def fit_predict(train_text, train_y, eval_texts: dict, C: float, class_weight):
    word, char = featurizer()
    x_tr = hstack([word.fit_transform(train_text), char.fit_transform(train_text)]).tocsr()
    clf = OneVsRestClassifier(LogisticRegression(C=C, class_weight=class_weight, solver="liblinear", max_iter=2000),
                              n_jobs=1)
    clf.fit(x_tr, train_y)
    out = {}
    for name, texts in eval_texts.items():
        x = hstack([word.transform(texts), char.transform(texts)]).tocsr()
        out[name] = clf.predict_proba(x)
    return out


def evaluate_all_strategies(y_dev, p_dev, y_test, p_test) -> tuple[dict, dict]:
    t_glob = M.tune_global_threshold(y_dev, p_dev)
    t_lab = M.tune_per_label_thresholds(y_dev, p_dev)
    strategies = {
        "T0_fixed_0.5": dict(thresholds=0.5, at_least_one=False),
        "T1_global_tuned": dict(thresholds=t_glob, at_least_one=False),
        "T2_per_label": dict(thresholds=t_lab, at_least_one=False),
        "T3_per_label_atleast1": dict(thresholds=t_lab, at_least_one=True),
    }
    results, preds = {}, {}
    for name, kw in strategies.items():
        pred = M.binarize(p_test, **kw)
        preds[name] = pred
        results[name] = {**M.core_scores(y_test, pred), **M.cardinality_scores(y_test, pred),
                         "by_gold_count": M.by_gold_count(y_test, pred),
                         "per_label_f1": M.per_label_f1(y_test, pred).round(2).tolist()}
    results["_thresholds"] = {"global": t_glob, "per_label": t_lab.round(2).tolist()}
    return results, preds


def main() -> None:
    t0 = time.time()
    df = pd.read_csv(ROOT / "data" / "processed" / "all.csv", dtype={"id": str})
    df["labels"] = df["labels"].apply(lambda s: [int(x) for x in s.strip("[]").split(",") if x != ""])
    df = df.set_index("id", drop=False)
    _, label_names = load_raw(ROOT / "data" / "raw" / "ViGoEmotions")
    names = [label_names[i] for i in range(NUM_LABELS)]

    tr, va, te = (df.loc[read_ids(f"standard_{s}")] for s in ["train", "val", "test"])
    y_tr, y_va, y_te = (to_matrix(d["labels"]) for d in (tr, va, te))
    summary = []

    # ---------- E0a: chọn C và class_weight trên dev (ngưỡng 0,5) ----------
    grid = []
    for cw in [None, "balanced"]:
        for C in [1.0, 4.0, 16.0]:
            p = fit_predict(tr[TEXT_COL], y_tr, {"dev": va[TEXT_COL]}, C, cw)["dev"]
            f_05 = M.core_scores(y_va, M.binarize(p, 0.5))["macro_f1"]
            f_tuned = M.core_scores(y_va, M.binarize(p, M.tune_per_label_thresholds(y_va, p)))["macro_f1"]
            grid.append({"class_weight": str(cw), "C": C, "dev_macro_f1_at_0.5": round(f_05, 2),
                         "dev_macro_f1_per_label_thr(optimistic)": round(f_tuned, 2)})
            print(grid[-1], flush=True)
    grid_df = pd.DataFrame(grid)
    best = {}
    for cw in ["None", "balanced"]:
        sub = grid_df[grid_df.class_weight == cw]
        best[cw] = float(sub.loc[sub["dev_macro_f1_at_0.5"].idxmax(), "C"])

    # ---------- E0a + E1a trên test chuẩn ----------
    all_results = {"grid_dev": grid}
    for cw_name, cw in [("None", None), ("balanced", "balanced")]:
        C = best[cw_name]
        p = fit_predict(tr[TEXT_COL], y_tr, {"dev": va[TEXT_COL], "test": te[TEXT_COL]}, C, cw)
        res, preds = evaluate_all_strategies(y_va, p["dev"], y_te, p["test"])
        res["_config"] = {"C": C, "class_weight": cw_name, "text_col": TEXT_COL}
        res["bootstrap_T2_vs_T0"] = M.bootstrap_diff(y_te, preds["T0_fixed_0.5"], preds["T2_per_label"])
        run = RUNS / f"tfidf_lr_cw-{cw_name}"
        run.mkdir(parents=True, exist_ok=True)
        np.save(run / "probs_dev.npy", p["dev"]); np.save(run / "probs_test.npy", p["test"])
        (run / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        all_results[f"standard_cw-{cw_name}"] = res
        for strat, r in res.items():
            if strat.startswith("T"):
                summary.append({"run": run.name, "experiment": "E0a/E1a", "test_set": "standard_test",
                                "threshold": strat, "macro_f1": r["macro_f1"], "weighted_f1": r["weighted_f1"],
                                "micro_f1": r["micro_f1"], "mean_pred_labels": r["mean_pred_labels"],
                                "count_exact_pct": r["count_exact_pct"], "count_fewer_pct": r["count_fewer_pct"]})
        print(cw_name, {k: round(v["macro_f1"], 2) for k, v in res.items() if k.startswith("T")}, flush=True)

    # ---------- E2: chuyển nền tảng ----------
    C, cw = best["balanced"], "balanced"
    fb_tr, fb_va, mix_tr = (df.loc[read_ids(n)] for n in ["platform_fb_train", "platform_fb_val", "platform_mix_train"])
    groups = ["facebook", "tiktok", "youtube", "other"]
    test_sets = {f"test_{g}": te[te.source_group == g] for g in groups}
    pool = df[(df.split != "test") & ~df.drop_leak]  # các câu không nằm trong train FB: dùng cho tập lớn hơn
    for g in ["tiktok", "youtube", "other"]:
        test_sets[f"all_nonFB_{g}"] = pd.concat([pool[pool.source_group == g], te[te.source_group == g]])
    platform = {}
    for model_name, train_df, dev_df in [("fb", fb_tr, fb_va), ("mix", mix_tr, va)]:
        texts = {"dev": dev_df[TEXT_COL], **{k: v[TEXT_COL] for k, v in test_sets.items()}}
        p = fit_predict(train_df[TEXT_COL], to_matrix(train_df["labels"]), texts, C, cw)
        thr = M.tune_per_label_thresholds(to_matrix(dev_df["labels"]), p["dev"])
        platform[model_name] = {}
        for k, d in test_sets.items():
            if model_name == "mix" and k.startswith("all_nonFB"):
                continue  # mô hình trộn đã thấy các câu này khi train
            y = to_matrix(d["labels"])
            r = {"n": len(d)}
            for tname, t in [("T0_fixed_0.5", 0.5), ("T2_per_label", thr)]:
                pred = M.binarize(p[k], t)
                r[tname] = {**M.core_scores(y, pred), **M.cardinality_scores(y, pred)}
                summary.append({"run": f"tfidf_lr_platform-{model_name}", "experiment": "E2", "test_set": k,
                                "threshold": tname, "macro_f1": r[tname]["macro_f1"],
                                "weighted_f1": r[tname]["weighted_f1"], "micro_f1": r[tname]["micro_f1"],
                                "mean_pred_labels": r[tname]["mean_pred_labels"],
                                "count_exact_pct": r[tname]["count_exact_pct"],
                                "count_fewer_pct": r[tname]["count_fewer_pct"]})
            if model_name == "fb":
                r["per_label_f1_T2"] = M.per_label_f1(y, M.binarize(p[k], thr)).round(2).tolist()
            platform[model_name][k] = r
        print(model_name, {k: (v["n"], round(v["T2_per_label"]["macro_f1"], 2)) for k, v in platform[model_name].items()},
              flush=True)
    all_results["platform"] = platform
    all_results["label_names"] = names
    all_results["runtime_min"] = round((time.time() - t0) / 60, 1)

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "preliminary_tfidf.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=1))
    pd.DataFrame(summary).round(2).to_csv(ROOT / "results" / "summary.csv", index=False)
    print("done in", all_results["runtime_min"], "min")


if __name__ == "__main__":
    main()
