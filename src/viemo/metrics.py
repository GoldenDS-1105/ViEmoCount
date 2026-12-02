"""Độ đo cho phân loại đa nhãn, tìm ngưỡng, và bootstrap."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, hamming_loss


def binarize(probs: np.ndarray, thresholds, at_least_one: bool = False) -> np.ndarray:
    thr = np.broadcast_to(np.asarray(thresholds, dtype=float), probs.shape[1:])
    pred = (probs >= thr).astype(np.int8)
    if at_least_one:
        empty = pred.sum(1) == 0
        pred[empty, probs[empty].argmax(1)] = 1
    return pred


def core_scores(y: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0) * 100,
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0) * 100,
        "micro_f1": f1_score(y, pred, average="micro", zero_division=0) * 100,
        "samples_f1": f1_score(y, pred, average="samples", zero_division=0) * 100,
        "subset_acc": float((y == pred).all(1).mean() * 100),
        "hamming_loss": float(hamming_loss(y, pred)),
    }


def cardinality_scores(y: np.ndarray, pred: np.ndarray) -> dict:
    gold, guess = y.sum(1), pred.sum(1)
    return {
        "mean_gold_labels": float(gold.mean()),
        "mean_pred_labels": float(guess.mean()),
        "count_exact_pct": float((guess == gold).mean() * 100),
        "count_fewer_pct": float((guess < gold).mean() * 100),
        "count_more_pct": float((guess > gold).mean() * 100),
        "empty_pred_pct": float((guess == 0).mean() * 100),
    }


def by_gold_count(y: np.ndarray, pred: np.ndarray) -> list[dict]:
    gold = y.sum(1)
    rows = []
    for name, mask in [("1", gold == 1), ("2", gold == 2), ("3", gold == 3), ("4-5", gold >= 4)]:
        if mask.sum() == 0:
            continue
        g, p = gold[mask], pred[mask].sum(1)
        rows.append({
            "gold_count": name,
            "n": int(mask.sum()),
            "samples_f1": f1_score(y[mask], pred[mask], average="samples", zero_division=0) * 100,
            "mean_pred_labels": float(p.mean()),
            "count_exact_pct": float((p == g).mean() * 100),
            "count_fewer_pct": float((p < g).mean() * 100),
            "count_more_pct": float((p > g).mean() * 100),
        })
    return rows


def per_label_f1(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return f1_score(y, pred, average=None, zero_division=0) * 100


def tune_global_threshold(y_dev, p_dev, grid=None) -> float:
    grid = np.arange(0.05, 0.96, 0.01) if grid is None else grid
    scores = [f1_score(y_dev, binarize(p_dev, t), average="macro", zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def tune_per_label_thresholds(y_dev, p_dev, grid=None) -> np.ndarray:
    grid = np.arange(0.05, 0.96, 0.01) if grid is None else grid
    thr = np.zeros(y_dev.shape[1])
    for j in range(y_dev.shape[1]):
        scores = [f1_score(y_dev[:, j], (p_dev[:, j] >= t).astype(int), zero_division=0) for t in grid]
        thr[j] = grid[int(np.argmax(scores))]
    return thr


def bootstrap_diff(y, pred_a, pred_b, n: int = 1000, seed: int = 42) -> dict:
    """Khoảng tin cậy 95% của chênh lệch macro-F1 (b - a) trên cùng tập test."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    diffs = []
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        a = f1_score(y[s], pred_a[s], average="macro", zero_division=0)
        b = f1_score(y[s], pred_b[s], average="macro", zero_division=0)
        diffs.append((b - a) * 100)
    diffs = np.array(diffs)
    return {"mean_diff": float(diffs.mean()), "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)), "p_le_0": float((diffs <= 0).mean())}
