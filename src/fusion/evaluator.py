"""Evaluator for Fusion (PR-AUC, ROC-AUC, Macro-F1, Recall, ECE 10-bin raw, Brier at t_val and 0.5)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    return float(((tp / np.arange(1, len(ys) + 1)) * ys).sum() / n_pos)


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=np.float64)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pd.Series(p).rank().to_numpy()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def f1_bin(y: np.ndarray, yh: np.ndarray) -> float:
    tp = int(((y == 1) & (yh == 1)).sum())
    fp = int(((y == 0) & (yh == 1)).sum())
    fn = int(((y == 1) & (yh == 0)).sum())
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def macro_f1(y: np.ndarray, yh: np.ndarray) -> float:
    return 0.5 * (f1_bin(y, yh) + f1_bin(1 - y, 1 - yh))


def best_threshold_macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    """t_val = toi da Macro-F1 tren Val, xet MOI gia tri xac suat; bang nhau -> nguong gan 0.5 (giong View 1)."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=np.float64)
    best_t, best_s = 0.5, -1.0
    for t in np.unique(np.r_[p, 1.0 + 1e-12]):
        s = macro_f1(y, (p >= t).astype(int))
        if s > best_s + 1e-12 or (abs(s - best_s) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_s = float(t), s
    return best_t


def ece_10bins(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected Calibration Error (10 bins deu) tren xac suat tho sigmoid(z)."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    total = 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            total += float(abs(p[m].mean() - y[m].mean()) * m.mean())
    return float(total)


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return float(((p - y) ** 2).mean())


def _threshold_metrics(y: np.ndarray, p: np.ndarray, thr: float, suffix: str) -> dict:
    yh = (p >= thr).astype(int)
    return {
        f"macro_f1_{suffix}": macro_f1(y, yh),
        f"f1_p_{suffix}": f1_bin(y, yh),
        f"recall_p_{suffix}": float(yh[y == 1].mean()) if (y == 1).any() else float("nan"),
        f"precision_p_{suffix}": float(y[yh == 1].mean()) if yh.any() else 0.0,
    }


def evaluate_logits(y: np.ndarray, z: np.ndarray, t_val: float) -> dict:
    """Danh gia day du tai ca 2 nguong t_val va 0.5, cung ECE/Brier tren xac suat tho."""
    y = np.asarray(y, dtype=int)
    p = sigmoid(z)
    out = {
        "pr_auc": average_precision(y, p),
        "roc_auc": roc_auc(y, p),
        "ece": ece_10bins(y, p, bins=10),
        "brier": brier_score(y, p),
        "t_val": float(t_val),
        "base_rate": float(y.mean()),
    }
    out.update(_threshold_metrics(y, p, t_val, "tval"))
    out.update(_threshold_metrics(y, p, 0.5, "05"))
    return out
