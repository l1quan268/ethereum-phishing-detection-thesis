"""
Metric danh gia (numpy, khong can scikit-learn). Lop duong (1) = phishing.

  roc_auc            : Mann-Whitney, xu ly diem bang nhau
  pr_auc             : average precision (tong theo buoc, giong sklearn.average_precision_score)
  precision/recall/f1: cho lop 1 tai mot nguong
  macro_f1           : trung binh F1 lop 1 va lop 0
  ece                : expected calibration error, 10 bin deu tren [0, 1]
  brier              : trung binh (p - y)^2
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

ECE_BINS = 10


def _check(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape:
        raise ValueError("y va p khac kich thuoc")
    if np.isnan(p).any():
        raise ValueError("xac suat co NaN")
    return y, p


def roc_auc(y, p) -> float:
    y, p = _check(y, p)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ranks = np.empty(len(p))
    i = 0
    while i < len(ps):                      # hang trung binh cho diem bang nhau
        j = i
        while j + 1 < len(ps) and ps[j + 1] == ps[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pr_auc(y, p) -> float:
    y, p = _check(y, p)
    n1 = int((y == 1).sum())
    if n1 == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    last = np.r_[np.diff(ps) != 0, True]     # chi lay diem cuoi cua moi nhom diem bang nhau
    tp, fp = tp[last], fp[last]
    precision = tp / (tp + fp)
    recall = tp / n1
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def confusion(y, p, thr) -> Tuple[int, int, int, int]:
    y, p = _check(y, p)
    pred = p >= thr
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return tp, fp, fn, tn


def _f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else 0.0


def threshold_metrics(y, p, thr) -> Dict[str, float]:
    tp, fp, fn, tn = confusion(y, p, thr)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1_pos, f1_neg = _f1(tp, fp, fn), _f1(tn, fn, fp)
    return {"precision": prec, "recall": rec, "f1_pos": f1_pos, "macro_f1": (f1_pos + f1_neg) / 2,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "pred_pos_rate": (tp + fp) / max(len(np.asarray(y)), 1)}


def ece(y, p, n_bins: int = ECE_BINS) -> float:
    y, p = _check(y, p)
    if len(y) == 0:
        return float("nan")
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(y[m].mean() - p[m].mean())
    return float(total / len(y))


def brier(y, p) -> float:
    y, p = _check(y, p)
    return float(np.mean((p - y) ** 2)) if len(y) else float("nan")


def best_threshold(y, p) -> Tuple[float, float]:
    """Nguong toi da Macro-F1 (chi goi tren VALIDATION). Bang nhau -> nguong gan 0.5 nhat."""
    y, p = _check(y, p)
    cands = np.unique(np.r_[p, 1.0 + 1e-12])
    best_t, best_s = 0.5, -1.0
    for t in cands:
        s = threshold_metrics(y, p, t)["macro_f1"]
        if s > best_s + 1e-12 or (abs(s - best_s) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_s = float(t), s
    return best_t, best_s


def all_metrics(y, p, thr) -> Dict[str, float]:
    y, p = _check(y, p)
    out = {"n": int(len(y)), "n_pos": int((y == 1).sum()), "roc_auc": roc_auc(y, p), "pr_auc": pr_auc(y, p),
           "ece": ece(y, p), "brier": brier(y, p), "pos_rate": float(y.mean()) if len(y) else float("nan")}
    out.update(threshold_metrics(y, p, thr))
    return out
