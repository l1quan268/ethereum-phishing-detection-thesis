"""
Class prior cho nnPU View 1. KHONG tron phuong an.

oracle_prior : dung so dem tong hop cua Train (so P that) -> gia dinh "biet prior" chuan cua nnPU.
               Nguon 1: data/processed/pu_masks/set_X/mask_summary.csv (dong split=train, dung c va seed).
               Nguon 2 (du phong, khi chua co mask_summary): so P = so s=1 cua mask c = 1.0 (moi P deu co nhan).
               B: pi = n_P / n          A: pi_U = (n_P - n_L) / (n - n_L)
formula_prior : GIAO THUC CHUNG voi View 2 / Fusion (chi phuong an A, U = {s = 0}):
               pi_U = (1 - c) pi / (1 - c pi), pi = n_P / n (so dem Train tong hop), c = muc giu nhan danh nghia.
               Ghi kem pi_U theo so dem (n_keep lam tron) de doi chieu; KHONG dung so dem thay cong thuc.
estimate_prior_elkan_noto : CHI dung nhan quan sat s va dac trung Train (khong nhan an, khong Val/Test).
               Cross-fit 5 fold theo group_id; moi fold fit Preprocessor + NumpyLogReg (s=1 vs s=0) tren 4 fold,
               du doan g(x) ~ P(s=1|x) cho fold giu ra; c_hat = trung binh g tren mau L giu ra (e1, Elkan & Noto 2008);
               n_P_hat = n_L / c_hat.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.view1_account import protocol as PC
from src.view1_account.models import NumpyLogReg
from src.view1_account.preprocess import Preprocessor

MASK_DIR = "data/processed/pu_masks"
EN_FOLDS = 5
EN_C = 1.0
PI_MAX, PI_U_MIN = 0.99, 0.01
ESTIMATOR_CONFIG = {"method": "elkan_noto_e1", "folds": EN_FOLDS, "group_col": "group_id", "classifier": "NumpyLogReg",
                    "C": EN_C, "class_weight": None, "preprocessing": "Preprocessor(linear), fit per fold",
                    "fold_seed": "seed of the run", "clip": {"pi_max": PI_MAX, "pi_U_min": PI_U_MIN}}


def prior_from_counts(n: int, n_p: int, n_l: int, mode: str) -> float:
    if mode == "B":
        return n_p / n
    if mode == "A":
        return (n_p - n_l) / (n - n_l)
    raise ValueError(mode)


def train_counts(root: Path, set_name: str, rate: float, seed: int, n_train: int, n_labeled: int) -> Dict:
    """So dem Train cho prior oracle. Kiem tra n, n_L khop voi du lieu cua run."""
    d = Path(root) / MASK_DIR / f"set_{set_name}"
    ms = d / "mask_summary.csv"
    if ms.exists():
        t = pd.read_csv(ms)
        t = t[(t["split"] == "train") & np.isclose(t["label_rate"], rate) & (t["seed"] == seed)]
        if len(t) != 1:
            raise ValueError(f"mask_summary set {set_name}: khong co dung 1 dong train c={rate} seed={seed}")
        r = t.iloc[0]
        out = {"n": int(r["n_samples"]), "n_p": int(r["n_p_true"]), "n_l": int(r["n_labeled_p"]),
               "source": ms.relative_to(root).as_posix()}
    else:
        m = pd.read_csv(d / "pu_masks.csv")
        full = m[np.isclose(m.label_rate, 1.0) & (m.seed == 0) & (m.split == "train")]
        cur = m[np.isclose(m.label_rate, rate) & (m.seed == seed) & (m.split == "train")]
        out = {"n": int(len(full)), "n_p": int(full.s_observed.sum()), "n_l": int(cur.s_observed.sum()),
               "source": (d / "pu_masks.csv").relative_to(root).as_posix() + " (c=1.0 fallback)"}
    if out["n"] != n_train or out["n_l"] != n_labeled:
        raise ValueError(f"so dem prior lech du lieu run: {out} vs n_train={n_train}, n_labeled={n_labeled}")
    return out


def oracle_prior(root: Path, set_name: str, rate: float, seed: int, n_train: int, n_labeled: int, mode: str) -> Dict:
    c = train_counts(root, set_name, rate, seed, n_train, n_labeled)
    return {"prior": prior_from_counts(c["n"], c["n_p"], c["n_l"], mode), "prior_source": "oracle", **c}


def formula_prior(root: Path, set_name: str, rate: float, seed: int, n_train: int, n_labeled: int,
                  mode: str = "A") -> Dict:
    """Prior theo giao thuc chung: pi_U = (1 - c) pi / (1 - c pi). Chi dinh nghia cho phuong an A (U = s = 0)."""
    if mode != "A":
        raise ValueError("prior 'formula' chi dung voi phuong an A (U = {s = 0}); phuong an B dung pi = n_P / n")
    c = train_counts(root, set_name, rate, seed, n_train, n_labeled)
    pi_full = PC.pi_full_from_counts(c["n"], c["n_p"])
    value = PC.prior_u_formula(float(rate), pi_full)
    counts_value = PC.prior_u_counts(c["n"], c["n_p"], c["n_l"])
    return {"prior": float(value), "prior_source": "formula", "pi_full": float(pi_full), "c_nominal": float(rate),
            "c_effective": c["n_l"] / c["n_p"] if c["n_p"] else float("nan"),
            "prior_counts_value": float(counts_value), "prior_formula_minus_counts": float(value - counts_value), **c}


def group_folds(groups: pd.Series, n_folds: int, seed: int) -> np.ndarray:
    """Fold theo nhom, tat dinh: nhom sap xep, hoan vi bang rng(seed), chia vong."""
    g = np.sort(pd.unique(groups.astype(str)))
    perm = np.random.default_rng(seed).permutation(g)
    fold_of = {gid: i % n_folds for i, gid in enumerate(perm)}
    return groups.astype(str).map(fold_of).to_numpy()


def estimate_prior_elkan_noto(X_train: pd.DataFrame, s_train: pd.Series, groups: pd.Series, cols: List[str],
                              mode: str, seed: int = 0, n_folds: int = EN_FOLDS) -> Dict:
    if not (X_train.index.equals(s_train.index) and X_train.index.equals(groups.index)):
        raise ValueError("X, s, groups phai cung index")
    s = s_train.astype(int).to_numpy()
    folds = group_folds(groups, n_folds, seed)
    g_hat = np.full(len(s), np.nan)
    for k in range(n_folds):
        te, tr = folds == k, folds != k
        if s[tr].sum() == 0 or s[tr].sum() == tr.sum():
            raise ValueError("fold huan luyen chi co mot lop")
        pre = Preprocessor(cols, mode="linear").fit(X_train.loc[tr])
        m = NumpyLogReg(C=EN_C).fit(pre.transform(X_train.loc[tr]), s[tr])
        g_hat[te] = m.predict_proba(pre.transform(X_train.loc[te]))
    n, n_l = len(s), int(s.sum())
    c_hat = float(np.mean(g_hat[s == 1]))
    n_p_hat = n_l / c_hat
    pi_hat = min(n_p_hat / n, PI_MAX)
    pi_u_hat = max((n_p_hat - n_l) / (n - n_l), PI_U_MIN)
    prior = pi_hat if mode == "B" else pi_u_hat
    return {"prior": float(prior), "prior_source": "est", "c_hat": c_hat, "n_p_hat": float(n_p_hat),
            "pi_hat": float(pi_hat), "pi_U_hat": float(pi_u_hat), "n": n, "n_l": n_l, "config": ESTIMATOR_CONFIG}
