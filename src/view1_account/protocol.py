"""
Giao thuc dong bo View 1 <-> View 2 <-> Fusion (phia View 1). Chi hang so va ham thuan, khong I/O, khong torch.

Da chot (2026-12-07):
  - Cau hinh dac trung chinh: no_age_rec (55 dac trung), KHONG them cot chi bao thieu (__missing).
  - PN tham chieu ("PN-count") = BCE KHONG trong so: trung binh theo mau, pos_weight = 1
        L = (1/n) [ sum_{s=1} softplus(-z) + sum_{s=0} softplus(z) ]
    "balanced" (pos_weight = n_U / n_L) chi la phan tich do nhay.
    Luu y: loss PN hien tai cua View 2 / Fusion (mean_P softplus(-z) + mean_U softplus(z)) la loss CAN BANG LOP,
    tuong duong "balanced" (sai khac hang so ty le va dem theo batch), KHONG phai PN-count.
  - nnPU: U chi gom mau s = 0 (phuong an A cua View 1), prior
        pi_U = (1 - c) pi / (1 - c pi),   pi = n_P / n tren Train (tu so dem tong hop, khong doc nhan tung mau)
    c = muc giu nhan danh nghia (0.5, 0.25). c = 1 -> pi_U = 0 -> khong chay nnPU.
  - Dung som: PR-AUC Val, patience 20, toi da 200 epoch, khoi phuc epoch tot nhat (bang nhau -> epoch som hon).
  - Nguong chinh t_val: toi da Macro-F1 tren Val (xet moi gia tri xac suat, bang nhau -> gan 0.5 nhat);
    bao cao them nguong co dinh 0.5.
  - Split: temporal cua benchmark; random lay tu file chung data/processed/splits/set_<X>/random_seed<k>.csv.
    PU mask sinh bang src.benchmark.pu_masks.make_pu_masks tren dung split do.
"""
from __future__ import annotations

from typing import Dict, List, Optional

PRIMARY_CONFIG = "no_age_rec"
PRIMARY_N_FEATURES = 55
EMB_DIM = 64

PN_REFERENCE = "count"           # BCE khong trong so (pos_weight = 1)
PN_SENSITIVITY = "balanced"      # pos_weight = n_U / n_L (phan tich do nhay)
PN_LEGACY = "grid"               # cach cu: chon pos_weight trong luoi theo PR-AUC Val (ket qua da freeze)
PN_POLICIES = (PN_REFERENCE, PN_SENSITIVITY, PN_LEGACY)

NNPU_PRIOR_MODE = "A"            # U = {s = 0}
NNPU_PRIOR_SOURCE = "formula"    # pi_U = (1 - c) pi / (1 - c pi)

EARLY_STOP = {"metric": "pr_auc_val", "patience": 20, "max_epochs": 200, "restore_best": True,
              "tie": "keep earlier epoch (improve only if > best + 1e-12)"}
THRESHOLDS = {"primary": "t_val = argmax Macro-F1 on Val over all predicted probabilities (tie -> closest to 0.5)",
              "secondary": 0.5}

SPLIT_DIR = "data/processed/splits"
RANDOM_SEEDS = (0, 1, 2)
RANDOM_SPLIT_ALGORITHM = ("view1_group_count: groups sorted, permuted by numpy default_rng(seed), "
                          "same number of groups per split as temporal")

# Khoa trong tung luoi sieu tham so dieu khien trong so lop
WEIGHT_KEYS = {"mlp": "pos_weight", "lr": "class_weight", "xgb": "scale_pos_weight"}
_UNWEIGHTED = {"pos_weight": (1, 1.0), "class_weight": (None,), "scale_pos_weight": (1, 1.0)}


def _is_unweighted(key: str, value) -> bool:
    if value is None:
        return None in _UNWEIGHTED[key]
    if isinstance(value, str):
        return False
    return any(v is not None and float(value) == float(v) for v in _UNWEIGHTED[key])


def weight_kind(model: str, params: Dict) -> str:
    """'count' (khong trong so) | 'balanced' cho mot to hop sieu tham so."""
    key = WEIGHT_KEYS[model]
    v = params.get(key)
    if _is_unweighted(key, v):
        return PN_REFERENCE
    if v == "balanced":
        return PN_SENSITIVITY
    raise ValueError(f"{model}: gia tri {key}={v!r} khong thuoc count/balanced")


def filter_grid(grid: List[Dict], model: str, policy: str) -> List[Dict]:
    """Loc luoi theo chinh sach PN, giu nguyen thu tu (de quy tac chon / tie-break khong doi)."""
    if policy not in PN_POLICIES:
        raise ValueError(f"chinh sach PN khong hop le: {policy}")
    if policy == PN_LEGACY:
        return list(grid)
    out = [g for g in grid if weight_kind(model, g) == policy]
    if not out:
        raise ValueError(f"luoi {model} khong co to hop nao cho chinh sach {policy}")
    return out


def pi_full_from_counts(n: int, n_p: int) -> float:
    if n <= 0 or not 0 <= n_p <= n:
        raise ValueError(f"so dem khong hop le: n={n}, n_p={n_p}")
    return n_p / n


def prior_u_formula(c: float, pi_full: float) -> float:
    """pi_U = (1 - c) pi / (1 - c pi): ty le P that trong U = {s = 0} khi giu nhan ngau nhien ty le c (SCAR)."""
    if not 0.0 < c <= 1.0:
        raise ValueError(f"c phai trong (0, 1]: {c}")
    if not 0.0 <= pi_full < 1.0:
        raise ValueError(f"pi phai trong [0, 1): {pi_full}")
    if c >= 1.0:
        return 0.0
    return (1.0 - c) * pi_full / (1.0 - c * pi_full)


def prior_u_counts(n: int, n_p: int, n_l: int) -> float:
    """pi_U theo so dem thuc te (n_keep lam tron) - chi de doi chieu voi cong thuc."""
    return (n_p - n_l) / (n - n_l)


def describe() -> Dict:
    """Ban mo ta giao thuc ghi vao manifest/metadata."""
    return {"primary_config": PRIMARY_CONFIG, "n_features": PRIMARY_N_FEATURES, "missing_indicators": False,
            "emb_dim": EMB_DIM, "pn_reference": "count: unweighted BCE (pos_weight=1)",
            "pn_sensitivity": "balanced: pos_weight = n_U/n_L",
            "nnpu": {"prior_mode": NNPU_PRIOR_MODE, "U": "s == 0",
                     "prior": "pi_U = (1-c)*pi/(1-c*pi), pi = n_P/n (Train counts), c nominal"},
            "early_stopping": EARLY_STOP, "thresholds": THRESHOLDS,
            "random_split": {"dir": SPLIT_DIR, "file": "set_<X>/random_seed<k>.csv", "seeds": list(RANDOM_SEEDS),
                             "algorithm_if_created_by_view1": RANDOM_SPLIT_ALGORITHM}}


def regime_suffix(policy: Optional[str]) -> str:
    return "" if policy in (None, PN_LEGACY) else f"_pn_{policy}"
