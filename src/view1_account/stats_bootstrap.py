"""
Bootstrap theo nhom (group_id) cho Test. Lay mau lai NHOM co hoan lai (P va cac BE ghep cap di cung nhau).

group_bootstrap(...)        : CI cho mot metric
paired_group_bootstrap(...) : CI cho hieu (B - A) cua hai du doan tren CUNG mau

Chay:  python -m src.view1_account.stats_bootstrap        # PN-naive vs nnPU (cung set, c, seed, cau hinh), Test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.view1_account import metrics as M  # noqa: E402
from src.view1_account import run_store as store  # noqa: E402

N_BOOT, SEED, ALPHA = 1000, 0, 0.05
OUT = "reports/view1/final/bootstrap_pn_vs_nnpu.csv"


def fast_roc_auc(y, p) -> float:
    """Giong metrics.roc_auc (hang trung binh cho diem bang nhau) nhung vector hoa."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    _, inv, cnt = np.unique(p[order], return_inverse=True, return_counts=True)
    avg = np.cumsum(cnt) - (cnt - 1) / 2.0
    ranks = np.empty(len(p))
    ranks[order] = avg[inv]
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metric_fns(thr_a: float, thr_b: float) -> Dict[str, tuple]:
    mf = lambda t: (lambda y, p: M.threshold_metrics(y, p, t)["macro_f1"])  # noqa: E731
    return {"pr_auc": (M.pr_auc, M.pr_auc), "roc_auc": (fast_roc_auc, fast_roc_auc), "ece": (M.ece, M.ece),
            "brier": (M.brier, M.brier), "macro_f1_tval": (mf(thr_a), mf(thr_b)), "macro_f1_0.5": (mf(0.5), mf(0.5))}


def _resample_index(groups: np.ndarray, rng: np.random.Generator):
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    def draw():
        pick = rng.integers(0, len(uniq), len(uniq))
        return np.concatenate([members[i] for i in pick])
    return draw


def group_bootstrap(y, p, groups, fn: Callable, n_boot: int = N_BOOT, seed: int = SEED, alpha: float = ALPHA) -> Dict:
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    draw = _resample_index(groups, np.random.default_rng(seed))
    vals = []
    for _ in range(n_boot):
        i = draw()
        v = fn(y[i], p[i])
        if np.isfinite(v):
            vals.append(v)
    return {"estimate": float(fn(y, p)), "lo": float(np.quantile(vals, alpha / 2)), "hi": float(np.quantile(vals, 1 - alpha / 2)),
            "n_boot_valid": len(vals)}


def paired_group_bootstrap(y, p_a, p_b, groups, fn_a: Callable, fn_b: Callable = None, n_boot: int = N_BOOT,
                           seed: int = SEED, alpha: float = ALPHA) -> Dict:
    fn_b = fn_b or fn_a
    y, p_a, p_b, groups = (np.asarray(v) for v in (y, p_a, p_b, groups))
    draw = _resample_index(groups, np.random.default_rng(seed))
    diffs = []
    for _ in range(n_boot):
        i = draw()
        d = fn_b(y[i], p_b[i]) - fn_a(y[i], p_a[i])
        if np.isfinite(d):
            diffs.append(d)
    a, b = float(fn_a(y, p_a)), float(fn_b(y, p_b))
    lo, hi = float(np.quantile(diffs, alpha / 2)), float(np.quantile(diffs, 1 - alpha / 2))
    return {"a": a, "b": b, "diff": b - a, "diff_lo": lo, "diff_hi": hi, "ci_excludes_0": bool(lo > 0 or hi < 0),
            "n_boot_valid": len(diffs)}


def compare_pn_nnpu(root: Path, n_boot: int = N_BOOT) -> pd.DataFrame:
    root = Path(root)
    pn = pd.read_csv(root / "reports/view1/mlp/results.csv", float_precision="round_trip")
    nn = pd.read_csv(root / "reports/view1/mlp_nnpu_B/results.csv", float_precision="round_trip")
    rows = []
    for (s, cfg, c, seed), g in nn[(nn.protocol == "temporal")].groupby(["set", "config", "label_rate", "seed"]):
        base = pn[(pn.protocol == "temporal") & (pn["set"] == s) & (pn.config == cfg) & (pn.regime == "pn_naive")
                  & np.isclose(pn.label_rate, c) & (pn.seed == seed)]
        if base.empty:
            continue
        rid_a, thr_a = base.run_id.iloc[0], float(base.threshold.iloc[0])
        pa = pd.read_parquet(root / f"data/processed/view1/mlp/predictions_set_{s}.parquet")
        pb = pd.read_parquet(root / f"data/processed/view1/mlp_nnpu_B/predictions_set_{s}.parquet")
        ev = pd.read_csv(root / f"data/processed/pu_masks/set_{s}/eval_labels.csv").set_index("sample_id")
        meta = pd.read_csv(root / f"data/processed/view1/set_{s}/meta.csv").set_index("sample_id")
        A = pa[(pa.run_id == rid_a) & (pa.split == "test")].set_index("sample_id").sort_index()
        for rid_b, gb in g.groupby("run_id"):
            thr_b = float(gb.threshold.iloc[0])
            B = pb[(pb.run_id == rid_b) & (pb.split == "test")].set_index("sample_id").sort_index()
            if not A.index.equals(B.index):
                raise ValueError(f"mau Test khac nhau: {rid_a} vs {rid_b}")
            y = ev.loc[A.index, "y_true"].to_numpy()
            grp = meta.loc[A.index, "group_id"].to_numpy()
            for name, (fa, fb) in metric_fns(thr_a, thr_b).items():
                r = paired_group_bootstrap(y, A.prob.to_numpy(), B.prob.to_numpy(), grp, fa, fb, n_boot)
                rows.append({"set": s, "config": cfg, "label_rate": c, "seed": seed, "run_a": rid_a, "run_b": rid_b,
                             "regime_b": gb.regime.iloc[0], "metric": name, **r})
    return pd.DataFrame(rows)


def main(argv=None, root: Path = ROOT) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    root = Path(root)
    if not (root / "reports/view1/mlp_nnpu_B/results.csv").exists():
        print("[SKIP] chua co ket qua nnPU (reports/view1/mlp_nnpu_B/results.csv)")
        return 0
    df = compare_pn_nnpu(root, a.n_boot)
    store.write_csv(root / OUT, df)
    print(f"[OK] {len(df)} dong -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
