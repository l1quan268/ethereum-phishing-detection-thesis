"""
Danh gia bo sung tu predictions DA LUU (khong huan luyen, khong sua ket qua cu):
  - tval_recheck.csv      : tinh lai metric tai nguong t_val cua tung run, so voi results.csv (kiem tra ghep sample_id)
  - results_fixed05.csv   : metric tai nguong co dinh 0.5 (toan bo, < 30 ngay, >= 30 ngay)
  - summary_fixed05.csv   : trung binh/do lech chuan qua seed (cung khoa voi summary.csv)
  - age_bucket_metrics.csv: metric theo 4 nhom tuoi (<1d, 1-7d, 7-30d, >=30d) tai t_val va 0.5
Nhan CHI lay cho cac mau Val/Test cua run (eval_labels.csv); khong doc nhan Train.
Ghi vao reports/view1/eval_thresholds/<source>/ (thu muc moi).

Chay:  python -m src.view1_account.eval_thresholds --sources baselines mlp
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.view1_account import metrics as M  # noqa: E402
from src.view1_account import run_store as store  # noqa: E402
from src.view1_account.train_baselines import summarize  # noqa: E402

OUT_DIR = "reports/view1/eval_thresholds"
MASK_DIR = "data/processed/pu_masks"
SOURCES: Dict[str, tuple] = {
    "baselines": ("reports/view1/baselines", "data/processed/view1/baselines"),
    "mlp": ("reports/view1/mlp", "data/processed/view1/mlp"),
    "mlp_nnpu_B": ("reports/view1/mlp_nnpu_B", "data/processed/view1/mlp_nnpu_B"),
    "mlp_nnpu_B_p0": ("reports/view1/mlp_nnpu_B_p0", "data/processed/view1/mlp_nnpu_B_p0"),
    "age_only": ("reports/view1/shortcut_age/age_only", "data/processed/view1/shortcut_age/age_only"),
    "ps_ablation_lr_xgb": ("reports/view1/ps/ablation_lr_xgb", "data/processed/view1/ps_ablation_lr_xgb"),
    "ps_ablation_mlp": ("reports/view1/ps/ablation_mlp", "data/processed/view1/ps_ablation_mlp"),
    "negative_control_lr_xgb": ("reports/view1/negative_control/lr_xgb", "data/processed/view1/negative_control_lr_xgb"),
    "negative_control_mlp": ("reports/view1/negative_control/mlp", "data/processed/view1/negative_control_mlp"),
    # giao thuc dong bo (2026-12-07): PN tham chieu count, do nhay balanced, nnPU A prior formula
    "baselines_pn_count": ("reports/view1/baselines_pn_count", "data/processed/view1/baselines_pn_count"),
    "baselines_pn_balanced": ("reports/view1/baselines_pn_balanced", "data/processed/view1/baselines_pn_balanced"),
    "mlp_pn_count": ("reports/view1/mlp_pn_count", "data/processed/view1/mlp_pn_count"),
    "mlp_pn_balanced": ("reports/view1/mlp_pn_balanced", "data/processed/view1/mlp_pn_balanced"),
    "mlp_nnpu_A": ("reports/view1/mlp_nnpu_A", "data/processed/view1/mlp_nnpu_A"),
}
BUCKETS = ["<1d", "1-7d", "7-30d", ">=30d"]
YOUNG = {"<1d", "1-7d", "7-30d"}
CHECK_COLS = ["roc_auc", "pr_auc", "macro_f1", "ece", "brier", "precision", "recall"]


def snap_threshold(thr: float, p_val, rel_tol: float = 1e-12) -> float:
    """t_val luon la mot xac suat Val (metrics.best_threshold). CSV doc/ghi co the lam lech vai ULP
    (vd. bang tong hop cu doc khong dung float_precision="round_trip") -> mau nam dung tai nguong bi lat nhan.
    Khoi phuc gia tri chinh xac: lay xac suat Val gan nhat neu cach <= rel_tol * max(1, |thr|); neu khong, giu nguyen."""
    p = np.asarray(p_val, dtype=float)
    if not len(p) or not np.isfinite(thr):
        return float(thr)
    i = int(np.argmin(np.abs(p - thr)))
    return float(p[i]) if abs(p[i] - thr) <= rel_tol * max(1.0, abs(thr)) else float(thr)


def _eval_labels(root: Path, set_name: str) -> pd.DataFrame:
    return pd.read_csv(Path(root) / MASK_DIR / f"set_{set_name}" / "eval_labels.csv").set_index("sample_id")


def evaluate_source(root: Path, report_dir: str, data_dir: str) -> Dict[str, pd.DataFrame]:
    root = Path(root)
    res = pd.read_csv(root / report_dir / "results.csv", float_precision="round_trip")
    thr_of = res.groupby("run_id").threshold.first()
    meta_cols = [c for c in ["run_id", "set", "protocol", "config", "model", "regime", "label_rate", "seed"] if c in res.columns]
    run_meta = res.drop_duplicates("run_id").set_index("run_id")[meta_cols[1:]]
    recheck, fixed, buckets = [], [], []
    for set_name in sorted(res["set"].unique()):
        pf = root / data_dir / f"predictions_set_{set_name}.parquet"
        preds = pd.read_parquet(pf)
        ev = _eval_labels(root, set_name)
        for rid, g in preds.groupby("run_id", sort=False):
            if rid not in thr_of.index:
                continue
            g = g[g.split.isin(["val", "test"])]
            thr_csv = float(thr_of[rid])
            thr = snap_threshold(thr_csv, g.loc[g.split == "val", "prob"])
            lab = ev.loc[g.sample_id]
            if lab.index.has_duplicates or g.sample_id.duplicated().any():
                raise ValueError(f"{rid}: trung sample_id")
            y, p = lab.y_true.to_numpy().astype(int), g.prob.to_numpy()
            ab = lab.age_bucket.to_numpy()
            for split in ("val", "test"):
                m_split = (g.split == split).to_numpy()
                subsets = {"all": m_split, "age_lt30d": m_split & np.isin(ab, list(YOUNG)),
                           "age_ge30d": m_split & ~np.isin(ab, list(YOUNG))}
                for sub, msk in subsets.items():
                    if msk.sum() == 0:
                        continue
                    a = M.all_metrics(y[msk], p[msk], thr)
                    old = res[(res.run_id == rid) & (res.eval_split == split) & (res.subset == sub)]
                    if len(old):
                        o = old.iloc[0]
                        diffs = [abs(a[c] - o[c]) for c in CHECK_COLS if c in o and np.isfinite(a[c]) and np.isfinite(o[c])]
                        recheck.append({"run_id": rid, "eval_split": split, "subset": sub,
                                        "n_match": int(a["n"] == o["n"]), "max_abs_diff": max(diffs) if diffs else 0.0,
                                        "thr_snap_abs": abs(thr - thr_csv)})
                    f = M.all_metrics(y[msk], p[msk], 0.5)
                    fixed.append({"run_id": rid, **run_meta.loc[rid].to_dict(), "threshold": 0.5, "threshold_rule": "fixed_0.5",
                                  "eval_split": split, "subset": sub, **f})
                for b in BUCKETS:
                    msk = m_split & (ab == b)
                    if msk.sum() == 0:
                        continue
                    for rule, t in (("val_opt", thr), ("fixed_0.5", 0.5)):
                        buckets.append({"run_id": rid, **run_meta.loc[rid].to_dict(), "eval_split": split,
                                        "age_bucket": b, "threshold_rule": rule, "threshold": t,
                                        **M.all_metrics(y[msk], p[msk], t)})
    fixed_df = pd.DataFrame(fixed)
    return {"tval_recheck": pd.DataFrame(recheck), "results_fixed05": fixed_df,
            "summary_fixed05": summarize(fixed_df) if len(fixed_df) else fixed_df,
            "age_bucket_metrics": pd.DataFrame(buckets)}


def main(argv=None, root: Path = ROOT) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", default=["baselines", "mlp"], choices=list(SOURCES))
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--tol", type=float, default=1e-9)
    a = ap.parse_args(argv)
    root = Path(root)
    rc = 0
    for src in a.sources:
        rep, dat = SOURCES[src]
        if not (root / rep / "results.csv").exists():
            print(f"[SKIP] {src}: chua co {rep}/results.csv")
            continue
        out = evaluate_source(root, rep, dat)
        d = root / a.out_dir / src
        for name, df in out.items():
            store.write_csv(d / f"{name}.csv", df)
        rc_ = out["tval_recheck"]
        bad = rc_[(rc_.max_abs_diff > a.tol) | (rc_.n_match == 0)] if len(rc_) else rc_
        status = "PASS" if len(rc_) and not len(bad) else "FAIL"
        if status == "FAIL":
            rc = 1
        print(f"[{status}] {src}: {rc_.run_id.nunique() if len(rc_) else 0} run, tval_recheck max diff = "
              f"{rc_.max_abs_diff.max() if len(rc_) else float('nan'):.3g} -> {d.relative_to(root).as_posix()}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
