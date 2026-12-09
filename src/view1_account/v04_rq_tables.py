#!/usr/bin/env python3
"""
V04 - Bang ket qua RQ1 / RQ2 cho View 1 tu cac file V02 (khong can torch).

Dau vao : reports/view1/v02_<X>.csv              temporal_default
          reports/view1/v02_<X>_random.csv       random_seed0/1/2 (--split random)
          reports/view1/v02_<X>_cut_*.csv         cac moc temporal khac
Dau ra  : reports/view1/rq/
            rq1/rq1_temporal_vs_random.csv     temporal_default vs random, ghep cap theo (set, model, c, loss, seed)
                                               delta = temporal - random (am: random danh gia cao hon)
            rq1/rq1_cutoffs.csv                moi moc temporal: trung binh +- SD qua seed
            rq2/rq2_label_rate.csv             delta PR-AUC(c) = PR-AUC(c) - PR-AUC(c = 1), cung model/loss/seed
            rq2/rq2_nnpu_vs_pn.csv             MLP nnPU - MLP PN, ghep cap theo (set, cutoff, c, seed); so seed nnPU thang
Ghi chu : n = so seed (mac dinh 3) -> bao cao trung binh +- SD va so lan thang, khong ket luan y nghia thong ke.
Chay    : python -m src.view1_account.v04_rq_tables
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METRICS = ["pr_auc", "roc_auc", "macro_f1_tval", "recall_p_tval", "ece", "brier"]


def load(rep: Path) -> pd.DataFrame:
    parts = [pd.read_csv(f) for f in sorted(rep.glob("v02_*.csv"))
             if not f.stem.endswith(("_summary", "_months"))]
    if not parts:
        raise SystemExit(f"khong thay {rep}/v02_<X>*.csv - chay src.view1_account.v02_train truoc")
    R = pd.concat(parts, ignore_index=True)
    R["pn_weight"] = R["pn_weight"].fillna("-")
    return R


def fmt(x: pd.Series) -> str:
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}" if len(x) > 1 else f"{x.mean():.3f}"


def paired(A: pd.DataFrame, B: pd.DataFrame, key: list, group: list) -> pd.DataFrame:
    """delta = A - B ghep theo key; tong hop theo group."""
    J = A.set_index(key)[METRICS].join(B.set_index(key)[METRICS], lsuffix="_a", rsuffix="_b", how="inner").reset_index()
    if J.empty:
        return J
    for m in METRICS:
        J[f"d_{m}"] = J[f"{m}_a"] - J[f"{m}_b"]
    out = J.groupby(group).agg(n=("seed", "size"), **{f"a_{m}": (f"{m}_a", fmt) for m in ("pr_auc", "macro_f1_tval")},
                               **{f"b_{m}": (f"{m}_b", fmt) for m in ("pr_auc", "macro_f1_tval")},
                               **{f"delta_{m}": (f"d_{m}", fmt) for m in METRICS},
                               a_wins_pr_auc=("d_pr_auc", lambda x: int((x > 0).sum())))
    return out.reset_index()


def main(argv=None, root: Path = ROOT) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report-dir", default="reports/view1")
    a = ap.parse_args(argv)
    rep = Path(root) / a.report_dir
    R = load(rep)
    out = rep / "rq"
    (out / "rq1").mkdir(parents=True, exist_ok=True)
    (out / "rq2").mkdir(parents=True, exist_ok=True)
    cfg = ["set", "model", "feature_setting", "loss", "pn_weight", "c"]

    T = R[R.cutoff == "temporal_default"]
    Q = R[R.split_mode == "random"]
    rq1 = paired(T, Q, cfg + ["seed"], cfg).rename(columns=lambda c: c.replace("a_", "temporal_", 1)
                                                    .replace("b_", "random_", 1) if c[:2] in ("a_", "b_") else c)
    rq1.to_csv(out / "rq1/rq1_temporal_vs_random.csv", index=False)
    cut = R[R.split_mode == "temporal"].groupby(cfg + ["cutoff"]).agg(
        n=("seed", "size"), **{m: (m, fmt) for m in METRICS}).reset_index()
    cut.to_csv(out / "rq1/rq1_cutoffs.csv", index=False)

    base = R[R.c == 1.0].drop(columns="c")
    k = ["set", "model", "feature_setting", "split_mode", "cutoff", "pn_weight", "seed"]
    L = R.merge(base[k + ["pr_auc"]], on=k, suffixes=("", "_c1"), how="inner")
    L = L[L.loss == "pn"].assign(delta_pr_auc_vs_c1=lambda x: x.pr_auc - x.pr_auc_c1)
    rq2a = L.groupby(["set", "model", "cutoff", "pn_weight", "c"]).agg(
        n=("seed", "size"), pr_auc=("pr_auc", fmt), delta_pr_auc_vs_c1=("delta_pr_auc_vs_c1", fmt)).reset_index()
    rq2a.to_csv(out / "rq2/rq2_label_rate.csv", index=False)

    mlp = R[(R.model == "mlp") & (R.c < 1.0)]
    k2 = ["set", "feature_setting", "split_mode", "cutoff", "c", "seed"]
    rq2b = paired(mlp[mlp.loss == "nnpu"], mlp[mlp.loss == "pn"], k2, ["set", "feature_setting", "cutoff", "c"])
    rq2b = rq2b.rename(columns=lambda c: c.replace("a_", "nnpu_", 1).replace("b_", "pn_", 1)
                       if c[:2] in ("a_", "b_") else c)
    rq2b.to_csv(out / "rq2/rq2_nnpu_vs_pn.csv", index=False)

    for name, df in [("RQ1 temporal vs random", rq1), ("RQ2 nhan thieu (PN)", rq2a), ("RQ2 nnPU - PN (MLP)", rq2b)]:
        print(f"\n== {name} ==")
        print(df.to_string(index=False) if len(df) else "(chua co du lieu ghep cap)")
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
