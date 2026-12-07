"""
Kiem chung shortcut tuoi vi (View 1).

  age-only : LR/XGB chi dung dac trung tuoi ("age4" = 4 dac trung nhom age; "age_days"), PN-oracle temporal, 3 set.
             Goi nguyen train_baselines.run_one (khong sua spec/baseline). Co resume (exp_runner).
  tables   : tong hop 117 run MLP + baseline: cau hinh x nhom tuoi, muc giam qua tung buoc bo dac trung,
             khoang cach (>=30d) - (<30d). Khong huan luyen.
  probe    : linear probe h1 -> log(1 + age_days). Fit tren h1 Val (CV 5 fold theo group_id chon alpha),
             danh gia R^2 tren Test (toan bo, rieng P, rieng BE dung nhan Test). Them probe logistic >=30d.
             Tham chieu: (1) 55 dac trung dau vao da tien xu ly, (2) encoder khoi tao ngau nhien (can PyTorch).
             Khong dung nhan Train.

Chay:  python -m src.view1_account.shortcut_age age-only [--plan-only]
       python -m src.view1_account.shortcut_age tables
       python -m src.view1_account.shortcut_age probe
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.view1_account import exp_runner as ER  # noqa: E402
from src.view1_account import metrics as M  # noqa: E402
from src.view1_account import run_store as store  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account.models import LR_GRID, XGB_GRID, NumpyLogReg, xgboost_version  # noqa: E402
from src.view1_account.preprocess import Preprocessor  # noqa: E402

OUT = "reports/view1/shortcut_age"
AGE_ONLY_DIRS = ("reports/view1/shortcut_age/age_only", "data/processed/view1/shortcut_age/age_only")
FEATURE_SETS: Dict[str, List[str]] = {"age4": [f.name for f in spec.FEATURES if f.group == "age"], "age_days": ["age_days"]}
CONFIGS = list(spec.ABLATIONS)
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)


# ------------------------------------------------------------------ age-only
def age_only_runs(sets, models) -> List[ER.RunSpec]:
    return [ER.RunSpec(set=s, config=fs, model=m, regime="pn_oracle", label_rate=1.0, seed=0)
            for s in sets for fs in FEATURE_SETS for m in models]


def age_only(a, root: Path) -> int:
    if "xgb" in a.models and xgboost_version() is None:
        print("[CRITICAL] chua cai xgboost")
        return 3
    exp = ER.Experiment(name="age_only", report_dir=AGE_ONLY_DIRS[0], data_out=AGE_ONLY_DIRS[1],
                        fingerprint={"experiment": "age_only", "feature_sets": FEATURE_SETS, "lr_grid": LR_GRID,
                                     "xgb_grid": XGB_GRID, "xgboost": xgboost_version(), "labels": "pn_oracle temporal",
                                     "feature_spec_version": spec.VERSION})
    runs = age_only_runs(a.sets, a.models)
    return ER.run_experiment(exp, runs, ER.baseline_train_fn(lambda r: FEATURE_SETS[r.config]), root, ER.mode_of(a),
                             sys.argv[1:])


# ------------------------------------------------------------------ tables
def config_tables(root: Path) -> Dict[str, pd.DataFrame]:
    frames = []
    for p in ("reports/view1/mlp/summary.csv", "reports/view1/baselines/summary.csv"):
        if (Path(root) / p).exists():
            frames.append(pd.read_csv(Path(root) / p))
    s = pd.concat(frames, ignore_index=True)
    s = s[(s.protocol == "temporal") & (s.eval_split == "test")]
    keys = ["set", "model", "regime", "label_rate", "subset"]
    wide = []
    for m in ("macro_f1_mean", "pr_auc_mean", "roc_auc_mean"):
        w = s.pivot_table(index=keys, columns="config", values=m, aggfunc="first")
        w = w[[c for c in CONFIGS if c in w.columns]]
        w.columns = [f"{m.replace('_mean', '')}_{c}" for c in w.columns]
        wide.append(w)
    t = pd.concat(wide, axis=1).reset_index()
    for m in ("macro_f1", "roc_auc"):
        for a_, b_ in zip(CONFIGS[:-1], CONFIGS[1:]):
            if f"{m}_{a_}" in t and f"{m}_{b_}" in t:
                t[f"{m}_drop_{a_}_to_{b_}"] = t[f"{m}_{a_}"] - t[f"{m}_{b_}"]
    g = s.pivot_table(index=["set", "model", "regime", "label_rate", "config"], columns="subset",
                      values=["macro_f1_mean", "roc_auc_mean"], aggfunc="first")
    gap = pd.DataFrame(index=g.index)
    for m in ("macro_f1_mean", "roc_auc_mean"):
        if (m, "age_ge30d") in g and (m, "age_lt30d") in g:
            gap[f"{m.replace('_mean', '')}_ge30_minus_lt30"] = g[(m, "age_ge30d")] - g[(m, "age_lt30d")]
    # kiem tra tai tao: moi o cua bang rong la gia tri cua summary goc
    chk = s.set_index(keys + ["config"]).macro_f1_mean
    w0 = t.set_index(keys)
    diffs = [abs(w0.loc[tuple(k), f"macro_f1_{c}"] - v) for (*k, c), v in chk.items() if f"macro_f1_{c}" in w0.columns]
    return {"config_by_age": t, "age_gap": gap.reset_index(),
            "tables_recheck": pd.DataFrame([{"n_cells": len(diffs), "max_abs_diff": float(np.nanmax(diffs)) if diffs else 0.0}])}


# ------------------------------------------------------------------ probe
def ridge_fit(X, y, alpha):
    Xc = np.c_[np.ones(len(X)), X]
    reg = alpha * np.eye(Xc.shape[1])
    reg[0, 0] = 0.0
    return np.linalg.solve(Xc.T @ Xc + reg, Xc.T @ y)


def ridge_predict(w, X):
    return np.c_[np.ones(len(X)), X] @ w


def r2(y, yhat) -> float:
    ss = float(((y - y.mean()) ** 2).sum())
    return float(1 - ((y - yhat) ** 2).sum() / ss) if ss > 0 else float("nan")


def probe_representation(Zva, yva, gva, Zte, yte, lab_te, age_te, seed=0) -> Dict:
    mu, sd = Zva.mean(0), Zva.std(0)
    sd[sd < 1e-12] = 1.0
    A, B = (Zva - mu) / sd, (Zte - mu) / sd
    from src.view1_account.prior import group_folds
    folds = group_folds(pd.Series(gva), 5, seed)
    cv = {}
    for al in RIDGE_ALPHAS:
        pred = np.empty(len(yva))
        for k in range(5):
            w = ridge_fit(A[folds != k], yva[folds != k], al)
            pred[folds == k] = ridge_predict(w, A[folds == k])
        cv[al] = r2(yva, pred)
    best = max(RIDGE_ALPHAS, key=lambda x: (cv[x], -x))
    w = ridge_fit(A, yva, best)
    yhat = ridge_predict(w, B)
    out = {"alpha": best, "r2_val_cv": cv[best], "r2_test": r2(yte, yhat),
           "r2_test_P": r2(yte[lab_te == 1], yhat[lab_te == 1]), "r2_test_BE": r2(yte[lab_te == 0], yhat[lab_te == 0])}
    zva, zte = (age_te[0] >= 30).astype(int), (age_te[1] >= 30).astype(int)
    if 0 < zva.sum() < len(zva) and 0 < zte.sum() < len(zte):
        m = NumpyLogReg(C=1.0).fit(A, zva)
        out["auc_ge30d_test"] = M.roc_auc(zte, m.predict_proba(B))
    else:
        out["auc_ge30d_test"] = float("nan")
    return out


def probe(a, root: Path) -> int:
    from src.view1_account.build_features import load_features
    idx_p = Path(root) / "data/processed/view1/h1/h1_index.csv"
    if not idx_p.exists():
        print("[SKIP] chua co h1 (chay export_h1 truoc)")
        return 0
    idx = pd.read_csv(idx_p)
    idx = idx[(idx.protocol == "temporal") & (idx.config == spec.PRIMARY_CONFIG)]
    sel = idx[((idx.regime == "pn_oracle") & (idx.seed == 0)) | ((idx.regime == "pn_naive") & np.isclose(idx.label_rate, 0.5) & (idx.seed == 0))
              | ((idx.regime == "nnpu_B_oracle") & np.isclose(idx.label_rate, 0.5) & (idx.seed == 0))]
    rows = []
    for _, r in sel.iterrows():
        d = Path(root) / r.export_dir
        man = store.read_json(d / "manifest.json")
        va, te = pd.read_parquet(d / "val.parquet"), pd.read_parquet(d / "test.parquet")
        hcols = [c for c in va.columns if c.startswith("h1_")]
        F, meta = load_features(r.set, "full", root=root)
        meta = meta.set_index("sample_id")
        ev = pd.read_csv(Path(root) / f"data/processed/pu_masks/set_{r.set}/eval_labels.csv").set_index("sample_id")
        age_va, age_te = F.loc[va.sample_id, "age_days"].to_numpy(), F.loc[te.sample_id, "age_days"].to_numpy()
        yva, yte = np.log1p(np.clip(age_va, 0, None)), np.log1p(np.clip(age_te, 0, None))
        gva = meta.loc[va.sample_id, "group_id"].to_numpy()
        lab_te = ev.loc[te.sample_id, "y_true"].to_numpy()
        reps = {"h1": (va[hcols].to_numpy(np.float64), te[hcols].to_numpy(np.float64))}
        pre = Preprocessor.from_dict(man["preprocessor"])
        cols = man["input_columns"]
        Xva = pre.transform(F.loc[va.sample_id])[:, [pre.out_columns.index(c) for c in cols]]
        Xte = pre.transform(F.loc[te.sample_id])[:, [pre.out_columns.index(c) for c in cols]]
        reps["input_features"] = (Xva, Xte)
        if not a.no_random_ref:
            try:
                import torch  # noqa: F401
                from src.view1_account import mlp as MLP
                MLP.configure_determinism()
                MLP.seed_everything(0)
                enc = MLP.MLPEncoder(len(cols))
                reps["random_encoder"] = (MLP.embed(enc, Xva).astype(np.float64), MLP.embed(enc, Xte).astype(np.float64))
            except ImportError:
                print("[WARN] khong co PyTorch -> bo qua tham chieu encoder ngau nhien")
        for name, (Zva, Zte) in reps.items():
            res = probe_representation(Zva, yva, gva, Zte, yte, lab_te, (age_va, age_te))
            rows.append({"run_id": r.run_id, "set": r.set, "regime": r.regime, "label_rate": r.label_rate,
                         "representation": name, "dim": Zva.shape[1], "n_val": len(yva), "n_test": len(yte), **res})
    out = pd.DataFrame(rows)
    store.write_csv(Path(root) / OUT / "h1_age_probe.csv", out)
    print(out.round(3).to_string(index=False) if len(out) else "[WARN] khong co run phu hop trong h1_index.csv")
    return 0


def main(argv=None, root: Path = ROOT) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = ER.add_common_args(sub.add_parser("age-only"))
    p1.add_argument("--sets", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    p1.add_argument("--models", nargs="+", default=["lr", "xgb"], choices=["lr", "xgb"])
    sub.add_parser("tables")
    p3 = sub.add_parser("probe")
    p3.add_argument("--no-random-ref", action="store_true")
    a = ap.parse_args(argv)
    root = Path(root)
    if a.cmd == "age-only":
        return age_only(a, root)
    if a.cmd == "tables":
        out = config_tables(root)
        for k, df in out.items():
            store.write_csv(root / OUT / f"{k}.csv", df)
        rc = out["tables_recheck"].iloc[0]
        st = "PASS" if rc.max_abs_diff <= 1e-12 else "FAIL"
        print(f"[{st}] tables: {int(rc.n_cells)} o, max diff {rc.max_abs_diff:.3g} -> {OUT}")
        return 0 if st == "PASS" else 1
    return probe(a, root)


if __name__ == "__main__":
    raise SystemExit(main())
