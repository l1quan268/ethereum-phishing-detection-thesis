"""
Negative control View 1: nhan Train xao tron (giu so P), pipeline giu nguyen hoan toan.

Nhan Train = nhan PU mask c = 1.0 (mask seed 0) hoan vi bang numpy.random.default_rng(perm_seed) giua cac mau Train.
Nhan Val/Test giu nguyen (chon to hop, nguong tren Val nhu binh thuong). Cau hinh no_age_rec, temporal.
Ky vong: ROC-AUC Test ~ 0.5, PR-AUC Test ~ ty le duong.

Quy tac (moi cap mo hinh x set, K seed hoan vi, mac dinh K = 10):
  PASS : |mean - 0.5| <= 0.05 va khong run nao > 0.60  (dung quy tac da thong nhat).
  FAIL : mean > 0.5 + max(0.05, 3*sd_null/sqrt(K))  hoac  mot run > max(0.60, q99.5_null)
         -> tin hieu tren muc ngau nhien co he thong / vuot pham vi null -> DUNG, dieu tra leakage.
  WARN : con lai (vd. mot run trong (0.60, q99.5_null], mean < 0.45, hoac K < 5): ghi ro ly do.
Null tham chieu (null_reference.csv): AUC tren Test cua 2 x 5000 huong tuyen tinh ngau nhien trong khong gian
dac trung da chuan hoa (Preprocessor fit chi tren Train, ca ban chuan hoa va ban lam trang). Khong dung nhan
Train, khong huan luyen, khong chon gi. Ly do: khi dac trung phan biet tot, mo hinh hoc tren nhan xao tron van
cho ra mot huong ngau nhien, nen AUC Test dao dong quanh 0.5 voi do rong khong giam theo co mau.

Chay:  python -m src.view1_account.negative_control --models lr xgb
       python -m src.view1_account.negative_control --models mlp --device cuda
       python -m src.view1_account.negative_control --check
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.view1_account import exp_runner as ER  # noqa: E402
from src.view1_account import run_store as store  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account.models import LR_GRID, XGB_GRID, xgboost_version  # noqa: E402

DIRS = {"lr_xgb": ("reports/view1/negative_control/lr_xgb", "data/processed/view1/negative_control_lr_xgb"),
        "mlp": ("reports/view1/negative_control/mlp", "data/processed/view1/negative_control_mlp")}
CHECK_OUT = "reports/view1/negative_control/negative_control_check.csv"
NULL_OUT = "reports/view1/negative_control/null_reference.csv"
PERM_SEEDS = tuple(range(10))
TOL, MAX_SINGLE, MIN_SEEDS = 0.05, 0.60, 5
N_DIRECTIONS, NULL_SEED, NULL_Q = 5000, 0, 0.995


def permuted_labels(sd, r: ER.RunSpec):
    L = ER.oracle_labels(sd, r)
    s = L["s_train"]
    perm = np.random.default_rng(int(r.extra["perm_seed"])).permutation(s.to_numpy())
    L["s_train"] = pd.Series(perm, index=s.index, name=s.name).astype(int)
    if int(L["s_train"].sum()) != int(s.sum()):
        raise AssertionError("hoan vi lam doi so P")
    return L


def plan(sets, models, seeds):
    return [ER.RunSpec(set=s, config=spec.PRIMARY_CONFIG, model=m, regime="negctl_shuffled", label_rate=1.0, seed=sd,
                       extra={"perm_seed": int(sd)}) for s in sets for m in models for sd in seeds]


def _auc_columns(y: np.ndarray, S: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    r = rankdata(S, axis=0)
    n1 = int(y.sum()); n0 = len(y) - n1
    return (r[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def null_reference(root: Path, set_name: str, n_dir: int = N_DIRECTIONS, seed: int = NULL_SEED) -> dict:
    """Phan bo AUC Test cua huong tuyen tinh ngau nhien (khong dung nhan Train, khong huan luyen)."""
    from src.view1_account.preprocess import Preprocessor
    from src.view1_account.train_baselines import SetData
    sd = SetData(set_name, root)
    cols = spec.feature_names(spec.PRIMARY_CONFIG)
    tr, te = sd.ids("train"), sd.ids("test")
    pre = Preprocessor(cols, mode="linear").fit(sd.X.loc[tr])
    Xtr, Xte = pre.transform(sd.X.loc[tr]), pre.transform(sd.X.loc[te])
    y = sd.y_eval.loc[te].to_numpy().astype(int)
    d = Xtr.shape[1]
    ev, V = np.linalg.eigh(np.cov(Xtr, rowvar=False) + 1e-3 * np.eye(d))
    W = V @ np.diag(np.clip(ev, 1e-6, None) ** -0.5) @ V.T
    rng = np.random.default_rng(seed)
    aucs = []
    for start in range(0, n_dir, 1000):
        Z = rng.standard_normal((d, min(1000, n_dir - start)))
        aucs += [_auc_columns(y, Xte @ Z), _auc_columns(y, Xte @ (W @ Z))]
    a = np.concatenate(aucs)
    return {"set": set_name, "n_directions": int(len(a)), "n_test": int(len(y)), "null_mean": float(a.mean()),
            "null_sd": float(a.std()), "null_q95": float(np.quantile(a, 0.95)), "null_q99": float(np.quantile(a, 0.99)),
            "null_q995": float(np.quantile(a, NULL_Q))}


def _status(row) -> tuple:
    k = int(row.n_runs)
    band = max(TOL, 3 * row.null_sd / np.sqrt(k))
    single = max(MAX_SINGLE, row.null_q995)
    if row.roc_auc_mean > 0.5 + band:
        return "FAIL", f"mean {row.roc_auc_mean:.3f} > {0.5 + band:.3f} (tren ngau nhien co he thong)"
    if row.roc_auc_max > single:
        return "FAIL", f"max {row.roc_auc_max:.3f} > {single:.3f} (vuot q99.5 null)"
    if abs(row.roc_auc_mean - 0.5) <= TOL and row.roc_auc_max <= MAX_SINGLE and k >= MIN_SEEDS:
        return "PASS", ""
    why = []
    if k < MIN_SEEDS:
        why.append(f"chi {k} seed (< {MIN_SEEDS})")
    if row.roc_auc_mean < 0.5 - TOL:
        why.append(f"mean {row.roc_auc_mean:.3f} < {0.5 - TOL:.2f} (duoi ngau nhien, khong phai dau hieu leakage)")
    elif abs(row.roc_auc_mean - 0.5) > TOL:
        why.append(f"mean {row.roc_auc_mean:.3f} ngoai 0.5+-{TOL} nhung trong dai 3SE null +-{band:.3f}")
    if row.roc_auc_max > MAX_SINGLE:
        why.append(f"max {row.roc_auc_max:.3f} > {MAX_SINGLE} nhung <= q99.5 null {row.null_q995:.3f}")
    return "WARN", "; ".join(why)


def check(root: Path) -> pd.DataFrame:
    root = Path(root)
    frames = [pd.read_csv(root / rep / "results.csv") for rep, _ in DIRS.values() if (root / rep / "results.csv").exists()]
    if not frames:
        return pd.DataFrame()
    r = pd.concat(frames, ignore_index=True)
    t = r[(r.eval_split == "test") & (r.subset == "all")]
    g = t.groupby(["model", "set"]).agg(n_runs=("seed", "nunique"), roc_auc_mean=("roc_auc", "mean"),
                                        roc_auc_sd=("roc_auc", "std"), roc_auc_min=("roc_auc", "min"),
                                        roc_auc_max=("roc_auc", "max"), pr_auc_mean=("pr_auc", "mean"),
                                        pos_rate=("pos_rate", "first")).reset_index()
    nf = root / NULL_OUT
    old = pd.read_csv(nf) if nf.exists() else pd.DataFrame(columns=["set"])
    need = sorted(set(g["set"]) - set(old["set"]))
    if need:
        old = pd.concat([old, pd.DataFrame([null_reference(root, s) for s in need])], ignore_index=True).sort_values("set")
        store.write_csv(nf, old)
    g = g.merge(old, on="set", how="left")
    st = [_status(row) for row in g.itertuples()]
    g["status"] = [a for a, _ in st]
    g["reason"] = [b for _, b in st]
    return g


def main(argv=None, root: Path = ROOT) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = ER.add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--models", nargs="+", default=["lr", "xgb"], choices=["lr", "xgb", "mlp"])
    ap.add_argument("--sets", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(PERM_SEEDS))
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--check", action="store_true", help="chi danh gia PASS/FAIL tu ket qua da co")
    a = ap.parse_args(argv)
    root = Path(root)
    if not a.check:
        fam = "mlp" if a.models == ["mlp"] else "lr_xgb"
        if fam == "lr_xgb" and "mlp" in a.models:
            print("[CRITICAL] chay lr/xgb va mlp o hai lenh rieng")
            return 2
        fp = {"experiment": "negative_control", "config": spec.PRIMARY_CONFIG,
              "labels": "pu_mask c=1.0 seed 0, permuted among Train by numpy default_rng(perm_seed)",
              "feature_spec_version": spec.VERSION}
        if fam == "lr_xgb":
            if "xgb" in a.models and xgboost_version() is None:
                print("[CRITICAL] chua cai xgboost")
                return 3
            fp.update({"lr_grid": LR_GRID, "xgb_grid": XGB_GRID, "xgboost": xgboost_version()})
            fn = ER.baseline_train_fn(lambda r: spec.feature_names(r.config), permuted_labels)
        else:
            try:
                device, info = ER.torch_fingerprint(a.device)
            except store.StoreError as e:
                print(f"[CRITICAL] {e}")
                return 2
            from src.view1_account import mlp as MLP
            fp.update({"grid": MLP.MLP_GRID, "train_config": MLP.train_config_dict(MLP.TrainConfig()),
                       "device": device, "torch": info.get("torch")})
            fn = ER.mlp_train_fn(lambda r: spec.feature_names(r.config), permuted_labels, device)
        rep, dat = DIRS[fam]
        exp = ER.Experiment(name=f"negative_control_{fam}", report_dir=rep, data_out=dat, fingerprint=fp)
        rc = ER.run_experiment(exp, plan(a.sets, a.models, a.seeds), fn, root, ER.mode_of(a), sys.argv[1:])
        if rc != 0 or ER.mode_of(a) != "train":
            return rc
    g = check(root)
    if g.empty:
        print("[SKIP] chua co ket qua negative control")
        return 0
    store.write_csv(root / CHECK_OUT, g)
    show = ["model", "set", "n_runs", "roc_auc_mean", "roc_auc_min", "roc_auc_max", "null_sd", "null_q995", "status"]
    print(g[show].round(3).to_string(index=False))
    for row in g[g.status != "PASS"].itertuples():
        print(f"  [{row.status}] {row.model}/{row.set}: {row.reason}")
    if (g.status == "FAIL").any():
        print("[FAIL] negative control vuot nguong -> DUNG, dieu tra leakage")
        return 1
    print("[WARN] negative control: xem ly do o tren" if (g.status == "WARN").any() else "[PASS] negative control")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
