"""
Kiem chung PS circularity (View 1). Ket luan chi o dang "B GIAM PS circularity", khong bao gio "loai bo hoan toan".

  matched      : ghep A va B theo (group_id, address), cung split, mot-mot. So sanh mo hinh A (dac trung A) va
                 mo hinh B (dac trung B) tren CUNG mau Test bang predictions da luu (MLP, LR, XGB; no_age_rec, full),
                 kem bootstrap co cap theo group_id. Dia chi chi dung de ghep, khong ghi ra file.
  feature-delta: chenh lech dac trung A - B tren mau khop; AUC don bien tren Val/Test cua A va B; danh dau dac trung
                 gan rui ro PS con phan biet manh o B (dau vet gian tiep). Chi dung nhan Val/Test.
  cross-set    : ap checkpoint MLP PN-oracle cua A len dac trung B cua mau Test khop va nguoc lai (can PyTorch);
                 kiem tra tai tao predictions da luu khi ap dung tren chinh set cua no.
  ablation     : bo 20 dac trung gan rui ro PS khoi no_age_rec (con 35), PN-oracle temporal.
                 --models lr xgb (thu muc ablation_lr_xgb) hoac --models mlp (thu muc ablation_mlp, can PyTorch).

Chay:  python -m src.view1_account.ps_circularity matched | feature-delta | cross-set --device cuda
       python -m src.view1_account.ps_circularity ablation --models lr xgb
       python -m src.view1_account.ps_circularity ablation --models mlp --sets B C --device cuda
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
from src.view1_account import exp_runner as ER  # noqa: E402
from src.view1_account import metrics as M  # noqa: E402
from src.view1_account import run_store as store  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account import stats_bootstrap as SB  # noqa: E402
from src.view1_account.models import LR_GRID, XGB_GRID, xgboost_version  # noqa: E402

OUT = "reports/view1/ps"
SAMPLES = "data/interim/benchmark_daas/samples_{}.csv"
PUBLIC = ["sample_id", "group_id", "address", "split"]
NOPS_CONFIG = "no_age_rec_noPS"
PS_FEATURES = [f.name for f in spec.FEATURES if "PS" in f.risks]
NOPS_COLS = [c for c in spec.feature_names(spec.PRIMARY_CONFIG) if c not in PS_FEATURES]
ABL_DIRS = {"lr_xgb": ("reports/view1/ps/ablation_lr_xgb", "data/processed/view1/ps_ablation_lr_xgb"),
            "mlp": ("reports/view1/ps/ablation_mlp", "data/processed/view1/ps_ablation_mlp")}
SOURCES = {"lr": ("reports/view1/baselines", "data/processed/view1/baselines"),
           "xgb": ("reports/view1/baselines", "data/processed/view1/baselines"),
           "mlp": ("reports/view1/mlp", "data/processed/view1/mlp")}


def read_public(root: Path, set_name: str) -> pd.DataFrame:
    return pd.read_csv(Path(root) / SAMPLES.format(set_name), usecols=PUBLIC)


def matched_pairs(root: Path, a: str = "A", b: str = "B") -> pd.DataFrame:
    A, B = read_public(root, a), read_public(root, b)
    m = A.merge(B, on=["group_id", "address"], suffixes=("_a", "_b"))
    m = m[m.split_a == m.split_b]
    if m.sample_id_a.duplicated().any() or m.sample_id_b.duplicated().any():
        raise ValueError("ghep A-B khong mot-mot")
    return m[["sample_id_a", "sample_id_b", "group_id", "split_a"]].rename(columns={"split_a": "split"}).reset_index(drop=True)


def _eval(root, s):
    return pd.read_csv(Path(root) / f"data/processed/pu_masks/set_{s}/eval_labels.csv").set_index("sample_id")


def matched_compare(root: Path, n_boot: int = SB.N_BOOT) -> Dict[str, pd.DataFrame]:
    root = Path(root)
    pairs = matched_pairs(root)
    te = pairs[pairs.split == "test"]
    evA, evB = _eval(root, "A"), _eval(root, "B")
    yA, yB = evA.loc[te.sample_id_a, "y_true"].to_numpy(), evB.loc[te.sample_id_b, "y_true"].to_numpy()
    if not np.array_equal(yA, yB):
        raise ValueError("nhan cua cap khop A/B khong trung")
    cnt = pairs.groupby("split").size().rename("n_pairs").reset_index()
    for sp in ("val", "test"):
        q = pairs[pairs.split == sp]
        cnt.loc[cnt.split == sp, "n_P"] = int(evA.loc[q.sample_id_a, "y_true"].sum())
    rows = []
    for model, (rep, dat) in SOURCES.items():
        if not (root / rep / "results.csv").exists():
            continue
        res = pd.read_csv(root / rep / "results.csv", float_precision="round_trip")
        res = res[(res.model == model) & (res.protocol == "temporal") & (res.regime == "pn_oracle")]
        for cfg in (spec.PRIMARY_CONFIG, "full"):
            for seed in sorted(res[res.config == cfg].seed.unique()):
                ra = res[(res["set"] == "A") & (res.config == cfg) & (res.seed == seed)]
                rb = res[(res["set"] == "B") & (res.config == cfg) & (res.seed == seed)]
                if ra.empty or rb.empty:
                    continue
                pa = pd.read_parquet(root / dat / "predictions_set_A.parquet")
                pb = pd.read_parquet(root / dat / "predictions_set_B.parquet")
                PA = pa[pa.run_id == ra.run_id.iloc[0]].set_index("sample_id").loc[te.sample_id_a, "prob"].to_numpy()
                PB = pb[pb.run_id == rb.run_id.iloc[0]].set_index("sample_id").loc[te.sample_id_b, "prob"].to_numpy()
                ta, tb = float(ra.threshold.iloc[0]), float(rb.threshold.iloc[0])
                for name, (fa, fb) in SB.metric_fns(ta, tb).items():
                    r = SB.paired_group_bootstrap(yA, PA, PB, te.group_id.to_numpy(), fa, fb, n_boot)
                    rows.append({"model": model, "config": cfg, "seed": seed, "metric": name, "n_test_pairs": len(te),
                                 "A": r["a"], "B": r["b"], "B_minus_A": r["diff"], "lo": r["diff_lo"], "hi": r["diff_hi"],
                                 "ci_excludes_0": r["ci_excludes_0"]})
    return {"ps_matched_AB": pd.DataFrame(rows), "matched_pairs_counts": cnt,
            "matched_pairs": pairs.drop(columns=["group_id"])}


def feature_delta(root: Path) -> pd.DataFrame:
    from src.view1_account.build_features import load_features
    root = Path(root)
    pairs = matched_pairs(root)
    FA, _ = load_features("A", "full", root=root)
    FB, _ = load_features("B", "full", root=root)
    a, b = FA.loc[pairs.sample_id_a].reset_index(drop=True), FB.loc[pairs.sample_id_b].reset_index(drop=True)
    vt = pairs.split.isin(["val", "test"]).to_numpy()
    y = np.full(len(pairs), -1)
    y[vt] = _eval(root, "A").loc[pairs.sample_id_a[vt], "y_true"].to_numpy()
    evA, evB = _eval(root, "A"), _eval(root, "B")
    rows = []
    for f in spec.FEATURE_NAMES:
        x, z = a[f].to_numpy(float), b[f].to_numpy(float)
        same = (x == z) | (np.isnan(x) & np.isnan(z))
        d = x - z
        r = {"feature": f, "group": spec.FEATURE_BY_NAME[f].group, "ps_risk": f in PS_FEATURES,
             "in_no_age_rec": f in spec.feature_names(spec.PRIMARY_CONFIG), "frac_changed_all": float((~same).mean())}
        for lab, nm in ((1, "P"), (0, "BE")):
            m = y == lab
            r[f"frac_changed_{nm}_valtest"] = float((~same[m]).mean()) if m.any() else np.nan
            r[f"median_delta_{nm}_valtest"] = float(np.nanmedian(d[m])) if m.any() else np.nan
        for s, F, ev in (("A", FA, evA), ("B", FB, evB)):
            ids = ev.index[ev.split.isin(["val", "test"])]
            v = F.loc[ids, f].to_numpy(float)
            yy = ev.loc[ids, "y_true"].to_numpy()
            ok = np.isfinite(v)
            auc = M.roc_auc(yy[ok], v[ok]) if ok.sum() > 1 else np.nan
            r[f"auc_{s}_valtest"] = auc
            r[f"sep_{s}"] = abs(auc - 0.5) + 0.5 if np.isfinite(auc) else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    out["indirect_ps_candidate"] = out.ps_risk & (out.sep_B >= 0.6)
    return out.sort_values(["ps_risk", "sep_B"], ascending=[False, False])


def cross_set(root: Path, device: str) -> pd.DataFrame:
    from src.view1_account import mlp as MLP
    from src.view1_account import train_mlp as T
    from src.view1_account.build_features import load_features
    root = Path(root)
    pairs = matched_pairs(root)
    te = pairs[pairs.split == "test"]
    F = {s: load_features(s, "full", root=root)[0] for s in ("A", "B")}
    y = _eval(root, "A").loc[te.sample_id_a, "y_true"].to_numpy()
    ids = {"A": te.sample_id_a.to_numpy(), "B": te.sample_id_b.to_numpy()}
    res = pd.read_csv(root / "reports/view1/mlp/results.csv", float_precision="round_trip")
    res = res[(res.protocol == "temporal") & (res.regime == "pn_oracle")].drop_duplicates("run_id")
    preds = {s: pd.read_parquet(root / f"data/processed/view1/mlp/predictions_set_{s}.parquet") for s in ("A", "B")}
    rows = []
    for _, r in res[res["set"].isin(["A", "B"]) & res.config.isin([spec.PRIMARY_CONFIG, "full"])].iterrows():
        model, pre, cols, meta = T.load_run_checkpoint(root / r.checkpoint, device)
        thr = float(meta["threshold"])
        for feat_set in ("A", "B"):
            X = T.model_matrix(pre, F[feat_set].loc[ids[feat_set]], cols)
            p = MLP.predict_proba(model, X)
            row = {"run_id": r.run_id, "model_set": r["set"], "feature_set": feat_set, "config": r.config, "seed": r.seed,
                   "n_test_pairs": len(te), **{k: v for k, v in M.all_metrics(y, p, thr).items()
                                               if k in ("roc_auc", "pr_auc", "macro_f1", "recall", "precision", "ece", "brier")}}
            if feat_set == r["set"]:
                saved = preds[feat_set][preds[feat_set].run_id == r.run_id].set_index("sample_id").loc[ids[feat_set], "prob"].to_numpy()
                row["recheck_max_abs_diff"] = float(np.abs(saved - p).max())
            rows.append(row)
    return pd.DataFrame(rows)


def ablation(a, root: Path) -> int:
    fam = "mlp" if a.models == ["mlp"] else "lr_xgb"
    if fam == "lr_xgb" and "mlp" in a.models:
        print("[CRITICAL] chay lr/xgb va mlp o hai lenh rieng (hai thu muc rieng)")
        return 2
    rep, dat = ABL_DIRS[fam]
    fp = {"experiment": "ps_ablation", "config": NOPS_CONFIG, "columns": NOPS_COLS, "removed_ps_features": PS_FEATURES,
          "labels": "pn_oracle temporal", "feature_spec_version": spec.VERSION}
    runs = [ER.RunSpec(set=s, config=NOPS_CONFIG, model=m, regime="pn_oracle", label_rate=1.0, seed=sd)
            for s in a.sets for m in a.models for sd in (a.seeds if fam == "mlp" else [0])]
    if fam == "lr_xgb":
        if "xgb" in a.models and xgboost_version() is None:
            print("[CRITICAL] chua cai xgboost")
            return 3
        fp.update({"lr_grid": LR_GRID, "xgb_grid": XGB_GRID, "xgboost": xgboost_version()})
        fn = ER.baseline_train_fn(lambda r: NOPS_COLS)
    else:
        try:
            device, info = ER.torch_fingerprint(a.device)
        except store.StoreError as e:
            print(f"[CRITICAL] {e}")
            return 2
        from src.view1_account import mlp as MLP
        fp.update({"grid": MLP.MLP_GRID, "train_config": MLP.train_config_dict(MLP.TrainConfig()), "device": device,
                   "torch": info.get("torch")})
        fn = ER.mlp_train_fn(lambda r: NOPS_COLS, ER.oracle_labels, device)
    exp = ER.Experiment(name=f"ps_ablation_{fam}", report_dir=rep, data_out=dat, fingerprint=fp)
    return ER.run_experiment(exp, runs, fn, root, ER.mode_of(a), sys.argv[1:])


def main(argv=None, root: Path = ROOT) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("matched")
    p.add_argument("--n-boot", type=int, default=SB.N_BOOT)
    sub.add_parser("feature-delta")
    p = sub.add_parser("cross-set")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p = ER.add_common_args(sub.add_parser("ablation"))
    p.add_argument("--models", nargs="+", default=["lr", "xgb"], choices=["lr", "xgb", "mlp"])
    p.add_argument("--sets", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    a = ap.parse_args(argv)
    root = Path(root)
    if a.cmd == "ablation":
        return ablation(a, root)
    if a.cmd == "matched":
        out = matched_compare(root, a.n_boot)
        for k, df in out.items():
            store.write_csv(root / OUT / f"{k}.csv", df)
        print(out["matched_pairs_counts"].to_string(index=False))
        print(f"[OK] {len(out['ps_matched_AB'])} dong -> {OUT}/ps_matched_AB.csv")
        return 0
    if a.cmd == "feature-delta":
        out = feature_delta(root)
        store.write_csv(root / OUT / "ps_feature_delta.csv", out)
        print(out.head(12)[["feature", "ps_risk", "frac_changed_P_valtest", "sep_A", "sep_B", "indirect_ps_candidate"]]
              .round(3).to_string(index=False))
        return 0
    try:
        device, _ = ER.torch_fingerprint(a.device)
    except store.StoreError as e:
        print(f"[CRITICAL] {e}")
        return 2
    out = cross_set(root, device)
    store.write_csv(root / OUT / "ps_cross_set.csv", out)
    mx = out.recheck_max_abs_diff.max() if "recheck_max_abs_diff" in out else float("nan")
    st = "PASS" if mx <= 1e-5 else "FAIL"
    print(f"[{st}] cross-set: {len(out)} dong, tai tao predictions max diff {mx:.3g}")
    return 0 if st == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
