"""
Huan luyen baseline View 1: B01 Logistic Regression va B02 XGBoost (offline, khong goi API).

Che do nhan (bo phan loai PN, KHONG phai PU):
  pn_oracle : nhan Train day du (PU mask c = 1.0) - moc doi chung khi biet het nhan
  pn_naive  : nhan Train quan sat s_observed tu PU mask (c = 0.5, 0.25; seed 0, 1, 2);
              P bi an mang nhan 0 nhu BE. Nhan that cua P bi an KHONG bao gio duoc doc.
Giao thuc:
  temporal  : split theo thoi gian cua benchmark (chinh, moi cau hinh)
  random    : RQ1 - chia ngau nhien theo nhom (giu ty le so nhom moi split), chi pn_oracle,
              mac dinh chi cau hinh chinh. Dung de so voi temporal, khong thay benchmark.
Quy trinh moi lan chay: fit tien xu ly tren Train -> thu luoi sieu tham so, chon theo PR-AUC Val
  -> chon nguong toi da Macro-F1 tren Val -> danh gia Val/Test (toan bo, tuoi < 30 ngay, >= 30 ngay).

Dau vao : data/processed/view1/set_X/{features.parquet, meta.csv}
          data/processed/pu_masks/set_X/{pu_masks.csv, eval_labels.csv}
Dau ra  : reports/view1/baselines/{results.csv, summary.csv, hparam_search.csv, feature_importance.csv,
                                   run_manifest.json}
          data/processed/view1/baselines/{predictions_set_X.parquet, preprocessors.jsonl}

Dong bo giao thuc (2026-12-07, xem src/view1_account/protocol.py):
  --pn-weight grid     : CACH CU (mac dinh) - chon class_weight / scale_pos_weight trong luoi theo PR-AUC Val.
                         Ghi vao reports/view1/baselines (ket qua da freeze; random dung split cu cua View 1).
  --pn-weight count    : PN tham chieu = khong trong so (LR class_weight=None, XGB scale_pos_weight=1).
  --pn-weight balanced : phan tich do nhay (class_weight / scale_pos_weight = "balanced").
     -> thu muc moi reports/view1/baselines_pn_<policy>, data/processed/view1/baselines_pn_<policy>;
        KHONG duoc ghi vao thu muc baseline cu; random BAT BUOC doc split chung
        data/processed/splits/set_<X>/random_seed<k>.csv (shared_split.py), mask theo dung split.
  Luoi duoc loc giu nguyen thu tu -> quy tac chon / tie-break khong doi.

Chay:   python -m src.view1_account.train_baselines
        python -m src.view1_account.train_baselines --sets A --configs no_age_rec --models lr   # nhanh
        python -m src.view1_account.train_baselines --pn-weight count                            # giao thuc chung
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.view1_account import metrics as M  # noqa: E402
from src.view1_account import protocol as PC  # noqa: E402
from src.view1_account import run_store as store  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account.build_features import load_features  # noqa: E402
from src.view1_account.models import LR_GRID, XGB_GRID, NumpyLogReg, XGBModel, xgboost_version  # noqa: E402
from src.view1_account.preprocess import Preprocessor  # noqa: E402

FEAT_DIR = "data/processed/view1"
MASK_DIR = "data/processed/pu_masks"
REPORT_DIR = "reports/view1/baselines"
DATA_OUT = "data/processed/view1/baselines"
LEGACY_DIRS = (REPORT_DIR, DATA_OUT, "reports/view1/mlp", "data/processed/view1/mlp",
               "data/processed/view1/set_A", "data/processed/view1/set_B", "data/processed/view1/set_C",
               MASK_DIR, "data/processed/splits", "data/interim", "data/raw")


def policy_dirs(policy: str):
    """Thu muc mac dinh theo chinh sach PN: grid -> thu muc cu; count/balanced -> thu muc moi."""
    if policy == PC.PN_LEGACY:
        return REPORT_DIR, DATA_OUT
    return f"{REPORT_DIR}_pn_{policy}", f"{DATA_OUT}_pn_{policy}"
YOUNG = {"<1d", "1-7d", "7-30d"}
NAIVE_RATES = (0.5, 0.25)
SEEDS = (0, 1, 2)
METRIC_COLS = ["n", "n_pos", "roc_auc", "pr_auc", "precision", "recall", "f1_pos", "macro_f1", "ece", "brier",
               "pred_pos_rate", "pos_rate", "tp", "fp", "fn", "tn"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


class SetData:
    """Dac trung + mask + nhan danh gia cua mot set. Nhan tham chieu cua Train bi tach rieng."""

    def __init__(self, set_name: str, root: Path):
        self.set_name = set_name
        X, meta = load_features(set_name, "full", root=root, out_dir=FEAT_DIR)
        self.X = X.sort_index()
        self.meta = meta.set_index("sample_id").loc[self.X.index]
        mdir = Path(root) / MASK_DIR / f"set_{set_name}"
        self.masks = pd.read_csv(mdir / "pu_masks.csv", dtype={"s_observed": "Int8"})
        ev = pd.read_csv(mdir / "eval_labels.csv").set_index("sample_id")
        ids = set(self.X.index)
        if set(ev.index) != ids:
            raise ValueError(f"set {set_name}: eval_labels khong khop features")
        if (ev.loc[self.X.index, "split"] != self.meta["split"]).any():
            raise ValueError(f"set {set_name}: split trong mask khac features")
        for (r, s), g in self.masks.groupby(["label_rate", "seed"]):
            if set(g.sample_id) != ids:
                raise ValueError(f"set {set_name}: mask c={r} seed={s} khong khop features")
        not_train = self.meta.index[self.meta.split != "train"]
        self.y_eval = ev.loc[not_train, "y_true"].astype(int)          # CHI val/test
        self._y_ref_all = ev["y_true"].astype(int)                    # chi cho pn_oracle giao thuc random
        self.paths = {"features": Path(root) / FEAT_DIR / f"set_{set_name}" / "features.parquet",
                      "pu_masks": mdir / "pu_masks.csv", "eval_labels": mdir / "eval_labels.csv"}

    def ids(self, split: str, split_col: Optional[pd.Series] = None) -> pd.Index:
        sc = self.meta.split if split_col is None else split_col
        return sc.index[sc == split]

    def observed_train_labels(self, rate: float, seed: int, train_ids: pd.Index) -> pd.Series:
        m = self.masks[np.isclose(self.masks.label_rate, rate) & (self.masks.seed == seed)].set_index("sample_id")
        if m.empty:
            raise ValueError(f"khong co mask c={rate} seed={seed}")
        m = m.loc[train_ids]
        if not m.pu_role.isin(["labeled_P", "unlabeled"]).all() or m.s_observed.isna().any():
            raise ValueError("mask Train khong hop le")
        return m.s_observed.astype(int)

    def reference_labels(self, ids: pd.Index) -> pd.Series:
        return self._y_ref_all.loc[ids]


def random_group_split(meta: pd.DataFrame, seed: int) -> pd.Series:
    g = meta.groupby("group_id")["split"].first()
    n_tr, n_va = int((g == "train").sum()), int((g == "val").sum())
    perm = np.random.default_rng(seed).permutation(np.sort(g.index.to_numpy()))
    new = pd.Series("test", index=perm)
    new.iloc[:n_tr] = "train"
    new.iloc[n_tr:n_tr + n_va] = "val"
    return meta["group_id"].map(new).rename("split")


def make_model(name: str, params: Dict, seed: int, n_jobs: int):
    if name == "lr":
        return NumpyLogReg(C=params["C"], class_weight=params["class_weight"])
    if name == "xgb":
        return XGBModel(params, seed=seed, n_jobs=n_jobs)
    raise ValueError(name)


def run_one(sd: SetData, cols: List[str], model_name: str, s_train: pd.Series, val_ids, test_ids,
            y_val: pd.Series, y_test: pd.Series, seed: int, n_jobs: int, age_bucket: pd.Series,
            grid: Optional[List[Dict]] = None) -> dict:
    train_ids = s_train.index
    pre = Preprocessor(cols, mode="linear" if model_name == "lr" else "tree").fit(sd.X.loc[train_ids])
    Xtr, Xva, Xte = (pre.transform(sd.X.loc[i]) for i in (train_ids, val_ids, test_ids))
    ytr = s_train.to_numpy()
    if ytr.sum() == 0 or ytr.sum() == len(ytr):
        raise ValueError("Train chi co mot lop")
    if grid is None:
        grid = LR_GRID if model_name == "lr" else XGB_GRID
    search, best = [], None
    for k, params in enumerate(grid):
        m = make_model(model_name, params, seed, n_jobs).fit(Xtr, ytr)
        pva = m.predict_proba(Xva)
        score = M.pr_auc(y_val.to_numpy(), pva)
        search.append({"grid_index": k, "params": json.dumps(params), "val_pr_auc": score,
                       "val_roc_auc": M.roc_auc(y_val.to_numpy(), pva)})
        if best is None or score > best[0] + 1e-12:
            best = (score, k, params, m, pva)
    _, k, params, model, pva = best
    thr, val_f1 = M.best_threshold(y_val.to_numpy(), pva)
    pte = model.predict_proba(Xte)
    rows = []
    for split, ids, y, p in [("val", val_ids, y_val, pva), ("test", test_ids, y_test, pte)]:
        ab = age_bucket.loc[ids]
        for subset, mask in [("all", np.ones(len(ids), bool)), ("age_lt30d", ab.isin(YOUNG).to_numpy()),
                             ("age_ge30d", (~ab.isin(YOUNG)).to_numpy())]:
            if mask.sum() == 0:
                continue
            r = M.all_metrics(y.to_numpy()[mask], p[mask], thr)
            r.update({"eval_split": split, "subset": subset})
            rows.append(r)
    if model_name == "lr":
        imp = dict(zip(pre.out_columns, model.coef_))
    else:
        v = model.importances()
        imp = dict(zip(pre.out_columns, v)) if len(v) == len(pre.out_columns) else {}
    preds = pd.DataFrame({"sample_id": list(val_ids) + list(test_ids), "split": ["val"] * len(val_ids) + ["test"] * len(test_ids),
                          "prob": np.r_[pva, pte], "pred": (np.r_[pva, pte] >= thr).astype(int)})
    return {"params": params, "grid_index": k, "threshold": thr, "val_macro_f1_at_thr": val_f1, "rows": rows,
            "search": search, "importance": imp, "preds": preds, "pre": pre.to_dict(),
            "n_train": len(train_ids), "n_train_pos_observed": int(ytr.sum())}


def plan_runs(protocols, configs, random_configs, models, rates, seeds):
    runs = []
    if "temporal" in protocols:
        for cfg in configs:
            for m in models:
                runs.append(("temporal", cfg, m, "pn_oracle", 1.0, 0))
                for r in rates:
                    for s in seeds:
                        runs.append(("temporal", cfg, m, "pn_naive", r, s))
    if "random" in protocols:
        for cfg in random_configs:
            for m in models:
                for s in seeds:
                    runs.append(("random", cfg, m, "pn_oracle", 1.0, s))
    return runs


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    keys = ["set", "protocol", "config", "model", "regime", "label_rate", "eval_split", "subset"]
    agg = {}
    for c in ["roc_auc", "pr_auc", "macro_f1", "f1_pos", "precision", "recall", "ece", "brier", "pred_pos_rate"]:
        agg[f"{c}_mean"] = (c, "mean")
        agg[f"{c}_std"] = (c, "std")
    agg["n_runs"] = ("seed", "nunique")
    agg["n"] = ("n", "first")
    agg["n_pos"] = ("n_pos", "first")
    return res.groupby(keys, dropna=False).agg(**agg).reset_index()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def main(argv=None, root: Path = ROOT) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    ap.add_argument("--configs", nargs="+", default=list(spec.ABLATIONS), choices=list(spec.ABLATIONS))
    ap.add_argument("--models", nargs="+", default=["lr", "xgb"], choices=["lr", "xgb"])
    ap.add_argument("--rates", nargs="+", type=float, default=list(NAIVE_RATES))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--protocols", nargs="+", default=["temporal", "random"], choices=["temporal", "random"])
    ap.add_argument("--random-configs", nargs="+", default=[spec.PRIMARY_CONFIG], choices=list(spec.ABLATIONS))
    ap.add_argument("--n-jobs", type=int, default=4, help="so luong CPU cho XGBoost")
    ap.add_argument("--pn-weight", default=PC.PN_LEGACY, choices=list(PC.PN_POLICIES),
                    help="grid = cach cu (mac dinh); count = PN tham chieu; balanced = do nhay")
    ap.add_argument("--random-split", default="auto", choices=["auto", "legacy", "shared"],
                    help="auto: legacy khi --pn-weight grid, shared khi count/balanced")
    ap.add_argument("--split-dir", default=PC.SPLIT_DIR)
    ap.add_argument("--report-dir", default=None)
    ap.add_argument("--data-out", default=None)
    a = ap.parse_args(argv)
    root = Path(root)
    legacy = a.pn_weight == PC.PN_LEGACY
    a.random_split = ("legacy" if legacy else "shared") if a.random_split == "auto" else a.random_split
    if not legacy and a.random_split != "shared" and "random" in a.protocols:
        print("[CRITICAL] giao thuc moi (--pn-weight count/balanced) bat buoc random split chung (--random-split shared)")
        return 2
    d_rep, d_out = policy_dirs(a.pn_weight)
    a.report_dir, a.data_out = a.report_dir or d_rep, a.data_out or d_out
    if not legacy:
        try:
            store.guard_dirs({"--report-dir": root / a.report_dir, "--data-out": root / a.data_out},
                             [root / d for d in LEGACY_DIRS])
        except store.StoreError as e:
            print(f"[CRITICAL] {e}")
            return 2
    grids = {m: PC.filter_grid(LR_GRID if m == "lr" else XGB_GRID, m, a.pn_weight) for m in a.models}
    if "random" in a.protocols and a.random_split == "shared":         # kiem tra split chung TRUOC khi huan luyen
        from src.view1_account import shared_split as SS
        for s in a.sets:
            for k in a.seeds:
                try:
                    SS.load_shared_split(root, s, k, a.split_dir)
                except (SS.SplitError, FileNotFoundError) as e:
                    print(f"[CRITICAL] {e}")
                    return 2
    if "xgb" in a.models and xgboost_version() is None:
        print("[CRITICAL] chua cai xgboost. Cai: .\\.venv\\Scripts\\python.exe -m pip install xgboost "
              "(hoac chay voi --models lr).")
        return 3
    np.random.seed(0)
    rep_dir, out_dir = root / a.report_dir, root / a.data_out
    rep_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = plan_runs(a.protocols, a.configs, a.random_configs, a.models, a.rates, a.seeds)
    print(f"[OK] {len(a.sets)} set x {len(runs)} lan chay/set | xgboost {xgboost_version()} | cau hinh chinh {spec.PRIMARY_CONFIG}"
          f" | PN {a.pn_weight} | random split {a.random_split} | {a.report_dir}")

    results, searches, imps, inputs = [], [], [], {}
    pre_lines = []
    t0 = time.time()
    for set_name in a.sets:
        sd = SetData(set_name, root)
        inputs[set_name] = {k: {"path": p.relative_to(root).as_posix(), "sha256": sha256(p)} for k, p in sd.paths.items()}
        spec_json = root / FEAT_DIR / f"set_{set_name}" / "feature_spec.json"
        if spec_json.exists():
            inputs[set_name]["benchmark_samples_sha256"] = json.loads(spec_json.read_text(encoding="utf-8")).get(
                "benchmark_samples_sha256")
        preds_all = []
        shared = {}
        for (protocol, cfg, model_name, regime, rate, seed) in runs:
            cols = spec.feature_names(cfg)
            split_info = {"split_mode": protocol, "split_file": "", "split_sha256": ""}
            if protocol == "random" and a.random_split == "shared":
                from src.view1_account import shared_split as SS
                if seed not in shared:
                    ref = SS.reference_table(root, set_name)
                    sp, info = SS.load_shared_split(root, set_name, seed, a.split_dir, ref)
                    shared[seed] = (ref, sp.reindex(sd.meta.index.astype(str)).set_axis(sd.meta.index), info)
                ref, split, split_info = shared[seed]
                inputs[set_name][f"random_seed{seed}"] = {"path": split_info["split_file"],
                                                          "sha256": split_info["split_sha256"]}
                train_ids, val_ids, test_ids = (split.index[split == s] for s in ("train", "val", "test"))
                s_train = SS.observed_labels_for_split(ref, split, 1.0, 0, train_ids)   # pn_oracle: mask c=1 theo split
                y_val, y_test = sd.reference_labels(val_ids), sd.reference_labels(test_ids)
            elif protocol == "temporal":
                split = sd.meta.split
                train_ids, val_ids, test_ids = sd.ids("train"), sd.ids("val"), sd.ids("test")
                s_train = sd.observed_train_labels(rate, seed, train_ids)     # khong doc nhan that cua Train
                y_val, y_test = sd.y_eval.loc[val_ids], sd.y_eval.loc[test_ids]
            else:
                split = random_group_split(sd.meta.reset_index(), seed).set_axis(sd.meta.index)
                train_ids, val_ids, test_ids = (split.index[split == s] for s in ("train", "val", "test"))
                s_train = sd.reference_labels(train_ids)                        # pn_oracle: nhan day du
                y_val, y_test = sd.reference_labels(val_ids), sd.reference_labels(test_ids)
            run_id = f"{protocol}|{set_name}|{cfg}|{model_name}|{regime}|c{rate}|s{seed}"
            out = run_one(sd, cols, model_name, s_train, val_ids, test_ids, y_val, y_test, seed, a.n_jobs,
                          sd.meta.age_bucket, grids[model_name])
            base = {"run_id": run_id, "set": set_name, "protocol": protocol, "config": cfg,
                    "n_features": len(cols), "model": model_name, "regime": regime, "label_rate": rate,
                    "seed": seed, "selected_params": json.dumps(out["params"]), "threshold": out["threshold"],
                    "val_macro_f1_at_thr": out["val_macro_f1_at_thr"], "n_train": out["n_train"],
                    "n_train_pos_observed": out["n_train_pos_observed"]}
            if not legacy:                                   # cot moi chi cho giao thuc moi (ket qua cu giu dinh dang)
                base.update({"pn_weight": a.pn_weight, "split_mode": split_info["split_mode"],
                             "split_file": split_info["split_file"], "split_sha256": split_info["split_sha256"]})
            for r in out["rows"]:
                results.append({**base, **r})
            for r in out["search"]:
                searches.append({"run_id": run_id, **r})
            for f, v in out["importance"].items():
                imps.append({"run_id": run_id, "set": set_name, "config": cfg, "model": model_name, "regime": regime,
                             "label_rate": rate, "seed": seed, "protocol": protocol, "feature": f, "importance": v})
            preds_all.append(out["preds"].assign(run_id=run_id))
            pre_lines.append(json.dumps({"run_id": run_id, **out["pre"]}))
            te = [r for r in out["rows"] if r["eval_split"] == "test" and r["subset"] == "all"][0]
            print(f"  {run_id:<52} thr={out['threshold']:.3f} test macroF1={te['macro_f1']:.3f} "
                  f"PR-AUC={te['pr_auc']:.3f} ROC-AUC={te['roc_auc']:.3f}  ({time.time() - t0:.0f}s)")
        pd.concat(preds_all, ignore_index=True).to_parquet(out_dir / f"predictions_set_{set_name}.parquet", index=False)

    res = pd.DataFrame(results)
    res = res[[c for c in res.columns if c not in METRIC_COLS] + [c for c in METRIC_COLS if c in res.columns]]
    res.to_csv(rep_dir / "results.csv", index=False)
    summ = summarize(res)
    summ.to_csv(rep_dir / "summary.csv", index=False)
    pd.DataFrame(searches).to_csv(rep_dir / "hparam_search.csv", index=False)
    pd.DataFrame(imps).to_csv(rep_dir / "feature_importance.csv", index=False)
    (out_dir / "preprocessors.jsonl").write_text("\n".join(pre_lines), encoding="utf-8")
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "git_commit": git_commit(),
                "feature_spec_version": spec.VERSION, "primary_config": spec.PRIMARY_CONFIG,
                "args": vars(a), "lr_grid": LR_GRID, "xgb_grid": XGB_GRID,
                "selection": {"hyperparameters": "max PR-AUC on validation (reference labels)",
                              "threshold": "max Macro-F1 on validation", "test": "evaluated once, never used for selection"},
                "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                             "xgboost": xgboost_version()},
                "inputs": inputs, "n_runs": len(runs) * len(a.sets)}
    if not legacy:
        manifest["protocol"] = {**PC.describe(), "pn_weight": a.pn_weight, "random_split": a.random_split,
                                "grids": grids}
    (rep_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    t = summ[(summ.protocol == "temporal") & (summ.config == spec.PRIMARY_CONFIG) & (summ.eval_split == "test")
             & (summ.subset == "all")]
    if len(t):
        print(f"\n== TEST, cau hinh chinh {spec.PRIMARY_CONFIG} (trung binh qua seed) ==")
        print(t[["set", "model", "regime", "label_rate", "macro_f1_mean", "pr_auc_mean", "roc_auc_mean",
                 "precision_mean", "recall_mean", "ece_mean", "brier_mean"]].round(3).to_string(index=False))
    o = summ[(summ.protocol == "temporal") & (summ.regime == "pn_oracle") & (summ.eval_split == "test")]
    if len(o):
        print("\n== TEST pn_oracle: ROC-AUC theo cau hinh va nhom tuoi (doi chieu shortcut tuoi/PS) ==")
        print(o.pivot_table(index=["set", "model", "subset"], columns="config", values="roc_auc_mean").round(3).to_string())
    r = summ[(summ.regime == "pn_oracle") & (summ.eval_split == "test") & (summ.subset == "all")
             & (summ.config.isin(a.random_configs))]
    if "random" in a.protocols and len(r):
        print("\n== RQ1: temporal vs random (pn_oracle, test) ==")
        print(r.pivot_table(index=["set", "model"], columns="protocol", values=["macro_f1_mean", "roc_auc_mean"]).round(3).to_string())
    print(f"\n-> {rep_dir} | {out_dir}")
    print(f"[OK] {len(res.run_id.unique())} lan chay, {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
