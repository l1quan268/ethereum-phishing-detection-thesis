"""
Huan luyen MLP-PN cho View 1 (PyTorch, offline). Cung giao thuc voi B01/B02 (train_baselines.py).

Che do nhan (bo phan loai PN, KHONG phai PU):
  pn_oracle : nhan Train day du (PU mask c = 1.0, mask seed 0); khoi tao seed 0, 1, 2
  pn_naive  : nhan Train quan sat s_observed (c = 0.5, 0.25; seed 0, 1, 2; seed khoi tao = seed mask).
              P bi an mang nhan 0 nhu BE. Nhan that cua P bi an KHONG bao gio duoc doc.
Giao thuc:
  temporal  : split thoi gian cua benchmark (moi cau hinh)
  random    : RQ1, chia ngau nhien theo nhom, chi pn_oracle, mac dinh chi cau hinh chinh
Moi lan chay: fit tien xu ly (mode linear, CHI Train) -> thu 16 to hop sieu tham so, moi to hop dung som
  theo PR-AUC Val -> chon to hop PR-AUC Val cao nhat -> nguong toi da Macro-F1 tren Val
  -> danh gia Val/Test (toan bo, < 30 ngay, >= 30 ngay) -> luu checkpoint cua to hop duoc chon.
Dau vao mo hinh: 'd' dac trung cua cau hinh (no_age_rec: 55). Mac dinh KHONG them cot chi bao thieu cua
  Preprocessor (cac cot nay suy ra duoc tu dac trung dem, xem docs/VIEW1_MLP.md); bat bang --missing-indicators.

Chay tiep (resume, mac dinh) - xem run_store.py:
  - moi run ghi ket qua thanh phan + done.json ngay khi xong; chay lai -> bo qua run da xong hop le
  - ket qua tong hop ghi lai sau MOI set (va khi bi ngat), gom moi run da xong trong thu muc
  - dau van tay (luoi, cau hinh huan luyen, thiet bi, phien ban torch, hash du lieu dau vao) khac -> tu choi
  - experiment.lock chan hai tien trinh; thu muc baseline / smoke / quick cu duoc bao ve
  --plan-only      : chi kiem tra va in ke hoach (khong huan luyen, khong ghi file)
  --aggregate-only : chi tong hop lai tu cac run da xong

Dau ra : reports/view1/mlp/{results.csv, summary.csv, hparam_search.csv, training_history.csv, run_manifest.json}
         data/processed/view1/mlp/{predictions_set_X.parquet, checkpoints/set_X/<run>.pt, _runs/, experiment.json}
         (--quick ghi vao reports/view1/mlp_quick_v2 va data/processed/view1/mlp_quick_v2;
          thu muc mlp_quick cu duoc giu nguyen va bao ve)

Dong bo giao thuc (2026-12-07, xem protocol.py):
  --pn-weight grid (mac dinh)  : cach cu, luoi 16 to hop (pos_weight 1 va balanced), thu muc reports/view1/mlp (da freeze)
  --pn-weight count            : PN tham chieu = BCE khong trong so (pos_weight = 1), luoi 8 to hop
  --pn-weight balanced         : do nhay (pos_weight = n_am / n_duong quan sat), luoi 8 to hop
     -> thu muc moi reports/view1/mlp_pn_<policy> | data/processed/view1/mlp_pn_<policy>
        (quick: *_quick_v2_pn_<policy>); thu muc cu duoc bao ve.
  Random (RQ1) o giao thuc moi BAT BUOC doc split chung data/processed/splits/set_<X>/random_seed<k>.csv;
  nhan Train = PU mask c = 1 sinh bang make_pu_masks tren dung split (shared_split.py). Hash file split vao dau vao.

Chay:   python -m src.view1_account.smoke_mlp --set A                       # smoke test truoc
        python -m src.view1_account.train_mlp --device cuda --plan-only      # kiem tra ke hoach
        python -m src.view1_account.train_mlp --device cuda                  # toan bo ma tran (117 lan chay)
        python -m src.view1_account.train_mlp --device cuda --pn-weight count --configs no_age_rec --plan-only
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.view1_account import mlp as MLP  # noqa: E402  (import dau tien: dat CUBLAS_WORKSPACE_CONFIG)
from src.view1_account import metrics as M  # noqa: E402
from src.view1_account import protocol as PC  # noqa: E402
from src.view1_account import run_store as store  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account.preprocess import Preprocessor  # noqa: E402
from src.view1_account.train_baselines import (  # noqa: E402
    MASK_DIR, METRIC_COLS, NAIVE_RATES, SEEDS, YOUNG, SetData, git_commit, random_group_split, sha256, summarize)

MODEL_NAME = "mlp"
ARCHITECTURE = "d -> 128 -> ReLU -> Dropout -> 64 (h1) -> ReLU -> 1"
FEAT_DIR = "data/processed/view1"
REPORT_DIR = "reports/view1/mlp"
DATA_OUT = "data/processed/view1/mlp"
QUICK_REPORT_DIR = "reports/view1/mlp_quick_v2"
QUICK_DATA_OUT = "data/processed/view1/mlp_quick_v2"
LEGACY_QUICK_DIRS = ("reports/view1/mlp_quick", "data/processed/view1/mlp_quick")      # quick da duyet: chi doc
SMOKE_DIRS = ("reports/view1/mlp/smoke", "data/processed/view1/mlp/smoke")
BASELINE_DIRS = ("reports/view1/baselines", "data/processed/view1/baselines")
INPUT_DIRS = ("data/processed/view1/set_A", "data/processed/view1/set_B", "data/processed/view1/set_C",
              "data/processed/pu_masks", "data/interim", "data/raw")
ORACLE_MASK_SEED = 0
ORACLE_SEEDS = (0, 1, 2)
QUICK_GRID = [MLP.MLP_GRID[0], MLP.MLP_GRID[-1]]
QUICK_CFG = MLP.TrainConfig(max_epochs=40, patience=10)
FULL_MATRIX_PER_SET = 39


def policy_dirs(policy: str, quick: bool):
    """(report_dir, data_out) mac dinh. grid -> thu muc cu; count/balanced -> thu muc moi, khong chong len cu."""
    rep, dat = (QUICK_REPORT_DIR, QUICK_DATA_OUT) if quick else (REPORT_DIR, DATA_OUT)
    if policy == PC.PN_LEGACY:
        return rep, dat
    return f"{rep}_pn_{policy}", f"{dat}_pn_{policy}"


def policy_grid(policy: str, quick: bool) -> List[Dict]:
    """Luoi theo chinh sach PN (giu thu tu). quick: to hop dau va cuoi cua luoi da loc (2 to hop)."""
    if policy == PC.PN_LEGACY:
        return list(QUICK_GRID) if quick else list(MLP.MLP_GRID)
    g = PC.filter_grid(MLP.MLP_GRID, "mlp", policy)
    return [g[0], g[-1]] if quick else g


# ------------------------------------------------------------------ nhan cho tung lan chay
@dataclass
class RunLabels:
    train_ids: pd.Index
    val_ids: pd.Index
    test_ids: pd.Index
    s_train: pd.Series          # nhan Train QUAN SAT (temporal) / tham chieu (random, chi oracle)
    y_val: pd.Series
    y_test: pd.Series
    mask_seed: Optional[int]


def resolve_run_labels(sd: SetData, protocol: str, regime: str, rate: float, seed: int,
                       shared: Optional[tuple] = None) -> RunLabels:
    """Temporal: Train lay tu PU mask (s_observed), Val/Test tu y_eval (khong chua Train).
    KHONG goi sd.reference_labels o giao thuc temporal.
    Random + shared=(ref, split, info): split chung; Train = mask c = 1 sinh tren dung split (khong doc nhan Train
    truc tiep); shared=None -> cach cu (random_group_split cua View 1, ket qua da freeze)."""
    if protocol == "temporal":
        if regime == "pn_oracle" and not np.isclose(rate, 1.0):
            raise ValueError("pn_oracle phai co c = 1.0")
        if regime == "pn_naive" and np.isclose(rate, 1.0):
            raise ValueError("pn_naive phai co c < 1.0")
        if regime not in ("pn_oracle", "pn_naive"):
            raise ValueError(regime)
        tr, va, te = sd.ids("train"), sd.ids("val"), sd.ids("test")
        mask_seed = ORACLE_MASK_SEED if regime == "pn_oracle" else int(seed)
        s_train = sd.observed_train_labels(rate, mask_seed, tr)
        return RunLabels(tr, va, te, s_train, sd.y_eval.loc[va], sd.y_eval.loc[te], mask_seed)
    if protocol == "random":
        if regime != "pn_oracle":
            raise ValueError("giao thuc random chi dung pn_oracle")
        if shared is not None:
            from src.view1_account import shared_split as SS
            ref, split, _info = shared
            tr, va, te = (split.index[split == s] for s in ("train", "val", "test"))
            s_train = SS.observed_labels_for_split(ref, split, 1.0, ORACLE_MASK_SEED, tr)
            return RunLabels(tr, va, te, s_train, sd.reference_labels(va), sd.reference_labels(te), ORACLE_MASK_SEED)
        split = random_group_split(sd.meta.reset_index(), seed).set_axis(sd.meta.index)
        tr, va, te = (split.index[split == s] for s in ("train", "val", "test"))
        return RunLabels(tr, va, te, sd.reference_labels(tr), sd.reference_labels(va), sd.reference_labels(te), None)
    raise ValueError(protocol)



def _unique(seq):
    out = []
    for x in seq:
        if x not in out:
            out.append(x)
    return out


def plan_mlp_runs(protocols, configs, random_configs, rates, seeds, oracle_seeds=ORACLE_SEEDS):
    """Ke hoach chay cho mot set. Doi so trung (vd --seeds 0 0) duoc loai; run_id phai duy nhat."""
    configs, random_configs = _unique(configs), _unique(random_configs)
    rates = _unique([float(r) for r in rates])
    seeds, oracle_seeds = _unique([int(s) for s in seeds]), _unique([int(s) for s in oracle_seeds])
    runs = []
    if "temporal" in protocols:
        for cfg in configs:
            for s in oracle_seeds:
                runs.append(("temporal", cfg, "pn_oracle", 1.0, s))
            for r in rates:
                for s in seeds:
                    runs.append(("temporal", cfg, "pn_naive", r, s))
    if "random" in protocols:
        for cfg in random_configs:
            for s in seeds:
                runs.append(("random", cfg, "pn_oracle", 1.0, s))
    ids = [make_run_id(p, "X", c, g, r, s) for (p, c, g, r, s) in runs]
    if len(set(ids)) != len(ids) or len({run_slug(i) for i in ids}) != len(ids):
        raise ValueError("ke hoach co run_id trung")
    return runs



def make_run_id(protocol, set_name, cfg, regime, rate, seed) -> str:
    return f"{protocol}|{set_name}|{cfg}|{MODEL_NAME}|{regime}|c{rate}|s{seed}"


def run_slug(run_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", run_id)


# ------------------------------------------------------------------ ma tran dau vao
def input_columns(pre: Preprocessor, use_missing_indicators: bool = False) -> List[str]:
    return list(pre.out_columns) if use_missing_indicators else list(pre.features)


def model_matrix(pre: Preprocessor, X: pd.DataFrame, cols: List[str]) -> np.ndarray:
    A = pre.transform(X)
    idx = [pre.out_columns.index(c) for c in cols]
    return np.ascontiguousarray(A[:, idx], dtype=np.float32)


# ------------------------------------------------------------------ mot lan chay
def run_one_mlp(sd: SetData, cols: List[str], lab: RunLabels, seed: int, device: str, grid: List[Dict],
                tcfg: MLP.TrainConfig, use_missing_indicators: bool = False) -> dict:
    pre = Preprocessor(cols, mode="linear").fit(sd.X.loc[lab.train_ids])
    in_cols = input_columns(pre, use_missing_indicators)
    Xtr, Xva, Xte = (model_matrix(pre, sd.X.loc[i], in_cols) for i in (lab.train_ids, lab.val_ids, lab.test_ids))
    ytr = MLP.check_labels(lab.s_train.to_numpy(), "s_train")
    yva = MLP.check_labels(lab.y_val.to_numpy(), "y_val")
    yte = MLP.check_labels(lab.y_test.to_numpy(), "y_test", need_both=False)
    search, best = [], None
    for k, params in enumerate(grid):
        fit = MLP.fit_mlp(Xtr, ytr, Xva, yva, params, seed, device, tcfg)
        search.append({"grid_index": k, "params": json.dumps(params), "val_pr_auc": fit.best_val_pr_auc,
                       "best_epoch": fit.best_epoch, "epochs_run": fit.epochs_run,
                       "stopped_early": fit.stopped_early, "pos_weight": fit.pos_weight,
                       "seconds": round(fit.seconds, 3)})
        if best is None or fit.best_val_pr_auc > best[0].best_val_pr_auc + 1e-12:
            best = (fit, k, params)
    fit, k, params = best
    pva, pte = MLP.predict_proba(fit.model, Xva), MLP.predict_proba(fit.model, Xte)
    thr, val_f1 = M.best_threshold(yva, pva)
    rows = []
    for split, ids, y, p in [("val", lab.val_ids, yva, pva), ("test", lab.test_ids, yte, pte)]:
        ab = sd.meta.age_bucket.loc[ids]
        for subset, mask in [("all", np.ones(len(ids), bool)), ("age_lt30d", ab.isin(YOUNG).to_numpy()),
                             ("age_ge30d", (~ab.isin(YOUNG)).to_numpy())]:
            if mask.sum() == 0:
                continue
            r = M.all_metrics(y[mask], p[mask], thr)
            r.update({"eval_split": split, "subset": subset})
            rows.append(r)
    preds = pd.DataFrame({"sample_id": list(lab.val_ids) + list(lab.test_ids),
                          "split": ["val"] * len(lab.val_ids) + ["test"] * len(lab.test_ids),
                          "prob": np.r_[pva, pte], "pred": (np.r_[pva, pte] >= thr).astype(int)})
    return {"fit": fit, "params": params, "grid_index": k, "threshold": thr, "val_macro_f1_at_thr": val_f1,
            "val_pr_auc_recheck": M.pr_auc(yva, pva), "rows": rows, "search": search, "preds": preds,
            "pre": pre, "input_columns": in_cols, "n_train": len(lab.train_ids),
            "n_train_pos_observed": int(ytr.sum())}


def checkpoint_meta(out: dict, run: dict, tcfg: MLP.TrainConfig, device: str, use_ind: bool) -> dict:
    fit = out["fit"]
    return {**run, "model": MODEL_NAME, "feature_spec_version": spec.VERSION,
            "feature_columns": list(out["pre"].features), "input_columns": out["input_columns"],
            "use_missing_indicators": use_ind, "preprocessor": out["pre"].to_dict(),
            "params": out["params"], "grid_index": out["grid_index"], "threshold": out["threshold"],
            "best_epoch": fit.best_epoch, "epochs_run": fit.epochs_run, "best_val_pr_auc": fit.best_val_pr_auc,
            "pos_weight": fit.pos_weight, "n_train": out["n_train"],
            "n_train_pos_observed": out["n_train_pos_observed"], "train_config": MLP.train_config_dict(tcfg),
            "device": device, "torch": MLP.torch_info(device),
            "created_utc": datetime.now(timezone.utc).isoformat()}


def load_run_checkpoint(path, device: str = "cpu"):
    """-> (model, preprocessor, input_columns, meta). Dung cho giai doan sau (nnPU, xuat h1)."""
    model, ck = MLP.load_checkpoint(path, device)
    meta = ck["meta"]
    return model, Preprocessor.from_dict(meta["preprocessor"]), meta["input_columns"], meta


# ------------------------------------------------------------------ luu tru, chay tiep
def experiment_fingerprint(grid, tcfg: MLP.TrainConfig, use_ind: bool, device: str, info: dict, quick: bool,
                           policy: str = PC.PN_LEGACY, random_split: str = "legacy") -> dict:
    """Moi thu quyet dinh ket qua cua mot run (ngoai du lieu dau vao, kiem tra rieng theo set).
    Chinh sach cu (grid + random legacy) -> dau van tay GIU NGUYEN nhu truoc (resume/aggregate thu muc cu van khop)."""
    fp = {"model": MODEL_NAME, "architecture": ARCHITECTURE, "grid": grid,
          "train_config": MLP.train_config_dict(tcfg), "missing_indicators": bool(use_ind),
          "feature_spec_version": spec.VERSION, "primary_config": spec.PRIMARY_CONFIG,
          "oracle_mask_seed": ORACLE_MASK_SEED, "device": device, "torch": info.get("torch"), "quick": bool(quick)}
    if policy != PC.PN_LEGACY or random_split != "legacy":
        fp.update({"pn_weight": policy, "random_split": random_split, "protocol": PC.describe()})
    return fp


def protected_dirs(root: Path, quick: bool, policy: str = PC.PN_LEGACY) -> List[Path]:
    rel = list(BASELINE_DIRS) + list(SMOKE_DIRS) + list(LEGACY_QUICK_DIRS) + list(INPUT_DIRS)
    rel += [REPORT_DIR, DATA_OUT] if quick else [QUICK_REPORT_DIR, QUICK_DATA_OUT]
    if policy != PC.PN_LEGACY:                               # giao thuc moi: moi thu muc cu deu chi doc
        rel += [REPORT_DIR, DATA_OUT, QUICK_REPORT_DIR, QUICK_DATA_OUT, PC.SPLIT_DIR]
    return [Path(root) / r for r in rel]


def set_input_paths(root: Path, set_name: str) -> Dict[str, Path]:
    return {"features": Path(root) / FEAT_DIR / f"set_{set_name}" / "features.parquet",
            "pu_masks": Path(root) / MASK_DIR / f"set_{set_name}" / "pu_masks.csv",
            "eval_labels": Path(root) / MASK_DIR / f"set_{set_name}" / "eval_labels.csv"}


def shared_split_files(a, set_name: str, root: Path) -> Dict[str, Path]:
    """File split chung can cho cac run random cua lan chay nay (rong neu khong dung split chung)."""
    if a is None or getattr(a, "random_split", "legacy") != "shared" or "random" not in a.protocols:
        return {}
    from src.view1_account import shared_split as SS
    return {f"random_seed{s}": SS.split_path(root, set_name, s, a.split_dir) for s in a.seeds}


def load_shared(sd: SetData, root: Path, seed: int, a) -> Optional[tuple]:
    """(ref, split theo thu tu sd.meta.index, info) cho run random; None neu dung cach cu."""
    if a is None or getattr(a, "random_split", "legacy") != "shared":
        return None
    cache = sd.__dict__.setdefault("_shared_split_cache", {})
    if seed not in cache:
        from src.view1_account import shared_split as SS
        ref = SS.reference_table(root, sd.set_name)
        sp, info = SS.load_shared_split(root, sd.set_name, seed, a.split_dir, ref)
        cache[seed] = (ref, sp.reindex(sd.meta.index.astype(str)).set_axis(sd.meta.index), info)
    return cache[seed]


def input_hashes(root: Path, set_name: str, a=None) -> Dict[str, str]:
    paths = {**set_input_paths(root, set_name), **shared_split_files(a, set_name, root)}
    miss = [p.as_posix() for p in paths.values() if not p.exists()]
    if miss:
        raise store.StoreError(f"set {set_name}: thieu dau vao {miss}")
    return {k: sha256(p) for k, p in paths.items()}


SET_ORDER = {"A": 0, "B": 1, "C": 2}


def run_sort_key(run: dict) -> tuple:
    cfgs = list(spec.ABLATIONS)
    return (SET_ORDER.get(run["set"], 9), run["set"], {"temporal": 0, "random": 1}.get(run["protocol"], 9),
            cfgs.index(run["config"]) if run["config"] in cfgs else 99, run["config"],
            {"pn_oracle": 0, "pn_naive": 1}.get(run["regime"], 9), -float(run["label_rate"]), int(run["seed"]))


def _rel(p: Path, root: Path) -> str:
    return Path(p).relative_to(root).as_posix() if store._inside(Path(p), Path(root)) else Path(p).as_posix()


def _ordered(res: pd.DataFrame) -> pd.DataFrame:
    return res[[c for c in res.columns if c not in METRIC_COLS] + [c for c in METRIC_COLS if c in res.columns]]


def train_and_record(sd: SetData, root: Path, out_dir: Path, set_name: str, run_tuple, a, grid, tcfg, device) -> dict:
    """Huan luyen mot run (logic giu nguyen nhu ban truoc), luu checkpoint, ghi ket qua thanh phan + done.json."""
    protocol, cfg, regime, rate, seed = run_tuple
    t0 = time.time()
    cols = spec.feature_names(cfg)
    shared = load_shared(sd, root, seed, a) if protocol == "random" else None
    lab = resolve_run_labels(sd, protocol, regime, rate, seed, shared)
    run_id = make_run_id(protocol, set_name, cfg, regime, rate, seed)
    slug = run_slug(run_id)
    out = run_one_mlp(sd, cols, lab, seed, device, grid, tcfg, a.missing_indicators)
    fit = out["fit"]
    ckpt = out_dir / "checkpoints" / f"set_{set_name}" / f"{slug}.pt"
    run = {"run_id": run_id, "set": set_name, "protocol": protocol, "config": cfg, "regime": regime,
           "label_rate": rate, "seed": seed, "mask_seed": lab.mask_seed}
    MLP.save_checkpoint(ckpt, fit.model, checkpoint_meta(out, run, tcfg, device, a.missing_indicators))
    base = {**run, "model": MODEL_NAME, "n_features": len(cols), "input_dim": len(out["input_columns"]),
            "selected_params": json.dumps(out["params"]), "grid_index": out["grid_index"],
            "threshold": out["threshold"], "val_macro_f1_at_thr": out["val_macro_f1_at_thr"],
            "best_epoch": fit.best_epoch, "epochs_run": fit.epochs_run, "pos_weight": fit.pos_weight,
            "n_train": out["n_train"], "n_train_pos_observed": out["n_train_pos_observed"],
            "device": device, "checkpoint": _rel(ckpt, root)}
    if getattr(a, "pn_weight", PC.PN_LEGACY) != PC.PN_LEGACY or shared is not None:
        info = shared[2] if shared is not None else {"split_mode": protocol, "split_file": "", "split_sha256": ""}
        base.update({"pn_weight": getattr(a, "pn_weight", PC.PN_LEGACY), "split_mode": info["split_mode"],
                     "split_file": info["split_file"], "split_sha256": info["split_sha256"]})
    parts = {"results": _ordered(pd.DataFrame([{**base, **r} for r in out["rows"]])),
             "search": pd.DataFrame([{"run_id": run_id, **r} for r in out["search"]]),
             "history": pd.DataFrame([{"run_id": run_id, **h} for h in fit.history]),
             "preds": out["preds"].assign(run_id=run_id)}
    store.write_run(store.run_dir(out_dir, set_name, slug), out_dir, run, parts, ckpt,
                    extra={"seconds": round(time.time() - t0, 2), "device": device})
    te = [r for r in out["rows"] if r["eval_split"] == "test" and r["subset"] == "all"][0]
    return {"run_id": run_id, "fit": fit, "threshold": out["threshold"], "test": te, "seconds": time.time() - t0}


def aggregate(root: Path, rep_dir: Path, out_dir: Path, exp: dict) -> pd.DataFrame:
    """Tong hop MOI run da xong trong thu muc -> file bao cao (ghi an toan). Tra ve results."""
    c = store.collect(out_dir, run_sort_key)
    runs, res = c["runs"], c["results"]
    rep_dir.mkdir(parents=True, exist_ok=True)
    warn = []

    def _w(fn, path, obj):
        try:
            fn(path, obj)
        except PermissionError as e:                     # vd file dang mo trong Excel
            warn.append(f"{Path(path).name}: {e}")

    if len(res):
        res = _ordered(res)
        _w(store.write_csv, rep_dir / "results.csv", res)
        _w(store.write_csv, rep_dir / "summary.csv", summarize(res))
        _w(store.write_csv, rep_dir / "hparam_search.csv", c["search"])
        _w(store.write_csv, rep_dir / "training_history.csv", c["history"])
        set_of = {d["run_id"]: d["run"]["set"] for d in runs}
        preds = c["preds"]
        for s, g in preds.groupby(preds.run_id.map(set_of), sort=True):
            _w(store.write_parquet, out_dir / f"predictions_set_{s}.parquet", g.reset_index(drop=True))
    full = plan_mlp_runs(["temporal", "random"], list(spec.ABLATIONS), [spec.PRIMARY_CONFIG], NAIVE_RATES, SEEDS,
                         ORACLE_SEEDS)
    done_ids = {d["run_id"] for d in runs}
    per_set = {}
    for s in ("A", "B", "C"):
        exp_ids = [make_run_id(p, s, cfg, g, r, sd) for (p, cfg, g, r, sd) in full]
        per_set[s] = {"done": sum(d["run"]["set"] == s for d in runs),
                      "missing_from_full_matrix": [i for i in exp_ids if i not in done_ids]}
    manifest = {"created_utc": store.now_utc(), "git_commit": git_commit(), "model": MODEL_NAME,
                "architecture": ARCHITECTURE, "fingerprint": exp["fingerprint"],
                "selection": {"early_stopping": "max PR-AUC on validation, restore best epoch",
                              "hyperparameters": "max PR-AUC on validation (reference labels)",
                              "threshold": "max Macro-F1 on validation",
                              "test": "evaluated once, never used for selection"},
                "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__},
                "data_dir": _rel(out_dir, root),
                "inputs": exp.get("inputs", {}), "n_runs_done": len(runs),
                "full_matrix_runs": 3 * FULL_MATRIX_PER_SET,
                "complete": all(not v["missing_from_full_matrix"] for v in per_set.values()),
                "per_set": per_set, "train_seconds_total": round(sum(float(d.get("seconds", 0)) for d in runs), 1),
                "sessions": exp.get("sessions", [])}
    _w(store.write_json, rep_dir / "run_manifest.json", manifest)
    for w in warn:
        print(f"[WARN] khong ghi duoc {w} -> dong file roi chay lai voi --aggregate-only")
    return res


def precheck(rep_dir: Path, out_dir: Path, rep_rel: str, fp: dict) -> Optional[dict]:
    """Chi doc. Tra ve experiment da co (dau van tay khop) hoac None (thu muc moi, khong co ket qua cu)."""
    exp = store.open_experiment(out_dir, rep_rel, fp, create=False)
    if exp is None:
        leg = store.legacy_outputs(rep_dir, out_dir)
        if leg:
            raise store.StoreError("thu muc da co ket qua nhung KHONG co experiment.json (ket qua kieu cu, vd quick da "
                                   "duyet) -> khong ghi vao: " + ", ".join(leg[:5]))
    return exp


def print_tables(res: pd.DataFrame) -> None:
    if res is None or not len(res):
        return
    summ = summarize(res)
    t = summ[(summ.protocol == "temporal") & (summ.config == spec.PRIMARY_CONFIG) & (summ.eval_split == "test")
             & (summ.subset == "all")]
    if len(t):
        print(f"\n== TEST, cau hinh chinh {spec.PRIMARY_CONFIG}, MLP (trung binh qua seed) ==")
        print(t[["set", "regime", "label_rate", "n_runs", "macro_f1_mean", "macro_f1_std", "pr_auc_mean",
                 "roc_auc_mean", "ece_mean", "brier_mean"]].round(3).to_string(index=False))
    o = summ[(summ.protocol == "temporal") & (summ.regime == "pn_oracle") & (summ.eval_split == "test")]
    if len(o):
        print("\n== TEST pn_oracle: ROC-AUC theo cau hinh va nhom tuoi ==")
        print(o.pivot_table(index=["set", "subset"], columns="config", values="roc_auc_mean").round(3).to_string())


def _plan_only(a, root, rep_dir, out_dir, rep_rel, runs, grid, fp) -> int:
    ok = True
    try:
        exp = precheck(rep_dir, out_dir, rep_rel, fp)
        print("[OK] thu muc moi -> se tao experiment.json" if exp is None else
              f"[OK] experiment.json khop dau van tay ({len(exp.get('sessions', []))} phien truoc)")
    except store.StoreError as e:
        print(f"[CRITICAL] {e}")
        return 2
    if (out_dir / store.LOCK_FILE).exists():
        print(f"[CRITICAL] dang co khoa {(out_dir / store.LOCK_FILE).as_posix()}")
        ok = False
    tot_done = tot_pend = 0
    for s in a.sets:
        try:
            h = input_hashes(root, s, a)
            if exp is not None and s in exp.get("inputs", {}) and exp["inputs"][s] != h:
                raise store.StoreError(f"set {s}: du lieu dau vao khac luc bat dau thuc nghiem")
            st = [store.run_status(store.run_dir(out_dir, s, run_slug(make_run_id(p, s, c, g, r, sd))),
                                   make_run_id(p, s, c, g, r, sd), out_dir) for (p, c, g, r, sd) in runs]
        except store.StoreError as e:
            print(f"[CRITICAL] {e}")
            ok = False
            continue
        nd = st.count("done")
        secs = [float(store.read_json(d / store.DONE_FILE).get("seconds", 0)) for d in store.iter_done_runs(out_dir)
                if d.parent.name == f"set_{s}"]
        eta = f", uoc tinh con {np.mean(secs) * (len(st) - nd) / 60:.0f} phut" if secs and len(st) > nd else ""
        print(f"  set {s}: {len(st)} run trong ke hoach | da xong {nd} | se huan luyen {len(st) - nd} "
              f"({(len(st) - nd) * len(grid)} luot huan luyen){eta}")
        tot_done, tot_pend = tot_done + nd, tot_pend + len(st) - nd
    print(f"[{'OK' if ok else 'CRITICAL'}] tong: da xong {tot_done}, se huan luyen {tot_pend} run "
          f"({tot_pend * len(grid)} luot) | KHONG huan luyen, KHONG ghi file (--plan-only)")
    return 0 if ok else 2


def _train(a, argv, root, rep_dir, out_dir, rep_rel, runs, grid, tcfg, device, info, fp) -> int:
    precheck(rep_dir, out_dir, rep_rel, fp)
    exp = store.open_experiment(out_dir, rep_rel, fp, create=True)
    session = {"started_utc": store.now_utc(), "argv": list(argv), "device": device,
               "device_name": info.get("device_name"), "git_commit": git_commit(), "status": "running",
               "trained": 0, "skipped": 0}
    exp["sessions"].append(session)
    # Pha 1: kiem tra toan bo truoc khi huan luyen (hash dau vao, run da xong con nguyen ven)
    todo = {}
    for s in a.sets:
        store.check_inputs(exp, s, input_hashes(root, s, a))
        todo[s] = []
        for rt in runs:
            rid = make_run_id(rt[0], s, rt[1], rt[2], rt[3], rt[4])
            if store.run_status(store.run_dir(out_dir, s, run_slug(rid)), rid, out_dir) == "done":
                session["skipped"] += 1
            else:
                todo[s].append(rt)
    store.save_experiment(out_dir, exp)
    n_todo = sum(len(v) for v in todo.values())
    print(f"[OK] {len(a.sets)} set x {len(runs)} run | da xong (bo qua) {session['skipped']} | "
          f"se huan luyen {n_todo} run x {len(grid)} to hop")
    t0, k, status = time.time(), 0, "running"
    res = None
    try:
        for s in a.sets:
            if not todo[s]:
                continue
            sd = SetData(s, root)
            for rt in todo[s]:
                r = train_and_record(sd, root, out_dir, s, rt, a, grid, tcfg, device)
                k += 1
                session["trained"] += 1
                el = time.time() - t0
                te, fit = r["test"], r["fit"]
                print(f"  [{k}/{n_todo}] {r['run_id']:<52} ep={fit.best_epoch:>3}/{fit.epochs_run:<3} "
                      f"thr={r['threshold']:.3f} test macroF1={te['macro_f1']:.3f} PR-AUC={te['pr_auc']:.3f} "
                      f"ROC-AUC={te['roc_auc']:.3f} ({r['seconds']:.0f}s, con ~{el / k * (n_todo - k) / 60:.0f} phut)")
            res = aggregate(root, rep_dir, out_dir, exp)             # ghi ket qua sau MOI set
            print(f"[OK] set {s}: da tong hop {res.run_id.nunique() if len(res) else 0} run -> {_rel(rep_dir, root)}")
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        print("\n[STOP] bi ngat (Ctrl+C). Run dang chay do se duoc huan luyen lai; run da xong duoc giu.")
    except BaseException as e:
        status = f"failed: {type(e).__name__}: {e}"
        raise
    finally:
        session.update({"status": status, "ended_utc": store.now_utc(), "seconds": round(time.time() - t0, 1)})
        store.save_experiment(out_dir, exp)
        try:                                                       # tong hop cuoi (manifest co trang thai phien)
            res = aggregate(root, rep_dir, out_dir, exp)
            if status != "completed":
                print(f"[OK] da tong hop {res.run_id.nunique() if len(res) else 0} run da xong")
        except Exception as e2:
            if status == "completed":
                raise
            print(f"[WARN] tong hop that bai: {e2} -> chay lai voi --aggregate-only")   # khong che loi goc
    if status == "interrupted":
        print("Chay tiep bang dung lenh cu: python -m src.view1_account.train_mlp " + " ".join(argv))
        return 130
    print_tables(res)
    print(f"\n-> {_rel(rep_dir, root)} | {_rel(out_dir, root)}")
    print(f"[OK] phien nay: huan luyen {session['trained']}, bo qua {session['skipped']} | {time.time() - t0:.0f}s")
    return 0


# ------------------------------------------------------------------ chuong trinh chinh
def main(argv=None, root: Path = ROOT) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    ap.add_argument("--configs", nargs="+", default=list(spec.ABLATIONS), choices=list(spec.ABLATIONS))
    ap.add_argument("--rates", nargs="+", type=float, default=list(NAIVE_RATES))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--oracle-seeds", nargs="+", type=int, default=list(ORACLE_SEEDS))
    ap.add_argument("--protocols", nargs="+", default=["temporal", "random"], choices=["temporal", "random"])
    ap.add_argument("--random-configs", nargs="+", default=[spec.PRIMARY_CONFIG], choices=list(spec.ABLATIONS))
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--quick", action="store_true", help="2 to hop, toi da 40 epoch; ghi vao thu muc *_quick_v2")
    ap.add_argument("--missing-indicators", action="store_true", help="them cot chi bao thieu vao dau vao")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--pn-weight", default=PC.PN_LEGACY, choices=list(PC.PN_POLICIES),
                    help="grid = cach cu (mac dinh); count = PN tham chieu (pos_weight 1); balanced = do nhay")
    ap.add_argument("--random-split", default="auto", choices=["auto", "legacy", "shared"],
                    help="auto: legacy khi --pn-weight grid, shared khi count/balanced")
    ap.add_argument("--split-dir", default=PC.SPLIT_DIR)
    ap.add_argument("--report-dir", default=None)
    ap.add_argument("--data-out", default=None)
    ap.add_argument("--plan-only", action="store_true", help="chi kiem tra va in ke hoach; khong huan luyen, khong ghi")
    ap.add_argument("--aggregate-only", action="store_true", help="chi tong hop lai tu cac run da xong")
    a = ap.parse_args(argv)
    a.sets = _unique(a.sets)
    root = Path(root)
    if a.plan_only and a.aggregate_only:
        print("[CRITICAL] chon mot trong --plan-only / --aggregate-only")
        return 2
    bad = [r for r in a.rates if not 0.0 < r < 1.0]
    if bad:
        print(f"[CRITICAL] --rates phai nam trong (0, 1): {bad}")
        return 2
    base_cfg = QUICK_CFG if a.quick else MLP.TrainConfig()
    tcfg = MLP.TrainConfig(max_epochs=a.max_epochs or base_cfg.max_epochs, patience=a.patience or base_cfg.patience,
                           batch_size=a.batch_size or base_cfg.batch_size)
    legacy = a.pn_weight == PC.PN_LEGACY
    a.random_split = ("legacy" if legacy else "shared") if a.random_split == "auto" else a.random_split
    if not legacy and a.random_split != "shared" and "random" in a.protocols:
        print("[CRITICAL] giao thuc moi (--pn-weight count/balanced) bat buoc random split chung (--random-split shared)")
        return 2
    grid = policy_grid(a.pn_weight, a.quick)
    d_rep, d_out = policy_dirs(a.pn_weight, a.quick)
    rep_rel = Path(a.report_dir or d_rep).as_posix()
    out_rel = Path(a.data_out or d_out).as_posix()
    rep_dir, out_dir = root / rep_rel, root / out_rel
    try:
        store.guard_dirs({"--report-dir": rep_dir, "--data-out": out_dir}, protected_dirs(root, a.quick, a.pn_weight))
    except store.StoreError as e:
        print(f"[CRITICAL] {e}")
        return 2
    if a.random_split == "shared" and "random" in a.protocols:
        from src.view1_account import shared_split as SS
        for s in a.sets:
            for k in a.seeds:
                try:
                    SS.load_shared_split(root, s, k, a.split_dir)
                except (SS.SplitError, FileNotFoundError) as e:
                    print(f"[CRITICAL] {e}")
                    return 2
    device = MLP.resolve_device(a.device)
    if a.device == "cuda" and device != "cuda":
        print("[CRITICAL] --device cuda nhung khong thay GPU CUDA -> dung (khong tu chuyen sang CPU)")
        return 2
    MLP.configure_determinism()
    info = MLP.torch_info(device)
    try:
        runs = plan_mlp_runs(a.protocols, a.configs, a.random_configs, a.rates, a.seeds, a.oracle_seeds)
    except ValueError as e:
        print(f"[CRITICAL] {e}")
        return 2
    fp = experiment_fingerprint(grid, tcfg, a.missing_indicators, device, info, a.quick, a.pn_weight, a.random_split)
    print(f"[OK] torch {info['torch']} | thiet bi {device} {info.get('device_name', '')} | max_epochs {tcfg.max_epochs}, "
          f"patience {tcfg.patience}, luoi {len(grid)} | PN {a.pn_weight} | random {a.random_split} | {rep_rel} | {out_rel}"
          + (" | QUICK" if a.quick else ""))

    if a.plan_only:
        return _plan_only(a, root, rep_dir, out_dir, rep_rel, runs, grid, fp)
    try:
        if a.aggregate_only:
            if not (out_dir / store.EXPERIMENT_FILE).exists():
                print(f"[CRITICAL] chua co {(out_dir / store.EXPERIMENT_FILE).as_posix()}")
                return 2
            with store.ExperimentLock(out_dir / store.LOCK_FILE):
                exp = store.read_json(out_dir / store.EXPERIMENT_FILE)
                if exp.get("report_dir") != rep_rel:
                    raise store.StoreError(f"thu muc bao cao khac: da luu {exp.get('report_dir')} | hien tai {rep_rel}")
                res = aggregate(root, rep_dir, out_dir, exp)
            print(f"[OK] da tong hop {res.run_id.nunique() if len(res) else 0} run (khong huan luyen)")
            print_tables(res)
            return 0
        precheck(rep_dir, out_dir, rep_rel, fp)                 # chi doc: kiem tra truoc khi tao thu muc/khoa
        out_dir.mkdir(parents=True, exist_ok=True)
        with store.ExperimentLock(out_dir / store.LOCK_FILE):
            return _train(a, argv, root, rep_dir, out_dir, rep_rel, runs, grid, tcfg, device, info, fp)
    except store.StoreError as e:
        print(f"[CRITICAL] {e}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
