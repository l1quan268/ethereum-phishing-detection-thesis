"""
Vong chay thuc nghiem CHUNG co resume cho View 1 (khong phu thuoc PyTorch).
Dung cho: MLP-nnPU, age-only baseline, PS ablation, negative control.

Co che giong train_mlp.py (da kiem chung tren 117 run), tong quat hoa cho danh sach run bat ky:
  - dau van tay thuc nghiem (experiment.json) khac -> tu choi; hash du lieu dau vao tung set phai khop
  - moi run: checkpoint/artifact -> results/search/history/preds -> done.json (ghi cuoi, co sha256)
  - chay lai -> bo qua run da xong hop le; run do dang -> huan luyen lai; done.json hong -> dung
  - tong hop sau moi set va khi bi ngat; khoa experiment.lock; bao ve thu muc cu; --plan-only khong ghi gi

train_fn(sd, spec, out_dir, root) -> {"parts": {results, search, history, preds}, "checkpoint": Path,
                                       "extra": dict, "line": str}
"""
from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.view1_account import run_store as store
from src.view1_account import spec as SPEC
from src.view1_account.train_baselines import MASK_DIR, METRIC_COLS, SetData, git_commit, sha256, summarize

FEAT_DIR = "data/processed/view1"
PROTECTED_BASE = ("reports/view1/baselines", "data/processed/view1/baselines",
                  "reports/view1/mlp", "data/processed/view1/mlp",
                  "reports/view1/mlp_quick", "data/processed/view1/mlp_quick",
                  "reports/view1/mlp_quick_v2", "data/processed/view1/mlp_quick_v2",
                  "data/processed/view1/set_A", "data/processed/view1/set_B", "data/processed/view1/set_C",
                  "data/processed/pu_masks", "data/interim", "data/raw")
SET_ORDER = {"A": 0, "B": 1, "C": 2}
PROTOCOL_ORDER = {"temporal": 0, "random": 1}


def run_slug(run_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", run_id)


def make_run_id(protocol, set_name, config, model, regime, rate, seed) -> str:
    return f"{protocol}|{set_name}|{config}|{model}|{regime}|c{float(rate)}|s{int(seed)}"


@dataclass
class RunSpec:
    set: str
    config: str
    model: str
    regime: str
    label_rate: float
    seed: int
    protocol: str = "temporal"
    extra: Dict = field(default_factory=dict)

    @property
    def run_id(self) -> str:
        return make_run_id(self.protocol, self.set, self.config, self.model, self.regime, self.label_rate, self.seed)

    @property
    def slug(self) -> str:
        return run_slug(self.run_id)

    def as_run(self) -> Dict:
        return {"run_id": self.run_id, "set": self.set, "protocol": self.protocol, "config": self.config,
                "model": self.model, "regime": self.regime, "label_rate": float(self.label_rate), "seed": int(self.seed)}


@dataclass
class Experiment:
    name: str
    report_dir: str
    data_out: str
    fingerprint: Dict
    protected: Sequence[str] = PROTECTED_BASE
    selection: Optional[Dict] = None      # mo ta quy trinh chon ghi vao run_manifest (None -> mac dinh: chon tren Val)


def unique_runs(runs: List[RunSpec]) -> List[RunSpec]:
    seen, out = set(), []
    for r in runs:
        if r.run_id not in seen:
            seen.add(r.run_id)
            out.append(r)
    if len({r.slug for r in out}) != len(out):
        raise ValueError("slug trung giua cac run")
    return out


def sort_key(run: Dict) -> tuple:
    cfgs = list(SPEC.ABLATIONS)
    c = run.get("config", "")
    return (SET_ORDER.get(run["set"], 9), run["set"], PROTOCOL_ORDER.get(run.get("protocol"), 9),
            cfgs.index(c) if c in cfgs else 99, c, str(run.get("model", "")), str(run.get("regime", "")),
            -float(run.get("label_rate", 0)), int(run.get("seed", 0)), run["run_id"])


def input_paths(root: Path, set_name: str) -> Dict[str, Path]:
    return {"features": Path(root) / FEAT_DIR / f"set_{set_name}" / "features.parquet",
            "pu_masks": Path(root) / MASK_DIR / f"set_{set_name}" / "pu_masks.csv",
            "eval_labels": Path(root) / MASK_DIR / f"set_{set_name}" / "eval_labels.csv"}


def input_hashes(root: Path, set_name: str) -> Dict[str, str]:
    p = input_paths(root, set_name)
    miss = [x.as_posix() for x in p.values() if not x.exists()]
    if miss:
        raise store.StoreError(f"set {set_name}: thieu dau vao {miss}")
    return {k: sha256(v) for k, v in p.items()}


def rel(p: Path, root: Path) -> str:
    return Path(p).relative_to(root).as_posix() if store._inside(Path(p), Path(root)) else Path(p).as_posix()


def ordered(res: pd.DataFrame) -> pd.DataFrame:
    return res[[c for c in res.columns if c not in METRIC_COLS] + [c for c in METRIC_COLS if c in res.columns]]


def empty_history(run_id: str) -> pd.DataFrame:
    return pd.DataFrame({"run_id": pd.Series([], dtype=str), "epoch": pd.Series([], dtype=int)})


# ------------------------------------------------------------------ tong hop
def aggregate(exp: Experiment, root: Path, expected: List[RunSpec], exp_rec: dict) -> pd.DataFrame:
    rep_dir, out_dir = root / exp.report_dir, root / exp.data_out
    c = store.collect(out_dir, sort_key)
    runs, res = c["runs"], c["results"]
    rep_dir.mkdir(parents=True, exist_ok=True)
    warn = []

    def _w(fn, path, obj):
        try:
            fn(path, obj)
        except PermissionError as e:
            warn.append(f"{Path(path).name}: {e}")

    if len(res):
        res = ordered(res)
        _w(store.write_csv, rep_dir / "results.csv", res)
        _w(store.write_csv, rep_dir / "summary.csv", summarize(res))
        _w(store.write_csv, rep_dir / "hparam_search.csv", c["search"])
        _w(store.write_csv, rep_dir / "training_history.csv", c["history"])
        set_of = {d["run_id"]: d["run"]["set"] for d in runs}
        preds = c["preds"]
        for s, g in preds.groupby(preds.run_id.map(set_of), sort=True):
            _w(store.write_parquet, out_dir / f"predictions_set_{s}.parquet", g.reset_index(drop=True))
    done_ids = {d["run_id"] for d in runs}
    manifest = {"created_utc": store.now_utc(), "experiment": exp.name, "git_commit": git_commit(),
                "fingerprint": exp_rec["fingerprint"], "data_dir": exp.data_out, "inputs": exp_rec.get("inputs", {}),
                "n_runs_done": len(runs), "n_runs_expected": len(expected),
                "missing": [r.run_id for r in expected if r.run_id not in done_ids],
                "complete": all(r.run_id in done_ids for r in expected),
                "train_seconds_total": round(sum(float(d.get("seconds", 0)) for d in runs), 1),
                "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__},
                "selection": exp.selection or {"hyperparameters": "max PR-AUC on validation",
                                               "threshold": "max Macro-F1 on validation",
                                               "test": "evaluated once, never used for selection"},
                "sessions": exp_rec.get("sessions", [])}
    _w(store.write_json, rep_dir / "run_manifest.json", manifest)
    for w in warn:
        print(f"[WARN] khong ghi duoc {w} -> dong file roi chay lai voi --aggregate-only")
    return res


def precheck(exp: Experiment, root: Path) -> Optional[dict]:
    rep_dir, out_dir = root / exp.report_dir, root / exp.data_out
    rec = store.open_experiment(out_dir, exp.report_dir, exp.fingerprint, create=False)
    if rec is None:
        leg = store.legacy_outputs(rep_dir, out_dir)
        if leg:
            raise store.StoreError("thu muc da co ket qua nhung KHONG co experiment.json -> khong ghi vao: "
                                   + ", ".join(leg[:5]))
    return rec


def statuses(exp: Experiment, root: Path, runs: List[RunSpec]) -> Dict[str, str]:
    out_dir = root / exp.data_out
    return {r.run_id: store.run_status(store.run_dir(out_dir, r.set, r.slug), r.run_id, out_dir) for r in runs}


# ------------------------------------------------------------------ chuong trinh
def run_experiment(exp: Experiment, runs: List[RunSpec], train_fn: Callable, root: Path, mode: str = "train",
                   argv: Sequence[str] = (), expected: Optional[List[RunSpec]] = None,
                   session_info: Optional[dict] = None) -> int:
    """mode: train | plan | aggregate. Ma thoat: 0 xong, 2 tu choi / loi bao ve, 130 bi ngat."""
    root = Path(root)
    rep_dir, out_dir = root / exp.report_dir, root / exp.data_out
    runs = unique_runs(runs)
    expected = unique_runs(expected or runs)
    try:
        store.guard_dirs({"report_dir": rep_dir, "data_out": out_dir}, [root / p for p in exp.protected])
        if mode == "plan":
            rec = precheck(exp, root)
            print("[OK] thu muc moi -> se tao experiment.json" if rec is None else
                  f"[OK] experiment.json khop dau van tay ({len(rec.get('sessions', []))} phien truoc)")
            if (out_dir / store.LOCK_FILE).exists():
                raise store.StoreError(f"dang co khoa {(out_dir / store.LOCK_FILE).as_posix()}")
            for s in sorted({r.set for r in runs}, key=lambda x: SET_ORDER.get(x, 9)):
                h = input_hashes(root, s)
                if rec is not None and s in rec.get("inputs", {}) and rec["inputs"][s] != h:
                    raise store.StoreError(f"set {s}: du lieu dau vao khac luc bat dau thuc nghiem")
            st = statuses(exp, root, runs)
            nd = sum(v == "done" for v in st.values())
            for s in sorted({r.set for r in runs}, key=lambda x: SET_ORDER.get(x, 9)):
                rs = [r for r in runs if r.set == s]
                d = sum(st[r.run_id] == "done" for r in rs)
                print(f"  set {s}: {len(rs)} run | da xong {d} | se chay {len(rs) - d}")
            print(f"[OK] {exp.name}: da xong {nd}, se chay {len(runs) - nd} run | KHONG huan luyen, KHONG ghi file")
            return 0
        if mode == "aggregate":
            if not (out_dir / store.EXPERIMENT_FILE).exists():
                raise store.StoreError(f"chua co {(out_dir / store.EXPERIMENT_FILE).as_posix()}")
            with store.ExperimentLock(out_dir / store.LOCK_FILE):
                rec = store.read_json(out_dir / store.EXPERIMENT_FILE)
                res = aggregate(exp, root, expected, rec)
            print(f"[OK] {exp.name}: tong hop {res.run_id.nunique() if len(res) else 0} run (khong huan luyen)")
            return 0
        precheck(exp, root)
        out_dir.mkdir(parents=True, exist_ok=True)
        with store.ExperimentLock(out_dir / store.LOCK_FILE):
            return _train(exp, runs, expected, train_fn, root, argv, session_info or {})
    except store.StoreError as e:
        print(f"[CRITICAL] {e}")
        return 2


def _train(exp, runs, expected, train_fn, root, argv, session_info) -> int:
    out_dir = root / exp.data_out
    precheck(exp, root)
    rec = store.open_experiment(out_dir, exp.report_dir, exp.fingerprint, create=True)
    session = {"started_utc": store.now_utc(), "argv": list(argv), "git_commit": git_commit(), "status": "running",
               "trained": 0, "skipped": 0, **session_info}
    rec["sessions"].append(session)
    sets = sorted({r.set for r in runs}, key=lambda x: SET_ORDER.get(x, 9))
    for s in sets:
        store.check_inputs(rec, s, input_hashes(root, s))
    st = statuses(exp, root, runs)
    session["skipped"] = sum(v == "done" for v in st.values())
    store.save_experiment(out_dir, rec)
    todo = [r for r in runs if st[r.run_id] != "done"]
    print(f"[OK] {exp.name}: {len(runs)} run | da xong (bo qua) {session['skipped']} | se chay {len(todo)}")
    t0, k, status, res = time.time(), 0, "running", None
    try:
        for s in sets:
            todo_s = [r for r in todo if r.set == s]
            if not todo_s:
                continue
            sd = SetData(s, root)
            for r in todo_s:
                t1 = time.time()
                out = train_fn(sd, r, out_dir, root)
                store.write_run(store.run_dir(out_dir, r.set, r.slug), out_dir, r.as_run(), out["parts"],
                                out["checkpoint"], extra={"seconds": round(time.time() - t1, 2), **out.get("extra", {})})
                k += 1
                session["trained"] += 1
                el = time.time() - t0
                print(f"  [{k}/{len(todo)}] {r.run_id:<60} {out.get('line', '')} "
                      f"({time.time() - t1:.0f}s, con ~{el / k * (len(todo) - k) / 60:.0f} phut)")
            res = aggregate(exp, root, expected, rec)
            print(f"[OK] set {s}: da tong hop {res.run_id.nunique() if len(res) else 0} run")
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        print("\n[STOP] bi ngat (Ctrl+C). Run da xong duoc giu; chay lai dung lenh de tiep tuc.")
    except BaseException as e:
        status = f"failed: {type(e).__name__}: {e}"
        raise
    finally:
        session.update({"status": status, "ended_utc": store.now_utc(), "seconds": round(time.time() - t0, 1)})
        store.save_experiment(out_dir, rec)
        try:
            res = aggregate(exp, root, expected, rec)
        except Exception as e2:
            if status == "completed":
                raise
            print(f"[WARN] tong hop that bai: {e2} -> chay lai voi --aggregate-only")
    if status == "interrupted":
        return 130
    print(f"[OK] {exp.name}: phien nay chay {session['trained']}, bo qua {session['skipped']} | {time.time() - t0:.0f}s")
    return 0


# ------------------------------------------------------------------ tien ich chung cho train_fn
def eval_rows(sd: SetData, y_val, p_val, y_test, p_test, thr, val_ids, test_ids, young=frozenset({"<1d", "1-7d", "7-30d"})):
    from src.view1_account import metrics as M
    rows = []
    for split, ids, y, p in [("val", val_ids, np.asarray(y_val), p_val), ("test", test_ids, np.asarray(y_test), p_test)]:
        ab = sd.meta.age_bucket.loc[ids]
        for subset, mask in [("all", np.ones(len(ids), bool)), ("age_lt30d", ab.isin(young).to_numpy()),
                             ("age_ge30d", (~ab.isin(young)).to_numpy())]:
            if mask.sum() == 0:
                continue
            r = M.all_metrics(y[mask], p[mask], thr)
            r.update({"eval_split": split, "subset": subset})
            rows.append(r)
    return rows


def preds_frame(val_ids, test_ids, p_val, p_test, thr, run_id) -> pd.DataFrame:
    p = np.r_[p_val, p_test]
    return pd.DataFrame({"sample_id": list(val_ids) + list(test_ids),
                         "split": ["val"] * len(val_ids) + ["test"] * len(test_ids),
                         "prob": p, "pred": (p >= thr).astype(int), "run_id": run_id})


def write_artifact(path: Path, payload: dict) -> Path:
    """Artifact JSON cho mo hinh khong co checkpoint torch (LR/XGB): tham so, Preprocessor, nguong, he so LR."""
    return store.write_json(path, json.loads(json.dumps(payload, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))))


def oracle_labels(sd, r: "RunSpec") -> Dict:
    """Nhan PN-oracle temporal: Train tu PU mask c = 1.0 (mask seed 0), Val/Test tu y_eval."""
    tr, va, te = sd.ids("train"), sd.ids("val"), sd.ids("test")
    return {"s_train": sd.observed_train_labels(1.0, 0, tr), "val_ids": va, "test_ids": te,
            "y_val": sd.y_eval.loc[va], "y_test": sd.y_eval.loc[te], "mask_seed": 0}


def _base_row(r: "RunSpec", cols, extra: Dict) -> Dict:
    return {**r.as_run(), **{k: v for k, v in r.extra.items() if not isinstance(v, (list, dict))},
            "n_features": len(cols), **extra}


def baseline_train_fn(cols_of: Callable, labels_of: Callable = oracle_labels, n_jobs: int = 4) -> Callable:
    """train_fn cho LR/XGB, goi nguyen train_baselines.run_one (khong sua baseline). Artifact JSON thay checkpoint."""
    from src.view1_account.train_baselines import run_one

    def fn(sd, r: RunSpec, out_dir: Path, root: Path):
        cols = cols_of(r)
        L = labels_of(sd, r)
        out = run_one(sd, cols, r.model, L["s_train"], L["val_ids"], L["test_ids"], L["y_val"], L["y_test"], r.seed,
                      n_jobs, sd.meta.age_bucket)
        base = _base_row(r, cols, {"mask_seed": L["mask_seed"], "selected_params": json.dumps(out["params"]),
                                   "threshold": out["threshold"], "val_macro_f1_at_thr": out["val_macro_f1_at_thr"],
                                   "n_train": out["n_train"], "n_train_pos_observed": out["n_train_pos_observed"]})
        ck = out_dir / "artifacts" / f"set_{r.set}" / f"{r.slug}.json"
        write_artifact(ck, {"run": r.as_run(), "columns": cols, "params": out["params"], "threshold": out["threshold"],
                            "preprocessor": out["pre"], "importance": out["importance"]})
        parts = {"results": ordered(pd.DataFrame([{**base, **row} for row in out["rows"]])),
                 "search": pd.DataFrame([{"run_id": r.run_id, **x} for x in out["search"]]),
                 "history": empty_history(r.run_id), "preds": out["preds"].assign(run_id=r.run_id)}
        te = [x for x in out["rows"] if x["eval_split"] == "test" and x["subset"] == "all"][0]
        return {"parts": parts, "checkpoint": ck,
                "line": f"thr={out['threshold']:.3f} test macroF1={te['macro_f1']:.3f} PR-AUC={te['pr_auc']:.3f} ROC-AUC={te['roc_auc']:.3f}"}
    return fn


def mlp_train_fn(cols_of: Callable, labels_of: Callable, device: str, grid=None, tcfg=None) -> Callable:
    """train_fn cho MLP (PN) voi cot/nhan tuy chinh, goi nguyen train_mlp.run_one_mlp. Can PyTorch."""
    from src.view1_account import mlp as MLP
    from src.view1_account import train_mlp as T
    grid = grid or MLP.MLP_GRID
    tcfg = tcfg or MLP.TrainConfig()

    def fn(sd, r: RunSpec, out_dir: Path, root: Path):
        cols = cols_of(r)
        L = labels_of(sd, r)
        lab = T.RunLabels(L["s_train"].index, L["val_ids"], L["test_ids"], L["s_train"], L["y_val"], L["y_test"],
                          L["mask_seed"])
        out = T.run_one_mlp(sd, cols, lab, r.seed, device, grid, tcfg)
        fit = out["fit"]
        ck = out_dir / "checkpoints" / f"set_{r.set}" / f"{r.slug}.pt"
        run = {**r.as_run(), "mask_seed": L["mask_seed"]}
        MLP.save_checkpoint(ck, fit.model, T.checkpoint_meta(out, run, tcfg, device, False))
        base = _base_row(r, cols, {"mask_seed": L["mask_seed"], "input_dim": len(out["input_columns"]),
                                   "selected_params": json.dumps(out["params"]), "grid_index": out["grid_index"],
                                   "threshold": out["threshold"], "val_macro_f1_at_thr": out["val_macro_f1_at_thr"],
                                   "best_epoch": fit.best_epoch, "epochs_run": fit.epochs_run,
                                   "pos_weight": fit.pos_weight, "n_train": out["n_train"],
                                   "n_train_pos_observed": out["n_train_pos_observed"], "device": device,
                                   "checkpoint": rel(ck, root)})
        parts = {"results": ordered(pd.DataFrame([{**base, **row} for row in out["rows"]])),
                 "search": pd.DataFrame([{"run_id": r.run_id, **x} for x in out["search"]]),
                 "history": pd.DataFrame([{"run_id": r.run_id, **h} for h in fit.history]),
                 "preds": out["preds"].assign(run_id=r.run_id)}
        te = [x for x in out["rows"] if x["eval_split"] == "test" and x["subset"] == "all"][0]
        return {"parts": parts, "checkpoint": ck, "extra": {"device": device},
                "line": f"ep={fit.best_epoch}/{fit.epochs_run} test macroF1={te['macro_f1']:.3f} PR-AUC={te['pr_auc']:.3f} ROC-AUC={te['roc_auc']:.3f}"}
    return fn


def torch_fingerprint(device_arg: str):
    """(device, info) khi can MLP; import torch tai day."""
    from src.view1_account import mlp as MLP
    device = MLP.resolve_device(device_arg)
    if device_arg == "cuda" and device != "cuda":
        raise store.StoreError("--device cuda nhung khong thay GPU CUDA -> dung (khong tu chuyen sang CPU)")
    MLP.configure_determinism()
    return device, MLP.torch_info(device)


def add_common_args(ap):
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    return ap


def mode_of(a) -> str:
    return "plan" if a.plan_only else ("aggregate" if a.aggregate_only else "train")
