"""
Negative Control v2 cho View 1 (chan doan; KHONG sua/ghi de Negative Control v1, 117 run MLP-PN, baseline).

Ly do: o NC v1, nhan Train da xao tron nhung epoch/checkpoint/to hop van chon theo nhan Val THAT
-> nhan Val la kenh duy nhat dua tin hieu vao mo hinh (MLP: 16 to hop x ~22-47 epoch, best_epoch trung vi 2-5).
NC v2 cat kenh do theo hai cach, Test chi dung de danh gia cuoi o nguong co dinh 0.5:

  v2a  (regime nc2a_fixed)  : nhan Train xao tron (CUNG hoan vi voi v1: default_rng(perm_seed)), sieu tham so va
                              so epoch CO DINH lay tu run PN-oracle tuong ung (s0, no_age_rec, temporal).
                              Khong dung nhan Val o bat ky buoc nao; khong dung som; lay trong so o epoch cuoi.
  v2b  (regime nc2b_permval): nhan Train xao tron (nhu v1) VA nhan Val xao tron doc lap
                              (default_rng(SeedSequence([perm_seed, 2026]))). Quy trinh chon GIU NGUYEN nhu pipeline
                              chinh (MLP: 16 to hop, dung som PR-AUC Val patience 20; LR/XGB: luoi, PR-AUC Val).
  init (regime nc2_init, chi MLP, chan doan): MLP khoi tao ngau nhien, KHONG huan luyen, khong dung nhan nao
                              -> do rong phan phoi AUC cua "ham ngau nhien" cua kien truc.

Han che (xem docs/VIEW1_NC_V2.md):
  - v2a dung cau hinh PN-oracle da duoc chon bang Val that (tren nhan Train that): vai bit thong tin (4 sieu tham so
    + so epoch) anh huong muc dieu chuan / do lech, khong ma hoa duoc mot huong trong khong gian dac trung.
  - v2b cat han kenh nhan Val that nen KHONG kiem duoc ro ri chi xay ra qua nhan Val that.
  - Ca hai chi phat hien ro ri NHAN qua pipeline, khong phat hien dac trung ma hoa nhan (da co PS/age kiem rieng).

Nhan Test: KHONG BAO GIO truyen vao ham huan luyen. v2b goi lai run_one_mlp / run_one voi nhan Test GIA (toan 0) va
bo qua cac dong metric cua no; Test that chi doc trong buoc danh gia (load_test_labels), sau khi da co xac suat.

Quy tac (dang ky truoc khi co ket qua; moi bien the x mo hinh x set, K seed, x_i = ROC-AUC Test, delta = 0.05):
  FAIL : mean - 0.5 > delta  VA  kiem dinh t mot phia "mean > 0.5" co p (Holm trong bien the) < 0.01
         -> tin hieu tren ngau nhien co he thong -> DUNG, dieu tra
  PASS : tuong duong (TOST, alpha 0.05): khoang tin cay 90% cua mean nam trong [0.5 - delta, 0.5 + delta], va K >= 10
  WARN : con lai (khong chung minh duoc tuong duong / lech nho nhung co y nghia / duoi ngau nhien / K < 10)

Chay:  python -m src.view1_account.negative_control_v2 --variant v2a --models mlp --device cuda
       python -m src.view1_account.negative_control_v2 --variant v2a --models lr xgb
       python -m src.view1_account.negative_control_v2 --variant v2b --models mlp --device cuda
       python -m src.view1_account.negative_control_v2 --variant v2b --models lr xgb
       python -m src.view1_account.negative_control_v2 --variant init --models mlp --device cuda
       python -m src.view1_account.negative_control_v2 --replay-check --device cuda
       python -m src.view1_account.negative_control_v2 --check
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.view1_account import exp_runner as ER  # noqa: E402
from src.view1_account import metrics as M  # noqa: E402
from src.view1_account import run_store as store  # noqa: E402
from src.view1_account import spec  # noqa: E402

BASE_REP = "reports/view1/diagnostics/negative_control_v2"
BASE_DAT = "data/processed/view1/diagnostics/negative_control_v2"
CHECK_OUT = f"{BASE_REP}/nc_v2_check.csv"
PAIRED_OUT = f"{BASE_REP}/v1_vs_v2a_paired.csv"
REPLAY_OUT = f"{BASE_REP}/replay_check.csv"
V1_REP = {"mlp": "reports/view1/negative_control/mlp", "lr_xgb": "reports/view1/negative_control/lr_xgb"}
MAIN_RESULTS = {"mlp": "reports/view1/mlp/results.csv", "lr": "reports/view1/baselines/results.csv",
                "xgb": "reports/view1/baselines/results.csv"}
MAIN_PREDS = {"mlp": "data/processed/view1/mlp/predictions_set_{s}.parquet",
              "lr": "data/processed/view1/baselines/predictions_set_{s}.parquet",
              "xgb": "data/processed/view1/baselines/predictions_set_{s}.parquet"}
VARIANTS = {"v2a": "nc2a_fixed", "v2b": "nc2b_permval", "init": "nc2_init"}
DEFAULT_SEEDS = {"v2a": tuple(range(40)), "v2b": tuple(range(20)), "init": tuple(range(40))}   # theo phan tich luc (README)
MAIN_SEED = 0
# Mo rong v2b da dang ky truoc (duyet 2026-12-05): chi 4 o WARN dau tien duoc them seed 20-39 -> K = 40, dung o do.
V2B_EXTENSION_CELLS = frozenset({("lr", "C"), ("xgb", "C"), ("mlp", "B"), ("mlp", "C")})
V2B_EXTENSION_SEEDS = tuple(range(20, 40))
VAL_PERM_SALT = 2026
THRESHOLD = 0.5
DELTA, ALPHA_TOST, ALPHA_FAIL, MIN_SEEDS = 0.05, 0.05, 0.01, 10
YOUNG = frozenset({"<1d", "1-7d", "7-30d"})
SELECTION = {
    "v2a": {"hyperparameters": "fixed from PN-oracle s0 run (read-only)", "epochs": "fixed = best_epoch of that run",
            "validation_labels": "not used", "threshold": "fixed 0.5", "test": "evaluated once"},
    "v2b": {"hyperparameters": "same grid/early stopping as main pipeline, on PERMUTED validation labels",
            "validation_labels": "permuted independently of train permutation", "threshold": "fixed 0.5",
            "test": "evaluated once"},
    "init": {"training": "none (random init)", "labels": "none", "threshold": "fixed 0.5", "test": "evaluated once"},
}


def dirs(variant: str, fam: str):
    return f"{BASE_REP}/{variant}/{fam}", f"{BASE_DAT}/{variant}/{fam}"


# ------------------------------------------------------------------ nhan
def permute_train(s_train: pd.Series, perm_seed: int) -> pd.Series:
    """Giong het NC v1 (negative_control.permuted_labels) de so sanh cap theo seed."""
    perm = np.random.default_rng(int(perm_seed)).permutation(s_train.to_numpy())
    out = pd.Series(perm, index=s_train.index, name=s_train.name).astype(int)
    if int(out.sum()) != int(s_train.sum()) or not out.index.equals(s_train.index):
        raise AssertionError("hoan vi Train lam doi so P hoac index")
    return out


def permute_val(y_val: pd.Series, perm_seed: int) -> pd.Series:
    """Luong ngau nhien DOC LAP voi hoan vi Train."""
    rng = np.random.default_rng(np.random.SeedSequence([int(perm_seed), VAL_PERM_SALT]))
    out = pd.Series(rng.permutation(y_val.to_numpy()), index=y_val.index, name=y_val.name).astype(int)
    if int(out.sum()) != int(y_val.sum()):
        raise AssertionError("hoan vi Val lam doi so P")
    return out


def train_inputs(sd, r: ER.RunSpec) -> Dict:
    """Moi thu buoc huan luyen duoc phep thay. KHONG co nhan Test; v2a/init KHONG co nhan Val."""
    tr, va, te = sd.ids("train"), sd.ids("val"), sd.ids("test")
    s_true = sd.observed_train_labels(1.0, 0, tr)                # PN-oracle mask c = 1.0, mask seed 0
    out = {"train_ids": tr, "val_ids": va, "test_ids": te, "s_perm": None, "y_val_perm": None}
    if r.regime != VARIANTS["init"]:
        out["s_perm"] = permute_train(s_true, r.extra["perm_seed"])
    if r.regime == VARIANTS["v2b"]:
        out["y_val_perm"] = permute_val(sd.y_eval.loc[va], r.extra["perm_seed"])
    return out


def load_test_labels(sd, test_ids) -> np.ndarray:
    """Diem DUY NHAT doc nhan Test (buoc danh gia, sau khi da co xac suat)."""
    return sd.y_eval.loc[test_ids].to_numpy().astype(int)


# ------------------------------------------------------------------ cau hinh co dinh tu run chinh (chi doc)
def main_run_id(model: str, set_name: str) -> str:
    return ER.make_run_id("temporal", set_name, spec.PRIMARY_CONFIG, model, "pn_oracle", 1.0, MAIN_SEED)


def main_run_params(root: Path, model: str, set_name: str) -> Dict:
    path = Path(root) / MAIN_RESULTS[model]
    if not path.exists():
        raise store.StoreError(f"thieu {MAIN_RESULTS[model]} (can de lay cau hinh co dinh)")
    res = pd.read_csv(path, float_precision="round_trip")
    rid = main_run_id(model, set_name)
    row = res[res.run_id == rid]
    if row.empty:
        raise store.StoreError(f"khong thay run chinh {rid} trong {MAIN_RESULTS[model]}")
    row = row.iloc[0]
    out = {"main_run_id": rid, "params": json.loads(row["selected_params"])}
    if model == "mlp":
        be = int(row["best_epoch"])
        if be < 1:
            raise store.StoreError(f"{rid}: best_epoch = {be} khong hop le")
        out.update({"epochs": be, "main_device": str(row.get("device", ""))})
    return out


def file_sha(root: Path, rel: str) -> Optional[str]:
    p = Path(root) / rel
    return ER.sha256(p) if p.exists() else None


# ------------------------------------------------------------------ MLP (can PyTorch, import trong ham)
def fit_fixed_epochs(X_train, y_train, params: Dict, seed: int, device: str, epochs: int, cfg=None):
    """Cung vong huan luyen voi mlp.fit_mlp (cung khoi tao, cung thu tu batch, AdamW, BCE, pos_weight) nhung
    KHONG co du lieu Val, khong dung som, tra ve trong so o epoch cuoi. Voi cung tham so/seed/thiet bi va
    epochs = best_epoch cua fit_mlp, mo hinh trung voi checkpoint ma fit_mlp chon (kiem bang test + replay)."""
    import math

    import torch
    import torch.nn.functional as F

    from src.view1_account import mlp as MLP
    cfg = cfg or MLP.TrainConfig()
    Xtr = MLP._check_matrix(X_train, "X_train")
    ytr = MLP.check_labels(y_train, "y_train")
    if len(Xtr) != len(ytr) or int(epochs) < 1:
        raise ValueError("kich thuoc X/y khong khop hoac epochs < 1")
    t0 = time.perf_counter()
    MLP.configure_determinism()
    MLP.seed_everything(int(seed))
    dev = torch.device(device)
    model = MLP.MLPEncoder(Xtr.shape[1], cfg.hidden_dim, cfg.emb_dim, float(params["dropout"])).to(dev)
    pw = MLP.resolve_pos_weight(ytr, params["pos_weight"])
    pw_t = torch.tensor([pw], dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    Xt, yt = torch.from_numpy(Xtr).to(dev), torch.from_numpy(ytr.astype(np.float32)).to(dev)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    n, bs = len(Xtr), int(cfg.batch_size)
    history = []
    for epoch in range(1, int(epochs) + 1):
        model.train()
        perm = torch.randperm(n, generator=gen).to(dev)
        total = torch.zeros((), dtype=torch.float64, device=dev)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = F.binary_cross_entropy_with_logits(model(Xt[b]), yt[b], pos_weight=pw_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach().double() * len(b)
        tl = float(total.item()) / n
        if not math.isfinite(tl):
            raise FloatingPointError(f"train loss khong huu han o epoch {epoch}")
        history.append({"epoch": epoch, "train_loss": tl})
    model.eval()
    return model, {"pos_weight": float(pw), "epochs_run": int(epochs), "seconds": time.perf_counter() - t0,
                   "history": history}


def init_model(in_dim: int, params: Dict, seed: int, device: str):
    """MLP khoi tao giong fit_mlp (seed_everything -> MLPEncoder), khong huan luyen."""
    import torch

    from src.view1_account import mlp as MLP
    cfg = MLP.TrainConfig()
    MLP.configure_determinism()
    MLP.seed_everything(int(seed))
    model = MLP.MLPEncoder(in_dim, cfg.hidden_dim, cfg.emb_dim, float(params["dropout"])).to(torch.device(device))
    model.eval()
    return model


def _mlp_matrices(sd, cols, ids_list, train_ids):
    from src.view1_account import train_mlp as T
    from src.view1_account.preprocess import Preprocessor
    pre = Preprocessor(cols, mode="linear").fit(sd.X.loc[train_ids])               # chi Train
    in_cols = T.input_columns(pre, False)
    return pre, in_cols, [T.model_matrix(pre, sd.X.loc[i], in_cols) for i in ids_list]


# ------------------------------------------------------------------ huan luyen mot run (khong co nhan Test)
def train_predict(sd, r: ER.RunSpec, inp: Dict, cfgm: Dict, device: str, n_jobs: int = 4) -> Dict:
    """-> {"p_test", "search", "history", "checkpoint_obj"/"artifact", "info"}. Khong nhan/khong doc nhan Test."""
    cols = spec.feature_names(spec.PRIMARY_CONFIG)
    tr, va, te = inp["train_ids"], inp["val_ids"], inp["test_ids"]
    if r.model == "mlp":
        from src.view1_account import mlp as MLP
        if r.regime == VARIANTS["v2a"]:
            pre, in_cols, (Xtr, Xte) = _mlp_matrices(sd, cols, [tr, te], tr)
            model, info = fit_fixed_epochs(Xtr, inp["s_perm"].to_numpy(), cfgm["params"], r.seed, device, cfgm["epochs"])
            return {"p_test": MLP.predict_proba(model, Xte), "model": model, "pre": pre, "input_columns": in_cols,
                    "history": info.pop("history"), "search": [], "info": {**info, "params": cfgm["params"]}}
        if r.regime == VARIANTS["init"]:
            pre, in_cols, (Xte,) = _mlp_matrices(sd, cols, [te], tr)
            model = init_model(len(in_cols), cfgm["params"], r.seed, device)
            return {"p_test": MLP.predict_proba(model, Xte), "model": model, "pre": pre, "input_columns": in_cols,
                    "history": [], "search": [], "info": {"epochs_run": 0, "params": cfgm["params"]}}
        if r.regime == VARIANTS["v2b"]:
            from src.view1_account import train_mlp as T
            dummy_test = pd.Series(0, index=te, name="y_test_dummy")             # nhan Test GIA: khong dung that
            lab = T.RunLabels(tr, va, te, inp["s_perm"], inp["y_val_perm"], dummy_test, 0)
            out = T.run_one_mlp(sd, cols, lab, r.seed, device, MLP.MLP_GRID, MLP.TrainConfig())
            p = out["preds"]
            p_test = p.loc[p.split == "test", "prob"].to_numpy()
            fit = out["fit"]
            return {"p_test": p_test, "model": fit.model, "pre": out["pre"], "input_columns": out["input_columns"],
                    "history": fit.history, "search": out["search"],
                    "info": {"params": out["params"], "grid_index": out["grid_index"], "best_epoch": fit.best_epoch,
                             "epochs_run": fit.epochs_run, "pos_weight": fit.pos_weight,
                             "val_pr_auc_permuted": fit.best_val_pr_auc}}
        raise ValueError(r.regime)
    # LR / XGB
    from src.view1_account.preprocess import Preprocessor
    from src.view1_account.train_baselines import make_model, run_one
    if r.regime == VARIANTS["v2a"]:
        pre = Preprocessor(cols, mode="linear" if r.model == "lr" else "tree").fit(sd.X.loc[tr])
        m = make_model(r.model, cfgm["params"], r.seed, n_jobs).fit(pre.transform(sd.X.loc[tr]), inp["s_perm"].to_numpy())
        return {"p_test": m.predict_proba(pre.transform(sd.X.loc[te])), "artifact": {"params": cfgm["params"],
                "preprocessor": pre.to_dict()}, "history": [], "search": [], "info": {"params": cfgm["params"]}}
    if r.regime == VARIANTS["v2b"]:
        dummy_test = pd.Series(0, index=te, name="y_test_dummy")
        out = run_one(sd, cols, r.model, inp["s_perm"], va, te, inp["y_val_perm"], dummy_test, r.seed, n_jobs,
                      sd.meta.age_bucket)
        p = out["preds"]
        return {"p_test": p.loc[p.split == "test", "prob"].to_numpy(),
                "artifact": {"params": out["params"], "preprocessor": out["pre"]}, "history": [],
                "search": out["search"], "info": {"params": out["params"], "grid_index": out["grid_index"]}}
    raise ValueError(f"{r.model} khong co bien the {r.regime}")


def evaluate(sd, test_ids, p_test, y_test) -> List[Dict]:
    rows = []
    ab = sd.meta.age_bucket.loc[test_ids]
    for subset, mask in [("all", np.ones(len(test_ids), bool)), ("age_lt30d", ab.isin(YOUNG).to_numpy()),
                         ("age_ge30d", (~ab.isin(YOUNG)).to_numpy())]:
        if mask.sum() == 0:
            continue
        x = M.all_metrics(y_test[mask], p_test[mask], THRESHOLD)
        x.update({"eval_split": "test", "subset": subset})
        rows.append(x)
    return rows


def label_diagnostics(sd, inp: Dict) -> Dict:
    """Tuong quan nhan xao tron voi nhan that (chi bao cao, tinh SAU khi huan luyen; mean = 0 theo thiet ke)."""
    out = {}
    if inp["s_perm"] is not None:
        s_true = sd.observed_train_labels(1.0, 0, inp["train_ids"]).to_numpy()
        out["perm_true_corr_train"] = float(np.corrcoef(s_true, inp["s_perm"].to_numpy())[0, 1])
    if inp["y_val_perm"] is not None:
        out["perm_true_corr_val"] = float(np.corrcoef(sd.y_eval.loc[inp["val_ids"]].to_numpy(),
                                                      inp["y_val_perm"].to_numpy())[0, 1])
    return out


def make_train_fn(variant: str, device: str, n_jobs: int = 4):
    def fn(sd, r: ER.RunSpec, out_dir: Path, root: Path):
        cfgm = main_run_params(root, r.model, r.set)
        inp = train_inputs(sd, r)
        res = train_predict(sd, r, inp, cfgm, device, n_jobs)                   # --- khong co nhan Test o tren
        y_test = load_test_labels(sd, inp["test_ids"])                          # --- danh gia
        p_test = np.asarray(res["p_test"], dtype=float)
        if len(p_test) != len(y_test) or not np.isfinite(p_test).all():
            raise ValueError("xac suat Test sai kich thuoc hoac khong huu han")
        rows = evaluate(sd, inp["test_ids"], p_test, y_test)
        info = res["info"]
        if r.model == "mlp":
            from src.view1_account import mlp as MLP
            ck = out_dir / "checkpoints" / f"set_{r.set}" / f"{r.slug}.pt"
            MLP.save_checkpoint(ck, res["model"], {**r.as_run(), "variant": variant, "main_run_id": cfgm["main_run_id"],
                                                   "input_columns": res["input_columns"],
                                                   "preprocessor": res["pre"].to_dict(), **info})
        else:
            ck = ER.write_artifact(out_dir / "artifacts" / f"set_{r.set}" / f"{r.slug}.json",
                                   {**r.as_run(), "variant": variant, "main_run_id": cfgm["main_run_id"],
                                    **res["artifact"], **{k: v for k, v in info.items() if k != "params"}})
        base = {**r.as_run(), "variant": variant, "perm_seed": int(r.extra["perm_seed"]),
                "main_run_id": cfgm["main_run_id"], "selected_params": json.dumps(info.get("params")),
                "threshold": THRESHOLD, "n_features": len(spec.feature_names(spec.PRIMARY_CONFIG)),
                "epochs_run": info.get("epochs_run"), "best_epoch": info.get("best_epoch"),
                "grid_index": info.get("grid_index"), "device": device if r.model == "mlp" else "cpu",
                "checkpoint": ER.rel(ck, root), **label_diagnostics(sd, inp)}
        search = res["search"] or [{"grid_index": -1, "params": json.dumps(info.get("params")),
                                    "source": "fixed from " + cfgm["main_run_id"] if variant != "init" else "init"}]
        parts = {"results": ER.ordered(pd.DataFrame([{**base, **x} for x in rows])),
                 "search": pd.DataFrame([{"run_id": r.run_id, **x} for x in search]),
                 "history": pd.DataFrame([{"run_id": r.run_id, **h} for h in res["history"]]) if res["history"]
                 else ER.empty_history(r.run_id),
                 "preds": ER.preds_frame([], inp["test_ids"], np.zeros(0), p_test, THRESHOLD, r.run_id)}
        te = [x for x in rows if x["subset"] == "all"][0]
        return {"parts": parts, "checkpoint": ck, "extra": {"variant": variant},
                "line": f"ROC-AUC={te['roc_auc']:.3f} PR-AUC={te['pr_auc']:.3f} @0.5 macroF1={te['macro_f1']:.3f}"}
    return fn


def plan(variant: str, sets, models, seeds) -> List[ER.RunSpec]:
    if variant == "init" and set(models) - {"mlp"}:
        raise ValueError("bien the init chi danh cho mlp")
    return [ER.RunSpec(set=s, config=spec.PRIMARY_CONFIG, model=m, regime=VARIANTS[variant], label_rate=1.0, seed=sd,
                       extra={"perm_seed": int(sd)}) for s in sets for m in models for sd in seeds]


def registered_plan(variant: str, models) -> List[ER.RunSpec]:
    """Toan bo run da dang ky cho bien the (dung lam 'expected' trong manifest)."""
    runs = plan(variant, ["A", "B", "C"], models, DEFAULT_SEEDS[variant])
    if variant == "v2b":
        runs += [r for r in plan(variant, ["A", "B", "C"], models, V2B_EXTENSION_SEEDS)
                 if (r.model, r.set) in V2B_EXTENSION_CELLS]
    return runs


def check_registered(variant: str, runs: List[ER.RunSpec], models) -> None:
    """Tu choi run ngoai ke hoach da dang ky (vd them seed > 39, hoac seed 20-39 cho o khong thuoc mo rong v2b)."""
    allowed = {r.run_id for r in registered_plan(variant, models)}
    bad = [r.run_id for r in runs if r.run_id not in allowed]
    if bad:
        raise ValueError(f"{len(bad)} run ngoai ke hoach da dang ky, vd {bad[0]} "
                         f"(v2b: seed 0-19 moi o; 20-39 chi cho {sorted(V2B_EXTENSION_CELLS)})")


def fingerprint(variant: str, fam: str, models, root: Path, torch_info: Optional[dict] = None) -> Dict:
    fp = {"experiment": "negative_control_v2", "variant": variant, "regime": VARIANTS[variant],
          "config": spec.PRIMARY_CONFIG, "feature_spec_version": spec.VERSION, "threshold": THRESHOLD,
          "train_labels": "pu_mask c=1.0 seed 0, permuted by numpy default_rng(perm_seed) (= NC v1)",
          "val_labels": ("permuted by default_rng(SeedSequence([perm_seed, %d]))" % VAL_PERM_SALT if variant == "v2b"
                         else "not used"),
          "test_labels": "evaluation only; dummy zeros passed to run_one/run_one_mlp in v2b",
          "main_config_source": {m: MAIN_RESULTS[m] for m in models},
          "main_config_sha256": {m: file_sha(root, MAIN_RESULTS[m]) for m in models if variant != "init" or m == "mlp"},
          "main_seed": MAIN_SEED}
    if fam == "mlp":
        from src.view1_account import mlp as MLP
        fp.update({"train_config": MLP.train_config_dict(MLP.TrainConfig()), "torch": (torch_info or {}).get("torch"),
                   "device": (torch_info or {}).get("device")})
        if variant == "v2b":
            fp["grid"] = MLP.MLP_GRID
    else:
        from src.view1_account.models import LR_GRID, XGB_GRID, xgboost_version
        fp.update({"xgboost": xgboost_version()})
        if variant == "v2b":
            fp.update({"lr_grid": LR_GRID, "xgb_grid": XGB_GRID})
    return fp


# ------------------------------------------------------------------ thong ke va trang thai
def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m, run = len(idx), 0.0
    for k, i in enumerate(idx):
        run = max(run, min(1.0, (m - k) * p[i]))
        out[i] = run
    return out


def cell_stats(x: np.ndarray) -> Dict:
    from scipy import stats
    x = np.asarray(x, float)
    k = len(x)
    mean = float(x.mean()) if k else float("nan")
    sd = float(x.std(ddof=1)) if k > 1 else float("nan")
    se = sd / np.sqrt(k) if k > 1 else float("nan")
    out = {"n_seeds": k, "roc_auc_mean": mean, "roc_auc_sd": sd, "roc_auc_se": se,
           "roc_auc_min": float(x.min()) if k else np.nan, "roc_auc_max": float(x.max()) if k else np.nan}
    if k > 1 and se > 0:
        t = (mean - 0.5) / se
        tq = stats.t.ppf(1 - ALPHA_TOST, k - 1)
        out.update({"t_stat": t, "p_one_above": float(stats.t.sf(t, k - 1)),
                    "ci90_low": mean - tq * se, "ci90_high": mean + tq * se,
                    "wilcoxon_p_two": float(stats.wilcoxon(x - 0.5).pvalue) if np.any(x != 0.5) else 1.0})
    else:
        out.update({"t_stat": np.nan, "p_one_above": np.nan, "ci90_low": np.nan, "ci90_high": np.nan,
                    "wilcoxon_p_two": np.nan})
    return out


def status_of(row) -> tuple:
    k, mean = int(row.n_seeds), row.roc_auc_mean
    if mean - 0.5 > DELTA and np.isfinite(row.p_one_above_holm) and row.p_one_above_holm < ALPHA_FAIL:
        return "FAIL", f"mean {mean:.3f} > {0.5 + DELTA:.2f}, p Holm {row.p_one_above_holm:.2g} < {ALPHA_FAIL}"
    equiv = np.isfinite(row.ci90_low) and row.ci90_low >= 0.5 - DELTA and row.ci90_high <= 0.5 + DELTA
    if equiv and k >= MIN_SEEDS:
        return "PASS", f"CI90 [{row.ci90_low:.3f}, {row.ci90_high:.3f}] trong [0.45, 0.55]"
    why = []
    if k < MIN_SEEDS:
        why.append(f"chi {k} seed (< {MIN_SEEDS})")
    if mean < 0.5 - DELTA:
        why.append(f"mean {mean:.3f} < 0.45 (duoi ngau nhien)")
    elif mean - 0.5 > DELTA:
        why.append(f"mean {mean:.3f} > 0.55 nhung p Holm {row.p_one_above_holm:.2g} >= {ALPHA_FAIL}")
    elif np.isfinite(row.p_one_above_holm) and row.p_one_above_holm < ALPHA_TOST:
        why.append(f"lech nho nhung co y nghia (mean {mean:.3f}, p Holm {row.p_one_above_holm:.2g})")
    if not equiv:
        why.append(f"chua chung minh tuong duong: CI90 [{row.ci90_low:.3f}, {row.ci90_high:.3f}]")
    return "WARN", "; ".join(why)


def collect_results(root: Path) -> pd.DataFrame:
    frames = []
    for v in VARIANTS:
        for fam in ("mlp", "lr_xgb"):
            p = Path(root) / dirs(v, fam)[0] / "results.csv"
            if p.exists():
                frames.append(pd.read_csv(p, float_precision="round_trip"))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def check(root: Path) -> pd.DataFrame:
    res = collect_results(root)
    if res.empty:
        return pd.DataFrame()
    t = res[(res.eval_split == "test") & (res.subset == "all")]
    rows = []
    for (v, m, s), g in t.groupby(["variant", "model", "set"]):
        g = g.sort_values("seed")
        x = cell_stats(g.roc_auc.to_numpy())
        x.update({"variant": v, "model": m, "set": s, "pr_auc_mean": g.pr_auc.mean(), "pos_rate": g.pos_rate.iloc[0],
                  "macro_f1_at_0.5_mean": g.macro_f1.mean(), "pred_pos_rate_at_0.5_mean": g.pred_pos_rate.mean(),
                  "perm_true_corr_train_mean": g["perm_true_corr_train"].mean() if "perm_true_corr_train" in g else np.nan})
        rows.append(x)
    g = pd.DataFrame(rows)
    g["p_one_above_holm"] = np.nan
    for v, idx in g.groupby("variant").groups.items():
        g.loc[idx, "p_one_above_holm"] = holm(g.loc[idx, "p_one_above"].to_numpy())
    st = [status_of(r) for r in g.itertuples()]
    g["status"], g["reason"] = [a for a, _ in st], [b for _, b in st]
    g["role"] = g.variant.map({"v2a": "chinh", "v2b": "phu", "init": "chan doan (khong tinh vao ket luan)"})
    lead = ["variant", "role", "model", "set", "n_seeds", "roc_auc_mean", "roc_auc_sd", "ci90_low", "ci90_high",
            "t_stat", "p_one_above", "p_one_above_holm", "status", "reason"]
    return g[lead + [c for c in g.columns if c not in lead]]


def paired_v1_v2a(root: Path) -> pd.DataFrame:
    """So sanh cap theo seed (cung hoan vi Train): v1 (chon theo Val that) - v2a (khong dung Val)."""
    from scipy import stats
    v2 = collect_results(root)
    if v2.empty:
        return pd.DataFrame()
    v2 = v2[(v2.variant == "v2a") & (v2.eval_split == "test") & (v2.subset == "all")]
    v1f = [pd.read_csv(Path(root) / d / "results.csv") for d in V1_REP.values() if (Path(root) / d / "results.csv").exists()]
    if not v1f or v2.empty:
        return pd.DataFrame()
    v1 = pd.concat(v1f, ignore_index=True)
    v1 = v1[(v1.eval_split == "test") & (v1.subset == "all")]
    j = v1[["model", "set", "seed", "roc_auc"]].merge(v2[["model", "set", "seed", "roc_auc"]], on=["model", "set", "seed"],
                                                       suffixes=("_v1", "_v2a"))
    out = []
    for (m, s), g in j.groupby(["model", "set"]):
        d = (g.roc_auc_v1 - g.roc_auc_v2a).to_numpy()
        t = stats.ttest_1samp(d, 0.0) if len(d) > 1 else None
        out.append({"model": m, "set": s, "n_pairs": len(d), "v1_mean": g.roc_auc_v1.mean(), "v2a_mean": g.roc_auc_v2a.mean(),
                    "diff_mean": d.mean(), "diff_sd": d.std(ddof=1) if len(d) > 1 else np.nan,
                    "t_stat": t.statistic if t is not None else np.nan, "p_two": t.pvalue if t is not None else np.nan})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ replay: v2a voi nhan THAT phai tai tao run chinh
def replay_check(root: Path, sets, models, device: str, n_jobs: int = 4) -> pd.DataFrame:
    """Huan luyen quy trinh co dinh voi nhan Train THAT, seed = seed run chinh, roi so voi predictions Test da luu
    cua run PN-oracle chinh (chi doc). Chung minh v2a = dung pipeline chinh, chi khac nhan Train."""
    from src.view1_account.train_baselines import SetData
    rows = []
    for s in sets:
        sd = SetData(s, root)
        tr, te = sd.ids("train"), sd.ids("test")
        s_true = sd.observed_train_labels(1.0, 0, tr)
        for m in models:
            cfgm = main_run_params(root, m, s)
            pp = Path(root) / MAIN_PREDS[m].format(s=s)
            stored = pd.read_parquet(pp)
            stored = stored[(stored.run_id == cfgm["main_run_id"]) & (stored.split == "test")].set_index("sample_id")
            r = ER.RunSpec(set=s, config=spec.PRIMARY_CONFIG, model=m, regime=VARIANTS["v2a"], label_rate=1.0,
                           seed=MAIN_SEED, extra={"perm_seed": -1})
            inp = {"train_ids": tr, "val_ids": sd.ids("val"), "test_ids": te, "s_perm": s_true, "y_val_perm": None}
            p = np.asarray(train_predict(sd, r, inp, cfgm, device, n_jobs)["p_test"], float)
            ref = stored.reindex(te)["prob"].to_numpy(float)
            diff = float(np.nanmax(np.abs(p - ref))) if len(ref) and np.isfinite(ref).all() else float("nan")
            same_dev = (m != "mlp") or cfgm.get("main_device", "") == device
            if not np.isfinite(diff):
                st = "FAIL"
            elif diff <= 1e-6:
                st = "PASS"
            elif not same_dev and diff <= 1e-3:
                st = "WARN"
            else:
                st = "FAIL"
            rows.append({"set": s, "model": m, "main_run_id": cfgm["main_run_id"], "device": device if m == "mlp" else "cpu",
                         "main_device": cfgm.get("main_device", "cpu"), "n_test": len(te),
                         "n_matched": int(np.isfinite(ref).sum()), "max_abs_diff_prob": diff, "status": st})
    return pd.DataFrame(rows)


REPLAY_KEYS = ["set", "model"]


def merge_replay(old: Optional[pd.DataFrame], new: pd.DataFrame) -> pd.DataFrame:
    """Gop ket qua replay theo khoa (set, model): dong moi thay dong cu cung khoa, dong cu khac khoa duoc giu.
    (Ban truoc ghi de ca file -> chay LR/XGB sau MLP lam mat dong MLP.)"""
    if old is None or old.empty:
        out = new.copy()
    else:
        k_new = set(map(tuple, new[REPLAY_KEYS].astype(str).to_numpy()))
        keep = old[[tuple(x) not in k_new for x in old[REPLAY_KEYS].astype(str).to_numpy()]]
        out = pd.concat([keep, new], ignore_index=True, sort=False)
    if out.duplicated(REPLAY_KEYS).any():
        raise ValueError("replay_check co khoa (set, model) trung")
    out = out.assign(_o=out.model.map({"lr": 0, "xgb": 1, "mlp": 2}).fillna(9))
    return out.sort_values(["set", "_o"]).drop(columns="_o").reset_index(drop=True)


# ------------------------------------------------------------------ chuong trinh
def main(argv=None, root: Path = ROOT) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = ER.add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--variant", choices=list(VARIANTS))
    ap.add_argument("--models", nargs="+", default=["mlp"], choices=["lr", "xgb", "mlp"])
    ap.add_argument("--sets", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--replay-check", action="store_true", help="v2a voi nhan that phai tai tao run chinh")
    ap.add_argument("--check", action="store_true", help="chi tinh thong ke/trang thai tu ket qua da co")
    a = ap.parse_args(argv)
    root = Path(root)
    models = list(dict.fromkeys(a.models))
    need_torch = "mlp" in models and not a.check
    device, info = "cpu", {}
    if need_torch:
        try:
            device, info = ER.torch_fingerprint(a.device)
        except store.StoreError as e:
            print(f"[CRITICAL] {e}")
            return 2
    if a.replay_check:
        try:
            rc = replay_check(root, a.sets, models, device, a.n_jobs)
        except store.StoreError as e:
            print(f"[CRITICAL] {e}")
            return 2
        rc["run_utc"] = store.now_utc()
        old = pd.read_csv(root / REPLAY_OUT, float_precision="round_trip") if (root / REPLAY_OUT).exists() else None
        merged = merge_replay(old, rc)
        store.write_csv(root / REPLAY_OUT, merged)
        print(rc.to_string(index=False))
        print(f"[OK] -> {REPLAY_OUT} | gop theo (set, model): {len(merged)} dong "
              f"({len(rc)} moi/cap nhat, {len(merged) - len(rc)} giu tu lan truoc)")
        return 1 if (rc.status == "FAIL").any() else 0
    if not a.check:
        if a.variant is None:
            print("[CRITICAL] can --variant (v2a | v2b | init) hoac --check / --replay-check")
            return 2
        fam = "mlp" if models == ["mlp"] else "lr_xgb"
        if fam == "lr_xgb" and "mlp" in models:
            print("[CRITICAL] chay lr/xgb va mlp o hai lenh rieng")
            return 2
        if fam == "lr_xgb" and "xgb" in models:
            from src.view1_account.models import xgboost_version
            if xgboost_version() is None:
                print("[CRITICAL] chua cai xgboost")
                return 3
        seeds = list(dict.fromkeys(a.seeds if a.seeds is not None else DEFAULT_SEEDS[a.variant]))
        try:
            runs = plan(a.variant, a.sets, models, seeds)
            check_registered(a.variant, runs, models)
            for m in models:                       # kiem tra cau hinh run chinh TRUOC khi huan luyen
                for s in a.sets:
                    main_run_params(root, m, s)
        except (ValueError, store.StoreError) as e:
            print(f"[CRITICAL] {e}")
            return 2
        rep, dat = dirs(a.variant, fam)
        exp = ER.Experiment(name=f"negative_control_v2_{a.variant}_{fam}", report_dir=rep, data_out=dat,
                            fingerprint=fingerprint(a.variant, fam, models, root, {**info, "device": device}),
                            protected=tuple(ER.PROTECTED_BASE) + ("reports/view1/negative_control",
                                                                  "data/processed/view1/negative_control_lr_xgb",
                                                                  "data/processed/view1/negative_control_mlp"),
                            selection=SELECTION[a.variant])
        print(f"[OK] NC v2 {a.variant} | {fam} | {len(runs)} run ({len(seeds)} seed x {len(a.sets)} set x {len(models)} mo hinh)"
              f" | thiet bi {device} | {rep}")
        rc = ER.run_experiment(exp, runs, make_train_fn(a.variant, device, a.n_jobs), root, ER.mode_of(a), sys.argv[1:],
                               expected=registered_plan(a.variant, models))
        if rc != 0 or ER.mode_of(a) != "train":
            return rc
    g = check(root)
    if g.empty:
        print("[SKIP] chua co ket qua NC v2")
        return 0
    store.write_csv(root / CHECK_OUT, g)
    pv = paired_v1_v2a(root)
    if len(pv):
        store.write_csv(root / PAIRED_OUT, pv)
    show = ["variant", "model", "set", "n_seeds", "roc_auc_mean", "roc_auc_sd", "ci90_low", "ci90_high",
            "p_one_above_holm", "status"]
    with pd.option_context("display.width", 200):
        print(g[show].round(4).to_string(index=False))
        for r in g[g.status != "PASS"].itertuples():
            print(f"  [{r.status}] {r.variant}/{r.model}/{r.set}: {r.reason}")
        if len(pv):
            print("\n== v1 (chon theo Val that) - v2a (khong dung Val), cap theo seed ==")
            print(pv.round(4).to_string(index=False))
    main_fail = ((g.status == "FAIL") & g.variant.isin(["v2a", "v2b"])).any()
    print(f"[OK] -> {CHECK_OUT}")
    if main_fail:
        print("[FAIL] NC v2: tin hieu tren ngau nhien co he thong -> DUNG, dieu tra ro ri nhan")
        return 1
    print("[WARN] NC v2: xem ly do o tren" if (g.status == "WARN").any() else "[PASS] NC v2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
