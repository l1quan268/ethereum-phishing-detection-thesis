#!/usr/bin/env python3
"""
V02 - Huan luyen View 1 doc lap: XGBoost (baseline PN) va MLP (PN / nnPU), cung giao thuc voi View 2 va Fusion.

Dau vao : data/processed/view1/set_<X>/{features.parquet, meta.csv}       (V01)
          data/processed/pu_masks/set_<X>/eval_labels.csv                  y_true (chi de danh gia + sinh mask)
          data/processed/splits/set_<X>/<split>.csv                        split chung cua ca 3 View
Dau ra  : reports/view1/v02_<X><hau to>.csv          1 dong / (model, c, seed, loss): chi so test + val
          reports/view1/v02_<X><hau to>_summary.csv  trung binh +- do lech chuan qua seed
          reports/view1/v02_<X><hau to>_months.csv   chi so test theo tung thang t* (chia temporal)
          data/processed/view1/v02/<split>/set_<X>/preds/<run>.csv   diem du doan val/test theo sample_id
                                                    (+ <run>.pt checkpoint MLP neu --save-ckpt,
                                                       + <run>_h1.npz embedding neu --save-emb)
          hau to: "" (temporal_default) | "_random" (random_seed0/1/2) | "_<ten moc>" (cut_*)
          Chay lai cung cau hinh -> THAY dong cu cung khoa, khong xoa ket qua model/c/seed khac.

Giao thuc (thong nhat De_xuat_thong_nhat_RQ1_RQ2_RQ3_Fusion123.md):
  Dac trung   : no_age_rec (55 cot). MLP: Preprocessor(linear) fit tren Train, KHONG cot __missing
                (encoder.View1Inputs, giong dau vao View 1 cua Fusion). XGB: Preprocessor(tree) - giu NaN,
                XGBoost tu xu ly, khong can chuan hoa.
  Model       : XGB = baseline cay (thong nhat H5: baseline View don = XGB + MLP View 1, GRU View 2);
                MLP = mo hinh View 1 dung lam encoder cho Fusion.
  Split       : file chung data/processed/splits/set_<X>/*.csv. --split random -> random_seed<k>.csv ghep
                voi seed k (k trong --seeds). Khong View nao tu chia.
  PU mask     : src.benchmark.pu_masks.make_pu_masks tren dung split dang chay (cung ham hash voi View 2 /
                Fusion -> cung mask). Chi an nhan Train; Val/Test luon dung y_true.
  PN          : --pn-weight count (mac dinh, tham chieu) = BCE trung binh moi mau, pos_weight = 1
                --pn-weight balanced (do nhay)          = pos_weight = n(s=0) / n(s=1)
                (XGB: scale_pos_weight 1 / "balanced")
  nnPU (MLP)  : U = {s = 0}, pi_U = (1 - c) pi / (1 - c pi), pi = n_P / n tren Train, c danh nghia
                r+ = pi_U mean_L l(z,+1);  r- = mean_U l(z,-1) - pi_U mean_L l(z,-1)
                r- < 0 -> buoc theo -r- (beta = 0, gamma = 1) [Kiryo et al., 2017]. c = 1 -> chi PN.
  Chon mo hinh: luoi sieu tham so co dinh, chon theo PR-AUC Val (y_true). MLP dung som PR-AUC Val,
                patience 20, toi da 200 epoch, khoi phuc epoch tot nhat.
  Nguong      : t_val = toi da Macro-F1 tren Val (xet moi xac suat, bang nhau -> gan 0.5); bao cao them 0.5.
  Chi so      : PR-AUC (chinh), ROC-AUC, Macro-F1, F1/Recall/Precision lop P, ECE 10 bin, Brier.
                Ten cot giong reports/fusion/*.csv de ghep: pr_auc, macro_f1_tval, recall_p_05, ...

Chay    : python -m src.view1_account.v02_train --set A --models mlp --quick            # thu nhanh
          python -m src.view1_account.v02_train --set A                                 # RQ2: temporal_default
          python -m src.view1_account.v02_train --set A --split random --label-rates 1.0 --losses pn    # RQ1
          python -m src.view1_account.v02_train --set A --split cut_2023_10_2024_01 --label-rates 1.0 --losses pn
          python -m src.view1_account.v02_train --set A --pn-weight balanced --losses pn                # do nhay
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # truoc khi import torch (tat dinh tren GPU)

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from typing import Dict, Tuple  # noqa: E402

from src.benchmark.pu_masks import make_pu_masks  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account.encoder import Preprocessor, View1Inputs, View1MLP  # noqa: E402
from src.view1_account.v01_build_features import load_features  # noqa: E402

SPLIT_DIR = "data/processed/splits"
MASK_DIR = "data/processed/pu_masks"
MODELS = ("xgb", "mlp")
PN_WEIGHTS = ("count", "balanced")

# Luoi co dinh truoc thuc nghiem (giu nguyen luoi cu cua View 1, chi tach theo pn_weight).
XGB_GRID = {w: [{"max_depth": d, "learning_rate": lr, "n_estimators": 300, "scale_pos_weight": spw}
                for d in (3, 6) for lr in (0.05, 0.1)]
            for w, spw in (("count", 1), ("balanced", "balanced"))}
MLP_GRID = [{"dropout": d, "lr": lr, "weight_decay": wd}
            for d in (0.1, 0.3) for lr in (1e-3, 3e-4) for wd in (1e-4, 1e-3)]
MLP_TRAIN = {"max_epochs": 200, "patience": 20, "batch_size": 256}
QUICK_TRAIN = {"max_epochs": 40, "patience": 10, "batch_size": 256}


# ----------------------------------------------------------------- chi so (numpy, khong can scikit-learn)
# roc_auc: Mann-Whitney (xu ly diem bang nhau); pr_auc: average precision theo buoc (= sklearn);
# macro_f1 = trung binh F1 lop 1 va lop 0; ece: 10 bin deu tren xac suat tho; brier = mean (p - y)^2.
ECE_BINS = 10


def _check(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape:
        raise ValueError("y va p khac kich thuoc")
    if np.isnan(p).any():
        raise ValueError("xac suat co NaN")
    return y, p


def roc_auc(y, p) -> float:
    y, p = _check(y, p)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ranks = np.empty(len(p))
    i = 0
    while i < len(ps):                      # hang trung binh cho diem bang nhau
        j = i
        while j + 1 < len(ps) and ps[j + 1] == ps[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pr_auc(y, p) -> float:
    y, p = _check(y, p)
    n1 = int((y == 1).sum())
    if n1 == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    last = np.r_[np.diff(ps) != 0, True]     # chi lay diem cuoi cua moi nhom diem bang nhau
    tp, fp = tp[last], fp[last]
    precision = tp / (tp + fp)
    recall = tp / n1
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def confusion(y, p, thr) -> Tuple[int, int, int, int]:
    y, p = _check(y, p)
    pred = p >= thr
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return tp, fp, fn, tn


def _f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else 0.0


def threshold_metrics(y, p, thr) -> Dict[str, float]:
    tp, fp, fn, tn = confusion(y, p, thr)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1_pos, f1_neg = _f1(tp, fp, fn), _f1(tn, fn, fp)
    return {"precision": prec, "recall": rec, "f1_pos": f1_pos, "macro_f1": (f1_pos + f1_neg) / 2,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "pred_pos_rate": (tp + fp) / max(len(np.asarray(y)), 1)}


def ece(y, p, n_bins: int = ECE_BINS) -> float:
    y, p = _check(y, p)
    if len(y) == 0:
        return float("nan")
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(y[m].mean() - p[m].mean())
    return float(total / len(y))


def brier(y, p) -> float:
    y, p = _check(y, p)
    return float(np.mean((p - y) ** 2)) if len(y) else float("nan")


def best_threshold(y, p) -> Tuple[float, float]:
    """Nguong toi da Macro-F1 (chi goi tren VALIDATION). Bang nhau -> nguong gan 0.5 nhat."""
    y, p = _check(y, p)
    cands = np.unique(np.r_[p, 1.0 + 1e-12])
    best_t, best_s = 0.5, -1.0
    for t in cands:
        s = threshold_metrics(y, p, t)["macro_f1"]
        if s > best_s + 1e-12 or (abs(s - best_s) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_s = float(t), s
    return best_t, best_s


def all_metrics(y, p, thr) -> Dict[str, float]:
    y, p = _check(y, p)
    out = {"n": int(len(y)), "n_pos": int((y == 1).sum()), "roc_auc": roc_auc(y, p), "pr_auc": pr_auc(y, p),
           "ece": ece(y, p), "brier": brier(y, p), "pos_rate": float(y.mean()) if len(y) else float("nan")}
    out.update(threshold_metrics(y, p, thr))
    return out


# ----------------------------------------------------------------- XGBoost (baseline)
class XGBModel:
    def __init__(self, params: Dict, seed: int, n_jobs: int = 4):
        self.params, self.seed, self.n_jobs = dict(params), int(seed), int(n_jobs)
        self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "XGBModel":
        import xgboost as xgb
        y = np.asarray(y, int)
        spw = self.params["scale_pos_weight"]
        if spw == "balanced":
            spw = max(int((y == 0).sum()), 1) / max(int((y == 1).sum()), 1)
        self.model = xgb.XGBClassifier(
            n_estimators=int(self.params["n_estimators"]), max_depth=int(self.params["max_depth"]),
            learning_rate=float(self.params["learning_rate"]), subsample=1.0, colsample_bytree=1.0,
            min_child_weight=1.0, reg_lambda=1.0, objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", scale_pos_weight=float(spw), random_state=self.seed, n_jobs=self.n_jobs)
        self.model.fit(np.asarray(X, float), y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(np.asarray(X, float))[:, 1]

    def importances(self) -> np.ndarray:
        return np.asarray(getattr(self.model, "feature_importances_", np.zeros(0)), float)


# ----------------------------------------------------------------- du lieu, split, mask, prior
def load_split(set_name: str, split_name: str, root: Path = ROOT) -> pd.DataFrame:
    f = Path(root) / SPLIT_DIR / f"set_{set_name}" / f"{split_name}.csv"
    if not f.exists():
        raise FileNotFoundError(f"khong co file split chung {f} (tao bang scripts.benchmark.build_shared_splits)")
    d = pd.read_csv(f, dtype={"sample_id": str})
    if d.sample_id.duplicated().any() or not d.split.isin(["train", "val", "test", "drop"]).all():
        raise ValueError(f"file split loi: {f}")
    if d.groupby("group_id").split.nunique().max() > 1:
        raise ValueError(f"group_id nam o nhieu split: {f}")
    return d.set_index("sample_id")


def load_set(set_name: str, split_name: str, config: str, root: Path = ROOT):
    """-> X (dac trung theo config, index sample_id), D (split, group_id, y_true, age_bucket, t_star_month)."""
    X, _ = load_features(set_name, config=config, root=root)
    ev = pd.read_csv(Path(root) / MASK_DIR / f"set_{set_name}" / "eval_labels.csv", dtype={"sample_id": str})
    ev = ev.drop_duplicates("sample_id").set_index("sample_id")
    sp = load_split(set_name, split_name, root)
    if set(X.index) != set(ev.index) or set(X.index) != set(sp.index):
        raise ValueError(f"set {set_name}: sample_id cua features / eval_labels / {split_name} khong khop")
    D = ev[["group_id", "y_true", "age_bucket"]].loc[X.index].copy()
    D["split"] = sp.split.loc[X.index]
    D["t_star_month"] = sp.t_star_month.loc[X.index] if "t_star_month" in sp else "na"
    return X, D


def observed_train_labels(D: pd.DataFrame, c: float, seed: int) -> pd.Series:
    """s_observed tren Train (P giu nhan = 1, con lai = 0) tu mask chung."""
    lab = D.reset_index()[["sample_id", "group_id", "split", "y_true"]]
    m = make_pu_masks(lab, rates=[c], seeds=[seed])
    m = m[m.split == "train"].set_index("sample_id")["s_observed"].astype(int)
    tr = D.index[D.split == "train"]
    s = m.loc[tr]
    if ((s == 1) & (D.y_true.loc[tr] != 1)).any():
        raise AssertionError("mask gan nhan cho mau khong phai P")
    return s


def nnpu_prior(c: float, y_train: np.ndarray) -> dict:
    n, n_p = len(y_train), int(np.sum(y_train))
    pi = n_p / n
    pi_u = 0.0 if c >= 1.0 else (1.0 - c) * pi / (1.0 - c * pi)
    return {"prior_value": pi_u, "prior_source": f"formula:pi_full={pi:.6f}", "pi_full": pi}


# ----------------------------------------------------------------- chi so
def evaluate(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    out = {"pr_auc": pr_auc(y, p), "roc_auc": roc_auc(y, p), "ece": ece(y, p), "brier": brier(y, p),
           "t_val": float(thr), "base_rate": float(np.mean(y))}
    for suf, t in (("tval", thr), ("05", 0.5)):
        tm = threshold_metrics(y, p, t)
        out.update({f"macro_f1_{suf}": tm["macro_f1"], f"f1_p_{suf}": tm["f1_pos"],
                    f"recall_p_{suf}": tm["recall"], f"precision_p_{suf}": tm["precision"]})
    return out


# ----------------------------------------------------------------- MLP (PN / nnPU)
def _torch():
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    return torch


def stratified_batches(s: np.ndarray, batch_size: int, gen) -> list:
    """nnPU: moi batch co ca mau co nhan (L) va khong nhan (U); moi mau Train dung dung 1 lan / epoch."""
    import torch
    L, U = np.flatnonzero(s == 1), np.flatnonzero(s == 0)
    k = max(1, min(math.ceil(len(s) / batch_size), len(L)))
    pl = L[torch.randperm(len(L), generator=gen).numpy()]
    pu = U[torch.randperm(len(U), generator=gen).numpy()]
    return [np.concatenate([a, b]) for a, b in zip(np.array_split(pl, k), np.array_split(pu, k))]


def mlp_loss(z, s, loss: str, pos_weight: float, prior: float):
    """-> (tensor de backward, co buoc nguoc nnPU hay khong)."""
    import torch.nn.functional as F
    if loss == "pn":
        pw = z.new_tensor([pos_weight])
        return F.binary_cross_entropy_with_logits(z, s, pos_weight=pw), False
    lp, ln = F.softplus(-z), F.softplus(z)
    wl, wu = s / s.sum(), (1.0 - s) / (1.0 - s).sum()
    r_pos = prior * (lp * wl).sum()
    r_neg = (ln * wu).sum() - prior * (ln * wl).sum()
    if r_neg.item() < 0.0:
        return -r_neg, True
    return r_pos + r_neg, False


def predict_proba(model, X: np.ndarray, device: str) -> np.ndarray:
    torch = _torch()
    model.eval()
    with torch.no_grad():
        z = model(torch.from_numpy(X).to(device)).double().cpu().numpy()
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def fit_mlp(Xtr, s, Xva, yva, params: dict, seed: int, loss: str, pn_weight: str, prior: float,
            train_cfg: dict, device: str) -> dict:
    """Mot to hop sieu tham so. s = nhan Train quan sat; yva = y_true Val (dung som theo PR-AUC Val)."""
    torch = _torch()
    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = View1MLP(Xtr.shape[1], dropout=float(params["dropout"])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    pos_weight = 1.0 if pn_weight == "count" else max(int((s == 0).sum()), 1) / max(int((s == 1).sum()), 1)
    Xt, st = torch.from_numpy(Xtr).to(device), torch.from_numpy(s.astype(np.float32)).to(device)
    Xv = torch.from_numpy(Xva).to(device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    n, bs = len(Xtr), int(train_cfg["batch_size"])
    best, best_ep, best_state, bad, n_back, epochs_run = -math.inf, 0, None, 0, 0, 0
    for ep in range(1, int(train_cfg["max_epochs"]) + 1):
        epochs_run = ep
        model.train()
        if loss == "nnpu":
            batches = [torch.from_numpy(b).to(device) for b in stratified_batches(s, bs, gen)]
        else:
            perm = torch.randperm(n, generator=gen).to(device)
            batches = [perm[i:i + bs] for i in range(0, n, bs)]
        for b in batches:
            obj, back = mlp_loss(model(Xt[b]), st[b], loss, pos_weight, prior)
            n_back += int(back)
            opt.zero_grad(set_to_none=True)
            obj.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pva = torch.sigmoid(model(Xv).double()).cpu().numpy()
        score = pr_auc(yva, pva)
        if score > best + 1e-12:
            best, best_ep, bad = score, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= int(train_cfg["patience"]):
                break
    model.load_state_dict(best_state)
    model.eval()
    return {"model": model, "val_pr_auc": float(best), "best_epoch": best_ep, "epochs_run": epochs_run,
            "nnpu_back_steps": n_back, "pos_weight": pos_weight if loss == "pn" else None,
            "seconds": time.perf_counter() - t0}


# ----------------------------------------------------------------- mot lan chay
def run_one(model_name: str, loss: str, pn_weight: str, X: pd.DataFrame, D: pd.DataFrame, s_train: pd.Series,
            config: str, seed: int, prior: float, a) -> dict:
    tr, va, te = (D.index[D.split == k] for k in ("train", "val", "test"))
    s = s_train.loc[tr].to_numpy(dtype=int)
    yva, yte = D.y_true.loc[va].to_numpy(int), D.y_true.loc[te].to_numpy(int)
    cols = spec.feature_names(config)
    out = {}
    if model_name == "mlp":
        inputs = View1Inputs(config).fit(X.loc[tr])
        Xtr, Xva, Xte = (inputs.transform(X.loc[i]) for i in (tr, va, te))
        grid = MLP_GRID[:1] if a.quick else MLP_GRID
        cfg = QUICK_TRAIN if a.quick else {"max_epochs": a.max_epochs, "patience": a.patience,
                                           "batch_size": a.batch_size}
        best = None
        for k, params in enumerate(grid):
            fit = fit_mlp(Xtr, s, Xva, yva, params, seed, loss, pn_weight, prior, cfg, a.device)
            if best is None or fit["val_pr_auc"] > best[0]["val_pr_auc"] + 1e-12:
                best = (fit, k, params)
        fit, k, params = best
        pva, pte = predict_proba(fit["model"], Xva, a.device), predict_proba(fit["model"], Xte, a.device)
        out.update({"best_epoch": fit["best_epoch"], "epochs_run": fit["epochs_run"],
                    "nnpu_back_steps": fit["nnpu_back_steps"], "model_obj": fit["model"], "inputs": inputs,
                    "X_all": {"val": Xva, "test": Xte, "train": Xtr}})
    else:
        pre = Preprocessor(cols, mode="tree").fit(X.loc[tr])                 # XGB: giu NaN, khong chuan hoa
        Xtr, Xva, Xte = (pre.transform(X.loc[i]) for i in (tr, va, te))
        best = None
        for k, params in enumerate(XGB_GRID[pn_weight]):
            m = XGBModel(params, seed=seed, n_jobs=a.n_jobs).fit(Xtr, s)
            p = m.predict_proba(Xva)
            score = pr_auc(yva, p)
            if best is None or score > best[0] + 1e-12:
                best = (score, k, params, m, p)
        _, k, params, m, pva = best
        pte = m.predict_proba(Xte)
        out.update({"best_epoch": None, "epochs_run": None, "nnpu_back_steps": 0})
    thr, _ = best_threshold(yva, pva)
    v, t = evaluate(yva, pva, thr), evaluate(yte, pte, thr)
    out.update({"metrics": {**t, "val_pr_auc": v["pr_auc"], "val_roc_auc": v["roc_auc"],
                            "val_macro_f1_tval": v["macro_f1_tval"]},
                "params": params, "grid_index": k, "n_train": len(tr), "n_labeled": int(s.sum()),
                "preds": pd.DataFrame({"sample_id": list(va) + list(te),
                                       "split": ["val"] * len(va) + ["test"] * len(te),
                                       "y_true": np.r_[yva, yte], "prob": np.r_[pva, pte]})})
    return out


def months_table(P: pd.DataFrame, D: pd.DataFrame) -> pd.DataFrame:
    P = P[P.split == "test"].assign(month=lambda x: x.sample_id.map(D.t_star_month))
    rows = []
    for key, g in P.groupby(["model", "loss", "pn_weight", "c", "seed", "month"]):
        y, p = g.y_true.to_numpy(int), g.prob.to_numpy()
        both = 0 < y.sum() < len(y)
        rows.append(dict(zip(["model", "loss", "pn_weight", "c", "seed", "month"], key),
                         n=len(g), n_p=int(y.sum()), base_rate=float(y.mean()),
                         pr_auc=pr_auc(y, p) if both else np.nan, roc_auc=roc_auc(y, p) if both else np.nan))
    return pd.DataFrame(rows)


def merge_save(new: pd.DataFrame, path: Path, key: list) -> pd.DataFrame:
    """Gop voi file cu: dong cung khoa bi thay, dong khac giu nguyen."""
    if path.exists():
        old = pd.read_csv(path)
        k_new = set(map(tuple, new[key].astype(str).to_numpy()))
        old = old[[tuple(r) not in k_new for r in old[key].astype(str).to_numpy()]]
        new = pd.concat([old, new], ignore_index=True)
    new = new.sort_values(key).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new


RESULT_KEY = ["model", "split_mode", "cutoff", "feature_setting", "loss", "pn_weight", "c", "seed"]
SUMMARY_COLS = ["pr_auc", "roc_auc", "macro_f1_tval", "recall_p_tval", "macro_f1_05", "ece", "brier"]


def main(argv=None, root: Path = ROOT) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="A", choices=["A", "B", "C"])
    ap.add_argument("--models", default="xgb,mlp")
    ap.add_argument("--losses", default="pn,nnpu", help="nnpu chi ap dung cho mlp va c < 1")
    ap.add_argument("--pn-weight", default="count", choices=PN_WEIGHTS)
    ap.add_argument("--split", default="temporal_default",
                    help="temporal_default | random | ten file trong data/processed/splits/set_<X>/ (vd cut_2023_10_2024_01)")
    ap.add_argument("--label-rates", default="1.0,0.5,0.25")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--feature-setting", default=spec.PRIMARY_CONFIG, choices=list(spec.ABLATIONS))
    ap.add_argument("--max-epochs", type=int, default=MLP_TRAIN["max_epochs"])
    ap.add_argument("--patience", type=int, default=MLP_TRAIN["patience"])
    ap.add_argument("--batch-size", type=int, default=MLP_TRAIN["batch_size"])
    ap.add_argument("--quick", action="store_true", help="thu nhanh: 1 to hop MLP, toi da 40 epoch, patience 10")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--n-jobs", type=int, default=4, help="so luong CPU cho XGBoost")
    ap.add_argument("--save-ckpt", action="store_true", help="luu checkpoint MLP (khoi tao encoder cho Fusion)")
    ap.add_argument("--save-emb", action="store_true", help="luu h1 (64 chieu) cua MLP cho train/val/test")
    ap.add_argument("--report-dir", default="reports/view1")
    ap.add_argument("--data-dir", default="data/processed/view1/v02")
    a = ap.parse_args(argv)

    models = [m.strip() for m in a.models.split(",") if m.strip()]
    losses = [x.strip() for x in a.losses.split(",") if x.strip()]
    if set(models) - set(MODELS) or set(losses) - {"pn", "nnpu"}:
        raise SystemExit(f"--models thuoc {MODELS}, --losses thuoc pn,nnpu")
    if "mlp" in models:
        import torch
        a.device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    rates = [float(x) for x in a.label_rates.split(",")]
    seeds = [int(x) for x in a.seeds.split(",")]
    random_mode = a.split == "random"
    split_mode = "random" if random_mode else "temporal"
    suffix = "" if a.split == "temporal_default" else ("_random" if random_mode else f"_{a.split}")
    rep_dir, data_dir = Path(root) / a.report_dir, Path(root) / a.data_dir
    print(f"View 1 V02 | set {a.set} | split {a.split} | models {models} | losses {losses} | PN {a.pn_weight} "
          f"| c {rates} | seeds {seeds} | {a.feature_setting}" + (" | QUICK" if a.quick else ""))

    rows, months = [], []
    cache = {}
    for seed in seeds:
        split_name = f"random_seed{seed}" if random_mode else a.split
        if split_name not in cache:
            cache[split_name] = load_set(a.set, split_name, a.feature_setting, root)
        X, D = cache[split_name]
        y_tr = D.y_true[D.split == "train"].to_numpy(int)
        for c in rates:
            s_train = observed_train_labels(D, c, seed)
            if c >= 1.0 and int(s_train.sum()) != int(y_tr.sum()):
                raise AssertionError("c = 1 nhung khong phai moi P Train deu co nhan")
            pr = nnpu_prior(c, y_tr)
            for model_name in models:
                for loss in losses:
                    if loss == "nnpu" and (model_name != "mlp" or c >= 1.0):
                        continue
                    pnw = a.pn_weight if loss == "pn" else "-"
                    prior = pr["prior_value"] if loss == "nnpu" else 0.0
                    t0 = time.perf_counter()
                    r = run_one(model_name, loss, a.pn_weight, X, D, s_train, a.feature_setting, seed, prior, a)
                    mt = r["metrics"]
                    meta = {"set": a.set, "model": model_name, "view_combination": "1", "split_mode": split_mode,
                            "cutoff": split_name, "feature_setting": a.feature_setting, "loss": loss,
                            "pn_weight": pnw, "c": c, "seed": seed,
                            "prior_mode": "A_formula" if loss == "nnpu" else "none_pn",
                            "prior_value": round(prior, 6), "prior_source": pr["prior_source"] if loss == "nnpu" else "",
                            "n_train": r["n_train"], "n_labeled": r["n_labeled"],
                            "params": json.dumps(r["params"]), "grid_index": r["grid_index"],
                            "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                            "nnpu_back_steps": r["nnpu_back_steps"], "quick": bool(a.quick),
                            "secs": round(time.perf_counter() - t0, 2)}
                    rows.append({**meta, **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in mt.items()}})
                    run = f"{model_name}_{loss}_{pnw}_c{c}_s{seed}".replace("_-", "")
                    pdir = data_dir / split_name / f"set_{a.set}" / "preds"
                    pdir.mkdir(parents=True, exist_ok=True)
                    P = r["preds"].assign(model=model_name, loss=loss, pn_weight=pnw, c=c, seed=seed)
                    P.to_csv(pdir / f"{run}.csv", index=False)
                    if split_mode == "temporal":
                        months.append(months_table(P, D))
                    if model_name == "mlp" and a.save_ckpt:
                        r["model_obj"].save(pdir / f"{run}.pt", r["inputs"], meta)
                    if model_name == "mlp" and a.save_emb:
                        torch = _torch()
                        with torch.no_grad():
                            emb = {k: r["model_obj"].embed(torch.from_numpy(v).to(a.device)).cpu().numpy()
                                   for k, v in r["X_all"].items()}
                        ids = {k: np.asarray(D.index[D.split == k]) for k in emb}
                        np.savez_compressed(pdir / f"{run}_h1.npz",
                                            **{f"h1_{k}": v for k, v in emb.items()},
                                            **{f"sample_id_{k}": v for k, v in ids.items()})
                    print(f"  {model_name:3s} {loss:4s} {pnw:8s} c={c:<4} seed={seed} pi={prior:.3f} "
                          f"ep={meta['best_epoch']} | val PR-AUC={mt['val_pr_auc']:.3f} | test PR-AUC={mt['pr_auc']:.3f} "
                          f"MacroF1(t_val)={mt['macro_f1_tval']:.3f} ({meta['secs']}s)")

    R = merge_save(pd.DataFrame(rows), rep_dir / f"v02_{a.set}{suffix}.csv", RESULT_KEY)
    gk = ["model", "split_mode", "feature_setting", "loss", "pn_weight", "c"]
    S = R.groupby(gk)[SUMMARY_COLS].agg(["mean", "std"]).round(4)
    S.columns = [f"{m}_{s}" for m, s in S.columns]
    S = R.groupby(gk).size().rename("n_seeds").to_frame().join(S).reset_index()
    S.insert(0, "set", a.set)
    S.to_csv(rep_dir / f"v02_{a.set}{suffix}_summary.csv", index=False)
    if months:
        merge_save(pd.concat(months, ignore_index=True), rep_dir / f"v02_{a.set}{suffix}_months.csv",
                   ["model", "loss", "pn_weight", "c", "seed", "month"])
    print("\n" + S[["model", "loss", "pn_weight", "c", "n_seeds", "pr_auc_mean", "pr_auc_std",
                    "macro_f1_tval_mean"]].to_string(index=False))
    print(f"\n-> {rep_dir}/v02_{a.set}{suffix}*.csv | {data_dir}/<split>/set_{a.set}/preds/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
