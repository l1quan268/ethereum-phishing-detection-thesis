"""
MLP-nnPU cho View 1 (Kiryo et al., 2017). Dung lai MLPEncoder va toan bo co che tat dinh cua mlp.py.

Phuong an prior (khong bao gio tron):
  B (chinh): U = TOAN BO Train (L thuoc U), prior = pi_train = n_P / n
             r+ = pi * mean_L softplus(-z)
             r- = mean_D softplus(z) - pi * mean_L softplus(z)
  A (phu)  : U = phan Train KHONG nhan, prior = pi_U = (n_P - n_L) / (n - n_L)
             r- = mean_U softplus(z) - pi_U * mean_L softplus(z)
Loss logistic: l(z,+1) = softplus(-z), l(z,-1) = softplus(z) (cung surrogate voi BCE cua MLP-PN).
Thuat toan 1 cua Kiryo, beta = 0, gamma = 1:
  r- >= -beta : buoc gradient tren r+ + r-
  r- <  -beta : buoc gradient tren -gamma * r-   (di nguoc, keo rui ro am ve 0)
Che do doi chung tren CUNG vong huan luyen (phep thu P0):
  "upu" : r+ + r- (khong cat, khong di nguoc)      "bce" : BCE pos_weight = 1 tren nhan quan sat s
Minibatch phan tang: hoan vi rieng L va phan khong nhan, chia thanh K doan, batch k = doan k cua ca hai.
Moi tinh toan dung trong so (mask so thuc) thay vi chi muc boolean -> tat dinh tren GPU.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.view1_account import metrics as M
from src.view1_account import mlp as MLP

NNPU_GRID: List[Dict] = [{"dropout": d, "lr": lr, "weight_decay": wd}
                         for d in (0.1, 0.3) for lr in (1e-3, 3e-4) for wd in (1e-4, 1e-3)]
PRIOR_MODES = ("A", "B")
LOSS_MODES = ("nnpu", "upu", "bce")
BETA, GAMMA = 0.0, 1.0


def stratified_batches(s: np.ndarray, batch_size: int, gen: torch.Generator) -> List[np.ndarray]:
    """Chi so cac batch cho mot epoch; moi mau Train dung mot lan; moi batch co it nhat 1 mau L."""
    s = np.asarray(s)
    L, U = np.flatnonzero(s == 1), np.flatnonzero(s == 0)
    n = len(s)
    if len(L) == 0 or len(U) == 0:
        raise ValueError("can ca mau co nhan va khong nhan")
    k = max(1, min(math.ceil(n / batch_size), len(L)))
    pl = L[torch.randperm(len(L), generator=gen).numpy()]
    pu = U[torch.randperm(len(U), generator=gen).numpy()]
    return [np.concatenate([a, b]) for a, b in zip(np.array_split(pl, k), np.array_split(pu, k))]


def risk_terms(z: torch.Tensor, s: torch.Tensor, prior: float, mode: str = "B") -> Tuple[torch.Tensor, torch.Tensor]:
    """(r+, r-) cua mot batch. z: logit (b,), s: nhan quan sat 0/1 (float)."""
    if mode not in PRIOR_MODES:
        raise ValueError(mode)
    lp, ln = F.softplus(-z), F.softplus(z)
    wl = s / s.sum()
    r_pos = prior * (lp * wl).sum()
    pos_neg = (ln * wl).sum()
    if mode == "B":
        u_mean = ln.mean()
    else:
        wu = (1.0 - s) / (1.0 - s).sum()
        u_mean = (ln * wu).sum()
    return r_pos, u_mean - prior * pos_neg


def nnpu_objective(z, s, prior, mode="B", loss_mode="nnpu", beta=BETA, gamma=GAMMA):
    """-> (tensor de backward, r+, r-, co_di_nguoc)."""
    if loss_mode == "bce":
        loss = F.binary_cross_entropy_with_logits(z, s)
        return loss, loss.detach(), torch.zeros_like(loss), False
    r_pos, r_neg = risk_terms(z, s, prior, mode)
    if loss_mode == "upu":
        return r_pos + r_neg, r_pos.detach(), r_neg.detach(), False
    if loss_mode != "nnpu":
        raise ValueError(loss_mode)
    if r_neg.item() < -beta:
        return -gamma * r_neg, r_pos.detach(), r_neg.detach(), True
    return r_pos + r_neg, r_pos.detach(), r_neg.detach(), False


def full_risk(z: torch.Tensor, s: torch.Tensor, prior: float, mode: str = "B") -> Dict[str, float]:
    r_pos, r_neg = risk_terms(z, s, prior, mode)
    return {"r_pos": float(r_pos), "r_neg": float(r_neg), "risk_upu": float(r_pos + r_neg),
            "risk_nnpu": float(r_pos + torch.clamp(r_neg, min=0.0))}


@dataclass
class NnpuFitResult:
    model: MLP.MLPEncoder
    best_epoch: int
    epochs_run: int
    best_val_pr_auc: float
    stopped_early: bool
    seconds: float
    n_ascent_total: int
    pos_weight: float = 1.0
    history: List[Dict] = field(default_factory=list)


def fit_nnpu(X_train, s_train, X_val, y_val, params: Dict, seed: int, prior: float, device: str = "cpu",
             cfg: MLP.TrainConfig = MLP.TrainConfig(), mode: str = "B", loss_mode: str = "nnpu",
             beta: float = BETA, gamma: float = GAMMA) -> NnpuFitResult:
    """Mot to hop sieu tham so. s_train = nhan quan sat; y_val = nhan Val (dung som theo PR-AUC Val)."""
    Xtr, Xva = MLP._check_matrix(X_train, "X_train"), MLP._check_matrix(X_val, "X_val")
    s = MLP.check_labels(s_train, "s_train")
    yva = MLP.check_labels(y_val, "y_val")
    if not 0.0 < prior < 1.0:
        raise ValueError(f"prior phai trong (0, 1): {prior}")
    if loss_mode not in LOSS_MODES:
        raise ValueError(loss_mode)
    t0 = time.perf_counter()
    MLP.configure_determinism()
    MLP.seed_everything(int(seed))
    dev = torch.device(device)
    model = MLP.MLPEncoder(Xtr.shape[1], cfg.hidden_dim, cfg.emb_dim, float(params["dropout"])).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    Xt = torch.from_numpy(Xtr).to(dev)
    st = torch.from_numpy(s.astype(np.float32)).to(dev)
    Xv, yv = torch.from_numpy(Xva).to(dev), torch.from_numpy(yva.astype(np.float32)).to(dev)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    best_score, best_epoch, best_state, bad = -math.inf, 0, None, 0
    history, n_ascent_total, stopped = [], 0, False
    for epoch in range(1, int(cfg.max_epochs) + 1):
        model.train()
        n_asc, rp_sum, rn_sum, rn_min, obj_sum, nb = 0, 0.0, 0.0, math.inf, 0.0, 0
        for idx in stratified_batches(s, cfg.batch_size, gen):
            b = torch.from_numpy(idx).to(dev)
            loss, rp, rn, asc = nnpu_objective(model(Xt[b]), st[b], prior, mode, loss_mode, beta, gamma)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            n_asc += int(asc)
            rp_f, rn_f = float(rp), float(rn)
            if not (math.isfinite(rp_f) and math.isfinite(rn_f)):
                raise FloatingPointError(f"rui ro khong huu han o epoch {epoch}")
            rp_sum, rn_sum, rn_min, nb = rp_sum + rp_f, rn_sum + rn_f, min(rn_min, rn_f), nb + 1
            obj_sum += rp_f + max(rn_f, 0.0) if loss_mode != "bce" else rp_f
        n_ascent_total += n_asc
        model.eval()
        with torch.no_grad():
            lv = model(Xv)
            val_loss = float(F.binary_cross_entropy_with_logits(lv, yv).item())
            pva = torch.sigmoid(lv.double()).cpu().numpy()
            fr = full_risk(model(Xt), st, prior, mode)
        score = M.pr_auc(yva, pva)
        improved = score > best_score + 1e-12
        history.append({"epoch": epoch, "train_objective": obj_sum / nb, "batch_r_pos_mean": rp_sum / nb,
                        "batch_r_neg_mean": rn_sum / nb, "batch_r_neg_min": rn_min, "n_ascent": n_asc,
                        "full_r_pos": fr["r_pos"], "full_r_neg": fr["r_neg"], "full_risk_nnpu": fr["risk_nnpu"],
                        "full_risk_upu": fr["risk_upu"], "val_loss": val_loss, "val_pr_auc": score,
                        "val_roc_auc": M.roc_auc(yva, pva), "is_best": improved})
        if improved:
            best_score, best_epoch, bad = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                stopped = True
                break
    model.load_state_dict(best_state)
    model.eval()
    return NnpuFitResult(model=model, best_epoch=best_epoch, epochs_run=len(history), best_val_pr_auc=float(best_score),
                         stopped_early=stopped, seconds=time.perf_counter() - t0, n_ascent_total=n_ascent_total,
                         history=history)
