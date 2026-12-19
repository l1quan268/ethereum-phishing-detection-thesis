"""PU Trainer (pn / nnpu) for FusionClassifier with full metadata tracking."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.fusion.evaluator import average_precision, best_threshold_macro_f1, evaluate_logits, sigmoid


def nnpu_prior_u(c: float, pi_full: float) -> float:
    """pi_U = (1 - c) * pi / (1 - c * pi), ty le P an trong nhom U (s=0)."""
    if c >= 1.0:
        return 0.0
    denom = 1.0 - c * pi_full
    if denom <= 0:
        raise ValueError(f"Mau so 1 - c*pi phai duong, nhan c={c}, pi={pi_full}")
    return float(np.clip((1.0 - c) * pi_full / denom, 0.0, 1.0))


def resolve_prior(
    c: float,
    loss_name: str,
    y_train: np.ndarray | None = None,
    s_train: np.ndarray | None = None,
    prior_mode: str = "formula",
    prior_override: float | None = None,
) -> tuple[float, str]:
    """Xac dinh prior pi_U cho nnPU (va ghi ro nguon)."""
    if loss_name == "pn" or c >= 1.0:
        return 0.0, "none_pn"
    if prior_override is not None:
        return float(prior_override), "override"
    if prior_mode == "formula":
        if y_train is None:
            raise ValueError("Can y_train de tinh pi_full cho prior_mode='formula'")
        pi_full = float(np.mean(y_train))
        return nnpu_prior_u(c, pi_full), f"formula:pi_full={pi_full:.6f}"
    if prior_mode == "true_u":
        if y_train is None or s_train is None:
            raise ValueError("Can y_train va s_train cho prior_mode='true_u'")
        unl = s_train == 0
        pi_u = float(np.mean(y_train[unl])) if unl.any() else 0.0
        return pi_u, "true_u"
    raise ValueError(f"prior_mode khong hop le: {prior_mode}")


def pu_loss(z: torch.Tensor, s: torch.Tensor, loss_name: str, prior: float,
            pn_weight: str = "count") -> tuple[torch.Tensor, bool]:
    """
    PN-count  (tham chieu): BCE trung binh moi mau, pos_weight = 1 (giong View 1 --pn-weight count).
    PN-balanced (do nhay) : mean_P l(z,+1) + mean_U l(z,-1) (cong thuc cu, can bang lop).
    nnPU (Kiryo et al., NeurIPS 2017; beta=0, gamma=1), U = {s = 0}, prior = pi_U.
    """
    zp = z[s == 1]
    zu = z[s == 0]
    if loss_name == "pn" or prior <= 0.0:
        if pn_weight == "count":
            return F.binary_cross_entropy_with_logits(z, s.float()), False
        if pn_weight != "balanced":
            raise ValueError(f"pn_weight khong hop le: {pn_weight}")
        lp = F.softplus(-zp).mean() if len(zp) else z.sum() * 0.0
        lu = F.softplus(zu).mean() if len(zu) else z.sum() * 0.0
        return lp + lu, False
    if len(zp) == 0 or len(zu) == 0:
        return z.sum() * 0.0, False
    r_pos = prior * F.softplus(-zp).mean()
    r_neg = F.softplus(zu).mean() - prior * F.softplus(zp).mean()
    if float(r_neg.item()) < 0.0:
        return -r_neg, True
    return r_pos + r_neg, False


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 128
    max_epochs: int = 200
    patience: int = 20
    fixed_epochs: int = 0
    seed: int = 0
    loss: str = "pn"
    pn_weight: str = "count"
    prior_mode: str = "formula"
    prior_override: float | None = None
    device: str = "cpu"


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class PUTrainer:
    """Huan luyen end-to-end FusionClassifier va tra ve chi so + predictions + metadata."""

    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg

    def _move_batch(self, batch: dict, dev: torch.device) -> dict:
        out = {}
        for k, v in batch.items():
            if k == "v2_x":
                out[k] = {tk: tv.to(dev) for tk, tv in v.items()}
            elif isinstance(v, torch.Tensor):
                out[k] = v.to(dev)
            else:
                out[k] = v
        return out

    @torch.no_grad()
    def predict(self, model: torch.nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        dev = _resolve_device(self.cfg.device)
        zs, alphas = [], []
        for batch in loader:
            b = self._move_batch(batch, dev)
            fused, alpha, _ = model.encode_views(b)
            z = model.head(fused).squeeze(-1)
            zs.append(z.cpu().numpy())
            alphas.append(alpha.cpu().numpy())
        return np.concatenate(zs), np.concatenate(alphas)

    def fit_eval(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        y_val: np.ndarray,
        y_test: np.ndarray,
        prior: float,
        prior_source: str,
        meta_extra: dict | None = None,
    ) -> dict:
        t0 = time.time()
        dev = _resolve_device(self.cfg.device)
        model.to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)

        epochs = self.cfg.fixed_epochs or self.cfg.max_epochs
        best_val_ap, best_ep, bad, n_back = -1.0, 0, 0, 0
        best_state = None

        for ep in range(1, epochs + 1):
            model.train()
            for batch in train_loader:
                b = self._move_batch(batch, dev)
                z = model(b)
                loss, back = pu_loss(z, b["label"].long(), self.cfg.loss, prior, self.cfg.pn_weight)
                n_back += int(back)
                opt.zero_grad()
                loss.backward()
                opt.step()

            if self.cfg.fixed_epochs:
                continue
            zv, _ = self.predict(model, val_loader)
            ap = average_precision(y_val, sigmoid(zv))
            if ap > best_val_ap + 1e-12:              # bang nhau -> giu epoch som hon
                best_val_ap, best_ep, bad = ap, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.cfg.patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        else:
            best_ep = epochs

        z_val, alpha_val = self.predict(model, val_loader)
        z_test, alpha_test = self.predict(model, test_loader)
        t_val = best_threshold_macro_f1(y_val, sigmoid(z_val))

        val_mt = evaluate_logits(y_val, z_val, t_val)
        test_mt = evaluate_logits(y_test, z_test, t_val)
        secs = round(time.time() - t0, 2)

        row = {
            **(meta_extra or {}),
            "loss": self.cfg.loss,
            "pn_weight": self.cfg.pn_weight if self.cfg.loss == "pn" else "-",
            "seed": self.cfg.seed,
            "prior_mode": self.cfg.prior_mode,
            "prior_value": round(float(prior), 6),
            "prior_source": prior_source,
            "best_epoch": best_ep,
            "epochs_run": ep if not self.cfg.fixed_epochs else epochs,
            "nnpu_back_steps": n_back,
            "secs": secs,
            "device": str(dev),
            # Chi so KHONG lam tron: tinh lai tu file du doan phai khop (< 1e-9)
            "val_pr_auc": float(val_mt["pr_auc"]),
            "val_roc_auc": float(val_mt["roc_auc"]),
            "val_macro_f1_tval": float(val_mt["macro_f1_tval"]),
        }
        for k, v in test_mt.items():
            row[k] = float(v) if isinstance(v, (float, np.floating)) else v

        return {
            "metrics": row,
            "z_val": z_val,
            "z_test": z_test,
            "alpha_val": alpha_val,
            "alpha_test": alpha_test,
            "t_val": t_val,
        }
