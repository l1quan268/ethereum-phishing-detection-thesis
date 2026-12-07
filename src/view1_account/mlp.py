"""
MLP Encoder cho View 1 (PyTorch). Chi chua mo hinh, vong huan luyen va checkpoint;
dieu phoi thuc nghiem nam o train_mlp.py.

Kien truc (da thong nhat):
    x (d) -> Linear(d, 128) -> ReLU -> Dropout(p) -> Linear(128, 64) = h1 -> ReLU -> Linear(64, 1) = logit
    d = so dac trung cua cau hinh (no_age_rec: 55). h1 = dau ra Linear(128, 64), TRUOC ReLU.
    Khong BatchNorm (ket qua khong phu thuoc thanh phan batch, tat dinh hon).

Huan luyen:
    BCEWithLogits voi pos_weight = 1 hoac "balanced" = n_am / n_duong tren nhan TRAIN QUAN SAT
    (PN-naive: P bi an tinh la am -> pos_weight tinh tren nhan quan sat, khong dung nhan an).
    AdamW, mini-batch 256 xao tron bang torch.Generator co seed. Toi da 200 epoch.
    Dung som theo PR-AUC Validation (patience 20), khoi phuc trong so cua epoch tot nhat.
    Bang nhau -> giu epoch som hon.

Tai lap:
    CUBLAS_WORKSPACE_CONFIG=:4096:8 duoc dat TRUOC khi khoi tao CUDA (luc import module nay),
    torch.use_deterministic_algorithms(True), cudnn.deterministic, khong TF32.
    Cung thiet bi + cung seed -> ket qua giong het. GPU va CPU co the lech rat nho (khac thu vien so hoc).
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # phai dat truoc khi tao cuBLAS handle

import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict, dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, List, Optional, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from src.view1_account import metrics as M  # noqa: E402

HIDDEN_DIM = 128
EMB_DIM = 64
CKPT_FORMAT = "view1-mlp-ckpt-v1"
PREDICT_BATCH = 8192

# Luoi 16 to hop, co dinh truoc thuc nghiem. Chon theo PR-AUC Validation.
MLP_GRID: List[Dict] = [{"dropout": d, "lr": lr, "weight_decay": wd, "pos_weight": pw}
                        for d in (0.1, 0.3) for lr in (1e-3, 3e-4) for wd in (1e-4, 1e-3)
                        for pw in (1, "balanced")]


@dataclass(frozen=True)
class TrainConfig:
    max_epochs: int = 200
    patience: int = 20
    batch_size: int = 256
    hidden_dim: int = HIDDEN_DIM
    emb_dim: int = EMB_DIM


# ------------------------------------------------------------------ thiet bi va tinh tat dinh
def configure_determinism() -> None:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")          # tat TF32 cho phep nhan ma tran


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)                                 # seed ca CPU va moi GPU


def resolve_device(name: str = "auto") -> str:
    if name not in ("auto", "cuda", "cpu"):
        raise ValueError(f"device khong hop le: {name}")
    if name == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if name == "cuda":
        print("[WARN] khong thay GPU CUDA -> chay tren CPU (thiet bi duoc ghi vao manifest)")
    return "cpu"


def torch_info(device: Optional[str] = None) -> Dict:
    d = {"torch": torch.__version__, "cuda_build": torch.version.cuda,
         "cuda_available": bool(torch.cuda.is_available()),
         "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
         "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
         "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
         "device": device}
    if device == "cuda" and torch.cuda.is_available():
        d["device_name"] = torch.cuda.get_device_name(0)
        d["compute_capability"] = list(torch.cuda.get_device_capability(0))
    return d


# ------------------------------------------------------------------ mo hinh
class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = HIDDEN_DIM, emb_dim: int = EMB_DIM, dropout: float = 0.1):
        super().__init__()
        if in_dim < 1:
            raise ValueError("in_dim phai >= 1")
        self.config = {"in_dim": int(in_dim), "hidden_dim": int(hidden_dim), "emb_dim": int(emb_dim),
                       "dropout": float(dropout)}
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(hidden_dim, emb_dim))
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(emb_dim, 1))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """h1 (emb_dim chieu)."""
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """logit, kich thuoc (n,)."""
        return self.head(self.encoder(x)).squeeze(-1)


# ------------------------------------------------------------------ kiem tra dau vao
def check_labels(y, name: str, need_both: bool = True) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or not np.isfinite(y).all() or set(np.unique(y)) - {0.0, 1.0}:
        raise ValueError(f"{name}: nhan phai la mang 1 chieu 0/1, khong NaN")
    if need_both and (y.sum() == 0 or y.sum() == len(y)):
        raise ValueError(f"{name}: chi co mot lop")
    return y.astype(np.int64)


def _check_matrix(X, name: str) -> np.ndarray:
    X = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError(f"{name}: ma tran phai 2 chieu va huu han (da tien xu ly chua?)")
    return X


def resolve_pos_weight(y, mode) -> float:
    y = np.asarray(y)
    if mode is None or (not isinstance(mode, str) and float(mode) == 1.0):
        return 1.0
    if mode == "balanced":
        return max(int((y == 0).sum()), 1) / max(int((y == 1).sum()), 1)
    raise ValueError(f"pos_weight khong hop le: {mode}")


# ------------------------------------------------------------------ huan luyen
@dataclass
class FitResult:
    model: MLPEncoder
    best_epoch: int
    epochs_run: int
    best_val_pr_auc: float
    pos_weight: float
    stopped_early: bool
    seconds: float
    history: List[Dict] = field(default_factory=list)


@torch.no_grad()
def predict_logits(model: MLPEncoder, X) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    X = _check_matrix(X, "X")
    out = [model(torch.from_numpy(X[i:i + PREDICT_BATCH]).to(dev)).double().cpu()
           for i in range(0, len(X), PREDICT_BATCH)]
    return torch.cat(out).numpy() if out else np.zeros(0)


def predict_proba(model: MLPEncoder, X) -> np.ndarray:
    z = predict_logits(model, X)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


@torch.no_grad()
def embed(model: MLPEncoder, X) -> np.ndarray:
    """h1 cho moi dong cua X, float32 (n, emb_dim). Che do eval (khong dropout)."""
    model.eval()
    dev = next(model.parameters()).device
    X = _check_matrix(X, "X")
    out = [model.embed(torch.from_numpy(X[i:i + PREDICT_BATCH]).to(dev)).float().cpu()
           for i in range(0, len(X), PREDICT_BATCH)]
    return torch.cat(out).numpy() if out else np.zeros((0, model.config["emb_dim"]), np.float32)


def fit_mlp(X_train, y_train, X_val, y_val, params: Dict, seed: int, device: str = "cpu",
            cfg: TrainConfig = TrainConfig()) -> FitResult:
    """Huan luyen mot to hop sieu tham so. y_train = nhan quan sat (0/1); y_val = nhan Validation."""
    Xtr, Xva = _check_matrix(X_train, "X_train"), _check_matrix(X_val, "X_val")
    ytr = check_labels(y_train, "y_train")
    yva = check_labels(y_val, "y_val")
    if Xtr.shape[1] != Xva.shape[1] or len(Xtr) != len(ytr) or len(Xva) != len(yva):
        raise ValueError("kich thuoc X/y khong khop")
    t0 = time.perf_counter()
    configure_determinism()
    seed_everything(int(seed))
    dev = torch.device(device)
    model = MLPEncoder(Xtr.shape[1], cfg.hidden_dim, cfg.emb_dim, float(params["dropout"])).to(dev)
    pw = resolve_pos_weight(ytr, params["pos_weight"])
    pw_t = torch.tensor([pw], dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]),
                            weight_decay=float(params["weight_decay"]))
    Xt, yt = torch.from_numpy(Xtr).to(dev), torch.from_numpy(ytr.astype(np.float32)).to(dev)
    Xv, yv = torch.from_numpy(Xva).to(dev), torch.from_numpy(yva.astype(np.float32)).to(dev)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    n, bs = len(Xtr), int(cfg.batch_size)

    best_score, best_epoch, best_state, bad = -math.inf, 0, None, 0
    history: List[Dict] = []
    stopped_early = False
    for epoch in range(1, int(cfg.max_epochs) + 1):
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
        train_loss = float(total.item()) / n
        if not math.isfinite(train_loss):
            raise FloatingPointError(f"train loss khong huu han o epoch {epoch}")
        model.eval()
        with torch.no_grad():
            lv = model(Xv)
            val_loss = float(F.binary_cross_entropy_with_logits(lv, yv).item())
            pva = torch.sigmoid(lv.double()).cpu().numpy()
        score = M.pr_auc(yva, pva)
        improved = score > best_score + 1e-12
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_pr_auc": score, "val_roc_auc": M.roc_auc(yva, pva), "is_best": improved})
        if improved:
            best_score, best_epoch, bad = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                stopped_early = True
                break
    model.load_state_dict(best_state)
    model.eval()
    return FitResult(model=model, best_epoch=best_epoch, epochs_run=len(history), best_val_pr_auc=float(best_score),
                     pos_weight=float(pw), stopped_early=stopped_early, seconds=time.perf_counter() - t0,
                     history=history)


# ------------------------------------------------------------------ checkpoint
def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (Path,)):
        return o.as_posix()
    raise TypeError(f"khong chuyen duoc sang JSON: {type(o)}")


def save_checkpoint(path, model: MLPEncoder, meta: Dict) -> Path:
    """Luu trong so + cau hinh + meta (chi kieu JSON) -> doc lai duoc voi torch.load(weights_only=True)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": CKPT_FORMAT, "model_config": dict(model.config),
               "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
               "meta": json.loads(json.dumps(meta, default=_jsonable))}
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(path, device: str = "cpu") -> Tuple[MLPEncoder, Dict]:
    ck = torch.load(Path(path), map_location="cpu", weights_only=True)
    if ck.get("format") != CKPT_FORMAT:
        raise ValueError(f"checkpoint khong dung dinh dang {CKPT_FORMAT}: {path}")
    model = MLPEncoder(**ck["model_config"])
    model.load_state_dict(ck["state_dict"])
    model.to(torch.device(device)).eval()
    return model, ck


def train_config_dict(cfg: TrainConfig) -> Dict:
    return asdict(cfg)
