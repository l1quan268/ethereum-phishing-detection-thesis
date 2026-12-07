"""
Encoder View 1 cho Fusion (adapter PHIA VIEW 1, khong sua code Fusion).

Kien truc DUNG NHU MLP goc cua View 1 (mlp.MLPEncoder.encoder):
    x1 (d = 55) -> Linear(d, 128) -> ReLU -> Dropout(p) -> Linear(128, 64) = h1      (h1 lay TRUOC ReLU)
    KHONG LayerNorm, KHONG BatchNorm. Gradient di qua binh thuong (train end-to-end).
Ten tham so: encoder.0.*, encoder.3.*  == dung ten trong checkpoint View 1 (mlp.MLPEncoder) -> nap truc tiep.

Chu ky khoi tao giu theo encoders.View1MLPEncoder cua Fusion de thay the bang MOT dong import:
    View1MLPEncoder(in_dim, hidden_dim=64, mid_dim=128, dropout=0.1)
    (o day hidden_dim = so chieu DAU RA h1 = 64, mid_dim = lop an 128 - dat ten theo Fusion.)
Thuoc tinh .hidden_dim = 64 (FusionClassifier dung de dung lop attention).

CHE DO train/eval (nguyen nhan loi lech h1 o ban truoc):
    Module PyTorch moi tao luon o che do train -> Dropout(p) dang BAT. mlp.load_checkpoint tra mo hinh o eval,
    nhung ban truoc dung encoder MOI (train) tu trong so do -> h1 bi Dropout lam lech. Ban nay:
      - from_mlp      : encoder moi nhan DUNG che do cua mo hinh nguon (model.training).
      - from_checkpoint: tra encoder o eval (giong mlp.load_checkpoint). Muon fine-tune: goi .train() nhu moi module.
      - freeze=True   : requires_grad=False VA khoa o eval (train() khong bat lai Dropout) -> h1 trong Fusion
                        luon trung h1 cua View 1, ke ca khi trainer cua Fusion goi model.train().
    embed_numpy(X) = dung quy uoc cua mlp.embed (eval, no_grad, float32) de doi chieu / xuat h1.

Su dung trong Fusion (de xuat cho owner Fusion, chua ap dung):
    from src.view1_account.encoder import View1MLPEncoder
    from src.view1_account.fusion_adapter import View1Inputs
    v1 = View1Inputs().fit(X1_raw.loc[train_ids]);  x1 = v1.transform(X1_raw)      # (n, 55) float32
    enc1 = View1MLPEncoder(v1.in_dim, hidden_dim=64, dropout=p)                       # khoi tao ngau nhien
    enc1, v1, meta = View1MLPEncoder.from_checkpoint("<checkpoint View 1>.pt")       # hoac khoi tao tu View 1
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn

from src.view1_account import protocol as PC

MID_DIM = 128
PREDICT_BATCH = 8192
ENCODER_KEYS = ("encoder.0.weight", "encoder.0.bias", "encoder.3.weight", "encoder.3.bias")


class View1MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = PC.EMB_DIM, mid_dim: int = MID_DIM, dropout: float = 0.1):
        super().__init__()
        if in_dim < 1:
            raise ValueError("in_dim phai >= 1")
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)                 # so chieu h1 (ten theo Fusion)
        self.config = {"in_dim": int(in_dim), "hidden_dim": int(mid_dim), "emb_dim": int(hidden_dim),
                       "dropout": float(dropout)}         # ten theo mlp.MLPEncoder (de ghi/nap checkpoint)
        self.encoder = nn.Sequential(nn.Linear(in_dim, mid_dim), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(mid_dim, hidden_dim))
        self.frozen = False

    def forward(self, x1: torch.Tensor) -> torch.Tensor:
        """h1 (B, 64), truoc ReLU - giong mlp.MLPEncoder.embed."""
        if x1.dim() != 2 or x1.shape[1] != self.in_dim:
            raise ValueError(f"x1 phai co dang (B, {self.in_dim}), nhan {tuple(x1.shape)}")
        return self.encoder(x1)

    # ------------------------------------------------------------ che do train/eval
    def train(self, mode: bool = True) -> "View1MLPEncoder":
        """Encoder bi dong bang luon o eval (Dropout tat), du Fusion goi model.train()."""
        return super().train(False if self.frozen else mode)

    def freeze(self) -> "View1MLPEncoder":
        self.frozen = True
        for p in self.parameters():
            p.requires_grad_(False)
        return self.eval()

    @torch.no_grad()
    def embed_numpy(self, X) -> np.ndarray:
        """h1 cho moi dong cua X (n, in_dim), float32 - cung quy uoc voi mlp.embed (eval, khong Dropout).
        Khoi phuc che do train/eval truoc do sau khi tinh."""
        X = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
        if X.ndim != 2 or X.shape[1] != self.in_dim or not np.isfinite(X).all():
            raise ValueError(f"X phai co dang (n, {self.in_dim}) va huu han")
        was_training = self.training
        self.eval()
        dev = next(self.parameters()).device
        try:
            out = [self(torch.from_numpy(X[i:i + PREDICT_BATCH]).to(dev)).float().cpu()
                   for i in range(0, len(X), PREDICT_BATCH)]
        finally:
            self.train(was_training)
        return torch.cat(out).numpy() if out else np.zeros((0, self.hidden_dim), np.float32)

    # ------------------------------------------------------------ nap tu View 1
    @classmethod
    def from_mlp(cls, model: nn.Module) -> "View1MLPEncoder":
        """Sao chep trong so encoder.* tu mlp.MLPEncoder (khong lay head); giu nguyen che do train/eval va thiet bi."""
        c = model.config
        enc = cls(c["in_dim"], hidden_dim=c["emb_dim"], mid_dim=c["hidden_dim"], dropout=c["dropout"])
        sd = {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith("encoder.")}
        if tuple(sorted(sd)) != tuple(sorted(ENCODER_KEYS)):
            raise ValueError(f"mo hinh nguon khong co dung tham so encoder View 1: {sorted(sd)}")
        enc.load_state_dict(sd, strict=True)              # strict: sai ten / thieu tham so -> loi ngay
        enc.to(next(model.parameters()).device)
        enc.train(model.training)                         # module moi mac dinh train -> phai chep che do nguon
        return enc

    @classmethod
    def from_checkpoint(cls, path, device: str = "cpu", freeze: bool = False) -> Tuple["View1MLPEncoder", object, Dict]:
        """Checkpoint View 1 (mlp.save_checkpoint) -> (encoder o EVAL, View1Inputs da fit tren Train cua run, meta).
        Preprocessor va thu tu cot lay tu metadata cua checkpoint -> dung y nhu luc huan luyen View 1 (KHONG fit lai)."""
        from src.view1_account import mlp as MLP
        from src.view1_account.fusion_adapter import View1Inputs
        model, ck = MLP.load_checkpoint(Path(path), "cpu")           # mlp.load_checkpoint tra mo hinh o eval
        meta = ck["meta"]
        if meta.get("use_missing_indicators"):
            raise ValueError("checkpoint dung cot chi bao thieu -> khong dung hop dong 55 cot cua giao thuc")
        inputs = View1Inputs.from_checkpoint_meta(meta)
        enc = cls.from_mlp(model)
        if inputs.in_dim != enc.in_dim:
            raise ValueError(f"so cot dau vao {inputs.in_dim} khac in_dim encoder {enc.in_dim}")
        enc = enc.to(torch.device(device)).eval()
        if freeze:
            enc.freeze()
        return enc, inputs, meta


def checkpoint_equivalence(path, X_raw) -> Dict[str, float]:
    """Doi chieu CHI DOC: checkpoint View 1 -> (h1, logit) qua mlp.* va qua adapter tren cung du lieu tho X_raw.
    Tra max |delta|; tuong duong khi ca hai bang 0."""
    from src.view1_account import mlp as MLP
    model, ck = MLP.load_checkpoint(Path(path), "cpu")
    enc, inputs, _ = View1MLPEncoder.from_checkpoint(path)
    X = inputs.transform(X_raw)
    h_ref, h_new = MLP.embed(model, X), enc.embed_numpy(X)
    with torch.no_grad():
        z_new = model.head(torch.from_numpy(h_new)).squeeze(-1).double().numpy()
    z_ref = MLP.predict_logits(model, X)
    return {"n": int(len(X)), "h1_max_abs_diff": float(np.abs(h_ref - h_new).max()) if len(X) else 0.0,
            "logit_max_abs_diff": float(np.abs(z_ref - z_new).max()) if len(X) else 0.0}
