"""
Dau vao + encoder View 1, dung chung cho MLP doc lap (v02_train.py) va Fusion
(giong vai tro src/view2_sequence/encoder.py). Gom: Preprocessor, View1Inputs, View1MLPEncoder, View1MLP.

Dau vao  : x1 = 55 dac trung no_age_rec da qua Preprocessor(linear) fit tren Train, KHONG cot __missing.
Kien truc: x1 (55) -> Linear(55, 128) -> ReLU -> Dropout(p) -> Linear(128, 64) = h1   (khong LayerNorm)
           MLP doc lap: logit = Linear(64, 1)(ReLU(h1))
Ten tham so encoder.0.*, encoder.3.*, head.1.* trung voi checkpoint MLP cu cua View 1 (mlp.MLPEncoder) -> nap truc tiep.

Fusion dung file nay (src/fusion/encoders.py import View1MLPEncoder; train_fusion.py dung View1Inputs):
    from src.view1_account.encoder import View1Inputs, View1MLPEncoder
    v1 = View1Inputs().fit(X1_raw.loc[train_ids])      # fit CHI tren Train cua split dang dung
    x1 = v1.transform(X1_raw)                          # (n, 55) float32, dung thu tu cot spec
    enc1 = View1MLPEncoder(v1.in_dim, hidden_dim=64, dropout=p)
    enc1 = View1MLP.load("<ckpt>.pt")[0].to_encoder()  # (tuy chon) khoi tao tu MLP View 1 da train
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.view1_account import spec
from src.view1_account.v01_build_features import UNIT_RATIOS

# ====================================================================================================
# TIEN XU LY (Preprocessor)
# Tien xu ly View 1. CHI fit tren Train, ap dung nguyen tham so cho Val/Test.
#
# mode="linear" (Logistic Regression, sau nay MLP):
#   1. +-inf -> NaN
#   2. bien doi: log1p cho dac trung khong am khong bi chan (dem, luong, thoi gian, ty le > 1);
#      log co dau sign(x)*log1p(|x|) cho eth_net_flow; giu nguyen ty le trong [0,1] va act_log_out_in_ratio
#   3. cot co NaN > 5% tren Train -> them cot chi bao thieu "<ten>__missing"
#   4. dien NaN bang trung vi Train (sau bien doi); trung vi khong xac dinh -> 0
#   5. chuan hoa z-score bang trung binh / do lech chuan Train (do lech 0 -> 1)
#   6. cat [-10, 10] de diem ngoai le Val/Test khong lam lech mo hinh tuyen tinh
# mode="tree" (XGBoost): chi +-inf -> NaN; giu NaN (XGBoost tu xu ly), khong bien doi don dieu.
# ====================================================================================================
MISSING_INDICATOR_MIN_RATE = 0.05
CLIP = 10.0
SIGNED_LOG = {"eth_net_flow"}
NO_TRANSFORM = set(UNIT_RATIOS) | {"act_log_out_in_ratio"}


def transform_kind(name: str) -> str:
    if name in SIGNED_LOG:
        return "signed_log1p"
    if name in NO_TRANSFORM:
        return "none"
    return "log1p"


@dataclass
class Preprocessor:
    features: List[str]
    mode: str = "linear"
    indicators: List[str] = field(default_factory=list)
    medians: Dict[str, float] = field(default_factory=dict)
    means: Dict[str, float] = field(default_factory=dict)
    stds: Dict[str, float] = field(default_factory=dict)
    fit_stats: Dict[str, float] = field(default_factory=dict)
    fitted: bool = False

    def __post_init__(self):
        if self.mode not in ("linear", "tree"):
            raise ValueError(self.mode)
        bad = set(self.features) & set(spec.FORBIDDEN_MODEL_COLUMNS)
        unknown = set(self.features) - set(spec.FEATURE_NAMES)
        if bad or unknown:
            raise ValueError(f"cot khong hop le: cam={bad}, la={unknown}")

    @property
    def out_columns(self) -> List[str]:
        if self.mode == "tree":
            return list(self.features)
        return list(self.features) + [f"{c}__missing" for c in self.indicators]

    def _base(self, X: pd.DataFrame) -> pd.DataFrame:
        miss = [c for c in self.features if c not in X.columns]
        if miss:
            raise ValueError(f"thieu cot {miss}")
        Z = X[self.features].astype("float64").replace([np.inf, -np.inf], np.nan)
        if self.mode == "tree":
            return Z
        for c in self.features:
            k = transform_kind(c)
            if k == "log1p":
                Z[c] = np.log1p(Z[c].clip(lower=0))
            elif k == "signed_log1p":
                Z[c] = np.sign(Z[c]) * np.log1p(Z[c].abs())
        return Z

    def fit(self, X_train: pd.DataFrame) -> "Preprocessor":
        raw = X_train[self.features].astype("float64")
        self.fit_stats = {"n_train": int(len(raw)), "inf_cells": int(np.isinf(raw.to_numpy()).sum()),
                          "nan_cells": int(raw.isna().to_numpy().sum())}
        Z = self._base(X_train)
        if self.mode == "linear":
            rate = Z.isna().mean()
            self.indicators = [c for c in self.features if rate[c] > MISSING_INDICATOR_MIN_RATE]
            med = Z.median()
            self.medians = {c: (float(med[c]) if med[c] == med[c] else 0.0) for c in self.features}
            Z = self._impute_and_indicate(Z)
            mu, sd = Z.mean(), Z.std(ddof=0)
            self.means = {c: float(mu[c]) for c in Z.columns}
            self.stds = {c: (float(sd[c]) if sd[c] > 1e-12 else 1.0) for c in Z.columns}
        self.fitted = True
        return self

    def _impute_and_indicate(self, Z: pd.DataFrame) -> pd.DataFrame:
        ind = {f"{c}__missing": Z[c].isna().astype(float) for c in self.indicators}
        Z = Z.fillna(self.medians)
        for k, v in ind.items():
            Z[k] = v
        return Z[self.out_columns]

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("chua fit")
        Z = self._base(X)
        if self.mode == "tree":
            return Z.to_numpy(dtype="float64")
        Z = self._impute_and_indicate(Z)
        Z = (Z - pd.Series(self.means)) / pd.Series(self.stds)
        A = Z[self.out_columns].to_numpy(dtype="float64").clip(-CLIP, CLIP)
        if not np.isfinite(A).all():
            raise ValueError("con gia tri khong huu han sau tien xu ly")
        return A

    def to_dict(self) -> dict:
        return {"features": self.features, "mode": self.mode, "indicators": self.indicators,
                "medians": self.medians, "means": self.means, "stds": self.stds, "fit_stats": self.fit_stats,
                "transforms": {c: transform_kind(c) for c in self.features} if self.mode == "linear" else {},
                "clip": CLIP if self.mode == "linear" else None}

    @classmethod
    def from_dict(cls, d: dict) -> "Preprocessor":
        p = cls(features=d["features"], mode=d["mode"], indicators=d["indicators"], medians=d["medians"],
                means=d["means"], stds=d["stds"], fit_stats=d.get("fit_stats", {}))
        p.fitted = True
        return p


# ====================================================================================================
# DAU VAO 55 COT + ENCODER
# ====================================================================================================
EMB_DIM = 64
MID_DIM = 128
CKPT_FORMAT = "view1-v02-ckpt-v1"


class View1Inputs:
    """Preprocessor(linear) + chon dung 55 cot cua cau hinh (bo cot __missing). fit() chi nhan Train."""

    def __init__(self, config: str = spec.PRIMARY_CONFIG):
        self.config = config
        self.columns: List[str] = spec.feature_names(config)
        self.pre: Optional[Preprocessor] = None

    @property
    def in_dim(self) -> int:
        return len(self.columns)

    def fit(self, X_train: pd.DataFrame) -> "View1Inputs":
        if self.pre is not None:
            raise RuntimeError("View1Inputs da fit -> tao doi tuong moi cho split khac")
        self.pre = Preprocessor(self.columns, mode="linear").fit(X_train[self.columns])
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.pre is None:
            raise RuntimeError("View1Inputs chua fit")
        A = self.pre.transform(X[self.columns])
        idx = [self.pre.out_columns.index(c) for c in self.columns]
        return np.ascontiguousarray(A[:, idx], dtype=np.float32)

    def to_dict(self) -> Dict:
        return {"config": self.config, "columns": self.columns, "preprocessor": self.pre.to_dict()}

    @classmethod
    def from_dict(cls, d: Dict) -> "View1Inputs":
        obj = cls(d["config"])
        if list(d["columns"]) != obj.columns:
            raise ValueError("cot trong checkpoint khac spec hien tai")
        obj.pre = Preprocessor.from_dict(d["preprocessor"])
        return obj


def _encoder_layers(in_dim: int, mid_dim: int, emb_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, mid_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(mid_dim, emb_dim))


class View1MLPEncoder(nn.Module):
    """x1 -> h1 (B, 64). Cung chu ky voi src/fusion/encoders.View1MLPEncoder (hidden_dim = so chieu h1)."""

    def __init__(self, in_dim: int, hidden_dim: int = EMB_DIM, mid_dim: int = MID_DIM, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.encoder = _encoder_layers(in_dim, mid_dim, hidden_dim, dropout)

    def forward(self, x1: torch.Tensor) -> torch.Tensor:
        return self.encoder(x1)


class View1MLP(nn.Module):
    """MLP View 1 doc lap: encoder (h1) + head -> 1 logit."""

    def __init__(self, in_dim: int, emb_dim: int = EMB_DIM, mid_dim: int = MID_DIM, dropout: float = 0.1):
        super().__init__()
        self.config = {"in_dim": int(in_dim), "emb_dim": int(emb_dim), "mid_dim": int(mid_dim),
                       "dropout": float(dropout)}
        self.encoder = _encoder_layers(in_dim, mid_dim, emb_dim, dropout)
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(emb_dim, 1))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x)).squeeze(-1)

    def to_encoder(self) -> View1MLPEncoder:
        """Encoder moi (train duoc tiep) mang trong so encoder cua MLP nay -> dung lam khoi tao cho Fusion."""
        c = self.config
        enc = View1MLPEncoder(c["in_dim"], c["emb_dim"], c["mid_dim"], c["dropout"])
        enc.encoder.load_state_dict(self.encoder.state_dict())
        return enc

    def save(self, path, inputs: View1Inputs, meta: Dict) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"format": CKPT_FORMAT, "config": self.config, "state_dict": self.state_dict(),
                    "inputs": inputs.to_dict(), "meta": meta}, path)
        return path

    @classmethod
    def load(cls, path, device: str = "cpu") -> Tuple["View1MLP", View1Inputs, Dict]:
        ck = torch.load(path, map_location=device, weights_only=False)
        if ck.get("format") != CKPT_FORMAT:
            raise ValueError(f"checkpoint khong phai {CKPT_FORMAT}: {path}")
        m = cls(**ck["config"]).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        return m, View1Inputs.from_dict(ck["inputs"]), ck["meta"]
