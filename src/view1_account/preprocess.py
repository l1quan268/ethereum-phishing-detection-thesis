"""
Tien xu ly View 1. CHI fit tren Train, ap dung nguyen tham so cho Val/Test.

mode="linear" (Logistic Regression, sau nay MLP):
  1. +-inf -> NaN
  2. bien doi: log1p cho dac trung khong am khong bi chan (dem, luong, thoi gian, ty le > 1);
     log co dau sign(x)*log1p(|x|) cho eth_net_flow; giu nguyen ty le trong [0,1] va act_log_out_in_ratio
  3. cot co NaN > 5% tren Train -> them cot chi bao thieu "<ten>__missing"
  4. dien NaN bang trung vi Train (sau bien doi); trung vi khong xac dinh -> 0
  5. chuan hoa z-score bang trung binh / do lech chuan Train (do lech 0 -> 1)
  6. cat [-10, 10] de diem ngoai le Val/Test khong lam lech mo hinh tuyen tinh
mode="tree" (XGBoost): chi +-inf -> NaN; giu NaN (XGBoost tu xu ly), khong bien doi don dieu.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd

from src.view1_account import spec
from src.view1_account.build_features import UNIT_RATIOS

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
