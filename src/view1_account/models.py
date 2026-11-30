"""
Mo hinh baseline cho View 1.

B01  Logistic Regression (numpy, Newton-Raphson co tim buoc, L2 khong phat he so chan).
     Muc tieu: sum_i w_i * logloss_i + (1 / (2C)) * ||beta||^2  (cung quy uoc C voi scikit-learn).
     Tat dinh, khong phu thuoc seed.
B02  XGBoost (thu vien xgboost). Khong lay mau con (subsample = colsample = 1) -> tat dinh voi random_state.

Ca hai la bo phan loai PN (P vs. "khong co nhan"). KHONG phai thuat toan PU: khi huan luyen voi
nhan quan sat s (PN-naive), P bi an duoc coi la am.
Luoi sieu tham so co dinh truoc, chon tren VALIDATION.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

LR_GRID: List[Dict] = [{"C": c, "class_weight": cw}
                       for c in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0) for cw in (None, "balanced")]
XGB_GRID: List[Dict] = [{"max_depth": d, "learning_rate": lr, "n_estimators": 300, "scale_pos_weight": spw}
                        for d in (3, 6) for lr in (0.05, 0.1) for spw in (1, "balanced")]


def class_weights(y: np.ndarray, mode: Optional[str]) -> np.ndarray:
    if mode is None:
        return np.ones(len(y))
    if mode != "balanced":
        raise ValueError(mode)
    n, n1 = len(y), max(int(y.sum()), 1)
    n0 = max(n - int(y.sum()), 1)
    return np.where(y == 1, n / (2 * n1), n / (2 * n0))


class NumpyLogReg:
    def __init__(self, C: float = 1.0, class_weight: Optional[str] = None, max_iter: int = 100, tol: float = 1e-8):
        self.C, self.class_weight, self.max_iter, self.tol = float(C), class_weight, max_iter, tol
        self.coef_ = None
        self.intercept_ = 0.0
        self.n_iter_ = 0
        self.converged_ = False

    @staticmethod
    def _sigmoid(z):
        return np.where(z >= 0, 1 / (1 + np.exp(-np.clip(z, -500, 500))),
                        np.exp(np.clip(z, -500, 500)) / (1 + np.exp(np.clip(z, -500, 500))))

    def _obj(self, X1, y, w, b, lam):
        z = X1 @ b
        return float(np.sum(w * (np.logaddexp(0, z) - y * z)) + 0.5 * lam * np.sum(b[1:] ** 2))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyLogReg":
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        if not np.isfinite(X).all():
            raise ValueError("X co gia tri khong huu han")
        if set(np.unique(y)) - {0.0, 1.0}:
            raise ValueError("y phai la 0/1")
        n, d = X.shape
        X1 = np.hstack([np.ones((n, 1)), X])
        w = class_weights(y, self.class_weight)
        lam = 1.0 / self.C
        reg = np.full(d + 1, lam)
        reg[0] = 1e-10
        b = np.zeros(d + 1)
        obj = self._obj(X1, y, w, b, lam)
        for it in range(1, self.max_iter + 1):
            p = self._sigmoid(X1 @ b)
            g = X1.T @ (w * (p - y)) + reg * b
            g[0] -= 1e-10 * b[0]
            H = (X1 * (w * p * (1 - p))[:, None]).T @ X1 + np.diag(reg)
            step = np.linalg.solve(H, g)
            t = 1.0
            while True:
                nb = b - t * step
                nobj = self._obj(X1, y, w, nb, lam)
                if nobj <= obj + 1e-12 or t < 1e-8:
                    break
                t *= 0.5
            done = np.max(np.abs(nb - b)) < self.tol or abs(obj - nobj) < self.tol * max(1.0, abs(obj))
            b, obj = nb, nobj
            self.n_iter_ = it
            if done:
                self.converged_ = True
                break
        self.intercept_, self.coef_ = float(b[0]), b[1:].copy()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._sigmoid(np.asarray(X, float) @ self.coef_ + self.intercept_)


def xgboost_version() -> Optional[str]:
    try:
        import xgboost
        return xgboost.__version__
    except Exception:
        return None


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
