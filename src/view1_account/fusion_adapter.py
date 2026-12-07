"""
Hop dong du lieu View 1 -> Fusion (adapter PHIA VIEW 1, khong torch, khong sua code Fusion).

View1Inputs: Preprocessor(linear) fit CHI tren Train, transform Val/Test, tra DUNG 55 cot no_age_rec theo thu tu
  spec.feature_names(config), KHONG cot chi bao thieu (__missing). Giong het train_mlp.model_matrix(pre, X, cols).
  Luu/nap duoc (to_dict/from_dict) va dung lai Preprocessor trong checkpoint View 1.
  Nhat quan tien xu ly:
    - fit() chi goi MOT lan (tren Train); goi lai -> loi, tru khi refit=True tuong minh (tranh vo tinh fit lai
      tren Val/Test hoac toan bo du lieu).
    - Nap tu dict/checkpoint -> KHONG fit lai; kiem tra mode linear, da fit, cot hop dong nam trong dau ra cua
      Preprocessor va khong co cot __missing.
    - fingerprint() = sha256 cua tham so Preprocessor + cot -> chung minh Fusion dung DUNG bo tien xu ly cua run.

Kiem tra chi doc (khong huan luyen, khong ghi du lieu):
  python -m src.view1_account.fusion_adapter contract          # ghi hop dong JSON
  python -m src.view1_account.fusion_adapter check-fusion-input  # Fusion hien tai (pre.transform) cho bao nhieu cot?
Dau ra: reports/view1/protocol_sync/{view1_fusion_contract.json, fusion_input_check.csv}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.view1_account import protocol as PC  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account.preprocess import CLIP, Preprocessor  # noqa: E402

REPORT_DIR = "reports/view1/protocol_sync"


class View1Inputs:
    """Preprocessor + chon cot theo hop dong. fit() chi nhan Train."""

    def __init__(self, config: str = PC.PRIMARY_CONFIG, columns: Optional[List[str]] = None):
        self.config = config
        self.columns = list(columns) if columns is not None else spec.feature_names(config)
        self.pre: Optional[Preprocessor] = None

    @property
    def in_dim(self) -> int:
        return len(self.columns)

    def fit(self, X_train: pd.DataFrame, refit: bool = False) -> "View1Inputs":
        """Fit CHI tren Train cua split dang dung. Mot lan duy nhat (refit=True de fit lai co chu dich)."""
        if self.pre is not None and not refit:
            raise RuntimeError("View1Inputs da fit (hoac nap tu checkpoint) -> khong fit lai; dung refit=True neu co chu dich")
        self.pre = Preprocessor(self.columns, mode="linear").fit(X_train)
        self._validate()
        return self

    def _validate(self) -> None:
        pre = self.pre
        if pre is None or not pre.fitted:
            raise ValueError("Preprocessor chua fit")
        if pre.mode != "linear":
            raise ValueError(f"Preprocessor phai mode 'linear', nhan '{pre.mode}'")
        bad = [c for c in self.columns if c.endswith("__missing")]
        if bad:
            raise ValueError(f"hop dong View 1 khong dung cot chi bao thieu: {bad}")
        miss = [c for c in self.columns if c not in pre.out_columns]
        if miss:
            raise ValueError(f"cot dau vao khong co trong dau ra Preprocessor: {miss}")
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("cot dau vao bi trung")
        no_stats = [c for c in self.columns if c not in pre.means or c not in pre.stds or c not in pre.medians]
        if no_stats:
            raise ValueError(f"Preprocessor thieu thong so cho cot: {no_stats}")

    def fingerprint(self) -> str:
        """sha256(cot + tham so Preprocessor) - giong nhau <=> tien xu ly giong nhau."""
        if self.pre is None:
            raise RuntimeError("View1Inputs chua fit")
        d = {"columns": self.columns, "preprocessor": self.pre.to_dict()}
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=float).encode("utf-8")).hexdigest()

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.pre is None:
            raise RuntimeError("View1Inputs chua fit tren Train")
        A = self.pre.transform(X)
        idx = [self.pre.out_columns.index(c) for c in self.columns]          # bo cot __missing
        out = np.ascontiguousarray(A[:, idx], dtype=np.float32)
        if not np.isfinite(out).all():
            raise ValueError("ma tran View 1 co gia tri khong huu han")
        return out

    def to_dict(self) -> Dict:
        if self.pre is None:
            raise RuntimeError("View1Inputs chua fit")
        return {"config": self.config, "columns": self.columns, "preprocessor": self.pre.to_dict(),
                "missing_indicators": False}

    @classmethod
    def from_dict(cls, d: Dict) -> "View1Inputs":
        obj = cls(d.get("config", PC.PRIMARY_CONFIG), d["columns"])
        obj.pre = Preprocessor.from_dict(d["preprocessor"])
        obj._validate()
        return obj

    @classmethod
    def from_checkpoint_meta(cls, meta: Dict) -> "View1Inputs":
        """Tu metadata checkpoint View 1 (train_mlp / train_nnpu): input_columns + preprocessor."""
        if meta.get("use_missing_indicators"):
            raise ValueError("checkpoint dung cot chi bao thieu -> khong dung hop dong cua giao thuc")
        cols = list(meta["input_columns"])
        if "feature_columns" in meta and list(meta["feature_columns"]) != cols:
            raise ValueError("input_columns khac feature_columns trong checkpoint")
        obj = cls(meta.get("config", PC.PRIMARY_CONFIG), cols)
        obj.pre = Preprocessor.from_dict(meta["preprocessor"])
        obj._validate()
        return obj


def contract(config: str = PC.PRIMARY_CONFIG) -> Dict:
    cols = spec.feature_names(config)
    return {
        "view": "view1_account", "feature_spec_version": spec.VERSION, "config": config, "n_features": len(cols),
        "columns": cols, "missing_indicators": False,
        "preprocessing": {"mode": "linear", "fit": "Train only (per split)", "steps": [
            "inf -> NaN", "log1p / signed_log1p theo transform_kind", "median impute (Train)",
            "z-score (Train)", f"clip +/-{CLIP}"],
            "class": "src.view1_account.fusion_adapter.View1Inputs"},
        "encoder": {"class": "src.view1_account.encoder.View1MLPEncoder",
                    "architecture": "d -> Linear(d,128) -> ReLU -> Dropout(p) -> Linear(128,64) = h1 (pre-ReLU)",
                    "emb_dim": PC.EMB_DIM, "normalization": "none (no LayerNorm, no BatchNorm)",
                    "state_dict_keys": ["encoder.0.weight", "encoder.0.bias", "encoder.3.weight", "encoder.3.bias"],
                    "load_checkpoint": "View1MLPEncoder.from_checkpoint(path) -> (encoder, View1Inputs, meta)",
                    "gradient": "trainable end-to-end (freeze=False by default)"},
        "protocol": PC.describe(),
    }


def fusion_input_check(root: Path, sets, config: str = PC.PRIMARY_CONFIG) -> pd.DataFrame:
    """Mo phong CHI DOC cach Fusion hien tai dung x1 (load_features(config) -> Preprocessor.fit(Train)
    -> pre.transform, gom ca cot __missing) va so voi hop dong View 1 (55 cot)."""
    from src.view1_account.build_features import load_features
    rows = []
    for s in sets:
        X, meta = load_features(s, config=config, root=root)
        Xf, _ = load_features(s, config="full", root=root)
        tr = meta.set_index("sample_id").loc[X.index, "split"].to_numpy() == "train"
        pre = Preprocessor(spec.feature_names(config), mode="linear").fit(X.loc[tr])
        miss = [c for c in pre.out_columns if c.endswith("__missing")]
        v1 = View1Inputs(config).fit(Xf.loc[X.index[tr]])
        rows.append({"set": s, "config": config, "fusion_current_in_dim": len(pre.out_columns),
                     "view1_contract_in_dim": v1.in_dim, "n_missing_indicator_cols": len(miss),
                     "missing_indicator_cols": ";".join(miss),
                     "column_order_equal": list(X.columns) == v1.columns,
                     "matrix_equal_on_contract_cols": bool(np.array_equal(
                         pre.transform(X)[:, [pre.out_columns.index(c) for c in v1.columns]].astype(np.float32),
                         v1.transform(Xf.loc[X.index]))),
                     "status": "OK" if len(pre.out_columns) == v1.in_dim else "LECH (Fusion them cot __missing)"})
    return pd.DataFrame(rows)


def main(argv=None, root: Path = ROOT) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["contract", "check-fusion-input"])
    ap.add_argument("--sets", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    ap.add_argument("--config", default=PC.PRIMARY_CONFIG, choices=list(spec.ABLATIONS))
    ap.add_argument("--report-dir", default=REPORT_DIR)
    a = ap.parse_args(argv)
    root = Path(root)
    rep = root / a.report_dir
    rep.mkdir(parents=True, exist_ok=True)
    if a.command == "contract":
        p = rep / "view1_fusion_contract.json"
        p.write_text(json.dumps(contract(a.config), indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] {p.as_posix()}")
        return 0
    df = fusion_input_check(root, a.sets, a.config)
    df.to_csv(rep / "fusion_input_check.csv", index=False)
    print(df[["set", "fusion_current_in_dim", "view1_contract_in_dim", "n_missing_indicator_cols",
              "column_order_equal", "matrix_equal_on_contract_cols", "status"]].to_string(index=False))
    return 0 if (df.status == "OK").all() else 1


if __name__ == "__main__":
    raise SystemExit(main())
