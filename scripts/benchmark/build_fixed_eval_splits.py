#!/usr/bin/env python3
"""
Sinh cac file split co dinh tap Val (01-03/2024) va Test (04-07/2024) cho RQ1 (muc 2f),
dung chung khung Val/Test voi temporal_default (T1=2024-01, T2=2024-04) de RQ1, RQ2, RQ3
danh gia tren cung mot tap.
Cac sample_id ngoai cua so Train duoc giu nguyen dong voi split = "drop" (khong xoa dong).

Kich ban mac dinh (luu tai data/processed/splits/set_<X>/):
  - fixed_eval_train_10m_full : Train [2023-03 .. 2023-12] (khop 100% temporal_default)
  - fixed_eval_train_6m_recent: Train [2023-07 .. 2023-12], con lai truoc 2024-01 -> drop
  - fixed_eval_train_4m_recent: Train [2023-09 .. 2023-12], con lai truoc 2024-01 -> drop
  - fixed_eval_train_4m_early : Train [2023-03 .. 2023-06], con lai truoc 2024-01 -> drop

Chay:
  python -m scripts.benchmark.build_fixed_eval_splits --sets A B C
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmark.dataset_loader import SETS, read_samples_raw  # noqa: E402

FIXED_VAL_START = "2024-01"
FIXED_TEST_START = "2024-04"

TRAIN_WINDOWS = [
    ("fixed_eval_train_10m_full", "2023-03", "2023-12"),  # khop 100% temporal_default
    ("fixed_eval_train_6m_recent", "2023-07", "2023-12"),
    ("fixed_eval_train_4m_recent", "2023-09", "2023-12"),
    ("fixed_eval_train_4m_early", "2023-03", "2023-06"),
]


def make_fixed_eval_split(
    samples: pd.DataFrame,
    train_start: str,
    train_end: str,
    name: str,
    val_start: str = FIXED_VAL_START,
    test_start: str = FIXED_TEST_START,
) -> pd.DataFrame:
    if train_end >= val_start or val_start >= test_start:
        raise ValueError(f"Moc khong hop le: train_end={train_end}, val_start={val_start}, test_start={test_start}")

    out = samples[["sample_id", "group_id", "t_star_month"]].copy()
    m = out["t_star_month"].astype(str)
    out["split"] = np.where(
        m >= test_start,
        "test",
        np.where(
            m >= val_start,
            "val",
            np.where((m >= train_start) & (m <= train_end), "train", "drop"),
        ),
    )
    _verify_fixed_eval_split(out, samples, name)
    return out


def _verify_fixed_eval_split(df: pd.DataFrame, samples: pd.DataFrame, name: str) -> None:
    if len(df) != len(samples) or set(df["sample_id"].astype(str)) != set(samples["sample_id"].astype(str)):
        raise ValueError(f"{name}: thieu hoac thua sample_id")
    if df["sample_id"].duplicated().any():
        raise ValueError(f"{name}: sample_id bi trung")
    if not set(df["split"]).issubset({"train", "val", "test", "drop"}):
        raise ValueError(f"{name}: gia tri split khong hop le")
    n_splits_per_group = df.groupby("group_id")["split"].nunique()
    if (n_splits_per_group > 1).any():
        bad = int((n_splits_per_group > 1).sum())
        raise ValueError(f"{name}: co {bad} group_id bi roi vao nhieu hon 1 split")
    vc = df["split"].value_counts()
    for sp in ("train", "val", "test"):
        if vc.get(sp, 0) == 0:
            raise ValueError(f"{name}: split {sp} bi rong")


def build_for_set(set_name: str, out_dir: Path) -> pd.DataFrame:
    samples = read_samples_raw(set_name, verify=True)
    set_dir = out_dir / f"set_{set_name}"
    set_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for name, t_start, t_end in TRAIN_WINDOWS:
        df = make_fixed_eval_split(samples, t_start, t_end, name)
        p = set_dir / f"{name}.csv"
        df.to_csv(p, index=False)

        vc = df["split"].value_counts().to_dict()
        merged = df.merge(samples[["sample_id", "y_true"]], on="sample_id", how="left")
        pc = merged[merged["y_true"] == 1]["split"].value_counts().to_dict()
        rows.append({
            "set": set_name,
            "scenario": name,
            "train_window": f"{t_start}..{t_end}",
            "n_train": vc.get("train", 0),
            "n_val": vc.get("val", 0),
            "n_test": vc.get("test", 0),
            "n_drop": vc.get("drop", 0),
            "p_train": pc.get("train", 0),
            "p_val": pc.get("val", 0),
            "p_test": pc.get("test", 0),
            "p_drop": pc.get("drop", 0),
            "path": str(p.relative_to(ROOT)).replace("\\", "/") if p.is_relative_to(ROOT) else str(p),
        })
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["A", "B", "C"], choices=list(SETS))
    ap.add_argument("--out-dir", default=str(ROOT / "data/processed/splits"))
    ap.add_argument("--report", default=str(ROOT / "reports/benchmark_daas/fixed_eval_splits_summary.csv"))
    a = ap.parse_args(argv)

    out_dir = Path(a.out_dir)
    rep = pd.concat([build_for_set(s, out_dir) for s in a.sets], ignore_index=True)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    rep.to_csv(a.report, index=False)
    print(rep.to_string(index=False))


if __name__ == "__main__":
    main()
