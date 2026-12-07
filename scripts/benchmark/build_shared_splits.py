#!/usr/bin/env python3
"""
Sinh cac file split dung chung cho ca 3 View (khong sua samples_{A,B,C}.csv da freeze SHA-256).

Sinh ra tai data/processed/splits/set_<X>/:
  - random_seed0.csv, random_seed1.csv, random_seed2.csv  (chia theo group_id, giu dung ty le nhom train/val/test)
  - temporal_default.csv                                   (moc mac dinh T1=2024-01, T2=2024-04)
  - cac moc temporal bo sung theo --temporal-specs (vd cut_2023_10_2024_01:2023-10:2024-01)

Moi file co cot: sample_id, group_id, t_star_month, split
Kiem tra bat bien: khong co group_id nao nam o nhieu hon 1 split.

Chay:
  python -m scripts.benchmark.build_shared_splits --sets A,B,C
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

from src.benchmark.dataset_loader import SETS, BenchmarkPaths, read_samples_raw  # noqa: E402

DEFAULT_TEMPORAL_SPECS = [
    "temporal_default:2024-01:2024-04",
    "cut_2023_10_2024_01:2023-10:2024-01",
    "cut_2023_11_2024_02:2023-11:2024-02",
    "cut_2024_03_2024_05:2024-03:2024-05",
]


def make_random_group_split(samples: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Chia ngau nhien theo group_id, bao toan so luong group moi split."""
    g = samples.groupby("group_id")["split"].first()
    n_tr = int((g == "train").sum())
    n_va = int((g == "val").sum())
    perm = np.random.default_rng(seed).permutation(np.sort(g.index.to_numpy()))
    mapping = pd.Series("test", index=perm)
    mapping.iloc[:n_tr] = "train"
    mapping.iloc[n_tr:n_tr + n_va] = "val"

    out = samples[["sample_id", "group_id", "t_star_month"]].copy()
    out["split"] = out["group_id"].map(mapping)
    _verify_group_isolation(out, f"random_seed{seed}")
    return out


def make_temporal_split(samples: pd.DataFrame, t1: str, t2: str, name: str) -> pd.DataFrame:
    """Chia theo thang t_star_month: train < T1, T1 <= val < T2, test >= T2."""
    if t1 >= t2:
        raise ValueError(f"T1 ({t1}) phai nho hon T2 ({t2})")
    out = samples[["sample_id", "group_id", "t_star_month"]].copy()
    m = out["t_star_month"].astype(str)
    out["split"] = np.where(m < t1, "train", np.where(m < t2, "val", "test"))
    _verify_group_isolation(out, name)
    return out


def _verify_group_isolation(df: pd.DataFrame, name: str) -> None:
    if df["sample_id"].duplicated().any():
        raise ValueError(f"{name}: sample_id bi trung")
    if df["split"].isna().any() or not set(df["split"]).issubset({"train", "val", "test"}):
        raise ValueError(f"{name}: split khong hop le")
    n_splits_per_group = df.groupby("group_id")["split"].nunique()
    if (n_splits_per_group > 1).any():
        bad = int((n_splits_per_group > 1).sum())
        raise ValueError(f"{name}: co {bad} group_id bi roi vao nhieu hon 1 split")
    counts = df["split"].value_counts()
    for sp in ("train", "val", "test"):
        if counts.get(sp, 0) == 0:
            raise ValueError(f"{name}: split {sp} bi rong")


def build_for_set(
    set_name: str,
    seeds: list[int],
    temporal_specs: list[str],
    out_dir: Path,
    paths: BenchmarkPaths | None = None,
) -> pd.DataFrame:
    samples = read_samples_raw(set_name, paths=paths, verify=True)
    set_dir = out_dir / f"set_{set_name}"
    set_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    def _save(name: str, kind: str, df: pd.DataFrame) -> None:
        p = set_dir / f"{name}.csv"
        df.to_csv(p, index=False)
        vc = df["split"].value_counts().to_dict()
        merged = df.merge(samples[["sample_id", "y_true"]], on="sample_id", how="left")
        pc = merged[merged["y_true"] == 1]["split"].value_counts().to_dict()
        summary.append({
            "set": set_name,
            "scenario": name,
            "kind": kind,
            "n_train": vc.get("train", 0),
            "n_val": vc.get("val", 0),
            "n_test": vc.get("test", 0),
            "p_train": pc.get("train", 0),
            "p_val": pc.get("val", 0),
            "p_test": pc.get("test", 0),
            "path": str(p.relative_to(ROOT)).replace("\\", "/") if p.is_relative_to(ROOT) else str(p),
        })

    for seed in seeds:
        _save(f"random_seed{seed}", "random", make_random_group_split(samples, seed))

    for spec_str in temporal_specs:
        parts = spec_str.split(":")
        if len(parts) != 3:
            raise ValueError(f"temporal spec phai co dang name:T1:T2, nhan duoc {spec_str!r}")
        name, t1, t2 = parts
        _save(name, "temporal", make_temporal_split(samples, t1, t2, name))

    return pd.DataFrame(summary)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="A,B,C")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--temporal-specs", nargs="*", default=DEFAULT_TEMPORAL_SPECS)
    ap.add_argument("--out-dir", default=str(ROOT / "data/processed/splits"))
    ap.add_argument("--report", default=str(ROOT / "reports/benchmark_daas/shared_splits_summary.csv"))
    a = ap.parse_args(argv)

    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    out_dir = Path(a.out_dir)
    all_sum = []
    for s in [x.strip().upper() for x in a.sets.split(",") if x.strip()]:
        if s not in SETS:
            raise ValueError(f"set khong hop le: {s}")
        all_sum.append(build_for_set(s, seeds, a.temporal_specs, out_dir))

    rep = pd.concat(all_sum, ignore_index=True)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    rep.to_csv(a.report, index=False)
    print(rep.to_string(index=False))


if __name__ == "__main__":
    main()
