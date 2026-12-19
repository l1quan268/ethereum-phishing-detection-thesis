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

Chay (mac dinh, ten cua so thong nhat theo docs/KE_HOACH_BANG_KET_QUA_RQ1_RQ3.md):
  python -m scripts.benchmark.build_fixed_eval_splits --sets A B C
    -> 10m_full.csv   : ban sao TUNG BYTE cua temporal_default.csv (alias, Train 2023-03..2023-12)
    -> 6m_recent.csv  : Train 2023-07..2023-12
    -> 4m_recent.csv  : Train 2023-09..2023-12
    -> 4m_early.csv   : Train 2023-03..2023-06
    Ba file sau sinh TU temporal_default.csv: Val/Test giu nguyen tung dong, mau Train ngoai cua so -> split = "drop"
    (code huan luyen chi dung split == "train"). Khong ghi de file da co neu noi dung khac (bao loi).
    In va luu Bang 0: reports/results/tables/T0_data_sizes.csv
  python -m scripts.benchmark.build_fixed_eval_splits --legacy --sets A B C   # ten cu fixed_eval_train_* (tu samples)
"""
from __future__ import annotations

import argparse
import shutil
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


# ------------------------------------------------------------------ cua so moi (ten thong nhat)
WINDOW_SPLITS = [
    ("6m_recent", "2023-07", "2023-12"),
    ("4m_recent", "2023-09", "2023-12"),
    ("4m_early", "2023-03", "2023-06"),
]
ALIAS_10M = ("10m_full", "temporal_default")       # 10m_full.csv = ban sao tung byte cua temporal_default.csv


def make_window_split(base: pd.DataFrame, train_start: str, train_end: str, name: str) -> pd.DataFrame:
    """Tu temporal_default: giu nguyen Val/Test; Train chi giu t* trong [train_start, train_end], con lai -> drop."""
    out = base[["sample_id", "group_id", "t_star_month", "split"]].copy()
    m = out["t_star_month"].astype(str)
    in_win = (m >= train_start) & (m <= train_end)
    out.loc[(out["split"] == "train") & ~in_win, "split"] = "drop"
    verify_window_split(out, base, train_start, train_end, name)
    return out


def verify_window_split(df: pd.DataFrame, base: pd.DataFrame, train_start: str, train_end: str, name: str) -> None:
    """Val/Test trung temporal_default (tap sample_id), Train nam trong cua so, khong tach group_id."""
    for sp in ("val", "test"):
        a = set(df.loc[df["split"] == sp, "sample_id"].astype(str))
        b = set(base.loc[base["split"] == sp, "sample_id"].astype(str))
        assert a == b, f"{name}: tap {sp} khac temporal_default ({len(a ^ b)} mau lech)"
    assert len(df) == len(base) and set(df["sample_id"]) == set(base["sample_id"]), f"{name}: thieu/thua sample_id"
    tr = df.loc[df["split"] == "train", "t_star_month"].astype(str)
    assert len(tr) > 0, f"{name}: Train rong"
    assert ((tr >= train_start) & (tr <= train_end)).all(), f"{name}: co mau Train ngoai cua so"
    assert set(df["split"]) <= {"train", "val", "test", "drop"}, f"{name}: gia tri split la"
    n_sp = df.groupby("group_id")["split"].nunique()
    assert (n_sp == 1).all(), f"{name}: {int((n_sp > 1).sum())} group_id bi tach qua nhieu tap"


def _write_new_csv(df: pd.DataFrame, path: Path, force: bool = False) -> str:
    """Chi THEM file moi; file da co: giong het -> bo qua, khac -> bao loi (tru khi --force)."""
    data = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() == data:
            return "unchanged"
        if not force:
            raise FileExistsError(f"{path} da ton tai voi noi dung khac; khong ghi de (dung --force neu chac chan)")
    path.write_bytes(data)
    return "written"


def build_windows_for_set(set_name: str, split_root: Path, force: bool = False) -> pd.DataFrame:
    set_dir = split_root / f"set_{set_name}"
    base_p = set_dir / f"{ALIAS_10M[1]}.csv"
    base = pd.read_csv(base_p, dtype={"sample_id": str})
    rows = []

    alias_p = set_dir / f"{ALIAS_10M[0]}.csv"
    if alias_p.exists():
        if alias_p.read_bytes() != base_p.read_bytes():
            raise FileExistsError(f"{alias_p} khac temporal_default.csv; khong ghi de")
        status = "unchanged"
    else:
        shutil.copyfile(base_p, alias_p)
        status = "copied"
    assert alias_p.read_bytes() == base_p.read_bytes()
    rows.append({"set": set_name, "window": "10m_full", "status": status, "path": alias_p})

    for name, t_start, t_end in WINDOW_SPLITS:
        df = make_window_split(base, t_start, t_end, name)
        p = set_dir / f"{name}.csv"
        status = _write_new_csv(df, p, force=force)
        back = pd.read_csv(p, dtype={"sample_id": str})
        verify_window_split(back, base, t_start, t_end, name)       # kiem tra lai file tren dia
        rows.append({"set": set_name, "window": name, "status": status, "path": p})
    for r in rows:
        r["path"] = str(Path(r["path"]).relative_to(ROOT)).replace("\\", "/") if Path(r["path"]).is_relative_to(ROOT) else str(r["path"])
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["A", "B", "C"], choices=list(SETS))
    ap.add_argument("--out-dir", default=str(ROOT / "data/processed/splits"))
    ap.add_argument("--legacy", action="store_true", help="sinh ten cu fixed_eval_train_* tu samples (hanh vi truoc)")
    ap.add_argument("--force", action="store_true", help="cho phep ghi de file cua so moi neu noi dung khac")
    ap.add_argument("--report", default=None)
    ap.add_argument("--t0", default=str(ROOT / "reports/results/tables/T0_data_sizes.csv"))
    a = ap.parse_args(argv)
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    out_dir = Path(a.out_dir)
    if a.legacy:
        rep = pd.concat([build_for_set(s, out_dir) for s in a.sets], ignore_index=True)
        rep_p = Path(a.report or ROOT / "reports/benchmark_daas/fixed_eval_splits_summary.csv")
        rep_p.parent.mkdir(parents=True, exist_ok=True)
        rep.to_csv(rep_p, index=False)
        print(rep.to_string(index=False))
        return

    rep = pd.concat([build_windows_for_set(s, out_dir, force=a.force) for s in a.sets], ignore_index=True)
    print(rep.to_string(index=False))
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        rep.to_csv(a.report, index=False)

    from src.analysis.experiment_plan import build_t0_data_sizes  # noqa: E402
    t0 = build_t0_data_sizes(out_dir.parents[2] if out_dir.name == "splits" else ROOT)
    Path(a.t0).parent.mkdir(parents=True, exist_ok=True)
    t0.to_csv(a.t0, index=False)
    print("\nBang 0 - quy mo du lieu (Tong / P) ->", a.t0)
    print(t0.to_string(index=False))


if __name__ == "__main__":
    main()
