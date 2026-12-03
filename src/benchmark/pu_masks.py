"""
Controlled PU masks dung chung cho View 1 / 2 / 3.

Y tuong: tap Train goc gom P (nhan that 1) va BE (nhan tham chieu 0). Voi muc giu nhan c:
  - giu nhan  round(c * so P train)  P  -> s_observed = 1   (pu_role = labeled_P)
  - phan P con lai bi AN nhan         -> s_observed = 0   (pu_role = unlabeled)
  - moi BE                            -> s_observed = 0   (pu_role = unlabeled)
  => U = BE + P bi an.  Val/Test KHONG bi an (pu_role = eval, s_observed rong), tru khi --mask-val.

Tinh chat:
  - Chon P giu nhan theo thu tu hash(seed, sample_id): tat dinh, khong phu thuoc thu tu dong,
    LONG NHAU giua cac muc c (25% c 50% c 100%) va nhat quan giua set A/B/C (cung sample_id P).
  - File model duoc doc (pu_masks.csv) KHONG co y_true. Nhan tham chieu nam rieng trong
    eval_labels.csv, chi dung de danh gia.
  - c = 1.0: khong P nao bi an -> U chi gom BE (moc doi chung day du nhan, khong phai PU thuc su).

Dau ra (moi set):
  data/processed/pu_masks/set_{X}/pu_masks.csv      sample_id, group_id, split, label_rate, seed, pu_role, s_observed
  data/processed/pu_masks/set_{X}/eval_labels.csv   sample_id, group_id, split, y_true, age_bucket  (CHI de danh gia)
  data/processed/pu_masks/set_{X}/mask_summary.csv  so luong + pi_U that (ty le P trong U)
  reports/benchmark_daas/pu_mask_summary.csv        tong hop cac set (commit duoc)

Chay:
  python -m src.benchmark.pu_masks                      # A,B,C; c = 1, 0.5, 0.25; seed 0,1,2
  python -m src.benchmark.pu_masks --seeds 0 1 2 3 4    # them seed
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.benchmark.dataset_loader import (SETS, SPLITS, BenchmarkPaths,  # noqa: E402
                                          load_reference_labels)

DEFAULT_RATES = (1.0, 0.5, 0.25)
DEFAULT_SEEDS = (0, 1, 2)
MASK_COLUMNS = ["sample_id", "group_id", "split", "label_rate", "seed", "pu_role", "s_observed"]
OUT_DIR = "data/processed/pu_masks"
REPORT = "reports/benchmark_daas/pu_mask_summary.csv"


def rank_key(seed: int, sample_id: str) -> str:
    return hashlib.sha256(f"pu|{int(seed)}|{sample_id}".encode()).hexdigest()


def n_keep(rate: float, n: int) -> int:
    return int(np.floor(rate * n + 0.5))


def make_pu_masks(labels: pd.DataFrame, rates: Sequence[float] = DEFAULT_RATES,
                  seeds: Sequence[int] = DEFAULT_SEEDS, mask_val: bool = False) -> pd.DataFrame:
    """labels: sample_id, group_id, split, y_true. Tra ve bang mask dang dai (khong co y_true)."""
    need = {"sample_id", "group_id", "split", "y_true"}
    if need - set(labels.columns):
        raise ValueError(f"labels thieu cot {need - set(labels.columns)}")
    if labels["sample_id"].duplicated().any():
        raise ValueError("sample_id bi trung")
    for r in rates:
        if not 0 < float(r) <= 1:
            raise ValueError(f"label_rate phai trong (0, 1]: {r}")
    mask_splits = ["train", "val"] if mask_val else ["train"]
    base = labels[["sample_id", "group_id", "split", "y_true"]].reset_index(drop=True)
    out = []
    for seed in seeds:
        order = base["sample_id"].map(lambda x: rank_key(seed, x))
        for rate in rates:
            s = pd.Series(pd.NA, index=base.index, dtype="Int8")
            role = pd.Series("eval", index=base.index, dtype=object)
            for sp in mask_splits:
                in_sp = base["split"] == sp
                role.loc[in_sp] = "unlabeled"
                s.loc[in_sp] = 0
                p_idx = base.index[in_sp & (base["y_true"] == 1)]
                keep = order[p_idx].sort_values(kind="mergesort").index[:n_keep(float(rate), len(p_idx))]
                role.loc[keep] = "labeled_P"
                s.loc[keep] = 1
            out.append(pd.DataFrame({"sample_id": base["sample_id"], "group_id": base["group_id"],
                                     "split": base["split"], "label_rate": float(rate), "seed": int(seed),
                                     "pu_role": role, "s_observed": s}))
    return pd.concat(out, ignore_index=True)[MASK_COLUMNS]


def summarize_masks(masks: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    m = masks.merge(labels[["sample_id", "y_true"]], on="sample_id", how="left", validate="many_to_one")
    rows = []
    for (rate, seed, sp), g in m.groupby(["label_rate", "seed", "split"], sort=True):
        lab = g["pu_role"] == "labeled_P"
        unl = g["pu_role"] == "unlabeled"
        hidden = unl & (g["y_true"] == 1)
        n_unl = int(unl.sum())
        n_p = int((g["y_true"] == 1).sum())
        rows.append({"label_rate": rate, "seed": seed, "split": sp, "n_samples": len(g),
                     "n_p_true": n_p, "n_be": int((g["y_true"] == 0).sum()),
                     "n_labeled_p": int(lab.sum()), "n_hidden_p": int(hidden.sum()), "n_unlabeled": n_unl,
                     "pi_U": round(int(hidden.sum()) / n_unl, 6) if n_unl else None,
                     "c_effective": round(int(lab.sum()) / n_p, 6) if (n_p and (lab | unl).any()) else None,
                     "masked": bool((lab | unl).any())})
    return pd.DataFrame(rows)


def check_masks(masks: pd.DataFrame, labels: pd.DataFrame, mask_val: bool = False) -> list:
    """Kiem tra bat bien; tra ve danh sach loi (rong = dat)."""
    err = []
    if "y_true" in masks.columns or "label_ref" in masks.columns:
        err.append("mask chua nhan tham chieu")
    m = masks.merge(labels[["sample_id", "y_true", "split"]], on="sample_id", how="left",
                    suffixes=("", "_ref"), validate="many_to_one")
    if m["y_true"].isna().any():
        err.append("mask co sample_id khong co trong labels")
    if (m["split"] != m["split_ref"]).any():
        err.append("split trong mask khac samples")
    masked_splits = ["train", "val"] if mask_val else ["train"]
    ev = ~m["split"].isin(masked_splits)
    if (m.loc[ev, "pu_role"] != "eval").any() or m.loc[ev, "s_observed"].notna().any():
        err.append("val/test bi an nhan")
    tr = ~ev
    if (m.loc[tr & (m["y_true"] == 0), "s_observed"] != 0).any():
        err.append("BE co s_observed khac 0")
    if (m.loc[m["s_observed"] == 1, "y_true"] != 1).any():
        err.append("mau duoc gan nhan khong phai P")
    for (rate, seed), g in m[tr].groupby(["label_rate", "seed"]):
        for sp, gs in g.groupby("split"):
            n_p = int((gs["y_true"] == 1).sum())
            if int((gs["s_observed"] == 1).sum()) != n_keep(float(rate), n_p):
                err.append(f"so P giu nhan sai (c={rate}, seed={seed}, {sp})")
    # long nhau giua cac muc c
    for seed, g in m[m["s_observed"] == 1].groupby("seed"):
        rates = sorted(g["label_rate"].unique())
        for lo, hi in zip(rates, rates[1:]):
            a = set(g.loc[g["label_rate"] == lo, "sample_id"])
            b = set(g.loc[g["label_rate"] == hi, "sample_id"])
            if not a <= b:
                err.append(f"mask khong long nhau seed={seed}: c={lo} khong nam trong c={hi}")
    return err


def build_and_save(set_name: str, rates: Sequence[float] = DEFAULT_RATES, seeds: Sequence[int] = DEFAULT_SEEDS,
                   mask_val: bool = False, paths: Optional[BenchmarkPaths] = None, out_dir: str = OUT_DIR,
                   verify: bool = True) -> pd.DataFrame:
    paths = paths or BenchmarkPaths()
    labels = load_reference_labels(set_name, paths, verify)
    masks = make_pu_masks(labels, rates, seeds, mask_val)
    errors = check_masks(masks, labels, mask_val)
    if errors:
        raise RuntimeError(f"PU mask set {set_name} sai: {errors}")
    d = Path(paths.root) / out_dir / f"set_{set_name}"
    d.mkdir(parents=True, exist_ok=True)
    masks.to_csv(d / "pu_masks.csv", index=False)
    labels[["sample_id", "group_id", "split", "y_true", "age_bucket"]].to_csv(d / "eval_labels.csv", index=False)
    summ = summarize_masks(masks, labels)
    summ.insert(0, "set", set_name)
    summ["mask_val"] = mask_val
    summ.to_csv(d / "mask_summary.csv", index=False)
    return summ


def load_pu_view(set_name: str, label_rate: float, seed: int, paths: Optional[BenchmarkPaths] = None,
                 out_dir: str = OUT_DIR) -> pd.DataFrame:
    """Phan model PU duoc phep doc: sample_id, split, pu_role, s_observed. Khong co y_true."""
    paths = paths or BenchmarkPaths()
    f = Path(paths.root) / out_dir / f"set_{set_name}" / "pu_masks.csv"
    m = pd.read_csv(f, dtype={"s_observed": "Int8"})
    m = m[np.isclose(m["label_rate"], float(label_rate)) & (m["seed"] == int(seed))]
    if m.empty:
        raise ValueError(f"khong co mask c={label_rate}, seed={seed} cho set {set_name}")
    return m[["sample_id", "group_id", "split", "pu_role", "s_observed"]].reset_index(drop=True)


def load_eval_labels(set_name: str, paths: Optional[BenchmarkPaths] = None, out_dir: str = OUT_DIR) -> pd.DataFrame:
    """Nhan tham chieu - CHI dung khi danh gia."""
    paths = paths or BenchmarkPaths()
    return pd.read_csv(Path(paths.root) / out_dir / f"set_{set_name}" / "eval_labels.csv")


def main(argv: Optional[Iterable[str]] = None) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--rates", nargs="+", type=float, default=list(DEFAULT_RATES))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    ap.add_argument("--mask-val", action="store_true", help="an nhan ca P trong val (bien the chon mo hinh kieu PU)")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--report", default=REPORT)
    a = ap.parse_args(argv)
    paths = BenchmarkPaths()
    allsum = []
    for s in a.sets:
        summ = build_and_save(s, a.rates, a.seeds, a.mask_val, paths, a.out_dir)
        allsum.append(summ)
        tr = summ[(summ["split"] == "train") & (summ["seed"] == a.seeds[0])]
        print(f"\n-- Set {s} (seed {a.seeds[0]}, train) --")
        print(tr[["label_rate", "n_p_true", "n_be", "n_labeled_p", "n_hidden_p", "n_unlabeled", "pi_U"]]
              .to_string(index=False))
    rep = pd.concat(allsum, ignore_index=True)
    r = Path(paths.root) / a.report
    r.parent.mkdir(parents=True, exist_ok=True)
    rep.to_csv(r, index=False)
    print(f"\n-> {Path(paths.root) / a.out_dir}/set_X/pu_masks.csv | {r}")
    print(f"[OK] PU masks: {len(a.sets)} set x {len(a.rates)} muc c x {len(a.seeds)} seed; kiem tra bat bien dat")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
