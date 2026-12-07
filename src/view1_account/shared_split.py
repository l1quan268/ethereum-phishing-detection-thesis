"""
Random split CHUNG giua cac View (RQ1) - phia View 1. Khong sua samples_*.csv, khong sua pu_masks.csv.

File chung : data/processed/splits/set_<X>/random_seed<k>.csv   cot: sample_id, group_id, split
             data/processed/splits/set_<X>/random_split_manifest.json   (sha256 tung file, thuat toan, nguon)
Nguyen tac :
  - Neu file da ton tai -> DUNG FILE DO, chi kiem tra (khong tao lai, khong ghi de).
  - Chi tao file con thieu, bang lenh 'create' tuong minh, theo dung thuat toan random cua View 1
    (train_baselines.random_group_split: nhom sap xep, hoan vi bang default_rng(seed), giu SO NHOM moi split)
    -> trung khop split random cu cua View 1, ket qua random cu cua View 1 giu duoc.
  - Khong thay doi thuat toan chia cua partner. Lenh 'check' chi DOI CHIEU (doc) voi cach chia cua View 2
    neu import duoc module cua partner, de bao ket qua random cu nao giu duoc / phai chay lai.
  - PU mask cho split moi: src.benchmark.pu_masks.make_pu_masks tren nhan voi cot split da thay
    (cung ham hash dung chung -> moi View sinh ra mask giong het nhau).

Chay (PowerShell):
  python -m src.view1_account.shared_split check                       # chi doc, ghi bao cao vao reports/view1/protocol_sync/
  python -m src.view1_account.shared_split create --sets A B C         # CHI tao file con thieu, khong ghi de
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.benchmark.pu_masks import check_masks, make_pu_masks  # noqa: E402
from src.view1_account import protocol as PC  # noqa: E402

MASK_DIR = "data/processed/pu_masks"
REPORT_DIR = "reports/view1/protocol_sync"
SPLITS = ("train", "val", "test")
MANIFEST = "random_split_manifest.json"


class SplitError(ValueError):
    pass


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def split_path(root: Path, set_name: str, seed: int, split_dir: str = PC.SPLIT_DIR) -> Path:
    return Path(root) / split_dir / f"set_{set_name}" / f"random_seed{int(seed)}.csv"


def reference_table(root: Path, set_name: str) -> pd.DataFrame:
    """sample_id, group_id, split (temporal), y_true, age_bucket tu eval_labels.csv (chi doc)."""
    ev = pd.read_csv(Path(root) / MASK_DIR / f"set_{set_name}" / "eval_labels.csv", dtype={"sample_id": str})
    if ev.sample_id.duplicated().any():
        raise SplitError(f"set {set_name}: eval_labels co sample_id trung")
    return ev


# ------------------------------------------------------------------ thuat toan View 1 (khong doi)
def view1_random_split(ref: pd.DataFrame, seed: int) -> pd.Series:
    """Dung lai NGUYEN VAN train_baselines.random_group_split (khong sao chep) -> Series index sample_id."""
    from src.view1_account.train_baselines import random_group_split
    meta = ref[["sample_id", "group_id", "split"]].reset_index(drop=True)
    sp = random_group_split(meta, int(seed))
    return pd.Series(sp.to_numpy(), index=meta.sample_id.astype(str).to_numpy(), name="split")


def view2_random_split(ref: pd.DataFrame, seed: int, v2_index: Optional[pd.DataFrame] = None) -> Optional[pd.Series]:
    """Chi DOI CHIEU: goi ham cua partner neu import duoc (can torch). Khong sua, khong sao chep thuat toan."""
    try:
        from src.view2_sequence.v02_train_gru import random_group_split as v2_split
    except Exception:
        return None
    if v2_index is not None:
        idx = v2_index[["sample_id", "split"]].astype({"sample_id": str}).merge(
            ref[["sample_id", "group_id"]], on="sample_id", how="left", validate="one_to_one")
    else:
        idx = ref[["sample_id", "group_id", "split"]].copy()
    if idx.group_id.isna().any():
        return None
    return pd.Series(np.asarray(v2_split(idx, int(seed))), index=idx.sample_id.astype(str).to_numpy(), name="split")


# ------------------------------------------------------------------ doc / kiem tra
def read_split_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"sample_id": str, "group_id": str})
    if not {"sample_id", "split"} <= set(df.columns):
        raise SplitError(f"{path}: thieu cot sample_id/split")
    if df.sample_id.duplicated().any():
        raise SplitError(f"{path}: sample_id bi trung")
    bad = set(df.split.astype(str)) - set(SPLITS)
    if bad:
        raise SplitError(f"{path}: gia tri split khong hop le {bad}")
    return df


def check_split(split: pd.Series, ref: pd.DataFrame) -> List[str]:
    """Bat bien: dung tap sample_id cua benchmark; moi group_id chi o mot split; du ca 3 split; moi split co P va BE."""
    err = []
    ids_ref = set(ref.sample_id.astype(str))
    ids = set(split.index.astype(str))
    if ids != ids_ref:
        err.append(f"tap sample_id khac benchmark (thieu {len(ids_ref - ids)}, thua {len(ids - ids_ref)})")
        return err
    r = ref.set_index("sample_id").loc[split.index]
    g = pd.DataFrame({"group_id": r.group_id.astype(str).to_numpy(), "split": split.to_numpy()})
    multi = g.groupby("group_id").split.nunique()
    if (multi > 1).any():
        err.append(f"{int((multi > 1).sum())} group_id nam o nhieu split (ro ri nhom)")
    for sp in SPLITS:
        m = split.to_numpy() == sp
        if not m.any():
            err.append(f"split {sp} rong")
            continue
        y = r.y_true.to_numpy()[m] if "y_true" in r.columns else None
        if y is not None and (y.sum() == 0 or y.sum() == m.sum()):
            err.append(f"split {sp} chi co mot lop")
    return err


def load_shared_split(root: Path, set_name: str, seed: int, split_dir: str = PC.SPLIT_DIR,
                      ref: Optional[pd.DataFrame] = None) -> Tuple[pd.Series, Dict]:
    """-> (Series sample_id -> split, thong tin nguon). KHONG co phuong an du phong: thieu file -> loi."""
    p = split_path(root, set_name, seed, split_dir)
    if not p.exists():
        raise SplitError(f"chua co file split chung {p.as_posix()} -> chay 'python -m src.view1_account.shared_split "
                         f"check' roi 'create' neu nhom dong y")
    df = read_split_file(p)
    s = pd.Series(df.split.astype(str).to_numpy(), index=df.sample_id.astype(str).to_numpy(), name="split")
    ref = reference_table(root, set_name) if ref is None else ref
    err = check_split(s, ref)
    if err:
        raise SplitError(f"{p.as_posix()} khong hop le: {err}")
    info = {"split_mode": "random", "split_file": p.relative_to(Path(root)).as_posix()
            if p.resolve().is_relative_to(Path(root).resolve()) else p.as_posix(),
            "split_sha256": sha256(p), "split_seed": int(seed)}
    return s, info


def masks_for_split(ref: pd.DataFrame, split: pd.Series, rates: Sequence[float], seeds: Sequence[int]) -> pd.DataFrame:
    """PU mask dung split moi: cung make_pu_masks (hash(seed, sample_id), long nhau) -> giong mask cua moi View."""
    lab = ref[["sample_id", "group_id", "y_true"]].copy()
    lab["sample_id"] = lab.sample_id.astype(str)
    lab["split"] = lab.sample_id.map(split)
    if lab.split.isna().any():
        raise SplitError("split thieu sample_id cua benchmark")
    m = make_pu_masks(lab, rates=rates, seeds=seeds)
    err = check_masks(m, lab)
    if err:
        raise SplitError(f"mask theo split sai: {err}")
    return m


def observed_labels_for_split(ref: pd.DataFrame, split: pd.Series, rate: float, mask_seed: int,
                              train_ids: pd.Index) -> pd.Series:
    m = masks_for_split(ref, split, [rate], [mask_seed]).set_index("sample_id")
    s = m.loc[train_ids.astype(str)]
    if not s.pu_role.isin(["labeled_P", "unlabeled"]).all() or s.s_observed.isna().any():
        raise SplitError("mask Train theo split khong hop le")
    return s.s_observed.astype(int).set_axis(train_ids)


# ------------------------------------------------------------------ CLI
def _v2_index(root: Path, set_name: str, tag: Optional[str]) -> Optional[pd.DataFrame]:
    if not tag:
        return None
    p = Path(root) / "data/processed/view2" / tag / f"set_{set_name}" / "view2_index.csv"
    return pd.read_csv(p, dtype={"sample_id": str}) if p.exists() else None


def check_cmd(root: Path, sets, seeds, split_dir: str, v2_tag: Optional[str], report_dir: str) -> int:
    rows = []
    for s in sets:
        ref = reference_table(root, s)
        v2i = _v2_index(root, s, v2_tag)
        for k in seeds:
            p = split_path(root, s, k, split_dir)
            row = {"set": s, "seed": k, "file": p.relative_to(root).as_posix() if p.is_relative_to(root) else p.as_posix(),
                   "exists": p.exists(), "valid": None, "errors": "", "n_diff_vs_view1": None, "n_diff_vs_view2": None}
            v1 = view1_random_split(ref, k)
            v2 = view2_random_split(ref, k, v2i)
            if p.exists():
                sp = None
                try:
                    df = read_split_file(p)
                    sp = pd.Series(df.split.astype(str).to_numpy(), index=df.sample_id.to_numpy())
                    err = check_split(sp, ref)
                    row.update({"sha256": sha256(p), "valid": not err, "errors": "; ".join(err)})
                    if not err:
                        row["n_diff_vs_view1"] = int((sp.loc[v1.index] != v1).sum())
                        row["n_diff_vs_view2"] = (int((sp.loc[v2.index] != v2).sum())
                                                  if v2 is not None and set(v2.index) == set(sp.index) else None)
                except SplitError as e:
                    row.update({"valid": False, "errors": str(e)})
                cand = sp if (row.get("valid") and sp is not None) else None
            else:
                row.update({"valid": None, "errors": "chua co file"})
                cand = v1                                                 # neu tao moi: dung cach chia View 1
                row["n_diff_vs_view1"] = 0
                row["n_diff_vs_view2"] = (int((v1.loc[v2.index] != v2).sum()) if v2 is not None
                                          and set(v2.index) == set(v1.index) else None)
            if cand is not None:
                gc = pd.DataFrame({"g": ref.set_index("sample_id").loc[cand.index, "group_id"].to_numpy(),
                                   "s": cand.to_numpy()})
                for sp_name in SPLITS:
                    row[f"n_{sp_name}"] = int((cand == sp_name).sum())
                    row[f"groups_{sp_name}"] = int(gc[gc.s == sp_name].g.nunique())
            d1, d2 = row.get("n_diff_vs_view1"), row.get("n_diff_vs_view2")
            row["view1_random_results"] = ("GIU (split trung)" if d1 == 0 else
                                           ("CHAY LAI" if d1 is not None else "KHONG XAC DINH"))
            row["view2_random_results"] = ("GIU (split trung)" if d2 == 0 else
                                           ("CHAY LAI" if d2 is not None else "NOT RUN (khong import duoc View 2)"))
            rows.append(row)
    out = pd.DataFrame(rows)
    rep = Path(root) / report_dir
    rep.mkdir(parents=True, exist_ok=True)
    out.to_csv(rep / "shared_split_check.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(out[["set", "seed", "exists", "valid", "n_diff_vs_view1", "n_diff_vs_view2",
                   "view1_random_results", "view2_random_results"]].to_string(index=False))
    print(f"-> {(rep / 'shared_split_check.csv').as_posix()} (chi doc du lieu, khong tao/ghi split)")
    bad = out.valid.eq(False).any()
    return 1 if bad else 0


def create_cmd(root: Path, sets, seeds, split_dir: str) -> int:
    created, skipped = [], []
    for s in sets:
        ref = reference_table(root, s)
        d = Path(root) / split_dir / f"set_{s}"
        man_p = d / MANIFEST
        man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.exists() else {"files": {}}
        for k in seeds:
            p = split_path(root, s, k, split_dir)
            if p.exists():
                skipped.append(p.as_posix())                              # KHONG ghi de
                continue
            sp = view1_random_split(ref, k)
            err = check_split(sp, ref)
            if err:
                print(f"[CRITICAL] split View 1 set {s} seed {k} khong hop le: {err}")
                return 2
            g = ref.set_index("sample_id").loc[sp.index, "group_id"].astype(str).to_numpy()
            df = pd.DataFrame({"sample_id": sp.index, "group_id": g, "split": sp.to_numpy()}).sort_values("sample_id")
            d.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + ".tmp")
            df.to_csv(tmp, index=False)
            tmp.replace(p)
            man["files"][p.name] = {"sha256": sha256(p), "seed": int(k), "algorithm": PC.RANDOM_SPLIT_ALGORITHM,
                                    "source": "src.view1_account.train_baselines.random_group_split",
                                    "eval_labels_sha256": sha256(Path(root) / MASK_DIR / f"set_{s}" / "eval_labels.csv"),
                                    "created_utc": datetime.now(timezone.utc).isoformat(), "created_by": "view1"}
            created.append(p.as_posix())
        if any(Path(c).parent == d for c in created):
            man_p.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    for c in created:
        print(f"[OK] tao {c}")
    for c in skipped:
        print(f"[SKIP] da co, giu nguyen: {c}")
    return 0


def main(argv=None, root: Path = ROOT) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="check", choices=["check", "create"])
    ap.add_argument("--sets", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(PC.RANDOM_SEEDS))
    ap.add_argument("--split-dir", default=PC.SPLIT_DIR)
    ap.add_argument("--v2-index-tag", default="extended_dup1",
                    help="thu muc V01 de doi chieu cach chia cua View 2 (chi doc); '' de bo qua")
    ap.add_argument("--report-dir", default=REPORT_DIR)
    a = ap.parse_args(argv)
    root = Path(root)
    try:
        if a.command == "create":
            return create_cmd(root, a.sets, a.seeds, a.split_dir)
        return check_cmd(root, a.sets, a.seeds, a.split_dir, a.v2_index_tag or None, a.report_dir)
    except (SplitError, FileNotFoundError) as e:
        print(f"[CRITICAL] {e}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
