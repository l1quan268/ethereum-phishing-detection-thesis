"""Gop lich su hub thu lai (max-records 10000) vao kho chinh cua View 3.

Chay tu goc repo, SAU KHI da sao luu data/raw/view3_neighbors:
    python scripts/merge_hub_recollect.py --main data/raw/view3_neighbors --new data/raw/view3_neighbors_hub10k

- Chi thay cac dia chi co status == "ok" trong kho moi; dia chi loi giu ban cu.
- Ghi de file parquet cua dia chi do trong kho chinh, thay dong tuong ung trong manifest.csv.
- --dry-run: chi in thong ke, khong ghi gi.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


def addr_path(root: Path, addr: str) -> Path:          # giong src/view3_egograph/neighbor_store.addr_path
    a = addr.lower()
    return Path(root) / a[2:4] / f"{a}.parquet"


def as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(["true", "1"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="data/raw/view3_neighbors")
    ap.add_argument("--new", default="data/raw/view3_neighbors_hub10k")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    main_root, new_root = Path(a.main), Path(a.new)

    m_old = pd.read_csv(main_root / "manifest.csv", dtype={"address": str})
    m_new = pd.read_csv(new_root / "manifest.csv", dtype={"address": str})
    m_old["address"] = m_old["address"].str.lower()
    m_new["address"] = m_new["address"].str.lower()

    # moi dia chi giu dong cuoi cung (chay tiep co the ghi them dong)
    m_old = m_old.drop_duplicates("address", keep="last")
    m_new = m_new.drop_duplicates("address", keep="last")
    ok_new = m_new[m_new["status"] == "ok"].copy()
    ok_new = ok_new[[addr_path(new_root, x).exists() for x in ok_new["address"]]]

    before = m_old[m_old["address"].isin(ok_new["address"])]
    print(f"kho chinh: {len(m_old)} dia chi | kho moi: {len(m_new)} (ok co file: {len(ok_new)}, "
          f"loi: {(m_new['status'] != 'ok').sum()})")
    print(f"truoc gop (cac dia chi duoc thay): truncated {as_bool(before['truncated']).sum()} | "
          f"tong t* khong phu {pd.to_numeric(before['n_uncovered_tstar'], errors='coerce').fillna(0).sum():.0f}")
    print(f"sau gop  (cac dia chi duoc thay): truncated {as_bool(ok_new['truncated']).sum()} | "
          f"tong t* khong phu {pd.to_numeric(ok_new['n_uncovered_tstar'], errors='coerce').fillna(0).sum():.0f}")
    if a.dry_run:
        print("[dry-run] khong ghi gi.")
        return

    for addr in ok_new["address"]:
        dst = addr_path(main_root, addr)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(addr_path(new_root, addr), dst)

    cols = list(m_old.columns)
    merged = pd.concat([m_old[~m_old["address"].isin(ok_new["address"])], ok_new.reindex(columns=cols)],
                       ignore_index=True)
    merged.to_csv(main_root / "manifest.csv", index=False)
    print(f"da gop {len(ok_new)} dia chi -> {main_root / 'manifest.csv'} ({len(merged)} dong)")


if __name__ == "__main__":
    main()
