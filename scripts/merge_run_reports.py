"""Gop ket qua chay o nhieu noi (local + Kaggle) vao MOT thu muc bao cao, khong ghi de mat dong.

    python scripts/merge_run_reports.py --inputs reports/runs_local reports/runs_kaggle --out reports/runs_all

- File .csv cung ten (vd fusion/fusion_A_10m_full.csv, results/run_log.csv) -> noi dong lai,
  bo trung theo khoa lan chay (neu co du cot khoa), giu dong cua thu muc dung SAU trong --inputs.
- File khac (preds/*.parquet, ...) -> chep sang; trung ten va khac noi dung thi bao loi, khong ghi de.
- Chi doc thu muc dau vao; chi ghi vao --out (phai chua ton tai hoac rong).
"""
from __future__ import annotations

import argparse
import filecmp
import shutil
from pathlib import Path

import pandas as pd

KEY = ["set", "cutoff", "split_mode", "view_combination", "loss", "pn_weight", "c", "seed",
       "prior_mode", "feature_config", "v3_tag", "v3_drop_truncated", "v3_drop_popularity"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} da co du lieu, chon thu muc khac")
    out.mkdir(parents=True, exist_ok=True)

    csvs: dict[Path, list[pd.DataFrame]] = {}
    n_copy = 0
    for root in map(Path, a.inputs):
        for f in sorted(p for p in root.rglob("*") if p.is_file()):
            rel = f.relative_to(root)
            if f.suffix.lower() == ".csv":
                df = pd.read_csv(f, dtype=str, keep_default_na=False)
                df["_src"] = str(root)
                csvs.setdefault(rel, []).append(df)
            else:
                dst = out / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    if not filecmp.cmp(f, dst, shallow=False):
                        raise SystemExit(f"Trung ten khac noi dung: {rel}")
                    continue
                shutil.copy2(f, dst)
                n_copy += 1

    for rel, parts in csvs.items():
        df = pd.concat(parts, ignore_index=True)
        key = [k for k in KEY if k in df.columns]
        n0 = len(df)
        if len(key) >= 6:                                  # file ket qua: bo trung theo khoa
            df = df.drop_duplicates(subset=key, keep="last")
        else:                                              # file khac (log, meta): bo dong trung hoan toan
            df = df.drop_duplicates(subset=[c for c in df.columns if c != "_src"], keep="last")
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        df.drop(columns="_src").to_csv(dst, index=False)
        print(f"{rel}: {n0} -> {len(df)} dong ({len(parts)} nguon)")
    print(f"chep {n_copy} file khac CSV -> {out}")


if __name__ == "__main__":
    main()
