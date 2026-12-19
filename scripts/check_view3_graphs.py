"""Kiem tra nhanh do thi View 3 (chi doc). Chay tu goc repo:
    python scripts/check_view3_graphs.py            (mac dinh B_k64, bo A,B,C)
    python scripts/check_view3_graphs.py --tag B_k64 --sets A,B,C
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="B_k64")
    ap.add_argument("--sets", default="A,B,C")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 160)

    for s in a.sets.split(","):
        d = Path("data/processed/view3") / a.tag / f"set_{s}"
        print(f"\n================ SET {s} ({d}) ================")
        z = np.load(d / "view3_graphs.npz", allow_pickle=False)
        print("[npz] keys / shape / dtype:")
        for k in z.files:
            v = z[k]
            print(f"   {k:<16} {str(v.shape):<18} {v.dtype}")

        idx = pd.read_csv(d / "view3_index.csv")
        lab = pd.read_csv(f"data/interim/benchmark_daas/samples_{s}.csv",
                          usecols=["sample_id", "y_true", "t_star_month"])
        m = idx.merge(lab, on="sample_id", how="left")
        print(f"[index] {len(idx)} dong | thieu nhan sau merge: {m['y_true'].isna().sum()} | "
              f"sample_id trung: {idx['sample_id'].duplicated().sum()}")

        m["empty"] = m["n_neighbors"].eq(0)
        m["trunc_share"] = m["n_trunc"] / m["n_neighbors"].clip(lower=1)
        m["has_nn"] = m["n_nn_edges"].gt(0)
        g = m.groupby("y_true")
        print("[theo nhan] trung vi:")
        print(g[["n_neighbors", "n_nn_edges", "n_trunc", "trunc_share"]].median().round(3).to_string())
        print("[theo nhan] trung binh / ti le:")
        print(g[["n_neighbors", "empty", "has_nn", "trunc_share"]].mean().round(3).to_string())
        print("[theo nhan] phan vi n_neighbors (p10/p50/p90):")
        print(g["n_neighbors"].quantile([0.1, 0.5, 0.9]).unstack().round(1).to_string())
        print("[theo thang t*] ti le do thi rong & trunc_share trung binh:")
        print(m.groupby("t_star_month")[["empty", "trunc_share"]].mean().round(3).T.to_string())


if __name__ == "__main__":
    main()
