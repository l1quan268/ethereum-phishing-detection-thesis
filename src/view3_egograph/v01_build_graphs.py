#!/usr/bin/env python3
"""
V3-01 - Dung ego-graph 1-hop cho moi vi tam (1 lan / bo; KHONG phu thuoc cach chia).

Dau vao : load_benchmark(set)  (events da cat t*, Set B da bo PS)
          data/raw/view3_neighbors/ (lich su doi tac, tu v00_collect_neighbors.py)  - chi can cho --level B
Dau ra  : data/processed/view3/<level>_k<K>/set_<X>/view3_graphs.npz   (mang phang + con tro, xem common.pack_graphs)
          data/processed/view3/<level>_k<K>/set_<X>/view3_index.csv    sample_id, split (goc), n_neighbors, n_nn_edges, n_trunc
          reports/view3/v01_<level>_k<K>_<X>.csv                       thong ke theo split (va theo nhan, chi de bao cao)
Muc     : B (chinh) = lich su doi tac + canh giua doi tac; A (ablation) = chi canh tam-doi tac, khong lich su.
Chuan hoa (fit tren train) lam o dataset.py luc nap -> do thi dung chung cho moi file chia.
Chay    : python -m scripts.run --name view3_graphs_A --outputs reports/view3/v01_B_k64_A.csv
              -- src.view3_egograph.v01_build_graphs --set A --level B --k 64
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.view3_egograph.common import build_graph, pack_graphs  # noqa: E402
from src.view3_egograph.neighbor_store import NeighborStore  # noqa: E402


def build_set(bd, k: int, level: str, store: NeighborStore | None, log_every: int = 1000):
    graphs, idx = [], []
    t0 = time.time()
    get_hist = store.history if (store is not None and level == "B") else None
    get_meta = store.meta if store is not None else None
    n = len(bd.samples)
    for i, (row, ev) in enumerate(bd.iter_accounts(None), 1):
        g = build_graph(ev, str(row["address"]), int(row["t_star_ts"]), k, get_hist, get_meta, level)
        graphs.append(g)
        idx.append({"sample_id": str(row["sample_id"]), "split": row["split"], "n_neighbors": g["n_neighbors"],
                    "n_nn_edges": g["n_nn_edges"], "n_trunc": g["n_trunc"],
                    "n_missing_hist": int((g["x"][1:, 1] == 0).sum()) if level == "B" else 0})
        if i % log_every == 0:
            print(f"  {i}/{n} ({time.time() - t0:.0f}s)", flush=True)
    idx = pd.DataFrame(idx)
    return pack_graphs(graphs, idx["sample_id"].tolist()), idx


def report(idx: pd.DataFrame, labels: pd.DataFrame | None) -> pd.DataFrame:
    df = idx.copy()
    if labels is not None:
        df = df.merge(labels[["sample_id", "y_true"]], on="sample_id", how="left")
        df["label"] = df["y_true"].map({1: "P", 0: "BE"}).fillna("na")
    else:
        df["label"] = "all"
    rows = []
    for (sp, lb), g in df.groupby(["split", "label"]):
        nn = g["n_neighbors"]
        rows.append({"split": sp, "label": lb, "n": len(g), "zero_neighbors": int((nn == 0).sum()),
                     "nb_median": float(nn.median()), "nb_p90": float(nn.quantile(0.9)),
                     "nb_le2_pct": round(100 * float((nn <= 2).mean()), 1),
                     "nn_edges_mean": round(float(g["n_nn_edges"].mean()), 2),
                     "trunc_neighbors_mean": round(float(g["n_trunc"].mean()), 2),
                     "missing_hist_neighbors_mean": round(float(g["n_missing_hist"].mean()), 2)})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="A", choices=["A", "B", "C"])
    ap.add_argument("--level", default="B", choices=["A", "B"])
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--neighbor-root", default=str(ROOT / "data/raw/view3_neighbors"))
    ap.add_argument("--out-dir", default=str(ROOT / "data/processed/view3"))
    ap.add_argument("--report-dir", default=str(ROOT / "reports/view3"))
    a = ap.parse_args(argv)

    from src.benchmark.dataset_loader import load_benchmark
    bd = load_benchmark(a.set)
    store = NeighborStore(Path(a.neighbor_root)) if Path(a.neighbor_root).exists() else None
    if a.level == "B" and store is None:
        raise SystemExit(f"--level B can lich su doi tac tai {a.neighbor_root} (chay v00_collect_neighbors truoc)")
    print(f"bo {a.set} | level {a.level} | K={a.k} | {len(bd.samples)} vi tam")
    packed, idx = build_set(bd, a.k, a.level, store)

    tag = f"{a.level}_k{a.k}"
    out = Path(a.out_dir) / tag / f"set_{a.set}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "view3_graphs.npz", **packed)
    idx.to_csv(out / "view3_index.csv", index=False)
    try:
        from src.benchmark.pu_masks import load_eval_labels
        labels = load_eval_labels(a.set)
    except Exception:                                              # noqa: BLE001
        labels = None
    rep = report(idx, labels)
    Path(a.report_dir).mkdir(parents=True, exist_ok=True)
    rep.to_csv(Path(a.report_dir) / f"v01_{tag}_{a.set}.csv", index=False)
    print(rep.to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
