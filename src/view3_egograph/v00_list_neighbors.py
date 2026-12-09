#!/usr/bin/env python3
"""
V3-00a - Liet ke doi tac can thu lich su (da ap K doi tac / vi tam TRUOC khi gom), va uoc luong chi phi API.

Dau vao : load_benchmark(set) cho cac bo --sets (mac dinh A,B,C)
Dau ra  : data/interim/view3/neighbors_k<K>.csv   address, n_centers, t_max, t_star_list (JSON, giay)
          reports/view3/v00_neighbors_estimate_k<K>.csv
Ghi chu : t* cua mot doi tac = t* cua cac vi tam co doi tac do; thu 1 lan, cat theo t* luc dung do thi.
Chay    : python -m scripts.run --name view3_list_neighbors --outputs reports/view3/v00_neighbors_estimate_k64.csv
              -- src.view3_egograph.v00_list_neighbors --sets A,B,C --k 64 --rate 4
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.view3_egograph.common import center_rows, select_top_k  # noqa: E402


def collect(sets: list[str], k: int, loader=None) -> tuple[pd.DataFrame, list[dict]]:
    if loader is None:
        from src.benchmark.dataset_loader import load_benchmark as loader
    tstars: dict[str, set[int]] = defaultdict(set)
    per_set = []
    for s in sets:
        bd = loader(s)
        n_c, n_nb, uniq = 0, [], set()
        for row, ev in bd.iter_accounts(None):
            t = int(row["t_star_ts"])
            nb = select_top_k(center_rows(ev, str(row["address"])), k)
            n_c += 1
            n_nb.append(len(nb))
            for a in nb:
                tstars[a].add(t)
                uniq.add(a)
        sr = pd.Series(n_nb) if n_nb else pd.Series([0])
        per_set.append({"set": s, "centers": n_c, "unique_neighbors": len(uniq), "median_per_center": float(sr.median()),
                        "p90_per_center": float(sr.quantile(0.9)), "zero_neighbor_centers": int((sr == 0).sum())})
    rows = [{"address": a, "n_centers": len(ts), "t_max": max(ts), "t_star_list": json.dumps(sorted(ts))}
            for a, ts in tstars.items()]
    df = pd.DataFrame(rows, columns=["address", "n_centers", "t_max", "t_star_list"])
    return df.sort_values(["n_centers", "address"], ascending=[False, True]).reset_index(drop=True), per_set


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="A,B,C")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--rate", type=float, default=4.0, help="so lan goi API / giay cua goi Etherscan (de uoc luong)")
    ap.add_argument("--out-dir", default=str(ROOT / "data/interim/view3"))
    ap.add_argument("--report-dir", default=str(ROOT / "reports/view3"))
    a = ap.parse_args(argv)
    sets = [x.strip() for x in a.sets.split(",") if x.strip()]
    df, per_set = collect(sets, a.k)
    out, rep = Path(a.out_dir), Path(a.report_dir)
    out.mkdir(parents=True, exist_ok=True); rep.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"neighbors_k{a.k}.csv", index=False)
    n = len(df)
    calls = 3 * n + -(-n // 5)                       # 3 loai giao dich + getcontractcreation (5 dia chi/lan)
    est = pd.DataFrame(per_set + [{"set": "UNION", "unique_neighbors": n, "est_calls_min": calls,
                                   "est_hours_at_rate": round(calls / max(a.rate, 1e-9) / 3600, 2), "rate": a.rate}])
    est.to_csv(rep / f"v00_neighbors_estimate_k{a.k}.csv", index=False)
    print(est.to_string(index=False))
    print("Luu y: chua tinh lan goi bo sung cho hub (chunk theo nhom t*, lay first_ts) va lan doi t*->block (co cache).")


if __name__ == "__main__":
    main()
