"""Chan doan "doi tac dung chung" cua View 3 (chi doc). Chay tu goc repo:
    python scripts/diag_view3_shared_neighbors.py --sets A,B,C --split 10m_full

Cau hoi: View 3 co dang "nho" ha tang cua cac duong day (hop dong drainer, operator, vi nan nhan dung chung)
hon la hoc hanh vi? Dia chi khong phai dac trung, nhung mot doi tac xuat hien trong nhieu do thi co cung
vector dac trung -> mo hinh co the nhan ra no nhu mot ID.

Cach do: KHONG dung mo hinh. Moi vi Test duoc cham diem chi bang viec cac doi tac cua no da tung la doi tac
cua vi P hay vi BE trong Train:
    score(v) = trung binh tren doi tac a cua v: (nP(a) + 1) / (nP(a) + nBE(a) + 2)
(nP, nBE = so do thi Train cua P / BE co doi tac a). Doi tac chua gap trong Train -> 0.5.
Neu diem nay da cho PR-AUC gan bang GAT -> View 3 chu yeu dua vao doi tac dung chung.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # goc repo (file nam trong scripts/)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))                     # de import duoc src.*

import numpy as np
import pandas as pd


def average_precision(y, s) -> float:
    y, s = np.asarray(y, int), np.asarray(s, float)
    o = np.argsort(-s, kind="mergesort")
    y, s = y[o], s[o]
    tp = np.cumsum(y)
    last = np.r_[np.diff(s) != 0, True]
    prec, rec = (tp / np.arange(1, len(y) + 1))[last], (tp / max(y.sum(), 1))[last]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def roc_auc(y, s) -> float:
    y, s = np.asarray(y, int), np.asarray(s, float)
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def collect_neighbors(set_name: str, k: int) -> pd.DataFrame:
    """sample_id -> danh sach doi tac, dung dung ham chon doi tac cua v01_build_graphs."""
    from src.benchmark.dataset_loader import load_benchmark
    from src.view3_egograph.common import center_rows, select_top_k
    bd = load_benchmark(set_name, verify=True)
    rows = []
    for sp in ("train", "val", "test"):
        for r, ev in bd.iter_accounts(sp):
            center = str(r["address"]).lower()
            nb = select_top_k(center_rows(ev, center), k)
            rows.append({"sample_id": str(r["sample_id"]), "neighbors": "|".join(a.lower() for a in nb)})
    return pd.DataFrame(rows)


def score_split(nb: pd.DataFrame, split: pd.DataFrame, labels: pd.DataFrame) -> dict:
    d = nb.merge(split, on="sample_id").merge(labels, on="sample_id")
    d["nbs"] = d["neighbors"].fillna("").map(lambda s: [a for a in s.split("|") if a])
    tr = d[d["split"] == "train"]
    cP, cB = Counter(), Counter()
    for nbs, y in zip(tr["nbs"], tr["y_true"]):
        (cP if y == 1 else cB).update(set(nbs))
    te = d[d["split"] == "test"].copy()

    def score(nbs):
        if not nbs:
            return 0.5
        return float(np.mean([(cP[a] + 1) / (cP[a] + cB[a] + 2) for a in nbs]))

    te["score"] = te["nbs"].map(score)
    te["seen_any"] = te["nbs"].map(lambda n: any((cP[a] + cB[a]) > 0 for a in n))
    te["seen_share"] = te["nbs"].map(lambda n: np.mean([(cP[a] + cB[a]) > 0 for a in n]) if n else 0.0)
    te["seen_in_trainP"] = te["nbs"].map(lambda n: any(cP[a] > 0 for a in n))
    out = {"n_test": len(te), "ti_le_P": round(te["y_true"].mean(), 3),
           "PR_AUC_doi_tac_chung": round(average_precision(te["y_true"], te["score"]), 3),
           "ROC_AUC_doi_tac_chung": round(roc_auc(te["y_true"], te["score"]), 3)}
    for lab, name in ((1, "P"), (0, "BE")):
        g = te[te["y_true"] == lab]
        out[f"{name}: co >=1 doi tac da gap"] = round(g["seen_any"].mean(), 3)
        out[f"{name}: ti le doi tac da gap (tb)"] = round(g["seen_share"].mean(), 3)
        out[f"{name}: co doi tac cua P-Train"] = round(g["seen_in_trainP"].mean(), 3)
    # doi tac duoc nhieu vi P-Train dung chung nhat (chi in so luong, khong in dia chi)
    top = sorted(((cP[a], cB[a]) for a in cP), reverse=True)[:5]
    out["top5 doi tac cua P-Train (nP/nBE)"] = ", ".join(f"{p}/{b}" for p, b in top)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="A,B,C")
    ap.add_argument("--split", default="10m_full")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--cache-dir", default="reports/_diag", help="luu danh sach doi tac de chay lai nhanh")
    a = ap.parse_args(argv)
    Path(a.cache_dir).mkdir(parents=True, exist_ok=True)
    res = []
    for s in a.sets.split(","):
        cache = Path(a.cache_dir) / f"v3_neighbors_{s}_k{a.k}.csv"
        nb = pd.read_csv(cache, dtype=str) if cache.exists() else collect_neighbors(s, a.k)
        if not cache.exists():
            nb.to_csv(cache, index=False)
        sp = pd.read_csv(Path("data/processed/splits") / f"set_{s}" / f"{a.split}.csv", dtype={"sample_id": str})
        sp = sp[["sample_id", "split"]]
        lab = pd.read_csv(f"data/interim/benchmark_daas/samples_{s}.csv", usecols=["sample_id", "y_true"],
                          dtype={"sample_id": str})
        res.append({"set": s, **score_split(nb, sp, lab)})
    print(pd.DataFrame(res).set_index("set").T.to_string())


if __name__ == "__main__":
    main()
