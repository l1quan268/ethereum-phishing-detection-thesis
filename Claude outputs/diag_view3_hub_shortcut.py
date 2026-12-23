"""Chan doan loi tat "hub" cua View 3 (chi doc). Chay tu goc repo:
    python scripts/diag_view3_hub_shortcut.py --sets A,B,C --split temporal_default

Y tuong: neu chi vai so tong hop ve "doi tac la nen tang lon" (khong dung GNN) da cho PR-AUC ~ GAT,
thi GAT dang dua chu yeu vao tin hieu do. Mo hinh: Logistic Regression (numpy, khong can sklearn), fit tren Train, cham tren Test.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# ---- thay sklearn (chi can numpy): LR co L2, AP va ROC-AUC
def _fit_lr(X, y, l2=1.0, iters=3000, lr=0.1):
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (X - mu) / sd
    w, b, n = np.zeros(Z.shape[1]), 0.0, len(y)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        w -= lr * (Z.T @ g / n + l2 * w / n)
        b -= lr * g.mean()
    return lambda Xn: 1.0 / (1.0 + np.exp(-(((Xn - mu) / sd) @ w + b)))


def average_precision_score(y, s):
    y, s = np.asarray(y, int), np.asarray(s, float)
    o = np.argsort(-s, kind="mergesort")
    y, s = y[o], s[o]
    tp = np.cumsum(y)
    last = np.r_[np.diff(s) != 0, True]          # chi tinh tai diem cuoi moi nhom diem bang nhau
    prec, rec = (tp / np.arange(1, len(y) + 1))[last], (tp / max(y.sum(), 1))[last]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def roc_auc_score(y, s):
    y, s = np.asarray(y, int), np.asarray(s, float)
    r = pd.Series(s).rank().to_numpy()            # hang trung binh khi bang nhau
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

# chi so cot trong NODE_FEATS (src/view3_egograph/common.py)
COL = {"log_age_days": 2, "log_n_tx": 3, "log_deg_in": 4, "log_deg_out": 5, "log_val_in_eth": 6,
       "log_val_out_eth": 7, "share_erc20": 8, "share_internal": 9, "log_active_days": 10,
       "is_contract": 12, "truncated": 13}
HUB = ["log_n_tx", "log_deg_in", "log_deg_out", "log_val_in_eth", "log_val_out_eth", "log_active_days"]


def graph_stats(z) -> pd.DataFrame:
    x, ptr = z["x"], z["node_ptr"]
    rows = []
    for i in range(len(ptr) - 1):
        nb = x[ptr[i] + 1:ptr[i + 1]]                     # bo nut tam (vi tri 0)
        r = {"sample_id": str(z["sample_id"][i]), "n_nb": np.log1p(len(nb))}
        for name, c in COL.items():
            v = nb[:, c] if len(nb) else np.zeros(1, np.float32)
            r[f"mean_{name}"], r[f"max_{name}"] = float(v.mean()), float(v.max())
        # canh tam-doi tac: lay kenh "tat ca" (2) va is_nn = 0 de khong dem trung
        e = z["edge_attr"][z["edge_ptr"][i]:z["edge_ptr"][i + 1]]
        ch = z["edge_ch"][z["edge_ptr"][i]:z["edge_ptr"][i + 1]]
        ce = e[(ch == 2) & (e[:, 11] == 0)]
        if len(ce) == 0:
            ce = np.zeros((1, e.shape[1] if e.ndim == 2 else 12), np.float32)
        r["e_min_h_last"], r["e_max_h_first"] = float(ce[:, 3].min()), float(ce[:, 4].max())
        r["e_mean_h_last"], r["e_mean_h_first"] = float(ce[:, 3].mean()), float(ce[:, 4].mean())
        r["e_sum_eth"], r["e_max_eth"] = float(np.log1p(np.expm1(ce[:, 0]).sum())), float(ce[:, 0].max())
        r["e_sum_cnt"] = float(np.log1p(np.expm1(ce[:, 2]).sum()))
        r["e_share_out"], r["e_share_in"] = float(ce[:, 5].mean()), float(ce[:, 6].mean())
        r["e_share_internal"], r["e_share_erc20"] = float(ce[:, 8].mean()), float(ce[:, 9].mean())
        rows.append(r)
    return pd.DataFrame(rows)


def evaluate(df: pd.DataFrame, cols: list[str]) -> tuple[float, float]:
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    f = _fit_lr(tr[cols].to_numpy(float), tr["y_true"].to_numpy(float))
    p = f(te[cols].to_numpy(float))
    return average_precision_score(te["y_true"], p), roc_auc_score(te["y_true"], p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="A,B,C")
    ap.add_argument("--split", default="temporal_default")
    ap.add_argument("--tag", default="B_k64")
    a = ap.parse_args(argv)

    feats = {
        "chi n_neighbors": ["n_nb"],
        "hub (khong truncated)": [f"{s}_{h}" for h in HUB for s in ("mean", "max")],
        "hub + tuoi + hop dong": [f"{s}_{h}" for h in HUB + ["log_age_days", "is_contract"] for s in ("mean", "max")],
        "chi truncated (tham khao)": ["mean_truncated"],
        "tat ca nut (khong truncated)": None,
        "canh: chi do gan t* (h_last, h_first)": ["e_min_h_last", "e_max_h_first", "e_mean_h_last", "e_mean_h_first"],
        "canh: tien, so lan, chieu, nguon": ["e_sum_eth", "e_max_eth", "e_sum_cnt", "e_share_out", "e_share_in",
                                            "e_share_internal", "e_share_erc20"],
        "nut + canh (khong do gan)": "NODE+EDGE_NOREC",
        "nut + canh (tat ca)": "NODE+EDGE",
    }
    out = []
    for s in a.sets.split(","):
        z = np.load(Path("data/processed/view3") / a.tag / f"set_{s}" / "view3_graphs.npz")
        g = graph_stats(z)
        sp = pd.read_csv(Path("data/processed/splits") / f"set_{s}" / f"{a.split}.csv")[["sample_id", "split"]]
        lab = pd.read_csv(f"data/interim/benchmark_daas/samples_{s}.csv", usecols=["sample_id", "y_true"])
        df = g.merge(sp.astype({"sample_id": str}), on="sample_id").merge(lab.astype({"sample_id": str}), on="sample_id")
        base = df.loc[df["split"] == "test", "y_true"].mean()
        node_cols = [c for c in g.columns if c != "sample_id" and "truncated" not in c and not c.startswith("e_")]
        edge_cols = [c for c in g.columns if c.startswith("e_")]
        rec = ["e_min_h_last", "e_max_h_first", "e_mean_h_last", "e_mean_h_first"]
        special = {None: node_cols, "NODE+EDGE": node_cols + edge_cols,
                   "NODE+EDGE_NOREC": node_cols + [c for c in edge_cols if c not in rec]}
        for name, cols in feats.items():
            cols = special[cols] if (cols is None or isinstance(cols, str)) else cols
            ap_, auc = evaluate(df, cols)
            out.append({"set": s, "dac_trung": name, "PR_AUC_test": round(ap_, 3), "ROC_AUC_test": round(auc, 3),
                        "ti_le_P_test": round(base, 3)})
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
