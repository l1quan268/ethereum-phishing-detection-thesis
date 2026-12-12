#!/usr/bin/env python3
"""
EDA bo sung (2a-2e) tren ca 3 bo A, B, C theo Context Sync 09/12/2026:
  2a: Ty le cum ho DaaS (gan tu profit-sharing contract / operator) theo thang t*.
  2b: method_id overlap tinh trung binh theo tung vi & theo luot goi sau khi bo top 1% vi nhieu su kien nhat.
  2c: Doi moc tham chieu sang cua so 3 thang lien truoc (sliding) va cua so Train tung kich ban.
  2d: Do drift (KS / PSI) rieng tren tap vi P (y_true == 1) so voi BE (y_true == 0).
  2e: Adversarial Validation (Train vs Test AUC) CHI dung 55 cot no_age_rec (tuyet doi khong age/rec/t_star).

Chay:
  python -m src.eda.eda_followups --sets A B C
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmark.dataset_loader import load_benchmark  # noqa: E402
from src.view1_account import spec as v1_spec  # noqa: E402
from src.view1_account.encoder import View1Inputs  # noqa: E402
from src.view1_account.v01_build_features import load_features  # noqa: E402


def _ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    vals = np.sort(np.unique(np.concatenate([a, b])))
    cdf_a = np.searchsorted(np.sort(a), vals, side="right") / len(a)
    cdf_b = np.searchsorted(np.sort(b), vals, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _psi(base: np.ndarray, curr: np.ndarray, bins: int = 10) -> float:
    base = base[~np.isnan(base)]
    curr = curr[~np.isnan(curr)]
    if len(base) < 10 or len(curr) < 10:
        return float("nan")
    qs = np.quantile(base, np.linspace(0, 1, bins + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    edges = np.unique(qs)
    if len(edges) < 3:
        return 0.0
    p = np.clip(np.histogram(base, bins=edges)[0] / len(base), 1e-4, None)
    q = np.clip(np.histogram(curr, bins=edges)[0] / len(curr), 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


def _roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(p).rank().to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


# ----------------------------------------------------------------- 2a: DaaS clusters
def run_2a_daas_families(out_dir: Path) -> pd.DataFrame:
    """Gan cum ho DaaS cho tung vi P qua profit_sharing_contracts / operators tu events.parquet."""
    raw_dir = ROOT / "data/raw/daas"
    ps_tx = set(raw_dir.joinpath("profit_sharing_transactions.log").read_text().splitlines())
    ps_contracts = set(a.lower() for a in raw_dir.joinpath("profit_sharing_contracts.log").read_text().splitlines() if a.strip())
    operators = set(a.lower() for a in raw_dir.joinpath("operator_accounts.log").read_text().splitlines() if a.strip())

    ev = pd.read_parquet(
        ROOT / "data/interim/daas_accounts/events.parquet",
        columns=["target_address", "tx_hash", "from_address", "to_address"],
    )
    ev["target_address"] = ev["target_address"].astype(str).str.lower()
    ev["from_address"] = ev["from_address"].astype(str).str.lower()
    ev["to_address"] = ev["to_address"].astype(str).str.lower()
    ps_ev = ev[ev["tx_hash"].astype(str).isin(ps_tx)].copy()

    # Lien ket moi P voi counterparty trong PS tx (uu tien operator, sau do ps_contract, sau do from_address)
    ps_ev["cp"] = np.where(ps_ev["from_address"] == ps_ev["target_address"], ps_ev["to_address"], ps_ev["from_address"])
    ps_ev["cluster_src"] = np.where(
        ps_ev["target_address"].isin(operators), ps_ev["target_address"],
        np.where(ps_ev["cp"].isin(operators), ps_ev["cp"],
                 np.where(ps_ev["cp"].isin(ps_contracts), ps_ev["cp"], ps_ev["from_address"]))
    )
    # Lay cluster xuat hien nhieu nhat cho moi P
    top_cluster = (
        ps_ev.groupby(["target_address", "cluster_src"]).size()
        .reset_index(name="cnt")
        .sort_values(["target_address", "cnt", "cluster_src"], ascending=[True, False, True])
        .drop_duplicates("target_address")
        .set_index("target_address")["cluster_src"]
        .to_dict()
    )

    samples_a = pd.read_csv(ROOT / "data/interim/benchmark_daas/samples_A.csv")
    p_df = samples_a[samples_a["y_true"] == 1][["sample_id", "address", "t_star_month"]].copy()
    p_df["addr"] = p_df["address"].astype(str).str.lower()
    p_df["raw_cluster"] = p_df["addr"].map(top_cluster).fillna("unlinked")
    p_df["role"] = np.where(p_df["addr"].isin(operators), "operator", "affiliate")

    top8 = p_df["raw_cluster"].value_counts().head(8).index.tolist()
    cluster_names = {c: f"cluster_{i+1}_{c[:8]}" for i, c in enumerate(top8)}
    p_df["cluster_group"] = p_df["raw_cluster"].map(lambda c: cluster_names.get(c, "other_clusters"))

    rows = []
    for m, g in p_df.groupby("t_star_month", sort=True):
        tot = len(g)
        vc = g["cluster_group"].value_counts()
        row = {
            "t_star_month": m,
            "n_p": tot,
            "n_operator": int((g["role"] == "operator").sum()),
            "pct_operator": round(float((g["role"] == "operator").mean()) * 100, 2),
        }
        for cname in list(cluster_names.values()) + ["other_clusters"]:
            cnt = int(vc.get(cname, 0))
            row[f"{cname}_n"] = cnt
            row[f"{cname}_pct"] = round(cnt / max(tot, 1) * 100, 2)
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "eda_2a_daas_clusters.csv", index=False)
    return out


# ----------------------------------------------------------------- 2b, 2c, 2d
def collect_per_account_data(set_name: str) -> pd.DataFrame:
    bd = load_benchmark(set_name, verify=True)
    raw_s = pd.read_csv(
        ROOT / f"data/interim/benchmark_daas/samples_{set_name}.csv",
        usecols=["sample_id", "y_true", "t_star_month"],
    )
    rows = []
    for sp in ("train", "val", "test"):
        for r, ev in bd.iter_accounts(sp):
            n_ev = len(ev)
            src = ev["source"].astype(str).str.lower()
            fr = ev["from_address"].astype(str).str.lower()
            addr = str(r["address"]).lower()
            mids = ev.loc[(src == "normal") & (fr == addr) & (ev["method_id"].astype(str) != ""), "method_id"].astype(str).tolist()
            toks = ev.loc[(src == "erc20") & (ev["token_address"].astype(str) != ""), "token_address"].astype(str).str.lower().tolist()
            rows.append({
                "sample_id": str(r["sample_id"]),
                "t_star_month": str(r["t_star_month"]),
                "n_events": n_ev,
                "share_erc20": float((src == "erc20").sum()) / max(n_ev, 1),
                "share_internal": float((src == "internal").sum()) / max(n_ev, 1),
                "mids": mids,
                "toks": toks,
            })
    df = raw_s.merge(pd.DataFrame(rows), on=["sample_id", "t_star_month"], how="inner", validate="one_to_one")
    return df


def run_2bcd_for_set(set_name: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = collect_per_account_data(set_name)
    months = sorted(df["t_star_month"].unique())

    # 2b: method_id overlap per-account & excluding top 1% heavy callers
    seen_mids: set[str] = set()
    rows_2b = []
    for m in months:
        sub = df[df["t_star_month"] == m]
        p99 = float(np.quantile(sub["n_events"], 0.99)) if len(sub) else 0.0
        sub_no_heavy = sub[sub["n_events"] <= p99]

        all_ev = [x for lst in sub["mids"] for x in lst]
        no_heavy_ev = [x for lst in sub_no_heavy["mids"] for x in lst]
        per_acc = [
            sum(1 for x in lst if x in seen_mids) / len(lst)
            for lst in sub["mids"] if len(lst) > 0
        ]
        rows_2b.append({
            "set": set_name,
            "month": m,
            "n_accounts": len(sub),
            "n_accounts_with_methods": len(per_acc),
            "p99_n_events": round(p99, 1),
            "method_overlap_ev_all": round(sum(1 for x in all_ev if x in seen_mids) / len(all_ev), 4) if all_ev else np.nan,
            "method_overlap_ev_no_top1pct": round(sum(1 for x in no_heavy_ev if x in seen_mids) / len(no_heavy_ev), 4) if no_heavy_ev else np.nan,
            "method_overlap_per_account_mean": round(float(np.mean(per_acc)), 4) if per_acc else np.nan,
        })
        seen_mids.update(all_ev)

    # 2c & 2d: 3-month sliding window + P-only vs BE-only drift
    rows_2c, rows_2d = [], []
    for i, m in enumerate(months):
        if i < 3:
            continue
        prev3 = months[i - 3:i]
        base = df[df["t_star_month"].isin(prev3)]
        cur = df[df["t_star_month"] == m]

        base_mids = {x for lst in base["mids"] for x in lst}
        base_toks = {x for lst in base["toks"] for x in lst}
        cur_mids = [x for lst in cur["mids"] for x in lst]
        cur_toks = [x for lst in cur["toks"] for x in lst]

        rows_2c.append({
            "set": set_name,
            "month": m,
            "ref_window": f"{prev3[0]}..{prev3[-1]}",
            "n_cur": len(cur),
            "method_overlap_ev_vs_prev3m": round(sum(1 for x in cur_mids if x in base_mids) / len(cur_mids), 4) if cur_mids else np.nan,
            "token_overlap_ev_vs_prev3m": round(sum(1 for x in cur_toks if x in base_toks) / len(cur_toks), 4) if cur_toks else np.nan,
            "ks_share_erc20_vs_prev3m": round(_ks_stat(base["share_erc20"].to_numpy(), cur["share_erc20"].to_numpy()), 4),
            "ks_n_events_vs_prev3m": round(_ks_stat(base["n_events"].to_numpy(float), cur["n_events"].to_numpy(float)), 4),
            "psi_n_events_vs_prev3m": round(_psi(base["n_events"].to_numpy(float), cur["n_events"].to_numpy(float)), 4),
        })

        for label_val, grp_name in [(1, "P_only"), (0, "BE_only")]:
            b_sub = base[base["y_true"] == label_val]
            c_sub = cur[cur["y_true"] == label_val]
            rows_2d.append({
                "set": set_name,
                "month": m,
                "group": grp_name,
                "ref_window": f"{prev3[0]}..{prev3[-1]}",
                "n_cur": len(c_sub),
                "ks_share_erc20_vs_prev3m": round(_ks_stat(b_sub["share_erc20"].to_numpy(), c_sub["share_erc20"].to_numpy()), 4),
                "ks_share_internal_vs_prev3m": round(_ks_stat(b_sub["share_internal"].to_numpy(), c_sub["share_internal"].to_numpy()), 4),
                "ks_n_events_vs_prev3m": round(_ks_stat(b_sub["n_events"].to_numpy(float), c_sub["n_events"].to_numpy(float)), 4),
                "psi_n_events_vs_prev3m": round(_psi(b_sub["n_events"].to_numpy(float), c_sub["n_events"].to_numpy(float)), 4),
            })

    return pd.DataFrame(rows_2b), pd.DataFrame(rows_2c), pd.DataFrame(rows_2d)


# ----------------------------------------------------------------- 2e: Adversarial Validation
def _fit_predict_logreg_l2(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, reg: float = 1.0, iters: int = 25) -> np.ndarray:
    """Pure-NumPy L2 Logistic Regression (Newton-Raphson / IRLS) khong can sklearn."""
    n, d = Xtr.shape
    Xb = np.hstack([Xtr, np.ones((n, 1), dtype=np.float64)])
    Xte_b = np.hstack([Xte, np.ones((len(Xte), 1), dtype=np.float64)])
    w = np.zeros(d + 1, dtype=np.float64)
    pen = np.eye(d + 1, dtype=np.float64) * reg
    pen[-1, -1] = 0.0  # khong phat bias
    for _ in range(iters):
        z = np.clip(Xb @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = Xb.T @ (p - ytr) + pen @ w
        s = np.clip(p * (1.0 - p), 1e-6, None)
        H = (Xb.T * s) @ Xb + pen + 1e-6 * np.eye(d + 1)
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    zte = np.clip(Xte_b @ w, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-zte))


def run_2e_adversarial_validation(sets: list[str], out_dir: Path) -> pd.DataFrame:
    """Train vs Test AUC chi dung dung 55 cot no_age_rec (tuyet doi khong age/rec/t_star)."""
    cols_55 = v1_spec.feature_names("no_age_rec")
    assert len(cols_55) == 55
    assert not set(cols_55) & set(v1_spec.FORBIDDEN_MODEL_COLUMNS)

    scenarios = [
        "cut_2023_10_2024_01", "cut_2023_11_2024_02", "temporal_default", "cut_2024_03_2024_05", "random_seed0",
        # RQ1 Fixed-Eval (Val 2024-01..03, Test 2024-04..07); 10m_full == temporal_default
        "fixed_eval_train_10m_full", "fixed_eval_train_6m_recent",
        "fixed_eval_train_4m_recent", "fixed_eval_train_4m_early",
    ]
    rows = []
    for s in sets:
        X_full, meta = load_features(s, config="no_age_rec", root=ROOT)
        X_full = X_full[cols_55]
        eval_df = pd.read_csv(ROOT / f"data/processed/pu_masks/set_{s}/eval_labels.csv", dtype={"sample_id": str})
        y_map = dict(zip(eval_df["sample_id"], eval_df["y_true"]))
        g_map = dict(zip(eval_df["sample_id"], eval_df["group_id"]))

        for sc in scenarios:
            sp_df = pd.read_csv(ROOT / f"data/processed/splits/set_{s}/{sc}.csv", dtype={"sample_id": str})
            sub = sp_df[sp_df["split"].isin(["train", "test"])].copy()
            sub["is_test"] = (sub["split"] == "test").astype(int)
            sub["y_true"] = sub["sample_id"].map(y_map).astype(int)
            sub["group_id"] = sub["sample_id"].map(g_map).astype(str)

            sids = sub["sample_id"].tolist()
            X_sc = X_full.loc[sids]
            y_adv = sub["is_test"].to_numpy()
            y_phish = sub["y_true"].to_numpy()
            groups = sub["group_id"].to_numpy()

            # 5-fold group-aware CV
            uniq_g = np.sort(np.unique(groups))
            perm_g = np.random.default_rng(42).permutation(uniq_g)
            fold_map = {gid: i % 5 for i, gid in enumerate(perm_g)}
            folds = np.array([fold_map[g] for g in groups])

            aucs_all, aucs_p, aucs_be = [], [], []
            for k in range(5):
                tr, te = folds != k, folds == k
                v1_in = View1Inputs(config="no_age_rec").fit(X_sc.iloc[tr])
                Xtr, Xte = v1_in.transform(X_sc.iloc[tr]), v1_in.transform(X_sc.iloc[te])
                assert Xtr.shape[1] == 55
                p = _fit_predict_logreg_l2(Xtr, y_adv[tr], Xte, reg=1.0)
                aucs_all.append(_roc_auc(y_adv[te], p))
                p_mask = y_phish[te] == 1
                be_mask = y_phish[te] == 0
                aucs_p.append(_roc_auc(y_adv[te][p_mask], p[p_mask]))
                aucs_be.append(_roc_auc(y_adv[te][be_mask], p[be_mask]))

            rows.append({
                "set": s,
                "scenario": sc,
                "n_features": len(cols_55),
                "n_train": int((y_adv == 0).sum()),
                "n_test": int((y_adv == 1).sum()),
                "adv_auc_all_mean": round(float(np.nanmean(aucs_all)), 4),
                "adv_auc_all_std": round(float(np.nanstd(aucs_all)), 4),
                "adv_auc_P_only_mean": round(float(np.nanmean(aucs_p)), 4),
                "adv_auc_BE_only_mean": round(float(np.nanmean(aucs_be)), 4),
            })

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "eda_2e_adversarial_validation.csv", index=False)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    ap.add_argument("--out-dir", default=str(ROOT / "reports/eda"))
    a = ap.parse_args(argv)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[2a] Analyzing DaaS operator/contract clusters by month...")
    df_2a = run_2a_daas_families(out_dir)

    b_all, c_all, d_all = [], [], []
    for s in a.sets:
        print(f"[2b/2c/2d] Analyzing Set {s}...")
        b_df, c_df, d_df = run_2bcd_for_set(s)
        b_all.append(b_df)
        c_all.append(c_df)
        d_all.append(d_df)

    df_2b = pd.concat(b_all, ignore_index=True)
    df_2c = pd.concat(c_all, ignore_index=True)
    df_2d = pd.concat(d_all, ignore_index=True)
    df_2b.to_csv(out_dir / "eda_2b_method_overlap_filtered.csv", index=False)
    df_2c.to_csv(out_dir / "eda_2c_sliding_prev3m.csv", index=False)
    df_2d.to_csv(out_dir / "eda_2d_drift_p_vs_be.csv", index=False)

    print("[2e] Running Adversarial Validation (55 no_age_rec features)...")
    df_2e = run_2e_adversarial_validation(a.sets, out_dir)

    print("\n=== 2b: SET A AROUND 2023-12 ===")
    print(df_2b[(df_2b["set"] == "A") & (df_2b["month"].isin(["2023-10", "2023-11", "2023-12", "2024-01", "2024-02"]))].to_string(index=False))

    print("\n=== 2e: ADVERSARIAL VALIDATION (55 no_age_rec) ===")
    print(df_2e.to_string(index=False))


if __name__ == "__main__":
    main()
