#!/usr/bin/env python3
"""
EDA 17 thang (2023-03 .. 2024-07) tren benchmark DaaS (samples_{A,B,C}.csv + events).

Muc tieu:
  1. Thong ke so luong P / BE theo tung thang (Set A, B, C).
  2. Do do chong lan dac trung cu (method_id, token_address) va ty le xuat hien moi theo thang.
  3. Do dich chuyen phan phoi hanh vi tai khoan (KS / PSI / median) qua 17 thang.
  4. Danh gia cac moc temporal cutoff ung vien de chon moc chia co co so dinh luong cho RQ1.

Chay:
  python -m scripts.benchmark.eda_17months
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

from src.benchmark.dataset_loader import load_benchmark, load_reference_labels  # noqa: E402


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
    qs[0] = -np.inf
    qs[-1] = np.inf
    edges = np.unique(qs)
    if len(edges) < 3:
        return 0.0
    p = np.histogram(base, bins=edges)[0] / len(base)
    q = np.histogram(curr, bins=edges)[0] / len(curr)
    eps = 1e-4
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def compute_account_summary(bd) -> tuple[pd.DataFrame, dict[str, set], dict[str, set], dict[str, list[str]], dict[str, list[str]]]:
    """Tinh thong ke hanh vi va tap method_id / token_address theo tung sample_id."""
    rows = []
    methods_by_month: dict[str, set] = {}
    tokens_by_month: dict[str, set] = {}
    method_list_by_month: dict[str, list[str]] = {}
    token_list_by_month: dict[str, list[str]] = {}

    for split in ("train", "val", "test"):
        for r, ev in bd.iter_accounts(split):
            sid = str(r["sample_id"])
            m = str(r["t_star_month"])
            addr = str(r["address"]).lower()
            n_ev = len(ev)
            src = ev["source"].astype(str).str.lower()
            n_norm = int((src == "normal").sum())
            n_int = int((src == "internal").sum())
            n_erc = int((src == "erc20").sum())

            fr = ev["from_address"].astype(str).str.lower()
            to = ev["to_address"].astype(str).str.lower()
            cp = np.where(fr == addr, to, fr)
            n_cp = int(pd.Series(cp[cp != addr]).nunique())

            mids = ev.loc[(src == "normal") & (fr == addr) & (ev["method_id"].astype(str) != ""), "method_id"].astype(str).tolist()
            toks = ev.loc[(src == "erc20") & (ev["token_address"].astype(str) != ""), "token_address"].astype(str).str.lower().tolist()

            methods_by_month.setdefault(m, set()).update(mids)
            tokens_by_month.setdefault(m, set()).update(toks)
            method_list_by_month.setdefault(m, []).extend(mids)
            token_list_by_month.setdefault(m, []).extend(toks)

            n_approve = sum(1 for x in mids if x in ("0x095ea7b3", "0xa22cb465"))
            rows.append({
                "sample_id": sid,
                "t_star_month": m,
                "n_events": n_ev,
                "share_internal": n_int / max(n_ev, 1),
                "share_erc20": n_erc / max(n_ev, 1),
                "n_cp": n_cp,
                "n_methods": len(set(mids)),
                "n_tokens": len(set(toks)),
                "has_approve": int(n_approve > 0),
            })
    return pd.DataFrame(rows), methods_by_month, tokens_by_month, method_list_by_month, token_list_by_month


def analyze_set(set_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    bd = load_benchmark(set_name, verify=True)
    raw_s = pd.read_csv(ROOT / f"data/interim/benchmark_daas/samples_{set_name}.csv",
                        usecols=["sample_id", "y_true", "split", "t_star_month", "age_days_at_tstar"])
    ref = raw_s
    acc, m_sets, t_sets, m_lists, t_lists = compute_account_summary(bd)
    df = ref.merge(acc, on=["sample_id", "t_star_month"], how="inner", validate="one_to_one")

    months = sorted(df["t_star_month"].unique())
    base_months = months[:3]  # 2023-03 .. 2023-05 lam moc tham chieu ban dau
    base_df = df[df["t_star_month"].isin(base_months)]

    seen_methods: set[str] = set()
    seen_tokens: set[str] = set()
    monthly_rows = []
    cum_n = 0
    total_n = len(df)

    for m in months:
        sub = df[df["t_star_month"] == m]
        n_m = len(sub)
        n_p = int((sub["y_true"] == 1).sum())
        n_be = int((sub["y_true"] == 0).sum())
        cum_n += n_m

        cur_m_set = m_sets.get(m, set())
        cur_t_set = t_sets.get(m, set())
        cur_m_list = m_lists.get(m, [])
        cur_t_list = t_lists.get(m, [])

        m_overlap_vocab = (len(cur_m_set & seen_methods) / len(cur_m_set)) if cur_m_set else np.nan
        m_new_vocab = (len(cur_m_set - seen_methods) / len(cur_m_set)) if cur_m_set else np.nan
        m_overlap_ev = (sum(1 for x in cur_m_list if x in seen_methods) / len(cur_m_list)) if cur_m_list else np.nan

        t_overlap_vocab = (len(cur_t_set & seen_tokens) / len(cur_t_set)) if cur_t_set else np.nan
        t_new_vocab = (len(cur_t_set - seen_tokens) / len(cur_t_set)) if cur_t_set else np.nan
        t_overlap_ev = (sum(1 for x in cur_t_list if x in seen_tokens) / len(cur_t_list)) if cur_t_list else np.nan

        ks_ev = _ks_stat(base_df["n_events"].to_numpy(float), sub["n_events"].to_numpy(float))
        psi_ev = _psi(base_df["n_events"].to_numpy(float), sub["n_events"].to_numpy(float))
        ks_erc = _ks_stat(base_df["share_erc20"].to_numpy(float), sub["share_erc20"].to_numpy(float))
        ks_int = _ks_stat(base_df["share_internal"].to_numpy(float), sub["share_internal"].to_numpy(float))

        monthly_rows.append({
            "set": set_name,
            "month": m,
            "n_total": n_m,
            "n_p": n_p,
            "n_be": n_be,
            "p_rate": round(n_p / max(n_m, 1), 4),
            "cum_pct": round(cum_n / total_n * 100, 1),
            "med_events_p": round(float(sub.loc[sub.y_true == 1, "n_events"].median()), 1) if n_p else np.nan,
            "med_events_be": round(float(sub.loc[sub.y_true == 0, "n_events"].median()), 1) if n_be else np.nan,
            "med_age_p": round(float(sub.loc[sub.y_true == 1, "age_days_at_tstar"].median()), 2) if n_p else np.nan,
            "med_age_be": round(float(sub.loc[sub.y_true == 0, "age_days_at_tstar"].median()), 2) if n_be else np.nan,
            "method_vocab_n": len(cur_m_set),
            "method_overlap_vocab": round(float(m_overlap_vocab), 4) if not np.isnan(m_overlap_vocab) else np.nan,
            "method_new_vocab": round(float(m_new_vocab), 4) if not np.isnan(m_new_vocab) else np.nan,
            "method_overlap_ev": round(float(m_overlap_ev), 4) if not np.isnan(m_overlap_ev) else np.nan,
            "token_vocab_n": len(cur_t_set),
            "token_overlap_vocab": round(float(t_overlap_vocab), 4) if not np.isnan(t_overlap_vocab) else np.nan,
            "token_new_vocab": round(float(t_new_vocab), 4) if not np.isnan(t_new_vocab) else np.nan,
            "token_overlap_ev": round(float(t_overlap_ev), 4) if not np.isnan(t_overlap_ev) else np.nan,
            "ks_n_events": round(ks_ev, 4),
            "psi_n_events": round(psi_ev, 4),
            "ks_share_erc20": round(ks_erc, 4),
            "ks_share_internal": round(ks_int, 4),
        })
        seen_methods.update(cur_m_set)
        seen_tokens.update(cur_t_set)

    # Danh gia cac moc cutoff ung vien (T1, T2: train < T1, T1 <= val < T2, test >= T2)
    candidates = [
        ("cut_2023_10_2024_01", "2023-10", "2024-01", "Early regime (7m train / 3m val / 7m test)"),
        ("cut_2023_11_2024_02", "2023-11", "2024-02", "Pre-surge split (8m train / 3m val / 6m test)"),
        ("cut_2024_01_2024_04", "2024-01", "2024-04", "Benchmark v1 default (10m train / 3m val / 4m test)"),
        ("cut_2024_03_2024_05", "2024-03", "2024-05", "Late horizon (12m train / 2m val / 3m test)"),
    ]
    cutoff_rows = []
    for name, t1, t2, desc in candidates:
        tr = df[df["t_star_month"] < t1]
        va = df[(df["t_star_month"] >= t1) & (df["t_star_month"] < t2)]
        te = df[df["t_star_month"] >= t2]

        tr_m = set().union(*(m_sets.get(m, set()) for m in tr["t_star_month"].unique()))
        te_m = set().union(*(m_sets.get(m, set()) for m in te["t_star_month"].unique()))
        tr_t = set().union(*(t_sets.get(m, set()) for m in tr["t_star_month"].unique()))
        te_t = set().union(*(t_sets.get(m, set()) for m in te["t_star_month"].unique()))

        te_m_list = [x for m in te["t_star_month"].unique() for x in m_lists.get(m, [])]
        te_t_list = [x for m in te["t_star_month"].unique() for x in t_lists.get(m, [])]

        cutoff_rows.append({
            "set": set_name,
            "scenario": name,
            "T1": t1,
            "T2": t2,
            "desc": desc,
            "n_train": len(tr),
            "n_val": len(va),
            "n_test": len(te),
            "pct_train": round(len(tr) / total_n * 100, 1),
            "pct_val": round(len(va) / total_n * 100, 1),
            "pct_test": round(len(te) / total_n * 100, 1),
            "p_train": int((tr["y_true"] == 1).sum()),
            "p_val": int((va["y_true"] == 1).sum()),
            "p_test": int((te["y_true"] == 1).sum()),
            "method_overlap_vocab_te_in_tr": round(len(te_m & tr_m) / max(len(te_m), 1), 4),
            "method_overlap_ev_te_in_tr": round(sum(1 for x in te_m_list if x in tr_m) / max(len(te_m_list), 1), 4),
            "token_overlap_vocab_te_in_tr": round(len(te_t & tr_t) / max(len(te_t), 1), 4),
            "token_overlap_ev_te_in_tr": round(sum(1 for x in te_t_list if x in tr_t) / max(len(te_t_list), 1), 4),
            "psi_events_tr_vs_te": round(_psi(tr["n_events"].to_numpy(float), te["n_events"].to_numpy(float)), 4),
            "ks_events_tr_vs_te": round(_ks_stat(tr["n_events"].to_numpy(float), te["n_events"].to_numpy(float)), 4),
            "ks_erc20_tr_vs_te": round(_ks_stat(tr["share_erc20"].to_numpy(float), te["share_erc20"].to_numpy(float)), 4),
        })

    return pd.DataFrame(monthly_rows), pd.DataFrame(cutoff_rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="A,B,C")
    ap.add_argument("--out-dir", default=str(ROOT / "reports/benchmark_daas"))
    a = ap.parse_args(argv)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m_all, c_all = [], []
    for s in [x.strip().upper() for x in a.sets.split(",") if x.strip()]:
        print(f"[EDA] Analyzing set {s}...")
        m_df, c_df = analyze_set(s)
        m_all.append(m_df)
        c_all.append(c_df)

    m_cat = pd.concat(m_all, ignore_index=True)
    c_cat = pd.concat(c_all, ignore_index=True)
    m_cat.to_csv(out_dir / "eda_17months_monthly.csv", index=False)
    c_cat.to_csv(out_dir / "eda_17months_cutoffs.csv", index=False)

    print("\n=== SET A MONTHLY SUMMARY ===")
    cols = ["month", "n_total", "n_p", "n_be", "cum_pct", "method_overlap_vocab", "method_overlap_ev",
            "token_overlap_vocab", "token_overlap_ev", "psi_n_events", "ks_share_erc20"]
    print(m_cat[m_cat["set"] == "A"][cols].to_string(index=False))

    print("\n=== CANDIDATE CUTOFFS (ALL SETS) ===")
    ccols = ["set", "scenario", "pct_train", "pct_val", "pct_test", "p_train", "p_val", "p_test",
             "method_overlap_ev_te_in_tr", "token_overlap_ev_te_in_tr", "psi_events_tr_vs_te", "ks_events_tr_vs_te"]
    print(c_cat[ccols].to_string(index=False))


if __name__ == "__main__":
    main()
