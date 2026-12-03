"""
Tinh 62 dac trung View 1 tu su kien da chuan bi (prepare.prepare_events).

Quy uoc gia tri:
  - dem, tong, max: khong co du lieu -> 0
  - trung binh, min, ty le, khoang cach thoi gian: khong xac dinh -> NaN (dien o buoc mo hinh, fit tren train)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.view1_account import spec


def _cnt(mask: pd.Series, e: pd.DataFrame, ids: pd.Index) -> pd.Series:
    return e[mask].groupby("sample_id").size().reindex(ids, fill_value=0).astype(float)


def _nuniq(mask, e, col, ids, drop_empty=True) -> pd.Series:
    sub = e[mask]
    if drop_empty:
        sub = sub[sub[col] != ""]
    return sub.groupby("sample_id")[col].nunique().reindex(ids, fill_value=0).astype(float)


def _agg(mask, e, col, how, ids, fill=np.nan) -> pd.Series:
    sub = e[mask & e[col].notna()]
    return sub.groupby("sample_id")[col].agg(how).reindex(ids).fillna(fill).astype(float)


def _div(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a / b.where(b > 0)).astype(float)


def _gap_stats(t: np.ndarray):
    """t: timestamp da sap xep cua cac giao dich phan biet."""
    g = np.diff(t).astype(float)
    if len(g) == 0:
        return np.nan, np.nan, np.nan
    med_h = float(np.median(g)) / spec.HOUR
    min_s = float(g.min())
    cv = float(g.std() / g.mean()) if (len(g) >= 2 and g.mean() > 0) else np.nan
    return med_h, min_s, cv


def _mean_gap_h(t: np.ndarray) -> float:
    return float(np.diff(t).mean()) / spec.HOUR if len(t) >= 2 else np.nan


def _max_in_window(t: np.ndarray, w: int) -> float:
    if len(t) == 0:
        return 0.0
    j = np.searchsorted(t, t + w, side="left")
    return float((j - np.arange(len(t))).max())


def compute_features(e: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    ids = pd.Index(samples["sample_id"], name="sample_id")
    tstar = samples.set_index("sample_id")["t_star_ts"].reindex(ids).astype(float)
    F = pd.DataFrame(index=ids)
    ALL = pd.Series(True, index=e.index)
    d_in, d_out, d_self = e.direction == "in", e.direction == "out", e.direction == "self"
    src = e.source

    # ---------------- ACT
    F["act_n_events"] = _cnt(ALL, e, ids)
    F["act_n_tx"] = _nuniq(ALL, e, "tx_hash", ids)
    F["act_n_normal_events"] = _cnt(src == "normal", e, ids)
    F["act_n_internal_events"] = _cnt(src == "internal", e, ids)
    F["act_n_erc20_events"] = _cnt(src == "erc20", e, ids)
    F["act_n_tx_initiated"] = _nuniq(e.initiated, e, "tx_hash", ids)
    F["act_n_tx_in"] = _nuniq(d_in, e, "tx_hash", ids)
    F["act_log_out_in_ratio"] = np.log((F.act_n_tx_initiated + 1) / (F.act_n_tx_in + 1))
    F["act_share_internal"] = _div(F.act_n_internal_events, F.act_n_events)
    F["act_share_erc20"] = _div(F.act_n_erc20_events, F.act_n_events)
    F["act_events_per_tx"] = _div(F.act_n_events, F.act_n_tx)
    tmin = e.groupby("sample_id")["timestamp"].transform("min")
    first_in = e[(e.timestamp == tmin) & d_in].groupby("sample_id").size()
    F["act_first_event_in"] = (first_in.reindex(ids, fill_value=0) > 0).astype(float)

    # ---------------- ETH (normal + internal, khong loi, khong self)
    ev = e.eth_valid
    in_m, out_m = ev & d_in, ev & d_out
    F["eth_in_total"] = _agg(in_m, e, "eth", "sum", ids, 0.0)
    F["eth_out_total"] = _agg(out_m, e, "eth", "sum", ids, 0.0)
    F["eth_net_flow"] = F.eth_in_total - F.eth_out_total
    pos_in, pos_out = in_m & (e.eth > 0), out_m & (e.eth > 0)
    F["eth_in_mean"] = _agg(pos_in, e, "eth", "mean", ids)
    F["eth_in_max"] = _agg(in_m, e, "eth", "max", ids, 0.0)
    F["eth_in_min_nonzero"] = _agg(pos_in, e, "eth", "min", ids)
    F["eth_out_mean"] = _agg(pos_out, e, "eth", "mean", ids)
    F["eth_out_max"] = _agg(out_m, e, "eth", "max", ids, 0.0)
    F["eth_n_in"] = _cnt(pos_in, e, ids)
    F["eth_n_out"] = _cnt(pos_out, e, ids)
    F["eth_out_in_ratio"] = _div(F.eth_out_total, F.eth_in_total)
    F["eth_share_internal_in"] = _div(_agg(in_m & (src == "internal"), e, "eth", "sum", ids, 0.0), F.eth_in_total)

    # ---------------- TOK
    t_in, t_out = (src == "erc20") & d_in, (src == "erc20") & d_out
    F["tok_n_in"] = _cnt(t_in, e, ids)
    F["tok_n_out"] = _cnt(t_out, e, ids)
    F["tok_n_distinct_in"] = _nuniq(t_in, e, "token_address", ids)
    F["tok_n_distinct_out"] = _nuniq(t_out, e, "token_address", ids)
    F["tok_n_zero_value_in"] = _cnt(t_in & e.is_zero_value, e, ids)
    F["tok_share_tx_with_token"] = _div(_nuniq(src == "erc20", e, "tx_hash", ids), F.act_n_tx)
    F["tok_stable_usd_in"] = _agg(t_in & e.is_stable, e, "stable_usd", "sum", ids, 0.0)
    F["tok_stable_usd_out"] = _agg(t_out & e.is_stable, e, "stable_usd", "sum", ids, 0.0)
    F["tok_share_stable_events"] = _div(_cnt(e.is_stable, e, ids), F.act_n_erc20_events)

    # ---------------- CP (khong tinh self, khong tinh doi tac rong)
    has_cp = (e.counterparty != "") & (d_in | d_out)
    F["cp_n_in"] = _nuniq(has_cp & d_in, e, "counterparty", ids)
    F["cp_n_out"] = _nuniq(has_cp & d_out, e, "counterparty", ids)
    F["cp_n_total"] = _nuniq(has_cp, e, "counterparty", ids)
    F["cp_tx_per_cp"] = _div(F.act_n_tx, F.cp_n_total)
    top = e[has_cp].groupby(["sample_id", "counterparty"]).size().groupby("sample_id").max()
    F["cp_top_share"] = _div(top.reindex(ids).astype(float), F.act_n_events)
    F["cp_n_self"] = _cnt(d_self, e, ids)

    # ---------------- EXE (tx tu ky; 1 dong normal moi tx)
    it = e[e.initiated].drop_duplicates(["sample_id", "tx_hash"])
    has_m = it.method_id != ""
    ones = pd.Series(True, index=it.index)
    F["exe_n_contract_calls"] = _cnt(has_m, it, ids)
    F["exe_share_contract_calls"] = _div(F.exe_n_contract_calls, F.act_n_tx_initiated)
    F["exe_n_distinct_methods"] = _nuniq(ones, it, "method_id", ids)
    F["exe_n_approve"] = _cnt(it.method_id == spec.SELECTOR_APPROVE, it, ids)
    F["exe_n_set_approval_for_all"] = _cnt(it.method_id == spec.SELECTOR_SET_APPROVAL_FOR_ALL, it, ids)
    F["exe_n_transfer_call"] = _cnt(it.method_id == spec.SELECTOR_TRANSFER, it, ids)
    F["exe_n_zero_value_calls"] = _cnt(it.is_zero_value, it, ids)
    F["exe_n_failed"] = _cnt(it.is_error == 1, it, ids)
    F["exe_failed_ratio"] = _div(F.exe_n_failed, F.act_n_tx_initiated)
    it_g = it.assign(gas=pd.to_numeric(it["gas_used"], errors="coerce").astype(float))
    F["exe_gas_used_mean"] = _agg(ones, it_g, "gas", "mean", ids)

    # ---------------- RHY + AGE + REC (thoi gian tuong doi so voi t*)
    tx = e.groupby(["sample_id", "tx_hash"])["timestamp"].min().reset_index()
    tx_in = set(map(tuple, e.loc[d_in, ["sample_id", "tx_hash"]].drop_duplicates().to_numpy()))
    tx_out = set(map(tuple, it[["sample_id", "tx_hash"]].to_numpy()))
    tx["is_in"] = [(s, h) in tx_in for s, h in zip(tx.sample_id, tx.tx_hash)]
    tx["is_out"] = [(s, h) in tx_out for s, h in zip(tx.sample_id, tx.tx_hash)]
    rows = {}
    for sid, g in tx.groupby("sample_id", sort=False):
        t = np.sort(g.timestamp.to_numpy())
        med, mn, cv = _gap_stats(t)
        rows[sid] = (med, mn, cv, _mean_gap_h(np.sort(g.timestamp[g.is_in].to_numpy())),
                     _mean_gap_h(np.sort(g.timestamp[g.is_out].to_numpy())),
                     _max_in_window(t, spec.BURST_WINDOW_S))
    r = pd.DataFrame.from_dict(rows, orient="index",
                               columns=["rhy_gap_median_h", "rhy_gap_min_s", "rhy_gap_cv", "rhy_gap_in_mean_h",
                                        "rhy_gap_out_mean_h", "rhy_max_tx_1h"]).reindex(ids)
    r["rhy_max_tx_1h"] = r["rhy_max_tx_1h"].fillna(0.0)
    for c in r.columns:
        F[c] = r[c].astype(float)

    ts = e.groupby("sample_id")["timestamp"].agg(["min", "max"]).reindex(ids).astype(float)
    F["age_days"] = (tstar - ts["min"]) / spec.DAY
    F["age_active_span_days"] = (ts["max"] - ts["min"]) / spec.DAY
    F["age_n_active_days"] = e.assign(day=e.timestamp // spec.DAY).groupby("sample_id")["day"].nunique() \
        .reindex(ids, fill_value=0).astype(float)
    F["age_tx_per_day"] = F.act_n_tx / np.maximum(F.age_days, 1 / 24)

    F["rec_hours_since_last"] = (tstar - ts["max"]) / spec.HOUR
    recent = e.timestamp >= (e.t_star_ts - spec.REC_WINDOW_S)
    F["rec_n_events_24h"] = _cnt(recent, e, ids)
    F["rec_share_events_24h"] = _div(F.rec_n_events_24h, F.act_n_events)

    F = F[spec.FEATURE_NAMES].astype("float64")
    F.columns.name = None
    return F
