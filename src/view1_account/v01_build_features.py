"""
V01 - Xay dung dac trung View 1 cho set A/B/C (offline, khong goi API, khong sua benchmark).
Gom 3 buoc trong mot file: (1) chuan bi su kien, (2) tinh 62 dac trung (danh sach trong spec.py), (3) kiem tra + ghi.

Dau vao : src.benchmark.dataset_loader.load_benchmark(set)  (da cat t*, set B da bo PS, khong nhan)
Dau ra  : data/processed/view1/set_X/features.parquet   sample_id + 62 dac trung (float64), KHONG nhan
          data/processed/view1/set_X/meta.csv            sample_id, group_id, split, age_bucket (phan tang/bao cao)
          data/processed/view1/set_X/feature_spec.json   phien ban, nhom, ablation, SHA-256 benchmark
          reports/view1/feature_report_set_X.csv         NaN/0 theo split, AUC don bien TREN TRAIN, tuong quan voi tuoi
          reports/view1/build_summary.csv                kiem tra + thong ke xu ly du lieu

Nhan tham chieu CHI duoc doc de viet bao cao chan doan (AUC tren train), khong bao gio ghi vao features.

Chay:   python -m src.view1_account.v01_build_features          # A, B, C
Dung :  from src.view1_account.v01_build_features import load_features
        X, meta = load_features("A", config="no_age_rec", split="train")
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.benchmark import dataset_loader as dl  # noqa: E402
from src.benchmark.dataset_loader import FORBIDDEN_EVENT_COLUMNS, HIDDEN_SAMPLE_COLUMNS  # noqa: E402
from src.view1_account import spec  # noqa: E402


# ====================================================================================================
# (1) CHUAN BI SU KIEN
# Chuan bi su kien cho View 1: chieu in/out/self, gia tri ETH, USD stablecoin, co tx tu ky.
#
# Quy tac (giong nhau cho P va BE):
#   - Chieu: in  = to == account va from != account
#            out = from == account va to != account (ke ca to rong: tao hop dong)
#            self = from == to == account   -> KHONG tinh vao dong tien va doi tac, co dem rieng
#            other = khong khop (du lieu thieu from/to) -> chi tinh vao so su kien
#   - ETH: chi normal + internal, is_error == 0, value_raw doc duoc. Don vi ETH = wei / 1e18.
#          normal va internal la hai chuyen ETH KHAC NHAU (internal = lenh goi con trong tx),
#          nen cong ca hai khong dem trung; van dem so cap normal/internal trung het
#          (cung tx, from, to, value) de bao cao.
#   - Token: khong quy doi don vi, tru 3 stablecoin (decimals co dinh trong spec).
#   - value_raw rong / khong phai so -> NaN, khong cong, dem vao thong ke.
# ====================================================================================================
REQUIRED_EVENT_COLUMNS = ["sample_id", "source", "tx_hash", "block_number", "timestamp", "from_address",
                          "to_address", "value_raw", "token_address", "token_decimal", "method_id", "is_error",
                          "gas_used"]
REQUIRED_SAMPLE_COLUMNS = ["sample_id", "address", "t_star_ts"]


def _parse_value(s: pd.Series) -> pd.Series:
    """value_raw (chuoi so nguyen co the > 2^63) -> float64; rong/khong hop le -> NaN."""
    s = s.astype("string").str.strip()
    ok = s.str.fullmatch(r"\d+").fillna(False).astype(bool)
    out = pd.Series(np.nan, index=s.index, dtype="float64")
    out[ok] = s[ok].astype(str).map(float)
    return out


def prepare_events(samples: pd.DataFrame, events: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    bad = [c for c in FORBIDDEN_EVENT_COLUMNS if c in events.columns] + \
          [c for c in HIDDEN_SAMPLE_COLUMNS if c in samples.columns]
    if bad:
        raise ValueError(f"dau vao chua cot sinh tu nhan: {bad}")
    miss = [c for c in REQUIRED_EVENT_COLUMNS if c not in events.columns] + \
           [c for c in REQUIRED_SAMPLE_COLUMNS if c not in samples.columns]
    if miss:
        raise ValueError(f"thieu cot: {miss}")
    if samples["sample_id"].duplicated().any():
        raise ValueError("sample_id trung trong samples")

    e = events.merge(samples[["sample_id", "address", "t_star_ts"]], on="sample_id", how="inner",
                     validate="many_to_one").copy()
    if len(e) != len(events):
        raise ValueError("co su kien khong thuoc mau nao")
    if (e["timestamp"] >= e["t_star_ts"]).any():
        raise ValueError("co su kien >= t* (phai cat truoc khi tinh dac trung)")

    for c in ["from_address", "to_address", "token_address", "method_id", "address"]:
        e[c] = e[c].astype("string").fillna("").str.lower()
    e["timestamp"] = e["timestamp"].astype("int64")
    e["is_error"] = pd.to_numeric(e["is_error"], errors="coerce").fillna(0).astype(int)
    a = e["address"]
    frm, to = e["from_address"], e["to_address"]
    e["direction"] = np.select([(frm == a) & (to == a), (to == a) & (frm != a), (frm == a) & (to != a)],
                               ["self", "in", "out"], default="other")
    e["counterparty"] = np.where(e["direction"] == "in", frm, np.where(e["direction"] == "out", to, ""))
    e["value"] = _parse_value(e["value_raw"])
    e["value_missing"] = e["value"].isna()
    e["is_zero_value"] = e["value"].eq(0)

    is_eth_src = e["source"].isin(["normal", "internal"])
    e["eth"] = np.where(is_eth_src & (e["is_error"] == 0), e["value"] / 1e18, np.nan)
    e["eth_valid"] = e["eth"].notna()

    e["is_stable"] = (e["source"] == "erc20") & e["token_address"].isin(spec.STABLECOINS.keys())
    dec = e["token_address"].map({k: v[1] for k, v in spec.STABLECOINS.items()})
    e["stable_usd"] = np.where(e["is_stable"], e["value"] / np.power(10.0, dec.fillna(0)), np.nan)

    e["initiated"] = (e["source"] == "normal") & (e["from_address"] == a)
    e["method_id"] = e["method_id"].where(~e["method_id"].isin(["", "0x"]), "")

    td = pd.to_numeric(e.loc[e["is_stable"], "token_decimal"], errors="coerce")
    expect = dec[e["is_stable"]]
    stats = {
        "events": len(e),
        "direction_in": int((e.direction == "in").sum()),
        "direction_out": int((e.direction == "out").sum()),
        "direction_self": int((e.direction == "self").sum()),
        "direction_other": int((e.direction == "other").sum()),
        "value_unparsed": int(e["value_missing"].sum()),
        "eth_failed_excluded": int((is_eth_src & (e["is_error"] == 1)).sum()),
        "stable_decimal_mismatch": int((td.notna() & (td != expect)).sum()),
        "normal_internal_identical_pairs": _normal_internal_overlap(e),
    }
    return e, stats


def _normal_internal_overlap(e: pd.DataFrame) -> int:
    """So cap normal/internal cung tx, from, to, value > 0 - dau hieu dem trung dong tien."""
    k = ["sample_id", "tx_hash", "from_address", "to_address", "value"]
    n = e[(e.source == "normal") & (e.value > 0)][k]
    i = e[(e.source == "internal") & (e.value > 0)][k]
    if n.empty or i.empty:
        return 0
    return int(len(n.merge(i, on=k, how="inner")))

# ====================================================================================================
# (2) TINH 62 DAC TRUNG
# Tinh 62 dac trung View 1 tu su kien da chuan bi (prepare.prepare_events).
#
# Quy uoc gia tri:
#   - dem, tong, max: khong co du lieu -> 0
#   - trung binh, min, ty le, khoang cach thoi gian: khong xac dinh -> NaN (dien o buoc mo hinh, fit tren train)
# ====================================================================================================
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

# ====================================================================================================
# (3) KIEM TRA, BAO CAO, GHI FILE, DOC LAI
# load_features() la ham cac buoc sau (V02, Fusion) dung de doc dac trung.
# ====================================================================================================
OUT_DIR = "data/processed/view1"
REPORT_DIR = "reports/view1"
YOUNG = ["<1d", "1-7d", "7-30d"]
SHORTCUT_AUC = 0.95
NONNEG_KINDS = {"count", "amount", "time"}
SIGNED = {"eth_net_flow", "act_log_out_in_ratio"}
UNIT_RATIOS = {"act_share_internal", "act_share_erc20", "eth_share_internal_in", "tok_share_tx_with_token",
               "tok_share_stable_events", "cp_top_share", "exe_share_contract_calls", "exe_failed_ratio",
               "rec_share_events_24h", "act_first_event_in"}


def auc(x: pd.Series, y: pd.Series) -> float:
    m = x.notna()
    x, y = x[m], y[m]
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = x.rank(method="average")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(x: pd.Series, z: pd.Series) -> float:
    """Tuong quan hang (khong can scipy). Bo cap co NaN; hang so -> NaN."""
    m = x.notna() & z.notna()
    if m.sum() < 3:
        return np.nan
    rx, rz = x[m].rank().to_numpy(float), z[m].rank().to_numpy(float)
    if rx.std() == 0 or rz.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, rz)[0, 1])


def validate(F: pd.DataFrame, samples: pd.DataFrame, expected_n: Optional[int]) -> list:
    err = []
    if expected_n is not None and len(F) != expected_n:
        err.append(f"so mau {len(F)} != {expected_n}")
    if len(F) != len(samples) or set(F.index) != set(samples.sample_id):
        err.append("sample_id khong khop samples")
    if F.index.duplicated().any():
        err.append("sample_id trung")
    if list(F.columns) != spec.FEATURE_NAMES:
        err.append("cot dac trung khac spec")
    if set(F.columns) & set(spec.FORBIDDEN_MODEL_COLUMNS):
        err.append("co cot cam trong dac trung")
    if np.isinf(F.to_numpy()).any():
        err.append("co gia tri vo cung")
    for f in spec.FEATURES:
        col = F[f.name]
        if f.kind == "count" and col.isna().any():
            err.append(f"{f.name}: dac trung dem co NaN")
        if f.kind in NONNEG_KINDS and f.name not in SIGNED and (col < 0).any():
            err.append(f"{f.name}: gia tri am")
        if f.name in UNIT_RATIOS and ((col < 0) | (col > 1 + 1e-9)).any():
            err.append(f"{f.name}: ngoai [0, 1]")
    if (F.act_n_tx > F.act_n_events).any() or (F.act_n_tx_initiated > F.act_n_tx).any():
        err.append("so tx vuot so su kien")
    if (F.act_n_events <= 0).any():
        err.append("mau khong co su kien")
    if (F.age_days <= 0).any() or (F.rec_hours_since_last <= 0).any():
        err.append("co su kien tai/sau t*")
    if (F.age_active_span_days > F.age_days + 1e-9).any():
        err.append("span > tuoi")
    return err


def feature_report(F: pd.DataFrame, meta: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    m = meta.set_index("sample_id").reindex(F.index)
    y = labels.set_index("sample_id")["y_true"].reindex(F.index)
    tr = m.split == "train"
    young = tr & m.age_bucket.isin(YOUNG)
    primary = set(spec.feature_names(spec.PRIMARY_CONFIG))
    rows = []
    for f in spec.FEATURES:
        x = F[f.name]
        r = {"feature": f.name, "group": f.group, "kind": f.kind, "risks": "|".join(f.risks),
             "in_primary_no_age_rec": f.name in primary}
        for sp in dl.SPLITS:
            r[f"nan_rate_{sp}"] = round(float(x[m.split == sp].isna().mean()), 4)
        r["zero_rate_all"] = round(float((x == 0).mean()), 4)
        r["train_median_P"] = float(x[tr & (y == 1)].median())
        r["train_median_BE"] = float(x[tr & (y == 0)].median())
        a = auc(x[tr], y[tr])
        r["train_auc"] = round(a, 4) if a == a else np.nan
        ay = auc(x[young], y[young])
        r["train_auc_age_lt30d"] = round(ay, 4) if ay == ay else np.nan
        rho = spearman(x[tr], F.age_days[tr])
        r["train_spearman_with_age"] = round(rho, 4) if rho == rho else np.nan
        r["shortcut_flag"] = bool(a == a and abs(a - 0.5) >= SHORTCUT_AUC - 0.5)
        rows.append(r)
    return pd.DataFrame(rows)


def build_set(set_name: str, paths: dl.BenchmarkPaths, out_dir: Path, report_dir: Path) -> dict:
    bd = dl.load_benchmark(set_name, paths)
    e, prep_stats = prepare_events(bd.samples, bd.events)
    F = compute_features(e, bd.samples)

    expected = None
    mf = paths.manifest_file()
    if mf.exists():
        c = json.loads(mf.read_text(encoding="utf-8")).get("counts", {}).get(set_name)
        if c:
            expected = sum(v for sp in c.values() for v in sp.values())
    errors = validate(F, bd.samples, expected)

    d = out_dir / f"set_{set_name}"
    d.mkdir(parents=True, exist_ok=True)
    out = F.reset_index()
    out.to_parquet(d / "features.parquet", index=False)
    meta = bd.samples[["sample_id", "group_id", "split", "age_bucket"]]
    meta.to_csv(d / "meta.csv", index=False)
    man_sha = None
    if mf.exists():
        man_sha = json.loads(mf.read_text(encoding="utf-8"))["files"][f"samples_{set_name}"]["sha256"]
    spec_json = {
        "version": spec.VERSION, "set": set_name, "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_samples": len(F), "n_features": F.shape[1], "primary_config": spec.PRIMARY_CONFIG,
        "ablations": {k: spec.feature_names(k) for k in spec.ABLATIONS},
        "features": [{"name": f.name, "group": f.group, "kind": f.kind, "risks": list(f.risks),
                      "description": f.description} for f in spec.FEATURES],
        "stablecoins_usd_approx": {k: v[0] for k, v in spec.STABLECOINS.items()},
        "benchmark_samples_sha256": man_sha, "loader_stats": bd.stats, "prepare_stats": prep_stats,
        "validation_errors": errors,
    }
    (d / "feature_spec.json").write_text(json.dumps(spec_json, indent=2, ensure_ascii=False), encoding="utf-8")

    labels = dl.load_reference_labels(set_name, paths)          # chi cho bao cao chan doan
    rep = feature_report(F, meta, labels)
    report_dir.mkdir(parents=True, exist_ok=True)
    rep.to_csv(report_dir / f"feature_report_set_{set_name}.csv", index=False)
    return {"set": set_name, "F": F, "errors": errors, "prep": prep_stats, "loader": bd.stats, "report": rep,
            "split_counts": meta.split.value_counts().to_dict()}


def load_features(set_name: str, config: str = spec.PRIMARY_CONFIG, split: Optional[str] = None,
                  root: Path = ROOT, out_dir: str = OUT_DIR) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ma tran dau vao model: CHI cot dac trung cua cau hinh (index = sample_id) + meta de ghep."""
    d = Path(root) / out_dir / f"set_{set_name}"
    F = pd.read_parquet(d / "features.parquet").set_index("sample_id")
    meta = pd.read_csv(d / "meta.csv").set_index("sample_id").reindex(F.index)
    if split is not None:
        keep = meta.split == split
        F, meta = F[keep], meta[keep]
    X = F[spec.feature_names(config)]
    bad = set(X.columns) & set(spec.FORBIDDEN_MODEL_COLUMNS)
    if bad:
        raise ValueError(f"cot cam trong ma tran model: {bad}")
    return X, meta.reset_index()


def main(argv=None) -> int:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=list(dl.SETS), choices=list(dl.SETS))
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--report-dir", default=REPORT_DIR)
    a = ap.parse_args(argv)
    paths = dl.BenchmarkPaths()
    summary, all_err = [], []
    for s in a.sets:
        print(f"[..] set {s}")
        r = build_set(s, paths, ROOT / a.out_dir, ROOT / a.report_dir)
        F, rep = r["F"], r["report"]
        all_err += [f"{s}: {x}" for x in r["errors"]]
        print(f"  {len(F)} mau x {F.shape[1]} dac trung | split {r['split_counts']}")
        print(f"  cau hinh: " + ", ".join(f"{k}={len(spec.feature_names(k))}" for k in spec.ABLATIONS)
              + f" | chinh = {spec.PRIMARY_CONFIG}")
        print(f"  xu ly: {r['prep']}")
        top = rep.assign(d=(rep.train_auc - 0.5).abs()).sort_values("d", ascending=False).head(6)
        print("  AUC don bien tren train (|AUC-0.5| lon nhat):")
        print(top[["feature", "group", "train_auc", "train_auc_age_lt30d", "train_spearman_with_age",
                   "in_primary_no_age_rec"]].to_string(index=False))
        for k, v in {**r["prep"], **{f"loader_{x}": y for x, y in r["loader"].items() if x != "set"}}.items():
            summary.append({"set": s, "metric": k, "value": v})
        summary += [{"set": s, "metric": "n_samples", "value": len(F)},
                    {"set": s, "metric": "n_features", "value": F.shape[1]},
                    {"set": s, "metric": "n_shortcut_flags_train", "value": int(rep.shortcut_flag.sum())},
                    {"set": s, "metric": "n_shortcut_flags_primary",
                     "value": int((rep.shortcut_flag & rep.in_primary_no_age_rec).sum())},
                    {"set": s, "metric": "validation_errors", "value": "; ".join(r["errors"]) or "none"}]
    rd = ROOT / a.report_dir
    rd.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(rd / "build_summary.csv", index=False)
    print(f"\n-> {ROOT / a.out_dir}/set_X/ | {rd}")
    if all_err:
        print("[FAIL] " + "; ".join(all_err))
        return 2
    print("[OK] View 1: du mau, 62 dac trung, khong nhan/dinh danh trong ma tran, kiem tra dat")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
