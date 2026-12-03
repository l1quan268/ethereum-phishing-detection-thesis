"""
Chuan bi su kien cho View 1: chieu in/out/self, gia tri ETH, USD stablecoin, co tx tu ky.

Quy tac (giong nhau cho P va BE):
  - Chieu: in  = to == account va from != account
           out = from == account va to != account (ke ca to rong: tao hop dong)
           self = from == to == account   -> KHONG tinh vao dong tien va doi tac, co dem rieng
           other = khong khop (du lieu thieu from/to) -> chi tinh vao so su kien
  - ETH: chi normal + internal, is_error == 0, value_raw doc duoc. Don vi ETH = wei / 1e18.
         normal va internal la hai chuyen ETH KHAC NHAU (internal = lenh goi con trong tx),
         nen cong ca hai khong dem trung; van dem so cap normal/internal trung het
         (cung tx, from, to, value) de bao cao.
  - Token: khong quy doi don vi, tru 3 stablecoin (decimals co dinh trong spec).
  - value_raw rong / khong phai so -> NaN, khong cong, dem vao thong ke.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from src.benchmark.dataset_loader import FORBIDDEN_EVENT_COLUMNS, HIDDEN_SAMPLE_COLUMNS
from src.view1_account import spec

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
