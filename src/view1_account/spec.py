"""
View 1 feature specification (single source of truth). Xem docs/VIEW1_FEATURE_SPEC.md.

62 dac trung, 8 nhom. 4 cau hinh co dinh TRUOC thuc nghiem:
  full (62), no_age (58), no_age_rec (55, CAU HINH CHINH), no_time (49).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

VERSION = "view1-v1.0"
PRIMARY_CONFIG = "no_age_rec"

DAY = 86_400
HOUR = 3_600
REC_WINDOW_S = 24 * HOUR       # chi cua so 24 gio
BURST_WINDOW_S = HOUR

# Quy doi don vi stablecoin (xap xi 1 token = 1 USD). Khong dung danh tinh token nao khac.
STABLECOINS: Dict[str, Tuple[str, int]] = {
    "0xdac17f958d2ee523a2206206994597c13d831ec7": ("USDT", 6),
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": ("USDC", 6),
    "0x6b175474e89094c44da98b954eedeac495271d0f": ("DAI", 18),
}
SELECTOR_APPROVE = "0x095ea7b3"
SELECTOR_SET_APPROVAL_FOR_ALL = "0xa22cb465"
SELECTOR_TRANSFER = "0xa9059cbb"

GROUPS = ["act", "eth", "tok", "cp", "exe", "rhy", "age", "rec"]


@dataclass(frozen=True)
class Feature:
    name: str
    group: str
    kind: str          # count | amount | ratio | time | binary
    risks: Tuple[str, ...]
    description: str


def _f(name, kind, risks, desc):
    return Feature(name, name.split("_")[0], kind, tuple(risks), desc)


FEATURES: List[Feature] = [
    # ACT (12)
    _f("act_n_events", "count", [], "so su kien (dong) truoc t*"),
    _f("act_n_tx", "count", [], "so giao dich phan biet (nunique tx_hash)"),
    _f("act_n_normal_events", "count", [], "so su kien normal"),
    _f("act_n_internal_events", "count", ["PS"], "so su kien internal"),
    _f("act_n_erc20_events", "count", ["PS"], "so su kien erc20"),
    _f("act_n_tx_initiated", "count", [], "so tx tu ky (normal, from == account)"),
    _f("act_n_tx_in", "count", ["PS"], "so tx co it nhat 1 su kien chieu in"),
    _f("act_log_out_in_ratio", "ratio", [], "log((tx tu ky + 1) / (tx nhan + 1))"),
    _f("act_share_internal", "ratio", ["PS"], "ty le su kien internal"),
    _f("act_share_erc20", "ratio", ["PS"], "ty le su kien erc20"),
    _f("act_events_per_tx", "ratio", [], "so su kien / so giao dich"),
    _f("act_first_event_in", "binary", ["PS"], "su kien som nhat co chieu in"),
    # ETH (12) - normal + internal, is_error == 0, khong tinh self
    _f("eth_in_total", "amount", ["PS"], "tong ETH nhan"),
    _f("eth_out_total", "amount", [], "tong ETH gui"),
    _f("eth_net_flow", "amount", ["PS"], "ETH nhan - ETH gui (chua tru phi gas)"),
    _f("eth_in_mean", "amount", ["PS", "N"], "trung binh ETH nhan (> 0)"),
    _f("eth_in_max", "amount", ["PS"], "ETH nhan lon nhat"),
    _f("eth_in_min_nonzero", "amount", ["PS", "N"], "ETH nhan nho nhat (> 0)"),
    _f("eth_out_mean", "amount", ["N"], "trung binh ETH gui (> 0)"),
    _f("eth_out_max", "amount", [], "ETH gui lon nhat"),
    _f("eth_n_in", "count", ["PS"], "so su kien nhan ETH > 0"),
    _f("eth_n_out", "count", [], "so su kien gui ETH > 0"),
    _f("eth_out_in_ratio", "ratio", ["PS"], "ETH gui / ETH nhan"),
    _f("eth_share_internal_in", "ratio", ["PS"], "ty le ETH nhan qua internal"),
    # TOK (9) - erc20, khong cong luong giua cac token
    _f("tok_n_in", "count", ["PS"], "so su kien erc20 nhan"),
    _f("tok_n_out", "count", [], "so su kien erc20 gui"),
    _f("tok_n_distinct_in", "count", ["PS"], "so token phan biet da nhan"),
    _f("tok_n_distinct_out", "count", [], "so token phan biet da gui"),
    _f("tok_n_zero_value_in", "count", [], "so su kien erc20 nhan gia tri 0"),
    _f("tok_share_tx_with_token", "ratio", ["PS"], "ty le giao dich co su kien erc20"),
    _f("tok_stable_usd_in", "amount", ["PS"], "USD xap xi nhan qua USDT/USDC/DAI"),
    _f("tok_stable_usd_out", "amount", [], "USD xap xi gui qua USDT/USDC/DAI"),
    _f("tok_share_stable_events", "ratio", [], "ty le su kien erc20 la stablecoin"),
    # CP (6) - chi so luong doi tac, khong dung danh tinh
    _f("cp_n_in", "count", ["PS"], "so doi tac phan biet chieu in"),
    _f("cp_n_out", "count", [], "so doi tac phan biet chieu out"),
    _f("cp_n_total", "count", [], "so doi tac phan biet"),
    _f("cp_tx_per_cp", "ratio", ["N"], "so giao dich / so doi tac"),
    _f("cp_top_share", "ratio", ["N"], "ty le su kien voi doi tac nhieu nhat"),
    _f("cp_n_self", "count", [], "so su kien tu gui cho chinh minh"),
    # EXE (10) - tx tu ky (normal)
    _f("exe_n_contract_calls", "count", [], "tx tu ky co method_id"),
    _f("exe_share_contract_calls", "ratio", ["N"], "ty le tx tu ky co method_id"),
    _f("exe_n_distinct_methods", "count", [], "so method_id phan biet"),
    _f("exe_n_approve", "count", [], "so lan approve (0x095ea7b3)"),
    _f("exe_n_set_approval_for_all", "count", [], "so lan setApprovalForAll (0xa22cb465)"),
    _f("exe_n_transfer_call", "count", [], "so lan transfer token (0xa9059cbb)"),
    _f("exe_n_zero_value_calls", "count", [], "tx tu ky co value = 0"),
    _f("exe_n_failed", "count", [], "tx tu ky that bai"),
    _f("exe_failed_ratio", "ratio", ["N"], "ty le tx tu ky that bai"),
    _f("exe_gas_used_mean", "amount", ["N"], "trung binh gas_used cua tx tu ky"),
    # RHY (6) - khoang cach giua cac giao dich
    _f("rhy_gap_median_h", "time", ["AGE", "N"], "trung vi khoang cach giua cac tx (gio)"),
    _f("rhy_gap_min_s", "time", ["N"], "khoang cach nho nhat (giay)"),
    _f("rhy_gap_cv", "ratio", ["N"], "do lech chuan / trung binh khoang cach"),
    _f("rhy_gap_in_mean_h", "time", ["AGE", "PS", "N"], "trung binh khoang cach giua cac tx nhan (gio)"),
    _f("rhy_gap_out_mean_h", "time", ["AGE", "N"], "trung binh khoang cach giua cac tx tu ky (gio)"),
    _f("rhy_max_tx_1h", "count", [], "so tx lon nhat trong cua so 1 gio"),
    # AGE (4)
    _f("age_days", "time", ["AGE"], "tuoi vi tai t* (ngay)"),
    _f("age_active_span_days", "time", ["AGE"], "su kien cuoi - su kien dau (ngay)"),
    _f("age_n_active_days", "count", ["AGE"], "so ngay UTC co hoat dong"),
    _f("age_tx_per_day", "ratio", ["AGE"], "so tx / max(tuoi, 1 gio)"),
    # REC (3) - chi 24 gio
    _f("rec_hours_since_last", "time", ["REC", "PS"], "gio tu su kien cuoi den t*"),
    _f("rec_n_events_24h", "count", ["REC", "PS"], "so su kien trong [t* - 24h, t*)"),
    _f("rec_share_events_24h", "ratio", ["REC", "PS"], "ty le su kien trong 24h cuoi"),
]

FEATURE_NAMES: List[str] = [f.name for f in FEATURES]
FEATURE_BY_NAME = {f.name: f for f in FEATURES}

ABLATIONS: Dict[str, List[str]] = {
    "full": [],
    "no_age": ["age"],
    "no_age_rec": ["age", "rec"],
    "no_time": ["age", "rec", "rhy"],
}
EXPECTED_SIZES = {"full": 62, "no_age": 58, "no_age_rec": 55, "no_time": 49}

# Cot KHONG BAO GIO duoc vao ma tran model
FORBIDDEN_MODEL_COLUMNS = (
    "sample_id", "group_id", "address", "from_address", "to_address", "tx_hash", "token_address",
    "y_true", "label_ref", "source", "events_dir", "is_profit_sharing_tx", "in_sigmetrics_tx_log",
    "t_star_ts", "t_star_month", "t_star_utc", "age_bucket", "n_be_in_group", "first_activity_ts",
    "age_days_at_tstar", "split", "set", "role", "evidence_ts", "kind",
)


def feature_names(config: str = PRIMARY_CONFIG) -> List[str]:
    if config not in ABLATIONS:
        raise ValueError(f"cau hinh khong ton tai: {config}; chon trong {list(ABLATIONS)}")
    drop = set(ABLATIONS[config])
    return [f.name for f in FEATURES if f.group not in drop]


def _self_check() -> None:
    assert len(FEATURES) == 62, len(FEATURES)
    assert len(set(FEATURE_NAMES)) == 62
    assert all(f.group in GROUPS for f in FEATURES)
    for cfg, n in EXPECTED_SIZES.items():
        assert len(feature_names(cfg)) == n, (cfg, len(feature_names(cfg)))
    assert not set(FEATURE_NAMES) & set(FORBIDDEN_MODEL_COLUMNS)


_self_check()
