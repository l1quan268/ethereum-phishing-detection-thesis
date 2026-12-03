"""Test View 1 (spec, prepare, features, build_features) tren du lieu gia lap; khong can du lieu that, khong goi API."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmark import dataset_loader as dl  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account.build_features import build_set, load_features, validate  # noqa: E402
from src.view1_account.features import compute_features  # noqa: E402
from src.view1_account.prepare import prepare_events  # noqa: E402

A = "0x" + "a" * 40
C1, C2, C3 = "0x" + "c" * 40, "0x" + "d" * 40, "0x" + "e" * 40
USDT = "0xdac17f958d2ee523a2206206994597c13d831ec7"
DAI = "0x6b175474e89094c44da98b954eedeac495271d0f"
OTHER_TOKEN = "0x" + "f" * 40
T = 1_700_000_000
H, D = 3600, 86400


def ev(ts, src, frm, to, value="0", h=None, method="", err=0, token="", dec=None, gas=None, sid="S1"):
    return {"sample_id": sid, "source": src, "tx_hash": h or f"0x{ts}{src}", "block_number": ts // 12,
            "timestamp": ts, "tx_index": 1, "trace_id": None, "from_address": frm, "to_address": to,
            "value_raw": value, "token_address": token, "token_decimal": dec, "method_id": method,
            "function_name": "", "call_type": "", "is_error": err, "contract_created": "", "gas_used": gas}


def run(rows, address=A, tstar=T, sid="S1"):
    samples = pd.DataFrame({"sample_id": [sid], "address": [address], "t_star_ts": [tstar]})
    e, st = prepare_events(samples, pd.DataFrame(rows))
    return compute_features(e, samples).iloc[0], st


def test_spec_sizes_and_primary():
    assert len(spec.FEATURE_NAMES) == 62
    assert {k: len(spec.feature_names(k)) for k in spec.ABLATIONS} == {"full": 62, "no_age": 58,
                                                                       "no_age_rec": 55, "no_time": 49}
    assert spec.PRIMARY_CONFIG == "no_age_rec"
    assert not any(n.startswith(("age_", "rec_")) for n in spec.feature_names("no_age_rec"))
    assert not any(n.startswith(("age_", "rec_", "rhy_")) for n in spec.feature_names("no_time"))
    assert not set(spec.FEATURE_NAMES) & set(spec.FORBIDDEN_MODEL_COLUMNS)


def test_tx_vs_event_and_no_double_count_eth():
    h = "0xtx1"
    f, st = run([ev(T - 2 * H, "normal", A, C1, str(10 ** 18), h=h, method="0x12345678", gas=50000),
                 ev(T - 2 * H, "internal", C1, A, str(5 * 10 ** 17), h=h),
                 ev(T - 2 * H, "erc20", C1, A, "2000000", h=h, token=USDT, dec=6)])
    assert f.act_n_events == 3 and f.act_n_tx == 1 and f.act_events_per_tx == 3
    assert f.act_n_tx_initiated == 1 and f.act_n_tx_in == 1
    assert f.eth_out_total == pytest.approx(1.0) and f.eth_in_total == pytest.approx(0.5)
    assert f.eth_share_internal_in == pytest.approx(1.0)
    assert f.tok_stable_usd_in == pytest.approx(2.0)
    assert f.exe_n_contract_calls == 1 and f.exe_gas_used_mean == 50000
    assert st["normal_internal_identical_pairs"] == 0


def test_normal_internal_identical_pair_is_reported():
    _, st = run([ev(T - H, "normal", C1, A, "7", h="0xdup"), ev(T - H, "internal", C1, A, "7", h="0xdup")])
    assert st["normal_internal_identical_pairs"] == 1


def test_self_transfer_excluded_from_flows_and_counterparties():
    f, st = run([ev(T - H, "normal", A, A, str(5 * 10 ** 18))])
    assert st["direction_self"] == 1
    assert f.eth_in_total == 0 and f.eth_out_total == 0
    assert f.cp_n_total == 0 and f.cp_n_self == 1
    assert f.act_n_tx_initiated == 1 and f.act_n_events == 1


def test_failed_tx_excluded_from_value():
    f, st = run([ev(T - H, "normal", A, C1, str(3 * 10 ** 18), err=1), ev(T - 2 * H, "normal", C1, A, str(10 ** 18))])
    assert f.eth_out_total == 0 and f.exe_n_failed == 1 and f.exe_failed_ratio == 1.0
    assert st["eth_failed_excluded"] == 1


def test_big_and_missing_values():
    big = "123456789012345678901234567890"                       # > 2^63 wei
    f, st = run([ev(T - H, "normal", C1, A, big), ev(T - 2 * H, "normal", C2, A, "")])
    assert f.eth_in_total == pytest.approx(int(big) / 1e18)
    assert st["value_unparsed"] == 1
    assert f.act_n_events == 2


def test_token_units_never_mixed():
    f, _ = run([ev(T - H, "erc20", C1, A, str(10 ** 30), token=OTHER_TOKEN, dec=18),
                ev(T - 2 * H, "erc20", C2, A, str(10 ** 18), token=DAI, dec=18),
                ev(T - 3 * H, "erc20", C3, A, "0", token=OTHER_TOKEN, dec=18)])
    assert f.tok_stable_usd_in == pytest.approx(1.0)               # chi DAI, token khac khong cong
    assert f.tok_n_distinct_in == 2 and f.tok_n_in == 3 and f.tok_n_zero_value_in == 1
    assert f.tok_share_stable_events == pytest.approx(1 / 3)
    assert f.eth_in_total == 0


def test_nan_policy_for_undefined_features():
    f, _ = run([ev(T - H, "normal", C1, A, str(10 ** 18))])
    assert f.eth_out_total == 0 and np.isnan(f.eth_out_mean)
    assert np.isnan(f.exe_failed_ratio) and np.isnan(f.exe_gas_used_mean)
    assert np.isnan(f.rhy_gap_median_h) and f.eth_out_in_ratio == 0
    assert f.rhy_max_tx_1h == 1
    assert f.act_first_event_in == 1


def test_time_rhythm_age_and_recency():
    f, _ = run([ev(T - 48 * H, "normal", C1, A, "1", h="0x1"), ev(T - int(47.5 * H), "normal", C2, A, "1", h="0x2"),
                ev(T - H, "normal", A, C3, "1", h="0x3")])
    assert f.rhy_gap_min_s == pytest.approx(0.5 * H)
    assert f.rhy_gap_median_h == pytest.approx((0.5 + 46.5) / 2)
    assert f.rhy_max_tx_1h == 2
    assert f.rhy_gap_in_mean_h == pytest.approx(0.5)
    assert f.age_days == pytest.approx(2.0) and f.age_active_span_days == pytest.approx(47 / 24)
    assert f.rec_hours_since_last == pytest.approx(1.0) and f.rec_n_events_24h == 1
    assert f.rec_share_events_24h == pytest.approx(1 / 3)


def test_missing_from_to_counted_but_not_a_counterparty():
    f, st = run([ev(T - H, "normal", "", "", "1"), ev(T - 2 * H, "normal", C1, A, "1")])
    assert st["direction_other"] == 1 and f.act_n_events == 2 and f.cp_n_total == 1


def test_rejects_future_events_and_label_columns():
    s = pd.DataFrame({"sample_id": ["S1"], "address": [A], "t_star_ts": [T]})
    with pytest.raises(ValueError):
        prepare_events(s, pd.DataFrame([ev(T, "normal", C1, A, "1")]))
    with pytest.raises(ValueError):
        prepare_events(s, pd.DataFrame([ev(T - 1, "normal", C1, A, "1")]).assign(is_profit_sharing_tx=True))
    with pytest.raises(ValueError):
        prepare_events(s.assign(y_true=1), pd.DataFrame([ev(T - 1, "normal", C1, A, "1")]))


def test_deterministic_and_validated():
    rows = [ev(T - k * H, "normal", C1 if k % 2 else A, A if k % 2 else C2, str(k), h=f"0x{k}") for k in range(1, 9)]
    s = pd.DataFrame({"sample_id": ["S1"], "address": [A], "t_star_ts": [T]})
    e1, _ = prepare_events(s, pd.DataFrame(rows))
    e2, _ = prepare_events(s, pd.DataFrame(rows[::-1]))
    F1, F2 = compute_features(e1, s), compute_features(e2, s)
    pd.testing.assert_frame_equal(F1, F2)
    assert validate(F1, s, 1) == []
    assert validate(F1.assign(act_n_events=-1), s, 1)


# ------------------------------------------------------------ end-to-end tren benchmark gia lap
def _sample_rows(set_name, gid, sp, t, members):
    out = []
    for sid, addr, lab, first in members:
        out.append({"sample_id": f"G{gid:05d}_{sid}", "group_id": f"G{gid:05d}", "set": set_name, "address": addr,
                    "source": "daas" if lab == "P" else "real_cats",
                    "events_dir": "data/interim/daas_accounts" if lab == "P" else "data/interim/benign_pool",
                    "label_ref": lab, "y_true": int(lab == "P"), "split": sp, "t_star_ts": t, "t_star_utc": "",
                    "t_star_month": "", "first_activity_ts": first, "age_days_at_tstar": (t - first) / D,
                    "age_bucket": "1-7d", "n_be_in_group": sum(m[2] == "BE" for m in members)})
    return out


@pytest.fixture
def bench(tmp_path):
    times = {"train": int(pd.Timestamp("2023-11-14", tz="UTC").timestamp()),
             "val": int(pd.Timestamp("2024-02-01", tz="UTC").timestamp()),
             "test": int(pd.Timestamp("2024-05-01", tz="UTC").timestamp())}
    p_rows, be_rows, samples = [], [], {"A": [], "B": [], "C": []}
    gid = 0
    for sp, t in times.items():
        for k in range(2):
            p, b1, b2 = (f"0x{gid:02d}{c * 38}" for c in "pbq")
            for addr, rows, first in [(p, p_rows, t - 3 * D), (b1, be_rows, t - 3 * D), (b2, be_rows, t - 2 * D)]:
                r1 = ev(first, "normal", C1, addr, str(10 ** 17), h=f"0x{addr[-6:]}1", sid=None)
                r2 = ev(t - 5 * H, "internal", C2, addr, str(10 ** 16), h=f"0x{addr[-6:]}2", sid=None)
                for r in (r1, r2):
                    r.pop("sample_id")
                    r["target_address"] = addr
                    r["is_profit_sharing_tx"] = (addr == p and r is r2)
                    rows.append(r)
            mem = [("P", p, "P", t - 3 * D), ("BE1", b1, "BE", t - 3 * D), ("BE2", b2, "BE", t - 2 * D)]
            samples["A"] += _sample_rows("A", gid, sp, t, mem)
            samples["B"] += _sample_rows("B", gid, sp, t, mem)
            samples["C"] += _sample_rows("C", gid, sp, t - D, mem)
            gid += 1
    for name, rows in [("daas_accounts", p_rows), ("benign_pool", be_rows)]:
        d = tmp_path / "data/interim" / name
        d.mkdir(parents=True)
        df = pd.DataFrame(rows)
        for c in ["tx_index", "token_decimal", "gas_used"]:
            df[c] = df[c].astype("Int64")
        df.to_parquet(d / "events.parquet", index=False)
    (tmp_path / "data/interim/benchmark_daas").mkdir(parents=True)
    for s, rows in samples.items():
        pd.DataFrame(rows).to_csv(tmp_path / f"data/interim/benchmark_daas/samples_{s}.csv", index=False)
    dl.clear_cache()
    return tmp_path


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_build_end_to_end(bench):
    paths = dl.BenchmarkPaths(root=bench)
    for s in dl.SETS:
        r = build_set(s, paths, bench / "out", bench / "rep")
        assert r["errors"] == []
        F = pd.read_parquet(bench / "out" / f"set_{s}" / "features.parquet")
        assert len(F) == 18 and F.shape[1] == 63 and list(F.columns) == ["sample_id"] + spec.FEATURE_NAMES
        meta = pd.read_csv(bench / "out" / f"set_{s}" / "meta.csv")
        assert list(meta.columns) == ["sample_id", "group_id", "split", "age_bucket"]
        js = json.loads((bench / "out" / f"set_{s}" / "feature_spec.json").read_text(encoding="utf-8"))
        assert js["primary_config"] == "no_age_rec" and js["n_features"] == 62
        rep = pd.read_csv(bench / "rep" / f"feature_report_set_{s}.csv")
        assert len(rep) == 62 and "train_auc" in rep.columns
        X, m = load_features(s, "no_age_rec", "train", root=bench, out_dir="out")
        assert X.shape == (6, 55) and set(m.split) == {"train"}
        assert not set(X.columns) & set(spec.FORBIDDEN_MODEL_COLUMNS)
    FA = pd.read_parquet(bench / "out/set_A/features.parquet").set_index("sample_id")
    FB = pd.read_parquet(bench / "out/set_B/features.parquet").set_index("sample_id")
    p_ids = [i for i in FA.index if i.endswith("_P")]
    assert (FA.loc[p_ids, "act_n_internal_events"] == 1).all()
    assert (FB.loc[p_ids, "act_n_internal_events"] == 0).all()       # set B: PS da bi bo


REAL = ROOT / "data/processed/view1"


@pytest.mark.skipif(not (REAL / "set_C" / "features.parquet").exists(), reason="chua build View 1 tren du lieu that")
def test_real_outputs_complete():
    for s, n in {"A": 6583, "B": 5011, "C": 2366}.items():
        F = pd.read_parquet(REAL / f"set_{s}" / "features.parquet")
        assert len(F) == n and list(F.columns) == ["sample_id"] + spec.FEATURE_NAMES
        assert F["sample_id"].is_unique
        for cfg, k in spec.EXPECTED_SIZES.items():
            X, _ = load_features(s, cfg)
            assert X.shape == (n, k)
