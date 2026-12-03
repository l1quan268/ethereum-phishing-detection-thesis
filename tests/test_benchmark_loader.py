"""Test src/benchmark/dataset_loader.py tren du lieu gia lap (khong can du lieu that, khong goi API).
Test cuoi dung du lieu that neu co trong workspace (tu dong bo qua neu khong co)."""
import json
import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmark import dataset_loader as dl  # noqa: E402

D = 86_400
T_TRAIN = int(pd.Timestamp("2023-11-14", tz="UTC").timestamp())
T_VAL = int(pd.Timestamp("2024-02-01", tz="UTC").timestamp())
T_TEST = int(pd.Timestamp("2024-05-01", tz="UTC").timestamp())


def _ev(addr, ts, ps=False, src="normal", h=None):
    return {"target_address": addr, "source": src, "tx_hash": h or f"0x{addr[-2:]}{ts}", "block_number": ts // 12,
            "timestamp": ts, "tx_index": 1, "trace_id": None, "from_address": "0xaa", "to_address": addr,
            "value_raw": "1", "token_address": "", "token_decimal": None, "method_id": "", "function_name": "",
            "call_type": "", "is_error": 0, "contract_created": "", "gas_used": 21000, "is_profit_sharing_tx": ps}


def _rows(set_name, gid, sp, t, members):
    out = []
    for sid, addr, lab, first in members:
        out.append({"sample_id": f"G{gid:05d}_{sid}", "group_id": f"G{gid:05d}", "set": set_name, "address": addr,
                    "source": "daas" if lab == "P" else "real_cats",
                    "events_dir": "data/interim/daas_accounts" if lab == "P" else "data/interim/benign_pool",
                    "label_ref": lab, "y_true": int(lab == "P"), "split": sp, "t_star_ts": t,
                    "t_star_utc": "", "t_star_month": "", "first_activity_ts": first,
                    "age_days_at_tstar": (t - first) / D, "age_bucket": "1-7d",
                    "n_be_in_group": sum(m[2] == "BE" for m in members)})
    return out


@pytest.fixture
def bench(tmp_path):
    T = T_TRAIN
    p_ev = pd.DataFrame([_ev("0xp1", T - 2 * D), _ev("0xp1", T - 2 * D),            # trung y het
                         _ev("0xp1", T - D, ps=True, src="internal"),                # PS
                         _ev("0xp1", T), _ev("0xp1", T + 5),                          # = t* va tuong lai
                         _ev("0xp2", T_VAL - 2 * D), _ev("0xp3", T_TEST - 3 * D)])
    be_ev = pd.DataFrame([_ev("0xb1", T - 3 * D), _ev("0xb1", T + 100), _ev("0xb2", T - 2 * D),
                          _ev("0xb3", T_VAL - 2 * D), _ev("0xb4", T_TEST - 2 * D), _ev("0xb5", T_TEST - 3 * D)])
    for c in ["tx_index", "token_decimal", "gas_used"]:
        p_ev[c] = p_ev[c].astype("Int64")
        be_ev[c] = be_ev[c].astype("Int64")
    (tmp_path / "data/interim/daas_accounts").mkdir(parents=True)
    (tmp_path / "data/interim/benign_pool").mkdir(parents=True)
    (tmp_path / "data/interim/benchmark_daas").mkdir(parents=True)
    p_ev.to_parquet(tmp_path / "data/interim/daas_accounts/events.parquet", index=False)
    be_ev.to_parquet(tmp_path / "data/interim/benign_pool/events.parquet", index=False)
    g0 = [("P", "0xp1", "P", T - 2 * D), ("BE1", "0xb1", "BE", T - 3 * D), ("BE2", "0xb2", "BE", T - 2 * D)]
    g1 = [("P", "0xp2", "P", T_VAL - 2 * D), ("BE1", "0xb3", "BE", T_VAL - 2 * D)]
    g2 = [("P", "0xp3", "P", T_TEST - 3 * D), ("BE1", "0xb4", "BE", T_TEST - 2 * D), ("BE2", "0xb5", "BE", T_TEST - 3 * D)]
    for s in ["A", "B"]:
        pd.DataFrame(_rows(s, 0, "train", T, g0) + _rows(s, 1, "val", T_VAL, g1) + _rows(s, 2, "test", T_TEST, g2)) \
            .to_csv(tmp_path / f"data/interim/benchmark_daas/samples_{s}.csv", index=False)
    pd.DataFrame(_rows("C", 0, "train", T - D, g0)).to_csv(tmp_path / "data/interim/benchmark_daas/samples_C.csv", index=False)
    dl.clear_cache()
    return dl.BenchmarkPaths(root=tmp_path)


def _ts(ev, sid):
    return sorted(ev.loc[ev.sample_id == sid, "timestamp"].tolist())


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_cut_strictly_before_tstar_and_dedupe(bench):
    ev, st = dl.load_events("A", bench, return_stats=True)
    assert _ts(ev, "G00000_P") == [T_TRAIN - 2 * D, T_TRAIN - D]       # bo = t*, tuong lai, dong trung
    assert _ts(ev, "G00000_BE1") == [T_TRAIN - 3 * D]                  # BE cung bi cat theo t* cua mau
    assert st["exact_duplicates_dropped"] == 1
    assert st["rows_after_tstar"] == 3
    assert st["samples_without_events"] == 0
    ev2, st2 = dl.load_events("A", bench, drop_exact_duplicates=False, return_stats=True)
    assert len(_ts(ev2, "G00000_P")) == 3 and st2["exact_duplicates_dropped"] == 0


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_set_B_removes_profit_sharing(bench):
    evA = dl.load_events("A", bench)
    ev, st = dl.load_events("B", bench, return_stats=True)
    assert _ts(ev, "G00000_P") == [T_TRAIN - 2 * D]
    assert st["ps_rows_removed"] == 1
    assert len(evA) - len(ev) == 1


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_set_C_uses_its_own_tstar(bench):
    ev = dl.load_events("C", bench)
    assert _ts(ev, "G00000_P") == [T_TRAIN - 2 * D]                    # t*_C = t*_A - 1 ngay
    assert _ts(ev, "G00000_BE1") == [T_TRAIN - 3 * D]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_public_outputs_have_no_label_columns(bench):
    bd = dl.load_benchmark("A", bench)
    assert list(bd.samples.columns) == dl.PUBLIC_SAMPLE_COLUMNS
    assert list(bd.events.columns) == dl.EVENT_COLUMNS
    for c in dl.HIDDEN_SAMPLE_COLUMNS:
        assert c not in bd.samples.columns
    for c in dl.FORBIDDEN_EVENT_COLUMNS:
        assert c not in bd.events.columns
    with pytest.raises(dl.BenchmarkIntegrityError):
        dl.assert_no_label_leakage(samples=bd.samples.assign(y_true=1))
    with pytest.raises(dl.BenchmarkIntegrityError):
        dl.assert_no_label_leakage(events=bd.events.assign(is_profit_sharing_tx=False))


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ids_and_split_preserved(bench):
    raw = dl.read_samples_raw("A", bench, verify=False).set_index("sample_id")
    pub = dl.load_samples("A", bench).set_index("sample_id")
    assert set(pub.index) == set(raw.index)
    assert (pub["group_id"] == raw.loc[pub.index, "group_id"]).all()
    assert (pub["split"] == raw.loc[pub.index, "split"]).all()
    assert (pub["t_star_ts"] == raw.loc[pub.index, "t_star_ts"]).all()
    assert pub.index.tolist() == dl.load_samples("A", bench).set_index("sample_id").index.tolist()  # tat dinh


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_reference_labels_are_separate(bench):
    lab = dl.load_reference_labels("A", bench)
    assert {"sample_id", "y_true", "split"} <= set(lab.columns)
    assert int(lab.y_true.sum()) == 3
    assert "y_true" not in dl.load_samples("A", bench).columns


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_split_and_iter_accounts(bench):
    bd = dl.load_benchmark("A", bench)
    s, e = bd.split("train")
    assert set(s.split) == {"train"} and set(e.sample_id) <= set(s.sample_id)
    for row, ev in bd.iter_accounts("train"):
        assert ev["timestamp"].is_monotonic_increasing
        assert (ev["timestamp"] < row["t_star_ts"]).all()


def test_manifest_verification(bench):
    with pytest.warns(UserWarning):
        assert dl.verify_manifest("A", bench) is False
    mf = bench.manifest_file()
    mf.parent.mkdir(parents=True, exist_ok=True)
    mf.write_text(json.dumps({"files": {"samples_A": {"sha256": dl.sha256(bench.samples_file("A"))}}}))
    assert dl.verify_manifest("A", bench) is True
    with open(bench.samples_file("A"), "a") as f:
        f.write("\n")
    with pytest.raises(dl.BenchmarkIntegrityError):
        dl.load_samples("A", bench)


def test_invalid_set_name(bench):
    with pytest.raises(ValueError):
        dl.load_samples("D", bench)


# ------------------------------------------------------------ du lieu that (neu co)
REAL = dl.BenchmarkPaths()
HAS_REAL = all(REAL.samples_file(s).exists() for s in dl.SETS) and (ROOT / REAL.p_events).exists() \
    and (ROOT / REAL.be_events).exists()


@pytest.mark.skipif(not HAS_REAL, reason="khong co du lieu benchmark that trong workspace")
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_real_benchmark_smoke():
    dl.clear_cache()
    expect = {"A": 6583, "B": 5011, "C": 2366}
    for s, n in expect.items():
        samples = dl.load_samples(s)
        assert len(samples) == n
        ev, st = dl.load_events(s, return_stats=True)
        assert st["samples_without_events"] == 0
        tmap = dict(zip(samples.sample_id, samples.t_star_ts))
        assert (ev["timestamp"] < ev["sample_id"].map(tmap)).all()
