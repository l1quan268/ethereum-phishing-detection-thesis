"""Test V01 (View 2 cap tai khoan) tren du lieu gia, khong can benchmark that."""
import numpy as np
import pandas as pd

from src.view2_sequence import v01_build_sequences as v

A = "0xaaa"
DAY = 86400


def ev_row(src, fr, to, ts, val, tok="", dec=18, mid="", err=0, block=None, txi=0):
    return {"sample_id": "s", "source": src, "tx_hash": f"h{ts}{fr}{to}", "block_number": block or ts,
            "timestamp": ts, "tx_index": txi, "trace_id": "", "from_address": fr, "to_address": to,
            "value_raw": str(val), "token_address": tok, "token_decimal": dec, "method_id": mid,
            "function_name": "", "call_type": "", "is_error": err, "contract_created": "", "gas_used": 0}


class FakeBD:
    def __init__(self, data):
        self.data = data                                   # split -> list[(row, ev)]

    def iter_accounts(self, split):
        yield from self.data.get(split, [])


def make_bd():
    e1 = pd.DataFrame([
        ev_row("normal", "0xbbb", A, 1000, 10**17),                  # in 0.1 ETH
        ev_row("normal", "0xbbb", A, 1000 + DAY, 10**17),            # lap, < 3 ngay -> gop
        ev_row("normal", "0xbbb", A, 1000 + 5 * DAY, 10**17),        # > 3 ngay -> khong gop
        ev_row("internal", "0xccc", A, 2000, 2 * 10**18),            # internal in
        ev_row("erc20", "0xddd", A, 3000, 500 * 10**6, tok="0xusdt", dec=6),
        ev_row("normal", A, "0xeee", 4000, 0, mid="0x095ea7b3"),     # out, approve
        ev_row("internal", "0xx1", "0xx2", 4500, 1),                 # vi khong tham gia -> bo
    ])
    e2 = pd.DataFrame([ev_row("erc20", "0xfff", "0xa2", 100, 10**18, tok="0xtok")])  # chi 1 su kien
    rows = [({"sample_id": "A_1_P", "address": A, "t_star_ts": 10**9}, e1),
            ({"sample_id": "A_2_BE", "address": "0xa2", "t_star_ts": 10**9}, e2)]
    return FakeBD({"train": rows, "val": [], "test": []})


def test_dedup_like_bert4eth():
    raw = v.account_elements(make_bd().data["train"][0][1], A, "extended")
    assert len(raw) == 6                                              # bo su kien trung gian
    merged = v.dedup(raw)
    nin = [e for e in merged if e["src"] == "normal" and e["dir"] == "in"]
    assert len(nin) == 2 and nin[0]["cnt"] == 2 and nin[0]["ts"] == 1000
    assert abs(nin[0]["val"] - 2 * 10**5) < 1e-6                      # micro-ETH cong lai


def test_strict_mode_only_normal():
    raw = v.account_elements(make_bd().data["train"][0][1], A, "strict")
    assert {e["src"] for e in raw} == {"normal"}


def test_buckets():
    assert v.eth_bucket(0) == 1 and v.eth_bucket(591) == 2 and v.eth_bucket(592) == 3
    assert v.eth_bucket(10**12) == 12
    assert v.cnt_bucket(8) == 8                                       # sua loi goc cua BERT4ETH
    assert v.cnt_bucket(7) == 7 and v.cnt_bucket(11) == 9 and v.cnt_bucket(21) == 10
    assert v.dt_bucket(None) == 1 and v.dt_bucket(0) == 2


def test_build_set_shapes_order_and_no_leak():
    arrays, index, spec = v.build_set(make_bd(), max_len=4, min_method_count=1)
    assert arrays["dir"].shape == (2, 4) and arrays["mask"].shape == (2, 4)
    assert index.loc[0, "seq_len"] == 4 and index.loc[0, "truncated"] == 1   # 5 phan tu sau gop, L = 4
    assert index.loc[1, "seq_len"] == 1 and arrays["mask"][1].tolist() == [1, 0, 0, 0]
    # chi con so nguyen, khong co chuoi dia chi / hash
    for k in v.TOKENS:
        assert np.issubdtype(arrays[k].dtype, np.integer)
    # thu tu tang dan: phan tu cuoi la giao dich muon nhat (normal in tai 1000 + 5 ngay)
    last = index.loc[0, "seq_len"] - 1
    assert arrays["dir"][0, last] == v.DIR["in"] and arrays["src"][0, last] == v.SRC["normal"]
    assert spec["method_vocab"]["0x095ea7b3"] in arrays["method"][0].tolist()
    # pad = 0 o moi token
    assert all(arrays[k][1, 1:].sum() == 0 for k in v.TOKENS)
    # erc20 dung ma rieng >= 13
    assert set(arrays["amt"][arrays["src"] == v.SRC["erc20"]]) <= set(range(13, 30))


def test_length_report():
    _, index, _ = v.build_set(make_bd(), max_len=4, min_method_count=1)
    rep = v.length_report(index, "A", "extended", True)
    assert list(rep.split) == ["train", "val", "test"]
    assert rep.loc[0, "n"] == 2


def test_split_override_fits_spec_only_on_train(tmp_path):
    e_tr = pd.DataFrame([ev_row("normal", A, "0xeee", 1000, 0, mid="0xaaaaaaaa")])
    e_te = pd.DataFrame([ev_row("normal", "0xa2", "0xeee", 2000, 0, mid="0xbbbbbbbb")])
    bd = FakeBD({
        "train": [({"sample_id": "S_1", "address": A, "t_star_ts": 10**9}, e_tr),
                  ({"sample_id": "S_2", "address": "0xa2", "t_star_ts": 10**9}, e_te)],
        "val": [], "test": [],
    })
    sf = tmp_path / "split.csv"
    pd.DataFrame([
        {"sample_id": "S_1", "custom_split": "train"},
        {"sample_id": "S_2", "custom_split": "test"},
    ]).to_csv(sf, index=False)

    ov = v.load_split_override(sf, split_col="custom_split")
    arrays, index, spec = v.build_set(bd, max_len=4, min_method_count=1, split_override=ov)
    assert index.set_index("sample_id")["split"].to_dict() == {"S_1": "train", "S_2": "test"}
    assert "0xaaaaaaaa" in spec["method_vocab"]
    assert "0xbbbbbbbb" not in spec["method_vocab"]
    assert arrays["method"][1, 0] == spec["method_vocab"]["<unk>"]
