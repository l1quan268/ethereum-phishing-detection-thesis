"""Kiem thu View 3 (ego-graph 1-hop): khong goi API, khong can du lieu that."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.view3_egograph import common as C
from src.view3_egograph.dataset import View3Dataset, View3GraphStore, view3_collate_fn
from src.view3_egograph.encoder import View3Classifier, View3GraphEncoder

CEN = "0xcenter0000000000000000000000000000000000"
NB = ["0x" + f"{i:040x}" for i in range(1, 8)]
T = 1_700_000_000


def ev(rows):
    cols = ["source", "from_address", "to_address", "value_raw", "token_decimal", "timestamp", "is_error"]
    return pd.DataFrame([dict(zip(cols, r)) for r in rows], columns=cols)


def center_events():
    return ev([
        ("normal", NB[0], CEN, str(10**18), None, T - 100, 0),      # nhan 1 ETH tu NB0
        ("normal", NB[0], CEN, str(10**18), None, T - 50, 0),
        ("normal", CEN, NB[1], str(5 * 10**17), None, T - 10, 0),  # gui NB1
        ("erc20", NB[2], CEN, str(500 * 10**6), 6, T - 5000, 0),   # nhan token NB2
        ("normal", CEN, CEN, "1", None, T - 3, 0),                 # tu gui -> bo
        ("erc20", C.ZERO_ADDR, CEN, "1", 18, T - 2, 0),            # mint -> bo
        ("nft", NB[3], CEN, "1", None, T - 1, 0),                  # loai khac -> bo
    ])


def hist(rows):
    return pd.DataFrame(rows, columns=C.HIST_COLS)


def test_center_rows_and_topk():
    r = C.center_rows(center_events(), CEN)
    assert set(r["cp"]) == {NB[0], NB[1], NB[2]}
    assert set(r.loc[r.cp == NB[1], "dir"]) == {"out"}
    assert np.isclose(r.loc[r.cp == NB[2], "tok"].iloc[0], 500.0)
    assert C.select_top_k(r, 2) == [NB[1], NB[0]]                   # gan t* nhat truoc
    assert C.select_top_k(r, 2) == C.select_top_k(r.sample(frac=1, random_state=1), 2)


def test_neighbor_features_cut_and_exclude_center():
    h = hist([
        ("h1", T - 10_000, NB[5], NB[0], "normal", 2.0, 0.0, 0.0),
        ("h2", T - 5_000, NB[0], NB[6], "erc20", 0.0, 9.0, 0.0),
        ("h3", T - 20, NB[0], CEN, "normal", 1.0, 0.0, 0.0),       # co vi tam -> bo
        ("h4", T + 10, NB[0], NB[5], "normal", 7.0, 0.0, 0.0),     # sau t* -> bo
    ])
    v = C.neighbor_node_features(h, CEN, T, {"address": NB[0], "truncated": True, "first_ts": T - 50 * 86400})
    f = dict(zip(C.NODE_FEATS, v))
    assert f["has_history"] == 1 and f["truncated"] == 1
    assert np.isclose(f["log_n_tx"], np.log1p(2))
    assert np.isclose(f["log_val_in_eth"], np.log1p(2.0))
    assert np.isclose(f["log_age_days"], np.log1p(50))
    assert f["share_erc20"] == 0.5
    v0 = C.neighbor_node_features(None, CEN, T, {"address": NB[0]})
    assert v0[1] == 0


def test_neighbor_edges_dedup_and_rules():
    tx = ("x1", T - 30, NB[0], NB[1], "normal", 3.0, 0.0, 0.0)
    hs = {NB[0]: hist([tx, ("x2", T + 1, NB[0], NB[1], "normal", 1.0, 0.0, 0.0)]),
          NB[1]: hist([tx, ("x3", T - 40, NB[1], CEN, "normal", 1.0, 0.0, 0.0)])}
    e = C.neighbor_edges(hs, [NB[0], NB[1]], CEN, T)
    assert len(e) == 1 and e[0][0] == NB[0] and e[0][1] == NB[1]
    assert np.isclose(e[0][2][C.EDGE_FEATS.index("log_cnt")], np.log1p(1))
    assert e[0][2][C.EDGE_FEATS.index("is_nn")] == 1


def _store_fn():
    hs = {NB[0]: hist([("x1", T - 30, NB[0], NB[1], "normal", 3.0, 0.0, 0.0)]),
          NB[1]: hist([("x1", T - 30, NB[0], NB[1], "normal", 3.0, 0.0, 0.0)])}
    return (lambda a, t: hs.get(a)), (lambda a: {"address": a})


def test_build_graph_levels_and_channels():
    gh, gm = _store_fn()
    g = C.build_graph(center_events(), CEN, T, 64, gh, gm, "B")
    assert g["n_neighbors"] == 3 and g["x"].shape == (4, C.NODE_DIM) and g["x"][0, 0] == 1
    assert g["n_nn_edges"] == 1
    ch = g["edge_ch"]
    assert (ch == C.CH_SEND).sum() == 1 and (ch == C.CH_RECV).sum() == 2 and (ch == C.CH_ALL).sum() == 4
    send = g["edge_index"][:, ch == C.CH_SEND]
    assert send[0, 0] == 0                                              # canh gui di tu nut tam
    gA = C.build_graph(center_events(), CEN, T, 64, gh, gm, "A")
    assert gA["n_nn_edges"] == 0 and gA["x"][1:, 1].sum() == 0
    g0 = C.build_graph(ev([]), CEN, T, 64, gh, gm, "B")
    assert g0["n_neighbors"] == 0 and g0["edge_index"].shape == (2, 0)
    gk = C.build_graph(center_events(), CEN, T, 2, gh, gm, "B")
    assert gk["n_neighbors"] == 2


def _packed(tmp_path):
    gh, gm = _store_fn()
    gs = [C.build_graph(center_events(), CEN, T, 64, gh, gm, "B"),
          C.build_graph(ev([]), CEN, T, 64, gh, gm, "B"),
          C.build_graph(center_events().iloc[:3], CEN, T, 64, gh, gm, "B")]
    p = tmp_path / "g.npz"
    np.savez_compressed(p, **C.pack_graphs(gs, ["s0", "s1", "s2"]))
    return p


def test_store_dataset_encoder(tmp_path):
    st = View3GraphStore(_packed(tmp_path)).fit_scaler(["s0", "s2"])
    ds = View3Dataset(st, ["s0", "s1", "s2"], [1, 0, 0])
    b = view3_collate_fn([ds[i] for i in range(3)])
    assert b["has_v3"].tolist() == [True, False, True]
    assert b["v3_center"].tolist() == [0, 4, 5]
    enc = View3GraphEncoder()
    h = enc(b)
    assert h.shape == (3, 64) and torch.isfinite(h).all()
    m = View3Classifier()
    z = m(b)
    z.sum().backward()
    assert m.encoder.inp.weight.grad is not None and torch.isfinite(m.encoder.inp.weight.grad).all()


def test_encoder_invariant_to_neighbor_order(tmp_path):
    st = View3GraphStore(_packed(tmp_path))
    g = st.graph("s0")
    n = len(g["x"])
    perm = np.r_[0, np.random.default_rng(0).permutation(np.arange(1, n))]
    inv = np.argsort(perm)
    g2 = dict(g, x=g["x"][perm], edge_index=inv[g["edge_index"]])
    from src.view3_egograph.dataset import collate_graphs
    enc = View3GraphEncoder().eval()
    with torch.no_grad():
        h1 = enc(collate_graphs([g])); h2 = enc(collate_graphs([g2]))
    assert torch.allclose(h1, h2, atol=1e-5)


class FakeClient:
    def __init__(self, n_rows):
        self.n_rows, self.calls = n_rows, []

    def block_by_time(self, ts, closest="before"):
        return int(ts // 10)

    def query(self, **p):
        self.calls.append(p)
        if p["offset"] == 1:
            return {"status": "1", "result": [{"timeStamp": "1000", "hash": "f", "from": "a", "to": "b", "value": "0"}]}
        n = self.n_rows.get(p["action"], 0)
        end_ts = p["endblock"] * 10
        res = [{"hash": f"{p['action']}{i}", "timeStamp": str(end_ts - i), "from": NB[0], "to": NB[1],
                "value": str(10**18), "tokenDecimal": "18", "isError": "0"} for i in range(min(n, p["offset"]))]
        return {"status": "1" if res else "0", "result": res or "No transactions found"}

    def contract_creation(self, addrs):
        return [{"contractAddress": addrs[0], "timestamp": "5"}]


def test_collect_not_truncated():
    from src.view3_egograph.v00_collect_neighbors import collect_one
    cl = FakeClient({"txlist": 3, "txlistinternal": 0, "tokentx": 2})
    df, meta = collect_one(cl, NB[0], [T, T - 86400 * 40], max_records=10, max_chunks=4)
    assert not meta["truncated"] and meta["chunks"] == [T] and len(df) == 5
    assert all(c["sort"] == "desc" for c in cl.calls) and cl.calls[0]["endblock"] == (T - 1) // 10


def test_collect_truncated_adds_chunk_and_first_ts():
    from src.view3_egograph.v00_collect_neighbors import collect_one
    cl = FakeClient({"txlist": 50})
    old_t = T - 86400 * 60
    df, meta = collect_one(cl, NB[0], [T, old_t], max_records=10, max_chunks=4)
    assert meta["truncated"] and meta["first_ts"] == 1000
    assert meta["chunks"][0] == T and old_t in meta["chunks"]
    assert any(c["sort"] == "asc" and c["offset"] == 1 for c in cl.calls)


def test_neighbor_store_chunk_selection(tmp_path):
    from src.view3_egograph.neighbor_store import NeighborStore, append_manifest, write_history
    df = pd.DataFrame([("a", T - 5, NB[0], NB[1], "normal", 1.0, 0.0, 0.0, T),
                       ("b", T - 90 * 86400, NB[0], NB[1], "normal", 1.0, 0.0, 0.0, T - 80 * 86400)],
                      columns=C.HIST_COLS + ["chunk_tmax"])
    write_history(tmp_path, NB[0], df)
    append_manifest(tmp_path, [{"address": NB[0], "status": "ok", "n_rows": 2, "truncated": True,
                                "first_ts": 1, "chunks": [T, T - 80 * 86400], "is_contract": False}])
    st = NeighborStore(tmp_path)
    assert st.history(NB[0], T - 85 * 86400)["hash"].tolist() == ["b"]
    assert st.history(NB[0], T)["hash"].tolist() == ["a"]
    assert st.history(NB[1], T) is None and st.meta(NB[0])["truncated"]


def test_run_one_smoke(tmp_path):
    from src.view3_egograph.v02_train_gat import run_one
    gh, gm = _store_fn()
    rng = np.random.default_rng(0)
    gs, ids, y, sp = [], [], [], []
    for i in range(60):
        e = center_events() if i % 2 == 0 else center_events().iloc[:2]
        gs.append(C.build_graph(e, CEN, T, 64, gh, gm, "B"))
        ids.append(f"s{i}"); y.append(i % 2 == 0); sp.append(["train", "val", "test"][i % 3])
    p = tmp_path / "g.npz"; np.savez_compressed(p, **C.pack_graphs(gs, ids))
    st = View3GraphStore(p)
    y = np.asarray(y, int); sp = np.asarray(sp)
    st.fit_scaler([s for s, m in zip(ids, sp == "train") if m])
    a = SimpleNamespace(batch_size=8, hidden=16, dropout=0.0, layers=1, aggr="max", lr=1e-2, weight_decay=0.0,
                        fixed_epochs=0, max_epochs=5, patience=2, pn_weight="count")
    s_train = y[sp == "train"]
    info, z, h = run_one(st, ids, y, sp, s_train, "pn", 0.0, a, 0)
    assert z.shape == (60,) and h.shape == (60, 16) and info["best_epoch"] >= 1
    info2, _, _ = run_one(st, ids, y, sp, (s_train * (rng.random(len(s_train)) < 0.5)).astype(int), "nnpu", 0.3, a, 0)
    assert "nnpu_back_steps" in info2


class FakeBD:
    def __init__(self):
        self.samples = pd.DataFrame({"sample_id": ["G1_P", "G1_BE1"], "address": [CEN, NB[6]],
                                     "t_star_ts": [T, T - 86400], "split": ["train", "test"]})

    def iter_accounts(self, split=None):
        yield self.samples.iloc[0], center_events()
        yield self.samples.iloc[1], ev([])


def test_list_neighbors_and_build_set():
    from src.view3_egograph.v00_list_neighbors import collect
    from src.view3_egograph.v01_build_graphs import build_set, report
    df, per = collect(["A"], 2, loader=lambda s: FakeBD())
    assert set(df["address"]) == {NB[0], NB[1]} and json.loads(df.iloc[0]["t_star_list"]) == [T]
    assert per[0]["zero_neighbor_centers"] == 1
    packed, idx = build_set(FakeBD(), 64, "A", None)
    assert idx["n_neighbors"].tolist() == [3, 0] and packed["node_ptr"].tolist() == [0, 4, 5]
    rep = report(idx, pd.DataFrame({"sample_id": ["G1_P", "G1_BE1"], "y_true": [1, 0]}))
    assert set(rep["label"]) == {"P", "BE"}


def test_hub_chunks_overlap_not_double_counted(tmp_path):
    from src.view3_egograph.neighbor_store import NeighborStore, append_manifest, write_history
    tx = ("dup", T - 100 * 86400, NB[5], NB[0], "normal", 2.0, 0.0, 0.0)
    df = pd.DataFrame([tx + (T,), ("new", T - 10, NB[5], NB[0], "normal", 1.0, 0.0, 0.0, T),
                       tx + (T - 90 * 86400,)], columns=C.HIST_COLS + ["chunk_tmax"])
    write_history(tmp_path, NB[0], df)
    append_manifest(tmp_path, [{"address": NB[0], "status": "ok", "n_rows": 3, "truncated": True,
                                "first_ts": 1, "chunks": [T, T - 90 * 86400], "is_contract": False}])
    st = NeighborStore(tmp_path)
    h = st.history(NB[0], T)
    assert h["hash"].tolist().count("dup") == 1
    v = C.neighbor_node_features(h, CEN, T, st.meta(NB[0]))
    assert np.isclose(v[C.NODE_FEATS.index("log_n_tx")], np.log1p(2))
    assert np.isclose(v[C.NODE_FEATS.index("log_val_in_eth")], np.log1p(3.0))


# ------------------------------------------------------------------ bo dac trung nut truncated khi nap
def _packed_trunc(tmp_path):
    """npz gia co cot truncated (13) khac 0 o moi nut doi tac."""
    from src.view3_egograph.dataset import TRUNCATED_COL
    p = _packed(tmp_path)
    z = dict(np.load(p, allow_pickle=False))
    nptr = z["node_ptr"]
    for i in range(len(nptr) - 1):
        z["x"][nptr[i] + 1:nptr[i + 1], TRUNCATED_COL] = np.array([1.0, 0.0] * 64)[: nptr[i + 1] - nptr[i] - 1]
    assert (z["x"][:, TRUNCATED_COL] != 0).any()
    q = tmp_path / "g_trunc.npz"
    np.savez_compressed(q, **z)
    return q


def test_store_drops_truncated_by_default(tmp_path):
    from src.view3_egograph.dataset import TRUNCATED_COL
    assert TRUNCATED_COL == C.NODE_FEATS.index("truncated") == 13
    st = View3GraphStore(_packed_trunc(tmp_path))
    assert st.drop_truncated and (st.x[:, TRUNCATED_COL] == 0).all()
    st.fit_scaler(["s0", "s2"])
    for sid in ("s0", "s1", "s2"):
        assert (st.graph(sid)["x"][:, TRUNCATED_COL] == 0).all()


def test_store_keep_truncated(tmp_path):
    from src.view3_egograph.dataset import TRUNCATED_COL
    p = _packed_trunc(tmp_path)
    raw = np.load(p)["x"][:, TRUNCATED_COL]
    st = View3GraphStore(p, drop_truncated=False)
    assert not st.drop_truncated and np.array_equal(st.x[:, TRUNCATED_COL], raw)
    st.fit_scaler(["s0", "s2"])
    i = st.pos["s0"]
    g = st.graph("s0")["x"]
    assert np.array_equal(g[1:, TRUNCATED_COL], raw[st.nptr[i] + 1:st.nptr[i + 1]])   # cot nhi phan: khong chuan hoa


def test_drop_truncated_does_not_modify_file(tmp_path):
    from src.view3_egograph.dataset import TRUNCATED_COL
    p = _packed_trunc(tmp_path)
    before = np.load(p)["x"].copy()
    View3GraphStore(p).fit_scaler(["s0", "s2"])
    after = np.load(p)["x"]
    assert np.array_equal(before, after) and (after[:, TRUNCATED_COL] != 0).any()


def test_scaler_no_nan_with_dropped_column(tmp_path):
    st = View3GraphStore(_packed_trunc(tmp_path)).fit_scaler(["s0", "s2"])
    for sid in ("s0", "s1", "s2"):
        g = st.graph(sid)
        assert np.isfinite(g["x"]).all() and np.isfinite(g["edge_attr"]).all()


# ------------------------------------------------------------------ 6 dac trung do pho bien doi tac
def _pop_cols():
    from src.view3_egograph.dataset import POPULARITY_COLS, POPULARITY_FEATS
    assert POPULARITY_FEATS == ["log_n_tx", "log_deg_in", "log_deg_out", "log_val_in_eth", "log_val_out_eth",
                                "log_active_days"]
    assert POPULARITY_COLS == [C.NODE_FEATS.index(f) for f in POPULARITY_FEATS]
    return POPULARITY_COLS


def _packed_pop(tmp_path):
    """npz gia: 6 cot do pho bien khac 0 (va khac nhau) o moi nut, truncated cung khac 0."""
    cols = _pop_cols()
    p = _packed_trunc(tmp_path)
    z = dict(np.load(p, allow_pickle=False))
    rng = np.random.default_rng(0)
    z["x"][:, cols] = rng.uniform(0.5, 5.0, size=(len(z["x"]), len(cols))).astype(z["x"].dtype)
    q = tmp_path / "g_pop.npz"
    np.savez_compressed(q, **z)
    return q


def test_store_drops_popularity_by_default(tmp_path):
    cols = _pop_cols()
    st = View3GraphStore(_packed_pop(tmp_path))
    assert st.drop_popularity and (st.x[:, cols] == 0).all()
    st.fit_scaler(["s0", "s2"])
    assert (st.node_sd[cols] == 1.0).all() and (st.node_mu[cols] == 0.0).all()   # sd = 0 -> 1, khong chia cho 0
    for sid in ("s0", "s1", "s2"):
        assert (st.graph(sid)["x"][:, cols] == 0).all()                          # ca nut tam lan doi tac
    kept = [i for i in range(C.NODE_DIM) if i not in cols and i != 13]
    assert [C.NODE_FEATS[i] for i in kept] == ["is_center", "has_history", "log_age_days", "share_erc20",
                                               "share_internal", "err_rate", "is_contract"]


def test_store_keep_popularity(tmp_path):
    cols = _pop_cols()
    p = _packed_pop(tmp_path)
    raw = np.load(p)["x"][:, cols]
    st = View3GraphStore(p, drop_popularity=False)
    assert not st.drop_popularity and np.array_equal(st.x[:, cols], raw)
    assert st.drop_truncated and (st.x[:, 13] == 0).all()                         # 2 co doc lap
    st.fit_scaler(["s0", "s2"])
    assert (st.graph("s0")["x"][1:, cols] != 0).any()


def test_drop_popularity_does_not_modify_file(tmp_path):
    cols = _pop_cols()
    p = _packed_pop(tmp_path)
    before = np.load(p)["x"].copy()
    View3GraphStore(p).fit_scaler(["s0", "s2"])
    after = np.load(p)["x"]
    assert np.array_equal(before, after) and (after[:, cols] != 0).all()


def test_no_nan_when_truncated_and_popularity_dropped(tmp_path):
    cols = _pop_cols()
    st = View3GraphStore(_packed_pop(tmp_path)).fit_scaler(["s0", "s2"])
    assert np.isfinite(st.node_mu).all() and np.isfinite(st.node_sd).all() and (st.node_sd > 0).all()
    for sid in ("s0", "s1", "s2"):
        g = st.graph(sid)
        assert np.isfinite(g["x"]).all() and np.isfinite(g["edge_attr"]).all()
        assert (g["x"][:, cols + [13]] == 0).all()
