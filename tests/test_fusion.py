"""Unit test cho src/fusion/ (7 cau hinh, has_v2 masking, PUTrainer, Evaluator)."""
import numpy as np
import pandas as pd
import pytest
from torch.utils.data import DataLoader

torch = pytest.importorskip("torch")

from src.fusion.dataset import MultiViewDataset, fusion_collate_fn  # noqa: E402
from src.fusion.encoders import View1MLPEncoder, View2SequenceEncoder, View3EmbeddingEncoder, View3GraphEncoder  # noqa: E402
from src.fusion.evaluator import evaluate_logits  # noqa: E402
from src.fusion.model import VALID_COMBOS, FusionClassifier  # noqa: E402
from src.fusion.trainer import PUTrainer, TrainConfig, nnpu_prior_u, resolve_prior  # noqa: E402
from src.view2_sequence.encoder import TOKENS  # noqa: E402
from src.view3_egograph.common import EDGE_DIM, NODE_DIM, pack_graphs  # noqa: E402
from src.view3_egograph.dataset import View3GraphStore  # noqa: E402


def _make_dummy_inputs(n=12, max_len=6, seed=0):
    rng = np.random.default_rng(seed)
    sids = [f"S{i}" for i in range(n)]
    x1 = rng.normal(size=(n, 55)).astype(np.float32)
    x3 = rng.normal(size=(n, 64)).astype(np.float32)
    v2 = {k: np.zeros((n, max_len), dtype=np.int32) for k in TOKENS}
    mask = np.zeros((n, max_len), dtype=np.uint8)
    for i in range(n):
        slen = 0 if i == 0 else int(rng.integers(2, max_len + 1))
        if slen > 0:
            for k in TOKENS:
                v2[k][i, :slen] = rng.integers(1, 5, size=slen)
            mask[i, :slen] = 1
    v2["mask"] = mask
    idx2 = pd.DataFrame({"sample_id": sids})
    y = np.array([1 if i % 3 == 0 else 0 for i in range(n)], dtype=int)
    return sids, x1, v2, idx2, x3, y


@pytest.mark.parametrize("combo", VALID_COMBOS)
def test_all_7_combos_forward_and_backward(combo):
    sids, x1, v2, idx2, x3, y = _make_dummy_inputs()
    vocab = {k: 6 for k in TOKENS}
    ds = MultiViewDataset(sids, x1=x1, v2_data=v2, v2_index=idx2, x3=x3, labels=y)
    batch = next(iter(DataLoader(ds, batch_size=6, shuffle=False, collate_fn=fusion_collate_fn)))

    model = FusionClassifier(
        combo=combo,
        v1_encoder=View1MLPEncoder(55, hidden_dim=64) if "1" in combo else None,
        v2_encoder=View2SequenceEncoder(vocab, emb=16, hidden=64) if "2" in combo else None,
        v3_encoder=View3EmbeddingEncoder(64, hidden_dim=64) if "3" in combo else None,
    )
    z = model(batch)
    assert z.shape == (6,)
    assert torch.isfinite(z).all()
    z.pow(2).mean().backward()


def test_has_v2_empty_sequence_gets_zero_attention_weight():
    sids, x1, v2, idx2, x3, y = _make_dummy_inputs(n=4)
    vocab = {k: 6 for k in TOKENS}
    ds = MultiViewDataset(sids, x1=x1, v2_data=v2, v2_index=idx2, x3=x3, labels=y)
    batch = next(iter(DataLoader(ds, batch_size=4, shuffle=False, collate_fn=fusion_collate_fn)))
    assert batch["has_v2"].tolist() == [False, True, True, True]

    enc2 = View2SequenceEncoder(vocab, emb=16, hidden=64, dropout=0.0)
    with torch.no_grad():
        enc2.norm.bias.fill_(5.0)  # ngay ca khi LayerNorm.bias != 0
    model = FusionClassifier(
        combo="123",
        v1_encoder=View1MLPEncoder(55, hidden_dim=64, dropout=0.0),
        v2_encoder=enc2,
        v3_encoder=View3EmbeddingEncoder(64, hidden_dim=64, dropout=0.0),
        dropout=0.0,
    )
    _, alpha, view_mask = model.encode_views(batch)
    assert view_mask[0].tolist() == [True, False, True]
    assert alpha[0, 1].item() == 0.0
    assert torch.isclose(alpha[0].sum(), torch.tensor(1.0))


def test_nnpu_prior_formula_and_trainer_evaluator():
    pi = 0.35
    c = 0.5
    assert abs(nnpu_prior_u(c, pi) - ((1 - c) * pi / (1 - c * pi))) < 1e-12
    y_tr = np.array([1, 1, 0, 0, 0, 0])
    p_val, src = resolve_prior(0.5, "nnpu", y_train=y_tr, prior_mode="formula")
    assert "formula" in src and abs(p_val - nnpu_prior_u(0.5, 2 / 6)) < 1e-6

    sids, x1, v2, idx2, x3, y = _make_dummy_inputs(n=30, seed=1)
    vocab = {k: 6 for k in TOKENS}
    ds_tr = MultiViewDataset(sids[:18], x1=x1[:18], v2_data=v2, v2_index=idx2, labels=y[:18])
    ds_va = MultiViewDataset(sids[18:24], x1=x1[18:24], v2_data=v2, v2_index=idx2, labels=y[18:24])
    ds_te = MultiViewDataset(sids[24:], x1=x1[24:], v2_data=v2, v2_index=idx2, labels=y[24:])

    tr_loader = DataLoader(ds_tr, batch_size=9, shuffle=True, collate_fn=fusion_collate_fn)
    va_loader = DataLoader(ds_va, batch_size=6, shuffle=False, collate_fn=fusion_collate_fn)
    te_loader = DataLoader(ds_te, batch_size=6, shuffle=False, collate_fn=fusion_collate_fn)

    model = FusionClassifier(
        combo="12",
        v1_encoder=View1MLPEncoder(55, hidden_dim=64),
        v2_encoder=View2SequenceEncoder(vocab, emb=16, hidden=64),
    )
    trainer = PUTrainer(TrainConfig(fixed_epochs=2, loss="nnpu", seed=0))
    res = trainer.fit_eval(
        model, tr_loader, va_loader, te_loader,
        y_val=y[18:24], y_test=y[24:], prior=0.2, prior_source="test",
        meta_extra={"view_combination": "12", "cutoff": "temporal_default", "c": 0.5},
    )
    mt = res["metrics"]
    for key in ("pr_auc", "roc_auc", "ece", "brier", "macro_f1_tval", "macro_f1_05",
                "recall_p_tval", "recall_p_05", "prior_mode", "prior_value", "view_combination", "cutoff"):
        assert key in mt
    ev = evaluate_logits(y[24:], res["z_test"], res["t_val"])
    assert abs(ev["ece"] - mt["ece"]) < 1e-6


@pytest.mark.parametrize("combo", VALID_COMBOS)
def test_all_7_combos_with_real_view3_graphs_and_has_v3(tmp_path, combo):
    sids, x1, v2, idx2, _, y = _make_dummy_inputs(n=6)
    rng = np.random.default_rng(42)
    graphs = []
    for i in range(6):
        if i == 0:  # khong co doi tac -> has_v3 = False
            x = np.zeros((1, NODE_DIM), dtype=np.float32)
            x[0, 0] = 1.0
            graphs.append({
                "x": x, "edge_index": np.zeros((2, 0), dtype=np.int64),
                "edge_attr": np.zeros((0, EDGE_DIM), dtype=np.float32),
                "edge_ch": np.zeros((0,), dtype=np.int64),
                "n_neighbors": 0, "n_nn_edges": 0, "n_trunc": 0,
            })
        else:
            x = rng.normal(size=(3, NODE_DIM)).astype(np.float32)
            x[0] = 0.0; x[0, 0] = 1.0
            ei = np.array([[0, 1, 1], [1, 0, 2]], dtype=np.int64)
            ea = rng.normal(size=(3, EDGE_DIM)).astype(np.float32)
            ech = np.array([0, 1, 2], dtype=np.int64)
            graphs.append({
                "x": x, "edge_index": ei, "edge_attr": ea, "edge_ch": ech,
                "n_neighbors": 2, "n_nn_edges": 1, "n_trunc": 0,
            })
    npz_path = tmp_path / "view3_graphs.npz"
    np.savez(npz_path, **pack_graphs(graphs, sids))
    v3_store = View3GraphStore(npz_path).fit_scaler(sids[:4])

    vocab = {k: 6 for k in TOKENS}
    ds = MultiViewDataset(sids, x1=x1, v2_data=v2, v2_index=idx2, v3_store=v3_store, labels=y)
    batch = next(iter(DataLoader(ds, batch_size=6, shuffle=False, collate_fn=fusion_collate_fn)))
    assert batch["has_v3"].tolist() == [False, True, True, True, True, True]

    model = FusionClassifier(
        combo=combo,
        v1_encoder=View1MLPEncoder(55, hidden_dim=64) if "1" in combo else None,
        v2_encoder=View2SequenceEncoder(vocab, emb=16, hidden=64) if "2" in combo else None,
        v3_encoder=View3GraphEncoder(hidden=64) if "3" in combo else None,
    )
    z = model(batch)
    assert z.shape == (6,)
    assert torch.isfinite(z).all()
    z.pow(2).mean().backward()

    if combo == "123":
        _, alpha, view_mask = model.encode_views(batch)
        assert view_mask[0].tolist() == [True, False, False]
        assert alpha[0, 2].item() == 0.0
        assert torch.isclose(alpha[0].sum(), torch.tensor(1.0))


def test_resolve_v2_dir_fallback_and_v1_layernorm(tmp_path):
    from src.fusion.train_fusion import _resolve_v2_dir
    base_dir = tmp_path / "data/processed/view2/extended_dup1/set_A"
    base_dir.mkdir(parents=True)
    (base_dir / "view2_sequences.npz").write_bytes(b"ok")
    assert _resolve_v2_dir(None, "extended_dup1", None, "A", root=tmp_path) == base_dir
    # Co file chia nhung thieu chuoi rieng -> bao loi ro rang, KHONG am tham dung chuoi mac dinh
    with pytest.raises(FileNotFoundError, match="v01_build_sequences"):
        _resolve_v2_dir(None, "extended_dup1", "splits/temporal_default.csv", "A", root=tmp_path)

    split_dir = tmp_path / "data/processed/view2/extended_dup1/temporal_default/set_A"
    split_dir.mkdir(parents=True)
    (split_dir / "view2_sequences.npz").write_bytes(b"split")
    assert _resolve_v2_dir(None, "extended_dup1", "splits/temporal_default.csv", "A", root=tmp_path) == split_dir
    # 10m_full.csv la ban sao tung byte cua temporal_default.csv -> dung chung chuoi qua SPLIT_ALIASES
    assert _resolve_v2_dir(None, "extended_dup1", "splits/10m_full.csv", "A", root=tmp_path) == split_dir
    with pytest.raises(FileNotFoundError):
        _resolve_v2_dir(None, "extended_dup1", "splits/6m_recent.csv", "A", root=tmp_path)

    sids, x1, v2, idx2, _, y = _make_dummy_inputs(n=4)
    vocab = {k: 6 for k in TOKENS}
    ds = MultiViewDataset(sids, x1=x1, v2_data=v2, v2_index=idx2, labels=y)
    batch = next(iter(DataLoader(ds, batch_size=4, shuffle=False, collate_fn=fusion_collate_fn)))
    model = FusionClassifier(
        combo="12",
        v1_encoder=View1MLPEncoder(55, hidden_dim=64),
        v2_encoder=View2SequenceEncoder(vocab, emb=16, hidden=64),
        v1_layernorm=True,
    )
    assert model.v1_norm is not None
    z = model(batch)
    assert z.shape == (4,)
    z.pow(2).mean().backward()


def test_merge_save_flag_cols_no_duplicate_when_old_file_lacks_column(tmp_path):
    """File cu chua co v3_drop_popularity: gop khong bien True thanh 1.0, chay lai khong sinh dong trung."""
    import pandas as pd
    from src.fusion.train_fusion import merge_save
    key = ["view_combination", "seed", "v3_drop_popularity"]
    path = tmp_path / "res.csv"
    pd.DataFrame([{"view_combination": "1", "seed": 0, "pr_auc": 0.5}]).to_csv(path, index=False)
    row = pd.DataFrame([{"view_combination": "123", "seed": 0, "v3_drop_popularity": True, "pr_auc": 0.9}])
    merge_save(row, path, key, csv=True)
    merge_save(row.assign(pr_auc=0.8), path, key, csv=True)
    out = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert len(out) == 2
    r = out[out.view_combination == "123"].iloc[0]
    assert r.v3_drop_popularity == "True" and float(r.pr_auc) == 0.8
    assert out[out.view_combination == "1"].iloc[0].v3_drop_popularity == ""
