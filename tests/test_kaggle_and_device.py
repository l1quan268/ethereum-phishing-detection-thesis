"""Tests for --device auto|cpu|cuda, writable --out-dir, and scripts/kaggle_prepare_env.py."""
import json
import sys
import types
import zipfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from scripts import kaggle_prepare_env as kpe  # noqa: E402
from src.fusion.dataset import MultiViewDataset, fusion_collate_fn  # noqa: E402
from src.fusion.encoders import View1MLPEncoder  # noqa: E402
from src.fusion.model import FusionClassifier  # noqa: E402
from src.fusion.trainer import PUTrainer, TrainConfig  # noqa: E402
from src.fusion.trainer import _resolve_device as fusion_resolve  # noqa: E402
from src.view2_sequence import v01_build_sequences as v2_v01  # noqa: E402
from src.view2_sequence import v02_train_gru as v2_gru  # noqa: E402
from src.view3_egograph import common as v3_common  # noqa: E402
from src.view3_egograph import v02_train_gat as v3_gat  # noqa: E402
from tests.test_view2_v02 import make_world  # noqa: E402
from tests.test_view3_egograph import CEN, T, _store_fn, center_events  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


def test_resolve_device_helpers():
    expected_auto = "cuda" if torch.cuda.is_available() else "cpu"
    for fn in (fusion_resolve, v2_gru._resolve_device, v3_gat._resolve_device):
        assert fn("auto").type == expected_auto
        assert fn("cpu").type == "cpu"


def test_fusion_trainer_auto_device():
    rng = np.random.default_rng(0)
    sids = [f"S{i}" for i in range(16)]
    x1 = rng.normal(size=(16, 55)).astype(np.float32)
    y = np.array([1 if i % 4 == 0 else 0 for i in range(16)], dtype=int)
    ds_tr = MultiViewDataset(sids[:8], x1=x1[:8], labels=y[:8])
    ds_va = MultiViewDataset(sids[8:12], x1=x1[8:12], labels=y[8:12])
    ds_te = MultiViewDataset(sids[12:], x1=x1[12:], labels=y[12:])
    tr_loader = DataLoader(ds_tr, batch_size=4, shuffle=True, collate_fn=fusion_collate_fn)
    va_loader = DataLoader(ds_va, batch_size=4, collate_fn=fusion_collate_fn)
    te_loader = DataLoader(ds_te, batch_size=4, collate_fn=fusion_collate_fn)

    model = FusionClassifier(combo="1", v1_encoder=View1MLPEncoder(55, hidden_dim=64))
    res = PUTrainer(TrainConfig(device="auto", fixed_epochs=1)).fit_eval(
        model, tr_loader, va_loader, te_loader,
        y_val=y[8:12], y_test=y[12:], prior=0.0, prior_source="none_pn",
    )
    assert np.isfinite(res["metrics"]["pr_auc"])


def test_view2_gru_device_and_out_dir(tmp_path, monkeypatch):
    bd, lab = make_world(n=120)
    arrays, index, spec = v2_v01.build_set(bd, max_len=12, min_method_count=1)
    d = tmp_path / "ro_data" / "extended_dup1" / "set_A"
    d.mkdir(parents=True)
    np.savez_compressed(d / "view2_sequences.npz", **arrays)
    index.to_csv(d / "view2_index.csv", index=False)
    (d / "view2_spec.json").write_text(json.dumps(spec))

    def load_pu_view(s, label_rate, seed):
        m = lab[["sample_id", "split", "y_true"]].copy()
        m["s_observed"] = ((m.split == "train") & (m.y_true == 1)).astype(int)
        return m

    pkg = types.ModuleType("src.benchmark")
    mod = types.ModuleType("src.benchmark.pu_masks")
    mod.load_pu_view = load_pu_view
    mod.load_eval_labels = lambda s: lab
    monkeypatch.setitem(sys.modules, "src.benchmark", pkg)
    monkeypatch.setitem(sys.modules, "src.benchmark.pu_masks", mod)

    rep = tmp_path / "out_reports"
    out_dir = tmp_path / "out_preds"
    v2_gru.main([
        "--set", "A", "--label-rates", "1.0", "--seeds", "0", "--losses", "pn",
        "--fixed-epochs", "1", "--device", "cpu",
        "--data-dir", str(tmp_path / "ro_data"),
        "--out-dir", str(out_dir),
        "--report-dir", str(rep),
    ])
    assert (rep / "v02_extended_dup1_A.csv").exists()
    assert (out_dir / "extended_dup1/set_A/preds/predictions.csv").exists()
    assert (out_dir / "extended_dup1/set_A/preds/run_config.json").exists()
    assert not (d / "preds").exists()


def test_view3_gat_device_and_out_dir(tmp_path, monkeypatch):
    gh, gm = _store_fn()
    gs, ids, y, sp = [], [], [], []
    for i in range(24):
        e = center_events() if i % 2 == 0 else center_events().iloc[:2]
        gs.append(v3_common.build_graph(e, CEN, T, 64, gh, gm, "B"))
        ids.append(f"S{i}")
        y.append(int(i % 2 == 0))
        sp.append(["train", "train", "val", "test"][i % 4])

    d = tmp_path / "ro_v3" / "B_k64" / "set_A"
    d.mkdir(parents=True)
    np.savez_compressed(d / "view3_graphs.npz", **v3_common.pack_graphs(gs, ids))

    lab = pd.DataFrame({
        "sample_id": ids,
        "group_id": list(range(len(ids))),
        "split": sp,
        "y_true": y,
    })

    def load_pu_view(s, label_rate, seed):
        m = lab.copy()
        m["s_observed"] = ((m.split == "train") & (m.y_true == 1)).astype(int)
        return m

    pkg = types.ModuleType("src.benchmark")
    mod = types.ModuleType("src.benchmark.pu_masks")
    mod.load_pu_view = load_pu_view
    mod.load_eval_labels = lambda s: lab
    mod.make_pu_masks = lambda df, rates, seeds: load_pu_view("A", rates[0], seeds[0])
    monkeypatch.setitem(sys.modules, "src.benchmark", pkg)
    monkeypatch.setitem(sys.modules, "src.benchmark.pu_masks", mod)

    rep = tmp_path / "rep_v3"
    out_dir = tmp_path / "out_v3"
    v3_gat.main([
        "--set", "A", "--label-rates", "1.0", "--seeds", "0", "--losses", "pn",
        "--fixed-epochs", "1", "--device", "cpu", "--hidden", "16", "--layers", "1",
        "--data-dir", str(tmp_path / "ro_v3"),
        "--out-dir", str(out_dir),
        "--report-dir", str(rep),
    ])
    assert (rep / "v02_B_k64_A_benchmark_default.csv").exists()
    assert (out_dir / "B_k64/set_A/preds/benchmark_default/predictions.csv").exists()
    assert not (d / "preds").exists()


def test_kaggle_prepare_env_setup_and_pack(tmp_path):
    inp = tmp_path / "kaggle_input"
    repo = tmp_path / "repo"
    out_root = tmp_path / "outputs"
    repo.mkdir()

    # Build fake Kaggle input layout
    (inp / "processed/pu_masks/set_A").mkdir(parents=True)
    (inp / "processed/pu_masks/set_A/eval_labels.csv").write_text("sample_id\nS1\n", encoding="utf-8")
    (inp / "processed/splits/set_A").mkdir(parents=True)
    (inp / "processed/splits/set_A/temporal_default.csv").write_text("sample_id,split\nS1,train\n", encoding="utf-8")
    (inp / "processed/view1/set_A").mkdir(parents=True)
    (inp / "processed/view1/set_A/features.parquet").write_bytes(b"fake")
    (inp / "processed/view3/B_k64/set_A").mkdir(parents=True)
    (inp / "processed/view3/B_k64/set_A/view3_graphs.npz").write_bytes(b"fake")
    (inp / "interim/benchmark_daas").mkdir(parents=True)
    (inp / "interim/benchmark_daas/samples_A.csv").write_text("sample_id\nS1\n", encoding="utf-8")

    rc = kpe.main([
        "setup", "--input-dir", str(inp), "--repo-dir", str(repo),
        "--out-root", str(out_root), "--copy-fallback",
    ])
    assert rc == 0
    assert (repo / "data/processed/splits/set_A/temporal_default.csv").exists()
    assert (repo / "data/interim/benchmark_daas/samples_A.csv").exists()
    assert (out_root / "reports/fusion").is_dir()

    # Populate sample outputs + one smoke file and checkpoint that must be excluded
    (out_root / "reports/fusion/fusion_A_temporal_default.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (out_root / "reports/fusion/smoke").mkdir(parents=True)
    (out_root / "reports/fusion/smoke/fusion_A_temporal_default.csv").write_text("bad\n", encoding="utf-8")
    (out_root / "preds/fusion/set_A/temporal_default").mkdir(parents=True)
    (out_root / "preds/fusion/set_A/temporal_default/predictions.parquet").write_bytes(b"pq")
    (out_root / "preds/fusion/set_A/temporal_default/run_manifest.jsonl").write_text("{}\n", encoding="utf-8")
    (out_root / "preds/view1/temporal_default/set_A/preds").mkdir(parents=True)
    (out_root / "preds/view1/temporal_default/set_A/preds/mlp_pn_count_c1.0_s0.csv").write_text("x\n1\n", encoding="utf-8")
    (out_root / "preds/view1/temporal_default/set_A/preds/mlp_pn_count_c1.0_s0.pt").write_bytes(b"pt")
    (out_root / "preds/view2/extended_dup1/set_A/preds").mkdir(parents=True)
    (out_root / "preds/view2/extended_dup1/set_A/preds/predictions.csv").write_text("x\n1\n", encoding="utf-8")
    (out_root / "preds/view2/extended_dup1/set_A/preds/emb_c1.0_s0_pn.npz").write_bytes(b"npz")
    (out_root / "preds/view3/B_k64/set_A/preds/temporal_default").mkdir(parents=True)
    (out_root / "preds/view3/B_k64/set_A/preds/temporal_default/predictions.csv").write_text("x\n1\n", encoding="utf-8")

    zip_path = tmp_path / "kaggle_results.zip"
    rc2 = kpe.main([
        "pack", "--repo-dir", str(repo), "--out-root", str(out_root), "--zip-path", str(zip_path),
    ])
    assert rc2 == 0 and zip_path.exists()

    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
    assert "reports/fusion/fusion_A_temporal_default.csv" in names
    assert "data/processed/fusion/set_A/temporal_default/predictions.parquet" in names
    assert "data/processed/fusion/set_A/temporal_default/run_manifest.jsonl" in names
    assert "data/processed/view1/v02/temporal_default/set_A/preds/mlp_pn_count_c1.0_s0.csv" in names
    assert "data/processed/view2/extended_dup1/set_A/preds/predictions.csv" in names
    assert "data/processed/view3/B_k64/set_A/preds/temporal_default/predictions.csv" in names
    assert not any("smoke" in n for n in names)
    assert not any(n.endswith((".pt", ".npz")) for n in names)
