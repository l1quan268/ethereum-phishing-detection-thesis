"""Fusion dong bo giao thuc voi View 1 (De_xuat_thong_nhat_RQ1_RQ2_RQ3_Fusion123.md): PN-count, 55 cot View 1,
dung som 200/20, batch nnPU phan tang, quy tac nguong, ket qua gop khong ghi de."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from src.fusion.dataset import StratifiedPUBatchSampler  # noqa: E402
from src.fusion.encoders import View1MLPEncoder  # noqa: E402
from src.fusion.evaluator import best_threshold_macro_f1  # noqa: E402
from src.fusion.train_fusion import merge_save  # noqa: E402
from src.fusion.trainer import TrainConfig, pu_loss  # noqa: E402
from src.view1_account import encoder as v1enc  # noqa: E402
from src.view1_account import v02_train as V2  # noqa: E402


def test_pn_count_matches_view1_and_balanced_is_old_formula():
    z = torch.tensor([0.3, -1.2, 2.0, 0.1, -0.4]); s = torch.tensor([1, 0, 0, 1, 0])
    cnt, _ = pu_loss(z, s, "pn", 0.0)
    assert torch.equal(cnt, F.binary_cross_entropy_with_logits(z, s.float()))
    assert torch.allclose(cnt, V2.mlp_loss(z, s.float(), "pn", 1.0, 0.0)[0])
    bal, _ = pu_loss(z, s, "pn", 0.0, "balanced")
    assert torch.allclose(bal, F.softplus(-z[s == 1]).mean() + F.softplus(z[s == 0]).mean())


def test_nnpu_same_as_view1():
    z = torch.tensor([1.0, -0.5, 0.2, 2.0, -1.0]); s = torch.tensor([1, 0, 0, 0, 1])
    a, ba = pu_loss(z, s, "nnpu", 0.21)
    b, bb = V2.mlp_loss(z, s.float(), "nnpu", 1.0, 0.21)
    assert ba == bb and torch.allclose(a, b)


def test_defaults_early_stopping_200_20():
    cfg = TrainConfig()
    assert (cfg.max_epochs, cfg.patience, cfg.pn_weight) == (200, 20, "count")


def test_view1_encoder_in_fusion_is_view1_contract():
    assert View1MLPEncoder is v1enc.View1MLPEncoder
    enc = View1MLPEncoder(55, hidden_dim=64)
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in enc.modules())
    assert enc(torch.randn(3, 55)).shape == (3, 64)


def test_stratified_sampler_same_batches_as_view1():
    s = np.r_[np.ones(13, int), np.zeros(87, int)]
    smp = StratifiedPUBatchSampler(s, 32, seed=0)
    ref = V2.stratified_batches(s, 32, torch.Generator().manual_seed(0))
    got = list(iter(smp))
    assert len(got) == len(ref) and all(list(a) == list(b) for a, b in zip(got, ref))
    assert sorted(np.concatenate(got)) == list(range(100))


def test_threshold_rule_same_as_view1():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200); p = np.clip(y * 0.3 + rng.random(200) * 0.7, 0, 1)
    assert best_threshold_macro_f1(y, p) == V2.best_threshold(y, p)[0]


def test_merge_save_keeps_other_rows(tmp_path):
    key = ["view_combination", "c", "seed", "loss", "pn_weight"]
    f = tmp_path / "r.csv"
    merge_save(pd.DataFrame({"view_combination": ["1", "12"], "c": [1.0, 1.0], "seed": [0, 0], "loss": ["pn", "pn"],
                             "pn_weight": ["count", "count"], "pr_auc": [0.1, 0.2]}), f, key, csv=True)
    merge_save(pd.DataFrame({"view_combination": ["12"], "c": [1.0], "seed": [0], "loss": ["pn"],
                             "pn_weight": ["count"], "pr_auc": [0.9]}), f, key, csv=True)
    r = pd.read_csv(f, dtype={"view_combination": str}).set_index("view_combination")
    assert len(r) == 2 and r.loc["12", "pr_auc"] == 0.9 and r.loc["1", "pr_auc"] == 0.1
