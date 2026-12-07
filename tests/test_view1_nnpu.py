"""Test toan hoc va vong huan luyen nnPU (nnpu.py). Can PyTorch."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.view1_account import metrics as M  # noqa: E402
from src.view1_account import mlp as MLP  # noqa: E402
from src.view1_account import nnpu as NN  # noqa: E402

FAST = MLP.TrainConfig(max_epochs=25, patience=8, batch_size=64)
P0 = NN.NNPU_GRID[0]


def _sp(x):
    return np.log1p(np.exp(x))


def test_grid_and_constants():
    assert len(NN.NNPU_GRID) == 8 and all("pos_weight" not in g for g in NN.NNPU_GRID)
    assert NN.BETA == 0.0 and NN.GAMMA == 1.0


def test_risk_terms_hand_computed_both_modes():
    z = np.array([0.5, -1.0, 2.0, 0.0])
    s = np.array([1.0, 0.0, 1.0, 0.0])
    pi = 0.3
    lp, ln = _sp(-z), _sp(z)
    rp_ref = pi * lp[[0, 2]].mean()
    rnB_ref = ln.mean() - pi * ln[[0, 2]].mean()
    rnA_ref = ln[[1, 3]].mean() - pi * ln[[0, 2]].mean()
    zt, st = torch.tensor(z, dtype=torch.float64), torch.tensor(s, dtype=torch.float64)
    rp, rn = NN.risk_terms(zt, st, pi, "B")
    assert float(rp) == pytest.approx(rp_ref, abs=1e-12) and float(rn) == pytest.approx(rnB_ref, abs=1e-12)
    _, rnA = NN.risk_terms(zt, st, pi, "A")
    assert float(rnA) == pytest.approx(rnA_ref, abs=1e-12)


def test_B_with_c1_reduces_exactly_to_bce():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(4), np.zeros(8)]
    pi = y.mean()
    z = torch.tensor(rng.normal(size=12), dtype=torch.float64, requires_grad=True)
    st = torch.tensor(y, dtype=torch.float64)
    rp, rn = NN.risk_terms(z, st, pi, "B")
    bce = F.binary_cross_entropy_with_logits(z, st)
    assert abs(float(rp + rn) - float(bce)) <= 1e-10
    assert float(rn) >= 0                                                # khong co ly do di nguoc
    g1 = torch.autograd.grad(rp + rn, z)[0]
    z2 = z.detach().clone().requires_grad_(True)
    g2 = torch.autograd.grad(F.binary_cross_entropy_with_logits(z2, st), z2)[0]
    assert torch.allclose(g1, g2, atol=1e-6)


def test_stratified_batches_cover_once_and_contain_L():
    s = np.r_[np.ones(20), np.zeros(180)].astype(int)
    g1, g2, g3 = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)
    b1, b2, b3 = NN.stratified_batches(s, 64, g1), NN.stratified_batches(s, 64, g2), NN.stratified_batches(s, 64, g3)
    assert len(b1) == 4 and all(s[b].sum() >= 1 for b in b1)
    assert np.array_equal(np.sort(np.concatenate(b1)), np.arange(200))
    assert all(np.array_equal(x, y) for x, y in zip(b1, b2)) and not all(np.array_equal(x, y) for x, y in zip(b1, b3))
    few = np.r_[np.ones(2), np.zeros(200)].astype(int)
    assert len(NN.stratified_batches(few, 16, torch.Generator().manual_seed(0))) == 2


def test_ascent_step_uses_negative_gamma_times_r_neg():
    z = torch.tensor([3.0, 3.0, -3.0, -3.0], dtype=torch.float64, requires_grad=True)
    s = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    loss, rp, rn, asc = NN.nnpu_objective(z, s, 0.9, "B", "nnpu", 0.0, 1.0)
    assert asc and float(rn) < 0 and float(loss) == pytest.approx(-float(rn))
    g = torch.autograd.grad(loss, z)[0]
    z2 = z.detach().clone().requires_grad_(True)
    _, rn2 = NN.risk_terms(z2, s, 0.9, "B")
    assert torch.allclose(g, torch.autograd.grad(-rn2, z2)[0])
    l2, _, _, asc2 = NN.nnpu_objective(z, s, 0.9, "B", "upu")
    assert not asc2 and float(l2) == pytest.approx(float(rp + rn))
    l3, _, _, _ = NN.nnpu_objective(z, s, 0.9, "B", "bce")
    assert float(l3) == pytest.approx(float(F.binary_cross_entropy_with_logits(z, s)))


def _pu(n=600, seed=0, c=0.5):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.35).astype(int)
    X = rng.normal(size=(n, 10)).astype(np.float32)
    X[:, 0] += 2.5 * y
    X[:, 1] -= 2.5 * y
    s = ((y == 1) & (rng.random(n) < c)).astype(int)
    return X, y, s


def test_fit_nnpu_learns_is_deterministic_and_non_negative():
    X, y, s = _pu()
    Xv, yv, _ = _pu(300, 1)
    pi = y.mean()
    a = NN.fit_nnpu(X, s, Xv, yv, P0, 0, pi, "cpu", FAST)
    b = NN.fit_nnpu(X, s, Xv, yv, P0, 0, pi, "cpu", FAST)
    pa, pb = MLP.predict_proba(a.model, Xv), MLP.predict_proba(b.model, Xv)
    assert np.array_equal(pa, pb) and a.history == b.history
    assert a.best_val_pr_auc > 0.9 and M.pr_auc(yv, pa) == pytest.approx(a.best_val_pr_auc, abs=1e-12)
    assert all(h["full_risk_nnpu"] >= -1e-12 for h in a.history)
    assert MLP.embed(a.model, Xv).shape == (300, 64)
    with pytest.raises(ValueError):
        NN.fit_nnpu(X, s, Xv, yv, P0, 0, 1.2, "cpu", FAST)


def test_upu_equals_nnpu_when_no_ascent_is_possible():
    X, y, s = _pu(400, 2)
    Xv, yv, _ = _pu(200, 3)
    a = NN.fit_nnpu(X, s, Xv, yv, P0, 0, y.mean(), "cpu", FAST, beta=1e9)       # beta rat lon: khong bao gio di nguoc
    b = NN.fit_nnpu(X, s, Xv, yv, P0, 0, y.mean(), "cpu", FAST, loss_mode="upu")
    assert a.n_ascent_total == 0
    assert np.array_equal(MLP.predict_proba(a.model, Xv), MLP.predict_proba(b.model, Xv))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="khong co GPU CUDA")
def test_fit_nnpu_gpu_deterministic():
    X, y, s = _pu()
    Xv, yv, _ = _pu(300, 1)
    a = NN.fit_nnpu(X, s, Xv, yv, P0, 0, y.mean(), "cuda", FAST)
    b = NN.fit_nnpu(X, s, Xv, yv, P0, 0, y.mean(), "cuda", FAST)
    assert np.array_equal(MLP.predict_proba(a.model, Xv), MLP.predict_proba(b.model, Xv))
