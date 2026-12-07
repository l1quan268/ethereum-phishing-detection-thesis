"""Test prior cho nnPU (prior.py). KHONG can PyTorch."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import view1_testutil as U  # noqa: E402
from src.view1_account import prior as PR  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account.train_baselines import SetData  # noqa: E402


def test_prior_from_counts_modes_are_consistent():
    n, n_p, n_l = 2561, 883, 442
    b, a = PR.prior_from_counts(n, n_p, n_l, "B"), PR.prior_from_counts(n, n_p, n_l, "A")
    assert b == pytest.approx(883 / 2561) and a == pytest.approx(441 / 2119)
    assert n_l + a * (n - n_l) == pytest.approx(n_p)                  # n_P = n_L + pi_U (n - n_L)
    with pytest.raises(ValueError):
        PR.prior_from_counts(n, n_p, n_l, "C")


def test_oracle_prior_from_summary_and_fallback(tmp_path):
    U.workspace(tmp_path, sets=("A",))
    sd = SetData("A", tmp_path)
    tr = sd.ids("train")
    s = sd.observed_train_labels(0.5, 1, tr)
    b = PR.oracle_prior(tmp_path, "A", 0.5, 1, len(tr), int(s.sum()), "B")
    assert b["prior"] == pytest.approx(25 / 75) and "mask_summary" in b["source"]
    a = PR.oracle_prior(tmp_path, "A", 0.5, 1, len(tr), int(s.sum()), "A")
    assert a["prior"] == pytest.approx((25 - int(s.sum())) / (75 - int(s.sum())))
    (tmp_path / "data/processed/pu_masks/set_A/mask_summary.csv").unlink()
    fb = PR.oracle_prior(tmp_path, "A", 0.5, 1, len(tr), int(s.sum()), "B")
    assert fb["prior"] == pytest.approx(b["prior"]) and "fallback" in fb["source"]
    with pytest.raises(ValueError):
        PR.oracle_prior(tmp_path, "A", 0.5, 1, len(tr) + 1, int(s.sum()), "B")   # so dem lech -> tu choi


def test_group_folds_keep_groups_together_and_are_deterministic():
    g = pd.Series([f"G{i // 3}" for i in range(60)])
    f1, f2 = PR.group_folds(g, 5, 0), PR.group_folds(g, 5, 0)
    assert np.array_equal(f1, f2) and set(f1) == set(range(5))
    assert pd.DataFrame({"g": g, "f": f1}).groupby("g").f.nunique().max() == 1
    assert not np.array_equal(f1, PR.group_folds(g, 5, 1))


def _scar(n=3000, c=0.4, pi=0.35, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < pi).astype(int)
    X = pd.DataFrame(rng.gamma(1.0, 5.0, size=(n, 62)), columns=spec.FEATURE_NAMES)
    X.loc[y == 1, "act_n_events"] += 40.0
    X.loc[y == 1, "eth_n_in"] += 30.0
    s = ((y == 1) & (rng.random(n) < c)).astype(int)
    g = pd.Series([f"G{i}" for i in range(n)])
    return X, pd.Series(s), pd.Series(y), g


def test_elkan_noto_recovers_label_frequency_on_scar_data():
    X, s, y, g = _scar()
    cols = spec.feature_names(spec.PRIMARY_CONFIG)
    est = PR.estimate_prior_elkan_noto(X, s, g, cols, "B", seed=0)
    c_true = s.sum() / y.sum()
    assert abs(est["c_hat"] - c_true) < 0.08
    assert abs(est["prior"] - y.mean()) < 0.06
    a = PR.estimate_prior_elkan_noto(X, s, g, cols, "A", seed=0)
    assert a["pi_U_hat"] == pytest.approx(est["pi_U_hat"]) and a["prior"] == pytest.approx(est["pi_U_hat"])


def test_elkan_noto_uses_only_observed_labels():
    X, s, y, g = _scar(n=1200)
    cols = spec.feature_names(spec.PRIMARY_CONFIG)
    e1 = PR.estimate_prior_elkan_noto(X, s, g, cols, "B", seed=3)
    e2 = PR.estimate_prior_elkan_noto(X, s, g, cols, "B", seed=3)
    assert e1 == e2                                                    # tat dinh
    # ham khong nhan y: doi nhan an (y) khong the anh huong; chi s va X di vao
    assert "y" not in PR.estimate_prior_elkan_noto.__code__.co_varnames[:6]
