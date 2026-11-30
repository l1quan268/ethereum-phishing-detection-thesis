"""Test tien xu ly, metric, mo hinh va quy trinh baseline View 1 (du lieu gia lap, khong goi API)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmark.pu_masks import make_pu_masks  # noqa: E402
from src.view1_account import metrics as M  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account import train_baselines as tb  # noqa: E402
from src.view1_account.models import NumpyLogReg, class_weights  # noqa: E402
from src.view1_account.preprocess import CLIP, Preprocessor, transform_kind  # noqa: E402


# ------------------------------------------------------------------ metric
def test_metrics_hand_computed():
    y, p = np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])
    assert M.roc_auc(y, p) == pytest.approx(0.75)
    assert M.pr_auc(y, p) == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)
    assert M.roc_auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    assert M.ece([0, 1], [0.05, 0.95]) == pytest.approx(0.05)
    assert M.brier([0, 1], [0.2, 0.6]) == pytest.approx((0.04 + 0.16) / 2)
    t = M.threshold_metrics(y, p, 0.36)                     # du doan [0,1,0,1]
    assert (t["tp"], t["fp"], t["fn"], t["tn"]) == (1, 1, 1, 1)
    assert t["macro_f1"] == pytest.approx(0.5) and t["precision"] == 0.5 and t["recall"] == 0.5
    assert np.isnan(M.roc_auc([1, 1], [0.2, 0.3]))
    with pytest.raises(ValueError):
        M.roc_auc([0, 1], [0.1, np.nan])


def test_best_threshold_on_separable_scores():
    y, p = np.array([0, 0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.7, 0.9])
    thr, f1 = M.best_threshold(y, p)
    assert f1 == pytest.approx(1.0) and 0.3 < thr <= 0.7


# ------------------------------------------------------------------ logistic regression
def _data(n=600, d=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = (rng.random(n) < 1 / (1 + np.exp(-(X @ rng.normal(size=d) - 0.5)))).astype(int)
    return X, y


def test_logreg_optimality_and_determinism():
    X, y = _data()
    m = NumpyLogReg(C=1.0).fit(X, y)
    p = m.predict_proba(X)
    grad = X.T @ (p - y) + m.coef_                          # dieu kien toi uu: gradient = 0
    assert m.converged_ and np.abs(grad).max() < 1e-5 and abs((p - y).sum()) < 1e-5
    m2 = NumpyLogReg(C=1.0).fit(X, y)
    assert np.array_equal(m.coef_, m2.coef_)
    small = NumpyLogReg(C=0.001).fit(X, y)
    assert np.abs(small.coef_).sum() < np.abs(m.coef_).sum()
    w = class_weights(y, "balanced")
    assert w[y == 1].sum() == pytest.approx(w[y == 0].sum())


def test_logreg_matches_sklearn_if_available():
    sk = pytest.importorskip("sklearn.linear_model")
    X, y = _data(seed=3)
    for C, cw in [(0.01, None), (10.0, "balanced")]:
        a = NumpyLogReg(C=C, class_weight=cw).fit(X, y).predict_proba(X)
        b = sk.LogisticRegression(C=C, class_weight=cw, max_iter=10000, tol=1e-12).fit(X, y).predict_proba(X)[:, 1]
        assert np.abs(a - b).max() < 1e-6


# ------------------------------------------------------------------ preprocess
def _frame(n, seed=0):
    rng = np.random.default_rng(seed)
    F = pd.DataFrame(rng.gamma(1.0, 5.0, size=(n, 62)), columns=spec.FEATURE_NAMES)
    for c in ["act_share_internal", "act_share_erc20", "cp_top_share", "act_first_event_in", "rec_share_events_24h"]:
        F[c] = rng.random(n)
    F["eth_net_flow"] = rng.normal(0, 10, n)
    F["act_log_out_in_ratio"] = rng.normal(0, 1, n)
    return F


def test_preprocess_linear_fit_on_train_only():
    tr, va = _frame(200), _frame(50, seed=1)
    tr.loc[:29, "eth_out_mean"] = np.nan                    # 15% NaN -> co cot chi bao
    tr.loc[:4, "exe_gas_used_mean"] = np.nan                # 2.5% NaN -> khong co cot chi bao
    tr.loc[0, "rhy_gap_cv"] = np.inf
    pre = Preprocessor(spec.feature_names("no_age_rec")).fit(tr)
    assert "eth_out_mean" in pre.indicators and "exe_gas_used_mean" not in pre.indicators
    assert pre.fit_stats["inf_cells"] == 1
    snap = pre.to_dict()
    va.loc[:, "act_n_events"] = 1e12                        # gia tri cuc doan o Val
    A = pre.transform(va)
    assert pre.to_dict() == snap                            # transform khong doi tham so
    assert np.isfinite(A).all() and A.max() <= CLIP and A.min() >= -CLIP
    Z = pre.transform(tr)
    j = pre.out_columns.index("act_n_events")
    assert abs(Z[:, j].mean()) < 1e-9 and Z[:, j].std() == pytest.approx(1.0)
    assert transform_kind("act_n_events") == "log1p" and transform_kind("act_share_erc20") == "none"
    assert transform_kind("eth_net_flow") == "signed_log1p" and transform_kind("act_log_out_in_ratio") == "none"
    again = Preprocessor.from_dict(pre.to_dict())
    assert np.array_equal(again.transform(va), A)


def test_preprocess_tree_keeps_nan_and_rejects_bad_columns():
    tr = _frame(30)
    tr.loc[0, "eth_out_mean"] = np.nan
    tr.loc[1, "rhy_gap_cv"] = np.inf
    pre = Preprocessor(spec.feature_names("full"), mode="tree").fit(tr)
    A = pre.transform(tr)
    assert np.isnan(A[0, pre.out_columns.index("eth_out_mean")])
    assert np.isnan(A[1, pre.out_columns.index("rhy_gap_cv")])
    assert A.shape[1] == 62
    with pytest.raises(ValueError):
        Preprocessor(["act_n_events", "y_true"])
    with pytest.raises(ValueError):
        Preprocessor(["address"])


# ------------------------------------------------------------------ quy trinh day du tren workspace gia lap
def _workspace(root: Path, n_groups=60, seed=0):
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for g in range(n_groups):
        sp = "train" if g < 30 else ("val" if g < 45 else "test")
        age = ["<1d", "1-7d", ">=30d"][g % 3]
        for sid, y in [("P", 1), ("BE1", 0), ("BE2", 0)]:
            s = f"G{g:05d}_{sid}"
            rows.append(s)
            labels.append({"sample_id": s, "group_id": f"G{g:05d}", "split": sp, "y_true": y, "age_bucket": age})
    lab = pd.DataFrame(labels)
    F = _frame(len(rows), seed)
    F.insert(0, "sample_id", rows)
    F.loc[lab.y_true == 1, "act_n_events"] += 8.0           # tin hieu that
    F.loc[rng.random(len(F)) < 0.1, "eth_out_mean"] = np.nan
    d = root / "data/processed/view1/set_A"
    d.mkdir(parents=True)
    F.to_parquet(d / "features.parquet", index=False)
    lab[["sample_id", "group_id", "split", "age_bucket"]].to_csv(d / "meta.csv", index=False)
    m = root / "data/processed/pu_masks/set_A"
    m.mkdir(parents=True)
    make_pu_masks(lab, rates=(1.0, 0.5, 0.25), seeds=(0, 1)).to_csv(m / "pu_masks.csv", index=False)
    lab.to_csv(m / "eval_labels.csv", index=False)
    return lab


ARGS = ["--sets", "A", "--configs", "no_age_rec", "full", "--models", "lr", "--seeds", "0", "1",
        "--protocols", "temporal", "random"]


def _results(root):
    return pd.read_csv(root / tb.REPORT_DIR / "results.csv")


def test_end_to_end_outputs_and_reproducible(tmp_path):
    _workspace(tmp_path)
    assert tb.main(ARGS, root=tmp_path) == 0
    r1 = _results(tmp_path)
    runs = tb.plan_runs(["temporal", "random"], ["no_age_rec", "full"], [spec.PRIMARY_CONFIG], ["lr"],
                        list(tb.NAIVE_RATES), [0, 1])
    assert r1.run_id.nunique() == len(runs) == 2 * (1 + 2 * 2) + 2
    for f in ["summary.csv", "hparam_search.csv", "feature_importance.csv", "run_manifest.json"]:
        assert (tmp_path / tb.REPORT_DIR / f).exists()
    assert (tmp_path / tb.DATA_OUT / "predictions_set_A.parquet").exists()
    assert set(r1.subset) == {"all", "age_lt30d", "age_ge30d"} and set(r1.eval_split) == {"val", "test"}
    oracle = r1[(r1.regime == "pn_oracle") & (r1.protocol == "temporal")]
    naive = r1[(r1.regime == "pn_naive")]
    assert (oracle.n_train_pos_observed == 30).all()
    assert set(naive.n_train_pos_observed) == {15, 8}            # c = 0.5 va 0.25 cua 30 P
    assert tb.main(ARGS, root=tmp_path) == 0
    pd.testing.assert_frame_equal(r1, _results(tmp_path))          # tai lap


def test_train_reference_labels_and_test_labels_never_used_for_fitting(tmp_path):
    lab = _workspace(tmp_path)
    args = ARGS[:-2] + ["temporal"]
    assert tb.main(args, root=tmp_path) == 0
    base = _results(tmp_path)
    ev = tmp_path / "data/processed/pu_masks/set_A/eval_labels.csv"
    bad = lab.copy()
    tr = bad.split == "train"
    bad.loc[tr, "y_true"] = 1 - bad.loc[tr, "y_true"]             # pha nhan that cua Train
    te = bad.split == "test"
    bad.loc[te, "y_true"] = 1 - bad.loc[te, "y_true"]             # pha nhan Test
    bad.to_csv(ev, index=False)
    assert tb.main(args, root=tmp_path) == 0
    new = _results(tmp_path)
    keep = ["run_id", "selected_params", "threshold", "n_train_pos_observed"]
    pd.testing.assert_frame_equal(base[keep], new[keep])          # chon mo hinh/nguong khong doi
    v_old = base[base.eval_split == "val"].reset_index(drop=True)
    v_new = new[new.eval_split == "val"].reset_index(drop=True)
    pd.testing.assert_series_equal(v_old.macro_f1, v_new.macro_f1)  # Val khong doi
    t_old = base[(base.eval_split == "test") & (base.subset == "all")].roc_auc.to_numpy()
    t_new = new[(new.eval_split == "test") & (new.subset == "all")].roc_auc.to_numpy()
    assert np.allclose(t_old + t_new, 1.0)                        # chi metric Test doi (nhan Test bi dao)


def test_hidden_p_are_negative_in_pn_naive(tmp_path):
    lab = _workspace(tmp_path)
    sd = tb.SetData("A", tmp_path)
    tr = sd.ids("train")
    s = sd.observed_train_labels(0.25, 0, tr)
    y = lab.set_index("sample_id").loc[tr, "y_true"]
    assert s.sum() == 8 and ((y == 1) & (s == 0)).sum() == 22 and ((y == 0) & (s == 1)).sum() == 0
    assert set(sd.y_eval.index) & set(tr) == set()                # nhan danh gia khong chua Train


def test_random_group_split_keeps_groups_and_sizes(tmp_path):
    _workspace(tmp_path)
    sd = tb.SetData("A", tmp_path)
    sp = tb.random_group_split(sd.meta.reset_index(), 0).set_axis(sd.meta.index)
    g = pd.DataFrame({"g": sd.meta.group_id, "s": sp})
    assert (g.groupby("g").s.nunique() == 1).all()
    assert g.groupby("s").g.nunique().to_dict() == {"train": 30, "val": 15, "test": 15}
    assert not sp.equals(tb.random_group_split(sd.meta.reset_index(), 1).set_axis(sd.meta.index))


def test_xgboost_path(tmp_path):
    pytest.importorskip("xgboost")
    _workspace(tmp_path)
    assert tb.main(["--sets", "A", "--configs", "no_age_rec", "--models", "xgb", "--seeds", "0",
                    "--rates", "0.5", "--protocols", "temporal", "--n-jobs", "1"], root=tmp_path) == 0
    r = _results(tmp_path)
    assert set(r.model) == {"xgb"} and r.run_id.nunique() == 2
