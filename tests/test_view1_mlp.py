"""Test MLP-PN View 1 (PyTorch). Du lieu gia lap + 1 test du lieu that (bo qua neu chua build dac trung)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmark.pu_masks import make_pu_masks  # noqa: E402
from src.view1_account import metrics as M  # noqa: E402
from src.view1_account import mlp as MLP  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account import train_mlp as T  # noqa: E402
from src.view1_account.preprocess import Preprocessor  # noqa: E402
from src.view1_account.train_baselines import SetData  # noqa: E402

FAST = MLP.TrainConfig(max_epochs=30, patience=10, batch_size=64)
P0 = {"dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4, "pos_weight": 1}


def _xy(n=400, d=10, seed=0, shift=2.0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.35).astype(int)
    X = rng.normal(size=(n, d)).astype(np.float32)
    X[:, 0] += shift * y
    X[:, 1] -= shift * y
    return X, y


# ------------------------------------------------------------------ kien truc
def test_architecture_shapes_and_param_count():
    m = MLP.MLPEncoder(55)
    x = torch.randn(7, 55)
    assert m(x).shape == (7,) and m.embed(x).shape == (7, 64)
    n = sum(p.numel() for p in m.parameters())
    assert n == (55 * 128 + 128) + (128 * 64 + 64) + (64 + 1)
    assert not any(isinstance(z, torch.nn.BatchNorm1d) for z in m.modules())
    assert m.config == {"in_dim": 55, "hidden_dim": 128, "emb_dim": 64, "dropout": 0.1}


def test_grid_is_fixed_16_combinations():
    assert len(MLP.MLP_GRID) == 16
    assert {g["pos_weight"] for g in MLP.MLP_GRID} == {1, "balanced"}
    assert T.QUICK_GRID[0] in MLP.MLP_GRID and T.QUICK_GRID[1] in MLP.MLP_GRID


def test_pos_weight_and_input_checks():
    y = np.array([1, 0, 0, 0, 1, 0])
    assert MLP.resolve_pos_weight(y, 1) == 1.0
    assert MLP.resolve_pos_weight(y, "balanced") == pytest.approx(2.0)
    with pytest.raises(ValueError):
        MLP.resolve_pos_weight(y, "abc")
    with pytest.raises(ValueError):
        MLP.check_labels([0, 0, 0], "y")                        # mot lop
    with pytest.raises(ValueError):
        MLP.check_labels([0, 1, np.nan], "y")
    with pytest.raises(ValueError):
        MLP.check_labels([0, 2, 1], "y")
    X, y = _xy(50)
    X[0, 0] = np.nan
    with pytest.raises(ValueError):
        MLP.fit_mlp(X, y, X, y, P0, 0, "cpu", FAST)              # chua tien xu ly


# ------------------------------------------------------------------ huan luyen
def test_fit_learns_restores_best_and_is_deterministic_cpu():
    Xtr, ytr = _xy(400, seed=0)
    Xva, yva = _xy(200, seed=1)
    a = MLP.fit_mlp(Xtr, ytr, Xva, yva, P0, 0, "cpu", FAST)
    b = MLP.fit_mlp(Xtr, ytr, Xva, yva, P0, 0, "cpu", FAST)
    c = MLP.fit_mlp(Xtr, ytr, Xva, yva, P0, 1, "cpu", FAST)
    pa, pb, pc = (MLP.predict_proba(f.model, Xva) for f in (a, b, c))
    assert a.best_val_pr_auc > 0.95
    assert np.array_equal(pa, pb) and a.history == b.history          # tai lap
    assert not np.array_equal(pa, pc)                                 # seed khac
    assert M.pr_auc(yva, pa) == pytest.approx(a.best_val_pr_auc, abs=1e-12)   # trong so epoch tot nhat
    h = pd.DataFrame(a.history)
    assert h.epoch.tolist() == list(range(1, a.epochs_run + 1)) and h.is_best.iloc[a.best_epoch - 1]
    assert np.isfinite(h[["train_loss", "val_loss"]]).all().all()
    assert h.train_loss.iloc[-1] < h.train_loss.iloc[0]
    assert ((pa >= 0) & (pa <= 1)).all()
    H = MLP.embed(a.model, Xva)
    assert H.shape == (200, 64) and H.dtype == np.float32


def test_early_stopping_with_zero_learning_rate():
    Xtr, ytr = _xy(200, seed=0)
    f = MLP.fit_mlp(Xtr, ytr, Xtr, ytr, {**P0, "lr": 0.0}, 0, "cpu", MLP.TrainConfig(max_epochs=50, patience=5))
    assert f.best_epoch == 1 and f.epochs_run == 6 and f.stopped_early


def test_balanced_pos_weight_raises_scores_of_positives():
    Xtr, ytr = _xy(300, seed=2, shift=0.5)
    a = MLP.fit_mlp(Xtr, ytr, Xtr, ytr, P0, 0, "cpu", FAST)
    b = MLP.fit_mlp(Xtr, ytr, Xtr, ytr, {**P0, "pos_weight": "balanced"}, 0, "cpu", FAST)
    assert b.pos_weight == pytest.approx((ytr == 0).sum() / ytr.sum())
    assert MLP.predict_proba(b.model, Xtr).mean() > MLP.predict_proba(a.model, Xtr).mean()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="khong co GPU CUDA")
def test_gpu_deterministic():
    Xtr, ytr = _xy(400, seed=0)
    Xva, yva = _xy(200, seed=1)
    a = MLP.fit_mlp(Xtr, ytr, Xva, yva, P0, 0, "cuda", FAST)
    b = MLP.fit_mlp(Xtr, ytr, Xva, yva, P0, 0, "cuda", FAST)
    assert np.array_equal(MLP.predict_proba(a.model, Xva), MLP.predict_proba(b.model, Xva))
    assert next(a.model.parameters()).is_cuda


def test_checkpoint_roundtrip(tmp_path):
    Xtr, ytr = _xy(200, seed=0)
    f = MLP.fit_mlp(Xtr, ytr, Xtr, ytr, P0, 0, "cpu", MLP.TrainConfig(max_epochs=5, patience=5))
    meta = {"threshold": np.float64(0.42), "n": np.int64(3), "cols": ["a", "b"], "nested": {"x": None}}
    p = MLP.save_checkpoint(tmp_path / "sub" / "m.pt", f.model, meta)
    model, ck = MLP.load_checkpoint(p, "cpu")
    assert ck["meta"] == {"threshold": 0.42, "n": 3, "cols": ["a", "b"], "nested": {"x": None}}
    assert np.array_equal(MLP.predict_proba(model, Xtr), MLP.predict_proba(f.model, Xtr))
    assert np.array_equal(MLP.embed(model, Xtr), MLP.embed(f.model, Xtr))
    torch.save({"format": "khac"}, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        MLP.load_checkpoint(tmp_path / "bad.pt")


# ------------------------------------------------------------------ dieu phoi
def test_plan_runs_matrix_size():
    runs = T.plan_mlp_runs(["temporal", "random"], list(spec.ABLATIONS), [spec.PRIMARY_CONFIG], [0.5, 0.25], [0, 1, 2])
    assert len(runs) == 4 * (3 + 2 * 3) + 3 == 39                   # x 3 set = 117
    assert ("temporal", "no_age_rec", "pn_oracle", 1.0, 2) in runs
    assert T.run_slug(T.make_run_id("temporal", "A", "no_age_rec", "pn_naive", 0.25, 1)) == \
        "temporal_A_no_age_rec_mlp_pn_naive_c0.25_s1"


def _frame(n, seed=0):
    rng = np.random.default_rng(seed)
    F = pd.DataFrame(rng.gamma(1.0, 5.0, size=(n, 62)), columns=spec.FEATURE_NAMES)
    for c in ["act_share_internal", "act_share_erc20", "cp_top_share", "act_first_event_in", "rec_share_events_24h"]:
        F[c] = rng.random(n)
    F["eth_net_flow"] = rng.normal(0, 10, n)
    F["act_log_out_in_ratio"] = rng.normal(0, 1, n)
    return F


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
    F.loc[lab.y_true == 1, "act_n_events"] += 8.0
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


def test_temporal_labels_come_from_masks_only(tmp_path):
    lab = _workspace(tmp_path)
    sd = SetData("A", tmp_path)

    def forbidden(*a, **k):
        raise AssertionError("doc nhan tham chieu")
    sd.reference_labels = forbidden
    y = lab.set_index("sample_id").y_true
    o = T.resolve_run_labels(sd, "temporal", "pn_oracle", 1.0, 2)
    n = T.resolve_run_labels(sd, "temporal", "pn_naive", 0.25, 1)
    assert o.mask_seed == 0 and n.mask_seed == 1
    assert o.s_train.sum() == 30 and n.s_train.sum() == 8
    tr = n.s_train.index
    assert ((y.loc[tr] == 0) & (n.s_train == 1)).sum() == 0          # khong co BE mang nhan 1
    assert ((y.loc[tr] == 1) & (n.s_train == 0)).sum() == 22         # P bi an = 0
    assert not set(o.y_val.index) & set(tr) and not set(o.y_test.index) & set(tr)
    with pytest.raises(ValueError):
        T.resolve_run_labels(sd, "temporal", "pn_naive", 1.0, 0)
    with pytest.raises(ValueError):
        T.resolve_run_labels(sd, "random", "pn_naive", 0.5, 0)


QUICK_ARGS = ["--sets", "A", "--configs", "no_age_rec", "--protocols", "temporal", "--rates", "0.5",
              "--seeds", "0", "--oracle-seeds", "0", "--device", "cpu", "--quick", "--max-epochs", "15",
              "--patience", "5", "--batch-size", "64"]


def _res(root):
    return pd.read_csv(root / T.QUICK_REPORT_DIR / "results.csv")


def test_end_to_end_outputs_checkpoint_and_reproducible(tmp_path):
    _workspace(tmp_path)
    assert T.main(QUICK_ARGS, root=tmp_path) == 0
    r1 = _res(tmp_path)
    assert r1.run_id.nunique() == 2 and set(r1.model) == {"mlp"}
    assert set(r1.subset) == {"all", "age_lt30d", "age_ge30d"} and set(r1.eval_split) == {"val", "test"}
    assert (r1.input_dim == 55).all() and (r1.device == "cpu").all()
    assert set(r1[r1.regime == "pn_oracle"].n_train_pos_observed) == {30}
    assert set(r1[r1.regime == "pn_naive"].n_train_pos_observed) == {15}
    for f in ["summary.csv", "hparam_search.csv", "training_history.csv", "run_manifest.json"]:
        assert (tmp_path / T.QUICK_REPORT_DIR / f).exists()
    assert len(pd.read_csv(tmp_path / T.QUICK_REPORT_DIR / "hparam_search.csv")) == 2 * len(T.QUICK_GRID)
    preds = pd.read_parquet(tmp_path / T.QUICK_DATA_OUT / "predictions_set_A.parquet")
    ck = tmp_path / r1.checkpoint.iloc[0]
    model, pre, cols, meta = T.load_run_checkpoint(ck)
    assert meta["run_id"] == r1.run_id.iloc[0] and len(cols) == 55
    sd = SetData("A", tmp_path)
    p = preds[(preds.run_id == meta["run_id"]) & (preds.split == "val")]
    again = MLP.predict_proba(model, T.model_matrix(pre, sd.X.loc[p.sample_id], cols))
    assert np.abs(again - p.prob.to_numpy()).max() < 1e-12
    root2 = tmp_path / "lan2"                                         # huan luyen lai tu dau o thu muc moi
    _workspace(root2)
    assert T.main(QUICK_ARGS, root=root2) == 0
    pd.testing.assert_frame_equal(r1, _res(root2))                    # tai lap toan bo
    assert T.main(QUICK_ARGS, root=tmp_path) == 0                     # chay lai cung thu muc: bo qua, khong doi
    pd.testing.assert_frame_equal(r1, _res(tmp_path))


def test_hidden_train_labels_and_test_labels_never_used_for_fitting(tmp_path):
    lab = _workspace(tmp_path)
    assert T.main(QUICK_ARGS, root=tmp_path) == 0
    base = _res(tmp_path)
    bad = lab.copy()
    for s in ("train", "test"):
        m = bad.split == s
        bad.loc[m, "y_true"] = 1 - bad.loc[m, "y_true"]               # pha nhan that Train va Test
    bad.to_csv(tmp_path / "data/processed/pu_masks/set_A/eval_labels.csv", index=False)
    assert T.main(QUICK_ARGS, root=tmp_path) == 2                     # nhan doi -> khong tron vao thuc nghiem cu
    other = ["--report-dir", "reports/view1/mlp_flip", "--data-out", "data/processed/view1/mlp_flip"]
    assert T.main(QUICK_ARGS + other, root=tmp_path) == 0             # huan luyen lai o thu muc rieng
    new = pd.read_csv(tmp_path / "reports/view1/mlp_flip/results.csv")
    keep = ["run_id", "selected_params", "threshold", "best_epoch", "n_train_pos_observed"]
    pd.testing.assert_frame_equal(base[keep], new[keep])
    v = lambda r: r[r.eval_split == "val"].reset_index(drop=True)  # noqa: E731
    pd.testing.assert_series_equal(v(base).pr_auc, v(new).pr_auc)
    t = lambda r: r[(r.eval_split == "test") & (r.subset == "all")].roc_auc.to_numpy()  # noqa: E731
    assert np.allclose(t(base) + t(new), 1.0)


def test_missing_indicator_option(tmp_path):
    _workspace(tmp_path)
    sd = SetData("A", tmp_path)
    cols = spec.feature_names("no_age_rec")
    pre = Preprocessor(cols).fit(sd.X.loc[sd.ids("train")])
    assert T.input_columns(pre) == cols
    assert T.input_columns(pre, True) == pre.out_columns and "eth_out_mean__missing" in pre.out_columns


# ------------------------------------------------------------------ du lieu that (bo qua neu chua co)
@pytest.mark.skipif(not (ROOT / "data/processed/view1/set_A/features.parquet").exists()
                    or not (ROOT / "data/processed/pu_masks/set_A/pu_masks.csv").exists(),
                    reason="chua co dac trung/mask that cua Set A")
def test_real_set_A_short_run_cpu():
    sd = SetData("A", ROOT)
    lab = T.resolve_run_labels(sd, "temporal", "pn_oracle", 1.0, 0)
    out = T.run_one_mlp(sd, spec.feature_names(spec.PRIMARY_CONFIG), lab, 0, "cpu", [T.QUICK_GRID[0]],
                        MLP.TrainConfig(max_epochs=5, patience=5))
    te = [r for r in out["rows"] if r["eval_split"] == "test" and r["subset"] == "all"][0]
    assert len(out["input_columns"]) == 55 and te["pr_auc"] > te["pos_rate"] + 0.1
