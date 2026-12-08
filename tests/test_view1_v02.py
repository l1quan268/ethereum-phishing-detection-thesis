"""Test pipeline View 1 (encoder.py, v02_train.py, v04_rq_tables.py) tren workspace gia lap, khong can du lieu that."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import view1_testutil as U  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account import v02_train as V2  # noqa: E402

torch = pytest.importorskip("torch")
from src.view1_account.encoder import Preprocessor, View1Inputs, View1MLP, View1MLPEncoder  # noqa: E402


def make_ws(root: Path, sets=("A",)):
    U.workspace(root, sets=sets)
    for s in sets:
        ev = pd.read_csv(root / f"data/processed/pu_masks/set_{s}/eval_labels.csv")
        d = root / f"data/processed/splits/set_{s}"
        d.mkdir(parents=True, exist_ok=True)
        ev.assign(t_star_month=np.where(ev.split == "test", "2024-05", "2023-09"))[
            ["sample_id", "group_id", "t_star_month", "split"]].to_csv(d / "temporal_default.csv", index=False)
        g = ev.groupby("group_id").split.first()
        for k in (0, 1):
            perm = np.random.default_rng(k).permutation(np.sort(g.index.to_numpy()))
            new = pd.Series("test", index=perm)
            new.iloc[:(g == "train").sum()] = "train"
            new.iloc[(g == "train").sum():(g != "test").sum()] = "val"
            ev.assign(split=ev.group_id.map(new), t_star_month="na")[
                ["sample_id", "group_id", "t_star_month", "split"]].to_csv(d / f"random_seed{k}.csv", index=False)


@pytest.fixture()
def ws(tmp_path):
    make_ws(tmp_path)
    return tmp_path


def matrices(root, config=spec.PRIMARY_CONFIG):
    X, D = V2.load_set("A", "temporal_default", config, root)
    tr, va, te = (D.index[D.split == k] for k in ("train", "val", "test"))
    inp = View1Inputs(config).fit(X.loc[tr])
    return X, D, inp, tr, va, te


# ------------------------------------------------------------------ du lieu / mask / prior
def test_mask_equals_shared_pu_masks(ws):
    _, D = V2.load_set("A", "temporal_default", spec.PRIMARY_CONFIG, ws)
    pm = pd.read_csv(ws / "data/processed/pu_masks/set_A/pu_masks.csv")
    for c in (1.0, 0.5, 0.25):
        for seed in (0, 1, 2):
            s = V2.observed_train_labels(D, c, seed)
            ref = pm[np.isclose(pm.label_rate, c) & (pm.seed == seed) & (pm.split == "train")] \
                .set_index("sample_id").s_observed.astype(int)
            assert s.sort_index().equals(ref.loc[s.index].sort_index())


def test_prior_formula_matches_protocol():
    y = np.r_[np.ones(1146), np.zeros(3299 - 1146)]
    for c in (0.5, 0.25):
        pi = 1146 / 3299
        assert V2.nnpu_prior(c, y)["prior_value"] == pytest.approx((1 - c) * pi / (1 - c * pi), abs=1e-15)
    # c = 0.5 tren so dem Set A ~ ty le P that trong U (= 0.2102 trong mask_summary)
    assert V2.nnpu_prior(0.5, y)["prior_value"] == pytest.approx((1146 - 573) / (3299 - 573), abs=1e-4)
    assert V2.nnpu_prior(1.0, y)["prior_value"] == 0.0


def test_split_file_must_not_split_groups(ws):
    f = ws / "data/processed/splits/set_A/random_seed0.csv"
    d = pd.read_csv(f)
    d.loc[d.index[0], "split"] = "test" if d.loc[d.index[0], "split"] != "test" else "train"
    d.to_csv(f, index=False)
    with pytest.raises(ValueError):
        V2.load_split("A", "random_seed0", ws)


# ------------------------------------------------------------------ dau vao + encoder
def test_inputs_are_55_columns_like_legacy(ws):
    X, D, inp, tr, va, te = matrices(ws)
    pre = Preprocessor(spec.feature_names(), mode="linear").fit(X.loc[tr])
    full = pre.transform(X.loc[va])                                    # 55 cot + cot __missing
    assert full.shape[1] > 55 and any(c.endswith("__missing") for c in pre.out_columns)
    ref = full[:, [pre.out_columns.index(c) for c in spec.feature_names()]]
    assert inp.in_dim == 55 and not any(c.endswith("__missing") for c in inp.columns)
    np.testing.assert_array_equal(inp.transform(X.loc[va]), ref.astype(np.float32))
    again = View1Inputs.from_dict(inp.to_dict())
    np.testing.assert_array_equal(again.transform(X.loc[te]), inp.transform(X.loc[te]))


def test_encoder_compatible_with_legacy_checkpoint_and_fusion():
    torch.manual_seed(0)
    new = View1MLP(55, dropout=0.1).eval()
    # ten tham so trung checkpoint MLP cu cua View 1 (encoder.0/3, head.1)
    assert set(new.state_dict()) == {"encoder.0.weight", "encoder.0.bias", "encoder.3.weight", "encoder.3.bias",
                                     "head.1.weight", "head.1.bias"}
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in new.modules())
    x = torch.randn(7, 55)
    enc = new.to_encoder().eval()
    assert isinstance(enc, View1MLPEncoder) and enc.hidden_dim == 64 and torch.equal(enc(x), new.embed(x))
    from src.fusion.model import FusionClassifier
    fm = FusionClassifier(combo="1", v1_encoder=View1MLPEncoder(55, hidden_dim=64))
    assert fm({"v1": x}).shape == (7,)


# ------------------------------------------------------------------ loss / huan luyen
def test_pn_count_is_plain_bce_and_balanced_reweights():
    z = torch.tensor([0.3, -1.2, 2.0, 0.1]); s = torch.tensor([1.0, 0.0, 0.0, 1.0])
    bce = torch.nn.functional.binary_cross_entropy_with_logits(z, s)
    assert torch.equal(V2.mlp_loss(z, s, "pn", 1.0, 0.0)[0], bce)
    assert V2.mlp_loss(z, s, "pn", 3.0, 0.0)[0] > bce


def test_nnpu_risk_matches_formula_and_clips():
    import torch.nn.functional as F
    z = torch.tensor([1.0, -0.5, 0.2, 2.0, -1.0]); s = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0]); pi = 0.21
    L, Uu = z[s == 1], z[s == 0]
    r_pos = pi * F.softplus(-L).mean()
    r_neg = F.softplus(Uu).mean() - pi * F.softplus(L).mean()
    loss, back = V2.mlp_loss(z, s, "nnpu", 1.0, pi)
    assert not back and torch.allclose(loss, r_pos + r_neg)
    z2 = torch.tensor([5.0, -5.0, -5.0, -5.0, 5.0])                       # U rat am, L rat duong -> r- < 0
    r_neg2 = F.softplus(z2[s == 0]).mean() - 0.9 * F.softplus(z2[s == 1]).mean()
    loss, back = V2.mlp_loss(z2, s, "nnpu", 1.0, 0.9)
    assert r_neg2 < 0 and back and torch.allclose(loss, -r_neg2)


def test_stratified_batches_cover_train_once_with_labeled_in_each():
    s = np.r_[np.ones(10, int), np.zeros(90, int)]
    bs = V2.stratified_batches(s, 32, torch.Generator().manual_seed(0))
    idx = np.concatenate(bs)
    assert sorted(idx) == list(range(100)) and all(s[b].sum() > 0 for b in bs)


def test_mlp_deterministic_and_early_stopping(ws):
    X, D, inp, tr, va, te = matrices(ws)
    s = V2.observed_train_labels(D, 0.5, 0).loc[tr].to_numpy()
    Xtr, Xva = inp.transform(X.loc[tr]), inp.transform(X.loc[va])
    yva = D.y_true.loc[va].to_numpy(int)
    cfg = {"max_epochs": 30, "patience": 3, "batch_size": 32}
    p = {"dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4}
    a = V2.fit_mlp(Xtr, s, Xva, yva, p, 0, "nnpu", "count", 0.2, cfg, "cpu")
    b = V2.fit_mlp(Xtr, s, Xva, yva, p, 0, "nnpu", "count", 0.2, cfg, "cpu")
    np.testing.assert_array_equal(V2.predict_proba(a["model"], Xva, "cpu"), V2.predict_proba(b["model"], Xva, "cpu"))
    assert a["epochs_run"] <= 30 and a["epochs_run"] - a["best_epoch"] <= 3


def test_threshold_rule_macro_f1_tie_to_half():
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.4, 0.6, 0.9])
    t, f1 = V2.best_threshold(y, p)
    assert f1 == 1.0 and 0.4 < t <= 0.6 and abs(t - 0.5) <= 0.1


# ------------------------------------------------------------------ CLI
def test_cli_temporal_and_random_outputs(ws):
    base = ["--set", "A", "--models", "xgb,mlp", "--seeds", "0", "--quick", "--device", "cpu", "--n-jobs", "1"]
    assert V2.main(base + ["--label-rates", "1.0,0.5"], root=ws) == 0
    R = pd.read_csv(ws / "reports/view1/v02_A.csv")
    assert set(zip(R.model, R.loss, R.c)) == {("xgb", "pn", 1.0), ("xgb", "pn", 0.5), ("mlp", "pn", 1.0),
                                              ("mlp", "pn", 0.5), ("mlp", "nnpu", 0.5)}
    assert (R.view_combination.astype(str) == "1").all() and (R.pn_weight.loc[R.loss == "pn"] == "count").all()
    assert R.loc[R.loss == "nnpu", "prior_value"].between(0.01, 0.5).all()
    assert (ws / "reports/view1/v02_A_months.csv").exists() and (ws / "reports/view1/v02_A_summary.csv").exists()
    # chay lai mot phan -> thay dong cung khoa, giu dong khac
    assert V2.main(base + ["--models", "xgb", "--label-rates", "1.0"], root=ws) == 0
    assert len(pd.read_csv(ws / "reports/view1/v02_A.csv")) == len(R)
    # RQ1 random: random_seed<k> ghep voi seed k
    assert V2.main(["--set", "A", "--models", "xgb", "--seeds", "0,1", "--label-rates", "1.0", "--losses", "pn",
                    "--split", "random", "--n-jobs", "1"], root=ws) == 0
    Q = pd.read_csv(ws / "reports/view1/v02_A_random.csv")
    assert list(zip(Q.seed, Q.cutoff)) == [(0, "random_seed0"), (1, "random_seed1")] and (Q.split_mode == "random").all()
    P = pd.read_csv(ws / "data/processed/view1/v02/random_seed1/set_A/preds/xgb_pn_count_c1.0_s1.csv")
    sp = pd.read_csv(ws / "data/processed/splits/set_A/random_seed1.csv").set_index("sample_id").split
    assert (P.split.to_numpy() == sp.loc[P.sample_id].to_numpy()).all()


def test_checkpoint_and_h1_export(ws):
    assert V2.main(["--set", "A", "--models", "mlp", "--seeds", "0", "--label-rates", "1.0", "--losses", "pn",
                    "--quick", "--device", "cpu", "--save-ckpt", "--save-emb"], root=ws) == 0
    d = ws / "data/processed/view1/v02/temporal_default/set_A/preds"
    model, inputs, meta = View1MLP.load(d / "mlp_pn_count_c1.0_s0.pt")
    X, D = V2.load_set("A", "temporal_default", spec.PRIMARY_CONFIG, ws)
    va = D.index[D.split == "val"]
    P = pd.read_csv(d / "mlp_pn_count_c1.0_s0.csv").set_index("sample_id")
    np.testing.assert_allclose(V2.predict_proba(model, inputs.transform(X.loc[va]), "cpu"), P.prob.loc[va], atol=1e-12)
    z = np.load(d / "mlp_pn_count_c1.0_s0_h1.npz", allow_pickle=True)
    assert z["h1_val"].shape == (len(va), 64) and list(z["sample_id_val"]) == list(va)
    assert meta["model"] == "mlp" and meta["view_combination"] == "1"


def test_rq_tables(ws):
    from src.view1_account import v04_rq_tables as V4
    base = ["--set", "A", "--models", "mlp", "--quick", "--device", "cpu"]
    assert V2.main(base + ["--seeds", "0,1", "--label-rates", "1.0,0.5"], root=ws) == 0
    assert V2.main(base + ["--seeds", "0,1", "--label-rates", "1.0", "--losses", "pn", "--split", "random"], root=ws) == 0
    assert V4.main([], root=ws) == 0
    rq = ws / "reports/view1/rq"
    r1 = pd.read_csv(rq / "rq1/rq1_temporal_vs_random.csv")
    assert len(r1) == 1 and r1.n.iloc[0] == 2 and "delta_pr_auc" in r1
    r2 = pd.read_csv(rq / "rq2/rq2_nnpu_vs_pn.csv")
    assert len(r2) == 1 and r2.c.iloc[0] == 0.5 and r2.n.iloc[0] == 2
    r3 = pd.read_csv(rq / "rq2/rq2_label_rate.csv")
    assert set(r3.c) == {1.0, 0.5}


def test_lr_removed_and_xgb_only_pn():
    with pytest.raises(SystemExit):
        V2.main(["--set", "A", "--models", "lr"])
    assert set(V2.XGB_GRID) == {"count", "balanced"}
    assert all(g["scale_pos_weight"] == 1 for g in V2.XGB_GRID["count"])
