"""Test dong bo giao thuc View 1 <-> View 2 / Fusion (phia View 1). Du lieu gia lap, khong goi API.
Phan khong can torch: prior formula, loc luoi PN, split chung, mask theo split, baseline count/shared, audit, adapter.
Phan can torch (tu bo qua neu khong co): encoder == MLP.embed, nnPU mode A == loss partner, MLP/nnPU CLI moi."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import view1_testutil as U  # noqa: E402
from src.benchmark.pu_masks import make_pu_masks  # noqa: E402
from src.view1_account import fusion_adapter as FA  # noqa: E402
from src.view1_account import pn_reference_audit as AU  # noqa: E402
from src.view1_account import prior as PR  # noqa: E402
from src.view1_account import protocol as PC  # noqa: E402
from src.view1_account import shared_split as SS  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account import train_baselines as tb  # noqa: E402
from src.view1_account.models import LR_GRID, XGB_GRID  # noqa: E402


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------ prior
def test_prior_u_formula_values_and_limits():
    pi = 1146 / 3299                                                  # so dem Train that cua Set A
    assert PC.prior_u_formula(0.5, pi) == pytest.approx((0.5 * pi) / (1 - 0.5 * pi), abs=1e-15)
    assert PC.prior_u_formula(0.5, pi) == pytest.approx(PC.prior_u_counts(3299, 1146, 573), abs=1e-4)
    assert PC.prior_u_formula(0.25, pi) == pytest.approx(PC.prior_u_counts(3299, 1146, 287), abs=5e-4)
    assert PC.prior_u_formula(1.0, pi) == 0.0
    for c in (0.1, 0.25, 0.5, 0.9):                                   # pi_U < pi khi 0 < c < 1
        assert 0 < PC.prior_u_formula(c, pi) < pi
    with pytest.raises(ValueError):
        PC.prior_u_formula(0.0, pi)
    with pytest.raises(ValueError):
        PC.prior_u_formula(0.5, 1.0)


def test_formula_prior_reads_counts_not_sample_labels(tmp_path):
    U.workspace(tmp_path, sets=("B",))
    ms = pd.read_csv(tmp_path / "data/processed/pu_masks/set_B/mask_summary.csv")
    r = ms[(ms.split == "train") & np.isclose(ms.label_rate, 0.5) & (ms.seed == 0)].iloc[0]
    out = PR.formula_prior(tmp_path, "B", 0.5, 0, int(r.n_samples), int(r.n_labeled_p), "A")
    pi = r.n_p_true / r.n_samples
    assert out["prior_source"] == "formula" and out["pi_full"] == pytest.approx(pi)
    assert out["prior"] == pytest.approx((0.5 * pi) / (1 - 0.5 * pi))
    assert out["prior_counts_value"] == pytest.approx((r.n_p_true - r.n_labeled_p) / (r.n_samples - r.n_labeled_p))
    assert abs(out["prior_formula_minus_counts"]) < 0.02
    with pytest.raises(ValueError):                                     # B khong dung formula
        PR.formula_prior(tmp_path, "B", 0.5, 0, int(r.n_samples), int(r.n_labeled_p), "B")
    with pytest.raises(ValueError):                                     # so dem lech du lieu run -> tu choi
        PR.formula_prior(tmp_path, "B", 0.5, 0, int(r.n_samples) + 1, int(r.n_labeled_p), "A")


# ------------------------------------------------------------------ luoi PN
def test_filter_grid_keeps_order_and_weight_kind():
    lr = PC.filter_grid(LR_GRID, "lr", "count")
    assert len(lr) == 6 and all(g["class_weight"] is None for g in lr)
    assert [LR_GRID.index(g) for g in lr] == sorted(LR_GRID.index(g) for g in lr)
    assert all(g["class_weight"] == "balanced" for g in PC.filter_grid(LR_GRID, "lr", "balanced"))
    xg = PC.filter_grid(XGB_GRID, "xgb", "count")
    assert len(xg) == 4 and all(g["scale_pos_weight"] == 1 for g in xg)
    assert PC.filter_grid(LR_GRID, "lr", "grid") == LR_GRID
    mlp_like = [{"dropout": 0.1, "pos_weight": 1}, {"dropout": 0.1, "pos_weight": "balanced"}]
    assert PC.filter_grid(mlp_like, "mlp", "count") == [mlp_like[0]]
    with pytest.raises(ValueError):
        PC.filter_grid(LR_GRID, "lr", "abc")
    with pytest.raises(ValueError):
        PC.weight_kind("mlp", {"pos_weight": 3.0})


# ------------------------------------------------------------------ split chung
def test_shared_split_check_create_never_overwrites(tmp_path):
    labs = U.workspace(tmp_path, sets=("A",))
    assert SS.main(["check", "--sets", "A", "--seeds", "0", "1"], root=tmp_path) == 0
    rep = pd.read_csv(tmp_path / SS.REPORT_DIR / "shared_split_check.csv")
    assert (~rep.exists).all() and (rep.n_diff_vs_view1 == 0).all()
    assert not (tmp_path / PC.SPLIT_DIR).exists()                                 # check khong tao file
    assert SS.main(["create", "--sets", "A", "--seeds", "0", "1"], root=tmp_path) == 0
    p0 = SS.split_path(tmp_path, "A", 0)
    h0 = _sha(p0)
    sp, info = SS.load_shared_split(tmp_path, "A", 0)
    meta = labs["A"][["sample_id", "group_id", "split"]]
    v1 = tb.random_group_split(meta, 0).set_axis(meta.sample_id)
    assert sp.loc[v1.index].equals(v1.rename("split").astype(str)) and info["split_sha256"] == h0
    man = json.loads((p0.parent / SS.MANIFEST).read_text(encoding="utf-8"))
    assert man["files"]["random_seed0.csv"]["sha256"] == h0
    assert SS.main(["create", "--sets", "A", "--seeds", "0", "1", "2"], root=tmp_path) == 0
    assert _sha(p0) == h0 and SS.split_path(tmp_path, "A", 2).exists()           # chi tao file thieu
    assert SS.main(["check", "--sets", "A", "--seeds", "0", "1", "2"], root=tmp_path) == 0
    rep = pd.read_csv(tmp_path / SS.REPORT_DIR / "shared_split_check.csv")
    assert rep.valid.all() and (rep.n_diff_vs_view1 == 0).all()
    assert set(rep.view1_random_results) == {"GIU (split trung)"}
    with pytest.raises(SS.SplitError):
        SS.load_shared_split(tmp_path, "A", 9)


def test_shared_split_detects_group_leak_and_missing_samples(tmp_path):
    labs = U.workspace(tmp_path, sets=("A",))
    ref = SS.reference_table(tmp_path, "A")
    sp = SS.view1_random_split(ref, 0)
    assert SS.check_split(sp, ref) == []
    bad = sp.copy()
    g = ref.set_index("sample_id").group_id
    sid = g[g == g.iloc[0]].index[0]
    bad.loc[sid] = "test" if bad.loc[sid] != "test" else "train"
    assert any("nhieu split" in e for e in SS.check_split(bad, ref))
    assert any("tap sample_id" in e for e in SS.check_split(sp.iloc[1:], ref))
    p = SS.split_path(tmp_path, "A", 0)
    p.parent.mkdir(parents=True)
    pd.DataFrame({"sample_id": bad.index, "split": bad.to_numpy()}).to_csv(p, index=False)
    with pytest.raises(SS.SplitError):
        SS.load_shared_split(tmp_path, "A", 0)
    assert SS.main(["check", "--sets", "A", "--seeds", "0"], root=tmp_path) == 1
    del labs


def test_masks_follow_the_split(tmp_path):
    U.workspace(tmp_path, sets=("A",))
    ref = SS.reference_table(tmp_path, "A")
    sp = SS.view1_random_split(ref, 1)
    m = SS.masks_for_split(ref, sp, [1.0, 0.5], [0])
    y = ref.set_index("sample_id").y_true
    tr = sp.index[sp == "train"]
    full = m[(m.label_rate == 1.0) & (m.s_observed == 1)].sample_id
    assert set(full) == set(y.loc[tr][y.loc[tr] == 1].index)                      # c = 1: moi P cua Train MOI
    half = set(m[(m.label_rate == 0.5) & (m.s_observed == 1)].sample_id)
    assert half <= set(full)
    lab = ref[["sample_id", "group_id", "y_true"]].assign(split=ref.sample_id.map(sp))
    pd.testing.assert_frame_equal(m, make_pu_masks(lab, rates=[1.0, 0.5], seeds=[0]))  # cung ham dung chung
    s = SS.observed_labels_for_split(ref, sp, 1.0, 0, pd.Index(tr))
    assert s.sum() == int(y.loc[tr].sum())


# ------------------------------------------------------------------ baseline: count + split chung
BASE = ["--sets", "A", "--configs", "no_age_rec", "--models", "lr", "--seeds", "0", "1", "--rates", "0.5"]


def test_baselines_count_policy_and_shared_split(tmp_path):
    U.workspace(tmp_path, sets=("A",))
    args = BASE + ["--protocols", "temporal", "random", "--pn-weight", "count"]
    assert tb.main(args, root=tmp_path) == 2                                      # chua co split chung -> dung
    assert not (tmp_path / "reports/view1/baselines_pn_count/results.csv").exists()
    assert tb.main(BASE + ["--protocols", "random", "--pn-weight", "count", "--random-split", "legacy"],
                   root=tmp_path) == 2
    assert tb.main(args + ["--report-dir", "reports/view1/baselines"], root=tmp_path) == 2   # thu muc cu: chan
    assert SS.main(["create", "--sets", "A", "--seeds", "0", "1"], root=tmp_path) == 0
    assert tb.main(args, root=tmp_path) == 0
    rep = tmp_path / "reports/view1/baselines_pn_count"
    r = pd.read_csv(rep / "results.csv")
    h = pd.read_csv(rep / "hparam_search.csv")
    assert all(json.loads(x)["class_weight"] is None for x in h.params)
    assert len(h) == r.run_id.nunique() * len(PC.filter_grid(LR_GRID, "lr", "count"))
    assert set(r.pn_weight) == {"count"} and set(r.split_mode) == {"temporal", "random"}
    rr = r[r.protocol == "random"]
    assert rr.split_sha256.str.len().eq(64).all()
    man = json.loads((rep / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["protocol"]["pn_weight"] == "count" and "random_seed0" in man["inputs"]["A"]
    assert not (tmp_path / tb.REPORT_DIR).exists()                                # thu muc cu khong bi dung toi


def test_shared_split_reproduces_legacy_random_results(tmp_path):
    """Split chung tao theo cach View 1 -> ket qua random cu (legacy) giu nguyen tung so."""
    U.workspace(tmp_path, sets=("A",))
    SS.main(["create", "--sets", "A", "--seeds", "0", "1"], root=tmp_path)
    common = BASE + ["--protocols", "random"]
    assert tb.main(common + ["--report-dir", "r/legacy", "--data-out", "d/legacy"], root=tmp_path) == 0
    assert tb.main(common + ["--random-split", "shared", "--report-dir", "r/shared", "--data-out", "d/shared"],
                   root=tmp_path) == 0
    a, b = (pd.read_csv(tmp_path / f"r/{k}/results.csv") for k in ("legacy", "shared"))
    keep = [c for c in a.columns if c in b.columns]
    pd.testing.assert_frame_equal(a[keep], b[keep])


# ------------------------------------------------------------------ audit PN (chi doc)
def test_pn_reference_audit_selection_and_ties():
    rows = []
    def add(rid, vals):                                                          # noqa: E306
        for k, (pw, v) in enumerate(vals):
            rows.append({"run_id": rid, "grid_index": k, "params": json.dumps({"pos_weight": pw}), "val_pr_auc": v})
    add("temporal|A|no_age_rec|mlp|pn_naive|c0.5|s0", [(1, 0.80), ("balanced", 0.90), (1, 0.85), ("balanced", 0.70)])
    add("temporal|A|no_age_rec|mlp|pn_naive|c0.5|s1", [(1, 0.90), ("balanced", 0.90), (1, 0.70), ("balanced", 0.95)])
    add("temporal|A|no_age_rec|mlp|pn_naive|c0.5|s2", [(1, 0.90), ("balanced", 0.90)])   # hoa -> giu to hop som
    R = AU.audit(pd.DataFrame(rows), "mlp").set_index("seed")
    assert (R.loc[0, "selected_grid_index"], R.loc[0, "count_grid_index"], bool(R.loc[0, "reuse_count"])) == (1, 2, False)
    assert bool(R.loc[0, "reuse_balanced"])
    assert R.loc[1, "selected_grid_index"] == 3 and R.loc[1, "count_grid_index"] == 0
    assert R.loc[2, "selected_grid_index"] == 0 and bool(R.loc[2, "reuse_count"]) and not bool(R.loc[2, "reuse_balanced"])


# ------------------------------------------------------------------ adapter Fusion (khong torch)
def test_view1_inputs_contract_55_columns_no_missing_indicators(tmp_path):
    U.workspace(tmp_path, sets=("A",))
    sd = tb.SetData("A", tmp_path)
    tr = sd.ids("train")
    v1 = FA.View1Inputs().fit(sd.X.loc[tr])
    X = v1.transform(sd.X)
    assert v1.in_dim == 55 == X.shape[1] and X.dtype == np.float32
    assert any(c.endswith("__missing") for c in v1.pre.out_columns)              # Preprocessor co cot chi bao...
    assert not any(c.endswith("__missing") for c in v1.columns)                   # ...nhung hop dong bo di
    cols = spec.feature_names("no_age_rec")
    ref = v1.pre.transform(sd.X)[:, [v1.pre.out_columns.index(c) for c in cols]]  # = train_mlp.model_matrix
    assert np.array_equal(X, ref.astype(np.float32))
    again = FA.View1Inputs.from_dict(json.loads(json.dumps(v1.to_dict())))
    assert np.array_equal(again.transform(sd.X), X)
    c = FA.contract()
    assert c["n_features"] == 55 and c["encoder"]["emb_dim"] == 64 and c["missing_indicators"] is False
    assert FA.main(["check-fusion-input", "--sets", "A"], root=tmp_path) == 1       # Fusion hien tai: > 55 cot
    chk = pd.read_csv(tmp_path / FA.REPORT_DIR / "fusion_input_check.csv").iloc[0]
    assert chk.fusion_current_in_dim > 55 and chk.view1_contract_in_dim == 55
    assert bool(chk.column_order_equal) and bool(chk.matrix_equal_on_contract_cols)


# ------------------------------------------------------------------ can torch
def _partner_pu_loss(z, s, prior):
    """Ban sao CONG THUC loss nnPU cua partner (src/fusion/trainer.pu_loss, nhanh nnpu) de doi chieu - khong import."""
    import torch.nn.functional as F
    zp, zu = z[s == 1], z[s == 0]
    r_pos = prior * F.softplus(-zp).mean()
    r_neg = F.softplus(zu).mean() - prior * F.softplus(zp).mean()
    if float(r_neg.item()) < 0.0:
        return -r_neg, True
    return r_pos + r_neg, False


def test_nnpu_mode_A_equals_partner_nnpu_loss():
    torch = pytest.importorskip("torch")
    from src.view1_account import nnpu as NN
    rng = np.random.default_rng(0)
    for k in range(20):
        z = torch.tensor(rng.normal(scale=3, size=40), dtype=torch.float64)
        s = torch.tensor((rng.random(40) < 0.3).astype(float), dtype=torch.float64)
        s[0], s[1] = 1.0, 0.0
        prior = float(rng.uniform(0.05, 0.6))
        a, _, _, asc = NN.nnpu_objective(z, s, prior, "A", "nnpu")
        b, back = _partner_pu_loss(z, s, prior)
        assert asc == back and float(a) == pytest.approx(float(b), abs=1e-12)


def test_encoder_is_original_mlp_trunk_and_loads_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from src.view1_account import mlp as MLP
    from src.view1_account.encoder import View1MLPEncoder
    torch.manual_seed(0)
    m = MLP.MLPEncoder(55, dropout=0.3)
    enc = View1MLPEncoder.from_mlp(m)
    assert enc.hidden_dim == 64 and enc.in_dim == 55
    assert not any(isinstance(x, (torch.nn.LayerNorm, torch.nn.BatchNorm1d)) for x in enc.modules())
    assert set(enc.state_dict()) == {k for k in m.state_dict() if k.startswith("encoder.")}
    assert sum(p.numel() for p in enc.parameters()) == 55 * 128 + 128 + 128 * 64 + 64
    X = np.random.default_rng(1).normal(size=(9, 55)).astype(np.float32)
    enc.eval()
    with torch.no_grad():
        h = enc(torch.from_numpy(X)).numpy()
    assert np.array_equal(h, MLP.embed(m, X))                                      # h1 truoc ReLU, giong View 1
    enc.train()
    out = enc(torch.from_numpy(X)).sum()
    out.backward()
    assert all(p.grad is not None for p in enc.parameters())                      # gradient end-to-end
    fresh = View1MLPEncoder(55, hidden_dim=64, dropout=0.2)                        # chu ky giong Fusion
    assert fresh(torch.zeros(2, 55)).shape == (2, 64)
    with pytest.raises(ValueError):
        fresh(torch.zeros(2, 71))                                                  # 71 = 55 + cot __missing
    U.workspace(tmp_path, sets=("A",))
    sd = tb.SetData("A", tmp_path)
    from src.view1_account.fusion_adapter import View1Inputs
    v1 = View1Inputs().fit(sd.X.loc[sd.ids("train")])
    meta = {"input_columns": v1.columns, "preprocessor": v1.pre.to_dict(), "use_missing_indicators": False}
    ck = MLP.save_checkpoint(tmp_path / "m.pt", m, meta)
    enc2, inputs, _ = View1MLPEncoder.from_checkpoint(ck, freeze=True)
    assert inputs.in_dim == 55 and not any(p.requires_grad for p in enc2.parameters())
    Xa = inputs.transform(sd.X.loc[sd.ids("val")])
    assert np.array_equal(enc2(torch.from_numpy(Xa)).detach().numpy(), MLP.embed(m, Xa))


def test_mlp_policy_grid_dirs_and_fingerprint():
    pytest.importorskip("torch")
    from src.view1_account import mlp as MLP
    from src.view1_account import train_mlp as T
    g = T.policy_grid("count", False)
    assert len(g) == 8 and all(x["pos_weight"] == 1 for x in g)
    assert T.policy_grid("grid", False) == MLP.MLP_GRID and T.policy_grid("grid", True) == T.QUICK_GRID
    assert all(x["pos_weight"] == "balanced" for x in T.policy_grid("balanced", True))
    assert T.policy_dirs("grid", False) == (T.REPORT_DIR, T.DATA_OUT)
    assert T.policy_dirs("count", False) == ("reports/view1/mlp_pn_count", "data/processed/view1/mlp_pn_count")
    fp_old = T.experiment_fingerprint(MLP.MLP_GRID, MLP.TrainConfig(), False, "cpu", {}, False)
    assert "pn_weight" not in fp_old                                               # dau van tay cu khong doi
    fp_new = T.experiment_fingerprint(g, MLP.TrainConfig(), False, "cpu", {}, False, "count", "shared")
    assert fp_new["pn_weight"] == "count" and fp_new["protocol"]["n_features"] == 55


E = ["--max-epochs", "4", "--patience", "2", "--device", "cpu"]


def test_mlp_count_policy_shared_random_end_to_end(tmp_path):
    pytest.importorskip("torch")
    from src.view1_account import train_mlp as T
    U.workspace(tmp_path, sets=("A",))
    args = ["--sets", "A", "--configs", "no_age_rec", "--protocols", "temporal", "random", "--rates", "0.5",
            "--seeds", "0", "--oracle-seeds", "0", "--quick", "--pn-weight", "count", *E]
    assert T.main(args, root=tmp_path) == 2                                       # thieu split chung
    SS.main(["create", "--sets", "A", "--seeds", "0"], root=tmp_path)
    assert T.main(args, root=tmp_path) == 0
    rep = tmp_path / "reports/view1/mlp_quick_v2_pn_count"
    r = pd.read_csv(rep / "results.csv")
    h = pd.read_csv(rep / "hparam_search.csv")
    assert set(r.pn_weight) == {"count"} and (r.input_dim == 55).all()
    assert all(json.loads(x)["pos_weight"] == 1 for x in h.params)
    assert r[r.protocol == "random"].split_sha256.str.len().eq(64).all()
    assert not (tmp_path / T.QUICK_REPORT_DIR).exists() and not (tmp_path / T.REPORT_DIR).exists()


def test_nnpu_A_formula_plan_and_run(tmp_path):
    pytest.importorskip("torch")
    from src.view1_account import train_nnpu as TN
    runs = TN.expected_main("A")
    assert len(runs) == 18 and {r.regime for r in runs} == {"nnpu_A_formula"}
    assert len(TN.expected_main("B")) == 60                                       # B giu nguyen
    with pytest.raises(ValueError):
        TN.plan_nnpu("B", ["B"], ["no_age_rec"], [0.5], [0], ["formula"])
    U.workspace(tmp_path, sets=("B",))
    assert TN.main(["--prior-mode", "A", "--sets", "B", "--rates", "0.5", "--seeds", "0", *E], root=tmp_path) == 0
    r = pd.read_csv(tmp_path / "reports/view1/mlp_nnpu_A/results.csv")
    assert set(r.regime) == {"nnpu_A_formula"} and (r.input_dim == 55).all()
    ms = pd.read_csv(tmp_path / "data/processed/pu_masks/set_B/mask_summary.csv")
    t = ms[(ms.split == "train") & np.isclose(ms.label_rate, 0.5) & (ms.seed == 0)].iloc[0]
    pi = t.n_p_true / t.n_samples
    assert r.prior_value.iloc[0] == pytest.approx(PC.prior_u_formula(0.5, pi), abs=1e-12)
    assert r.prior_value.iloc[0] == pytest.approx(r.prior_formula.iloc[0])
    assert not (tmp_path / "reports/view1/mlp_nnpu_B").exists()


# ------------------------------------------------------------------ tuong duong sau khi nap checkpoint (bo sung)
def test_view1_inputs_fit_once_train_only_and_fingerprint(tmp_path):
    U.workspace(tmp_path, sets=("A",))
    sd = tb.SetData("A", tmp_path)
    tr, va = sd.ids("train"), sd.ids("val")
    v1 = FA.View1Inputs().fit(sd.X.loc[tr])
    with pytest.raises(RuntimeError):                                             # khong vo tinh fit lai
        v1.fit(sd.X)
    fp = v1.fingerprint()
    Xtr = v1.transform(sd.X.loc[tr])
    j = v1.columns.index("act_n_events")
    assert abs(Xtr[:, j].mean()) < 1e-6                                           # thong so z-score lay tu Train
    allfit = FA.View1Inputs().fit(sd.X)                                            # fit (sai) tren toan bo du lieu
    assert allfit.fingerprint() != fp and not np.array_equal(allfit.transform(sd.X.loc[va]), v1.transform(sd.X.loc[va]))
    again = FA.View1Inputs.from_dict(json.loads(json.dumps(v1.to_dict())))
    assert again.fingerprint() == fp and np.array_equal(again.transform(sd.X.loc[va]), v1.transform(sd.X.loc[va]))
    with pytest.raises(RuntimeError):
        again.fit(sd.X.loc[tr])                                                    # nap tu dict -> khong fit lai
    assert FA.View1Inputs().fit(sd.X.loc[tr]).fingerprint() == fp                  # fit lai tren cung Train: tat dinh
    d = v1.to_dict()
    with pytest.raises(ValueError):
        FA.View1Inputs.from_dict({**d, "columns": d["columns"][:-1] + ["eth_out_mean__missing"]})
    meta = {"input_columns": v1.columns, "feature_columns": v1.columns, "preprocessor": d,
            "use_missing_indicators": False}
    meta["preprocessor"] = v1.pre.to_dict()
    assert FA.View1Inputs.from_checkpoint_meta(meta).fingerprint() == fp
    with pytest.raises(ValueError):
        FA.View1Inputs.from_checkpoint_meta({**meta, "use_missing_indicators": True})
    with pytest.raises(ValueError):
        FA.View1Inputs.from_checkpoint_meta({**meta, "feature_columns": v1.columns[::-1]})


def _ckpt(tmp_path, dropout=0.3):
    import torch
    from src.view1_account import mlp as MLP
    U.workspace(tmp_path, sets=("A",))
    sd = tb.SetData("A", tmp_path)
    v1 = FA.View1Inputs().fit(sd.X.loc[sd.ids("train")])
    torch.manual_seed(0)
    m = MLP.MLPEncoder(55, dropout=dropout)
    meta = {"config": "no_age_rec", "input_columns": v1.columns, "feature_columns": v1.columns,
            "preprocessor": v1.pre.to_dict(), "use_missing_indicators": False}
    return sd, v1, m, MLP.save_checkpoint(tmp_path / "m.pt", m, meta)


def test_from_checkpoint_returns_eval_encoder_equal_h1(tmp_path):
    torch = pytest.importorskip("torch")
    from src.view1_account import mlp as MLP
    from src.view1_account.encoder import View1MLPEncoder
    sd, v1, m, ck = _ckpt(tmp_path)
    enc, inputs, _ = View1MLPEncoder.from_checkpoint(ck)
    assert not enc.training and not any(x.training for x in enc.modules())       # nguyen nhan loi cu: train mode
    assert inputs.fingerprint() == v1.fingerprint()                               # dung Preprocessor cua run
    Xa = inputs.transform(sd.X.loc[sd.ids("val")])
    ref = MLP.embed(m, Xa)
    with torch.no_grad():
        h = enc(torch.from_numpy(Xa)).numpy()
    assert h.shape == (len(Xa), 64) and np.array_equal(h, ref)                    # h1 bang tung bit
    assert np.array_equal(enc.embed_numpy(Xa), ref)
    with torch.no_grad():                                                         # h1 truoc ReLU: co gia tri am
        assert (h < 0).any()
        z = m.head(torch.from_numpy(h)).squeeze(-1).double().numpy()
    assert np.array_equal(z, MLP.predict_logits(m, Xa))                           # cung h1 -> cung logit View 1
    enc.train()                                                                   # chung minh nguyen nhan:
    with torch.no_grad():
        assert not np.array_equal(enc(torch.from_numpy(Xa)).numpy(), ref)         # Dropout bat -> lech
    assert enc.training and np.array_equal(enc.embed_numpy(Xa), ref) and enc.training   # embed_numpy giu che do


def test_from_mlp_copies_mode_and_frozen_stays_eval_in_parent(tmp_path):
    torch = pytest.importorskip("torch")
    from src.view1_account import mlp as MLP
    from src.view1_account.encoder import View1MLPEncoder
    m = MLP.MLPEncoder(55, dropout=0.3)
    assert View1MLPEncoder.from_mlp(m.train()).training
    assert not View1MLPEncoder.from_mlp(m.eval()).training
    sd, v1, m, ck = _ckpt(tmp_path)
    Xa = torch.from_numpy(v1.transform(sd.X.loc[sd.ids("val")]))
    ref = MLP.embed(m, Xa.numpy())
    frozen, _, _ = View1MLPEncoder.from_checkpoint(ck, freeze=True)
    tuned, _, _ = View1MLPEncoder.from_checkpoint(ck)
    parent = torch.nn.ModuleDict({"v1": frozen, "v1_tuned": tuned}).train()       # nhu Fusion goi model.train()
    assert not frozen.training and tuned.training
    assert not any(p.requires_grad for p in frozen.parameters())
    with torch.no_grad():
        assert np.array_equal(frozen(Xa).numpy(), ref)                            # dong bang: h1 = View 1 ca khi train
    parent.eval()
    with torch.no_grad():
        assert np.array_equal(tuned(Xa).numpy(), ref)


def test_checkpoint_from_train_mlp_run_equivalence(tmp_path):
    """Checkpoint THAT do train_mlp tao: adapter tai tao dung h1, logit va xac suat da luu cua run."""
    pytest.importorskip("torch")
    from src.view1_account import mlp as MLP
    from src.view1_account import train_mlp as T
    from src.view1_account.encoder import View1MLPEncoder, checkpoint_equivalence
    U.workspace(tmp_path, sets=("A",))
    args = ["--sets", "A", "--configs", "no_age_rec", "--protocols", "temporal", "--rates", "0.5", "--seeds", "0",
            "--oracle-seeds", "0", "--quick", *E]
    assert T.main(args, root=tmp_path) == 0
    r = pd.read_csv(tmp_path / T.QUICK_REPORT_DIR / "results.csv")
    preds = pd.read_parquet(tmp_path / T.QUICK_DATA_OUT / "predictions_set_A.parquet")
    sd = tb.SetData("A", tmp_path)
    for rid, ckp in r[["run_id", "checkpoint"]].drop_duplicates().itertuples(index=False):
        ck = tmp_path / ckp
        model, pre, cols, meta = T.load_run_checkpoint(ck)
        enc, inputs, _ = View1MLPEncoder.from_checkpoint(ck)
        p = preds[(preds.run_id == rid) & (preds.split == "val")]
        Xraw = sd.X.loc[p.sample_id]
        Xa = inputs.transform(Xraw)
        assert np.array_equal(Xa, T.model_matrix(pre, Xraw, cols))                  # tien xu ly giong het run
        assert np.array_equal(enc.embed_numpy(Xa), MLP.embed(model, Xa))
        eq = checkpoint_equivalence(ck, Xraw)
        assert eq["h1_max_abs_diff"] == 0.0 and eq["logit_max_abs_diff"] == 0.0
        assert np.abs(MLP.predict_proba(model, Xa) - p.prob.to_numpy()).max() < 1e-12
