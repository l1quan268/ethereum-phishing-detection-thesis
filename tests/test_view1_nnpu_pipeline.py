"""Test pipeline nnPU, xuat h1, OOF, probe, ap cheo checkpoint, MLP ablation va negative control.
Can PyTorch (MLP that, du lieu gia lap nho, CPU)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent))
import view1_testutil as U  # noqa: E402
from src.view1_account import export_h1 as EX  # noqa: E402
from src.view1_account import negative_control as NC  # noqa: E402
from src.view1_account import nnpu as NN  # noqa: E402
from src.view1_account import ps_circularity as PS  # noqa: E402
from src.view1_account import run_store as S  # noqa: E402
from src.view1_account import shortcut_age as SA  # noqa: E402
from src.view1_account import train_baselines as tb  # noqa: E402
from src.view1_account import train_mlp as T  # noqa: E402
from src.view1_account import train_nnpu as TN  # noqa: E402

E = ["--max-epochs", "6", "--patience", "3", "--device", "cpu"]
REP, DAT = Path("reports/view1/mlp_nnpu_B"), Path("data/processed/view1/mlp_nnpu_B")


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    root = tmp_path_factory.mktemp("ws")
    U.workspace(root, sets=("A", "B"))
    # MLP-PN that (luoi 16, it epoch) cho A, B: PN-oracle s0 va PN-naive c0.5 s0, no_age_rec va full
    assert T.main(["--sets", "A", "B", "--configs", "no_age_rec", "full", "--protocols", "temporal", "--rates", "0.5",
                   "--seeds", "0", "--oracle-seeds", "0", *E], root=root) == 0
    return root


class FitCount:
    def __init__(self):
        self.n, self.orig = 0, NN.fit_nnpu

    def __call__(self, *a, **k):
        self.n += 1
        return self.orig(*a, **k)


def test_plan_and_arguments():
    runs = TN.expected_main("B")
    assert len(runs) == 60 and len({r.run_id for r in runs}) == 60
    assert sum(r.extra["prior_source"] == "sens" for r in runs) == 24
    with pytest.raises(ValueError):
        TN.plan_nnpu("A", ["B"], ["no_age_rec"], [1.0], [0], ["oracle"])
    with pytest.raises(SystemExit):                                             # --prior-mode bat buoc
        TN.main(["--sets", "B"])


def test_smoke_pilot_resume_and_label_lock(ws, monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("doc nhan tham chieu Train")
    monkeypatch.setattr(tb.SetData, "reference_labels", forbidden)
    assert TN.main(["--prior-mode", "B", "--smoke", "--device", "cpu"], root=ws) == 0
    sm = pd.read_csv(ws / "reports/view1/mlp_nnpu_B_smoke/smoke_checks.csv")
    assert (sm.status == "PASS").all()
    assert TN.main(["--prior-mode", "B", "--pilot", *E], root=ws) == 0
    r = pd.read_csv(ws / REP / "results.csv")
    assert set(r.regime) == {"nnpu_B_oracle", "nnpu_B_est"} and (r.input_dim == 55).all()
    orc = r[r.regime == "nnpu_B_oracle"].prior_value.iloc[0]
    assert orc == pytest.approx(25 / 75)                                      # Set B: 25 P / 75 Train
    assert (ws / DAT / "priors/set_B/no_age_rec_c0.5_s0.json").exists()
    assert {"r_neg", "batch_r_neg_min"} & set(pd.read_csv(ws / REP / "training_history.csv").columns)
    c = FitCount()
    monkeypatch.setattr(NN, "fit_nnpu", c)
    assert TN.main(["--prior-mode", "B", "--sets", "B", "--rates", "0.5", "--seeds", "0", *E], root=ws) == 0
    assert c.n == 0                                                            # pilot thuoc ma tran chinh -> bo qua
    assert TN.main(["--prior-mode", "B", "--sets", "B", "--rates", "0.5", "--seeds", "0", "--max-epochs", "7",
                    "--patience", "3", "--device", "cpu"], root=ws) == 2          # dau van tay khac
    assert TN.main(["--prior-mode", "B", "--plan-only", "--sets", "A", "B", *E], root=ws) == 0


def test_label_flip_invariance(tmp_path):
    U.workspace(tmp_path, sets=("B",))
    args = ["--prior-mode", "B", "--sets", "B", "--rates", "0.5", "--seeds", "0", "--prior-source", "oracle", *E]
    assert TN.main(args, root=tmp_path) == 0
    base = pd.read_csv(tmp_path / REP / "results.csv")
    ev = tmp_path / "data/processed/pu_masks/set_B/eval_labels.csv"
    lab = pd.read_csv(ev)
    for sp in ("train", "test"):
        m = lab.split == sp
        lab.loc[m, "y_true"] = 1 - lab.loc[m, "y_true"]
    lab.to_csv(ev, index=False)
    assert TN.main(args, root=tmp_path) == 2                                   # nhan doi -> khong tron
    assert TN.main(args + ["--report-dir", "reports/view1/nn2", "--data-out", "data/processed/view1/nn2"], root=tmp_path) == 0
    new = pd.read_csv(tmp_path / "reports/view1/nn2/results.csv")
    keep = ["run_id", "selected_params", "threshold", "best_epoch", "prior_value"]
    pd.testing.assert_frame_equal(base[keep], new[keep])
    v = lambda d: d[d.eval_split == "val"].pr_auc.to_numpy()  # noqa: E731
    assert np.array_equal(v(base), v(new))
    t = lambda d: d[(d.eval_split == "test") & (d.subset == "all")].roc_auc.to_numpy()  # noqa: E731
    assert np.allclose(t(base) + t(new), 1.0)


def test_p0_check(ws):
    assert TN.main(["--prior-mode", "B", "--p0-check", *E], root=ws) in (0, 1)
    p0 = pd.read_csv(ws / "reports/view1/mlp_nnpu_B_p0/p0_check.csv")
    alg = p0[p0.check.str.startswith("dai so")].iloc[0]
    assert alg.status == "PASS"
    assert TN.main(["--prior-mode", "A", "--p0-check", *E], root=ws) == 2


def test_export_h1_oof_probe_and_cross_set(ws):
    if not (ws / REP / "results.csv").exists():
        assert TN.main(["--prior-mode", "B", "--pilot", *E], root=ws) == 0
    pn = T.make_run_id("temporal", "B", "no_age_rec", "pn_naive", 0.5, 0)
    nn = "temporal|B|no_age_rec|mlp_nnpu|nnpu_B_oracle|c0.5|s0"
    assert EX.main(["--runs", pn, nn, "--device", "cpu"], root=ws) == 0
    idx = pd.read_csv(ws / EX.H1_DIR / "h1_index.csv")
    assert set(idx.run_id) == {pn, nn} and (idx.emb_dim == 64).all() and (idx.alignment_max_abs_diff <= 1e-5).all()
    d = ws / idx[idx.run_id == nn].export_dir.iloc[0]
    parts = {s: pd.read_parquet(d / f"{s}.parquet") for s in ("train", "val", "test")}
    meta = pd.read_csv(ws / "data/processed/view1/set_B/meta.csv")
    assert sum(len(v) for v in parts.values()) == len(meta)
    for s, v in parts.items():
        assert (v.split == s).all() and v.sample_id.is_monotonic_increasing and not v.sample_id.duplicated().any()
        assert len(v) == int((meta.split == s).sum())
        assert not EX.FORBIDDEN & set(v.columns) and sum(c.startswith("h1_") for c in v.columns) == 64
        assert v.filter(like="h1_").dtypes.eq(np.float32).all()
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert man["emb_dim"] == 64 and all(man["checks"].values()) and man["prior_source"] == "oracle"
    assert EX.main(["--runs", nn, "--device", "cpu"], root=ws) == 0                 # idempotent
    assert pd.read_csv(ws / EX.H1_DIR / "export_log.csv").status.iloc[0] == "SKIP"
    assert EX.main(["--runs", "random|B|no_age_rec|mlp|pn_oracle|c1.0|s0", "--device", "cpu"], root=ws) == 2
    assert EX.main(["--oof", "--run", nn, "--device", "cpu"], root=ws) == 0
    o = pd.read_parquet(d / "oof_v1_prob.parquet")
    assert not any(c.startswith("h1_") for c in o.columns) and len(o) == len(parts["train"])
    assert set(o.fold) == set(range(5)) and not o.sample_id.duplicated().any()
    assert (ws / EX.H1_DIR / "analysis/insample_vs_oof.csv").exists()
    assert SA.main(["probe"], root=ws) == 0
    pr = pd.read_csv(ws / "reports/view1/shortcut_age/h1_age_probe.csv")
    assert {"h1", "input_features", "random_encoder"} <= set(pr.representation)
    assert PS.main(["cross-set", "--device", "cpu"], root=ws) == 0
    cs = pd.read_csv(ws / "reports/view1/ps/ps_cross_set.csv")
    assert cs.recheck_max_abs_diff.max() <= 1e-5 and set(cs.feature_set) == {"A", "B"}


def test_mlp_ablation_and_negative_control(ws):
    assert PS.main(["ablation", "--models", "mlp", "--sets", "B", "--seeds", "0", "--device", "cpu"], root=ws) == 0
    r = pd.read_csv(ws / "reports/view1/ps/ablation_mlp/results.csv")
    assert set(r.n_features) == {35} and (r.input_dim == 35).all()
    assert NC.main(["--models", "mlp", "--sets", "B", "--seeds", "0", "--device", "cpu"], root=ws) in (0, 1)
    g = pd.read_csv(ws / NC.CHECK_OUT)
    assert "mlp" in set(g.model)
