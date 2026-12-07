"""Test cac khoi kiem chung View 1 (exp_runner, eval_thresholds, bootstrap, shortcut tuoi, PS, negative control,
summarize). Chi dung LR -> KHONG can PyTorch."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import view1_testutil as U  # noqa: E402
from src.view1_account import exp_runner as ER  # noqa: E402
from src.view1_account import metrics as M  # noqa: E402
from src.view1_account import negative_control as NC  # noqa: E402
from src.view1_account import ps_circularity as PS  # noqa: E402
from src.view1_account import run_store as S  # noqa: E402
from src.view1_account import shortcut_age as SA  # noqa: E402
from src.view1_account import stats_bootstrap as SB  # noqa: E402
from src.view1_account import summarize_view1 as SV  # noqa: E402
from src.view1_account import train_baselines as tb  # noqa: E402
from src.view1_account.eval_thresholds import evaluate_source  # noqa: E402


def _baselines(root):
    assert tb.main(["--sets", "A", "B", "--configs", "no_age_rec", "full", "--models", "lr", "--seeds", "0",
                    "--protocols", "temporal"], root=root) == 0


class Count:
    def __init__(self, stop_at=None):
        self.n, self.stop_at, self.orig = 0, stop_at, tb.run_one

    def __call__(self, *a, **k):
        self.n += 1
        if self.stop_at and self.n == self.stop_at:
            raise KeyboardInterrupt
        return self.orig(*a, **k)


AGE = ["age-only", "--sets", "A", "B", "--models", "lr"]
AGE_REP = Path("reports/view1/shortcut_age/age_only")


# ------------------------------------------------------------------ exp_runner
def test_runner_resume_interrupt_fingerprint_lock(tmp_path, monkeypatch):
    r1, r2 = tmp_path / "a", tmp_path / "b"
    for r in (r1, r2):
        U.workspace(r)
    assert SA.main(AGE, root=r1) == 0
    full = pd.read_csv(r1 / AGE_REP / "results.csv")
    assert full.run_id.nunique() == 4 and set(full.n_features) == {4, 1}
    c = Count(stop_at=3)
    monkeypatch.setattr(tb, "run_one", c)
    assert SA.main(AGE, root=r2) == 130
    assert not (r2 / "data/processed/view1/shortcut_age/age_only" / S.LOCK_FILE).exists()
    c2 = Count()
    monkeypatch.setattr(tb, "run_one", c2)
    assert SA.main(AGE, root=r2) == 0 and c2.n == 2                    # chi chay 2 run con lai
    pd.testing.assert_frame_equal(full, pd.read_csv(r2 / AGE_REP / "results.csv"))
    assert SA.main(AGE, root=r2) == 0 and c2.n == 2                    # chay lai: bo qua het
    snap = U.snapshot(r2)
    assert SA.main(AGE + ["--plan-only"], root=r2) == 0 and U.snapshot(r2) == snap
    ep = r2 / "data/processed/view1/shortcut_age/age_only" / S.EXPERIMENT_FILE
    raw = ep.read_bytes()
    e = json.loads(raw)
    e["fingerprint"]["lr_grid"] = []
    ep.write_text(json.dumps(e), encoding="utf-8")
    assert SA.main(AGE, root=r2) == 2 and c2.n == 2                    # dau van tay khac -> tu choi
    ep.write_bytes(raw)
    lk = ep.parent / S.LOCK_FILE
    lk.write_text("{}", encoding="utf-8")
    assert SA.main(AGE, root=r2) == 2
    lk.unlink()


def test_runner_refuses_protected_dirs(tmp_path):
    U.workspace(tmp_path, sets=("A",))
    exp = ER.Experiment(name="x", report_dir="reports/view1/baselines/x", data_out="data/processed/view1/x", fingerprint={})
    assert ER.run_experiment(exp, [ER.RunSpec("A", "age4", "lr", "pn_oracle", 1.0, 0)], lambda *a: None, tmp_path) == 2
    exp = ER.Experiment(name="x", report_dir="reports/view1/x", data_out="data/processed/view1/mlp/x", fingerprint={})
    assert ER.run_experiment(exp, [ER.RunSpec("A", "age4", "lr", "pn_oracle", 1.0, 0)], lambda *a: None, tmp_path) == 2


# ------------------------------------------------------------------ danh gia
def test_eval_thresholds_recheck_fixed05_and_buckets(tmp_path):
    U.workspace(tmp_path)
    _baselines(tmp_path)
    out = evaluate_source(tmp_path, "reports/view1/baselines", "data/processed/view1/baselines")
    rc = out["tval_recheck"]
    assert len(rc) and rc.max_abs_diff.max() <= 1e-9 and rc.n_match.all()
    f = out["results_fixed05"]
    assert (f.threshold == 0.5).all() and set(f.eval_split) == {"val", "test"}
    rid = f.run_id.iloc[0]
    preds = pd.read_parquet(tmp_path / "data/processed/view1/baselines/predictions_set_A.parquet")
    ev = pd.read_csv(tmp_path / "data/processed/pu_masks/set_A/eval_labels.csv").set_index("sample_id")
    p = preds[(preds.run_id == rid) & (preds.split == "test")]
    ref = M.all_metrics(ev.loc[p.sample_id, "y_true"].to_numpy(), p.prob.to_numpy(), 0.5)
    got = f[(f.run_id == rid) & (f.eval_split == "test") & (f.subset == "all")].iloc[0]
    assert got.macro_f1 == pytest.approx(ref["macro_f1"]) and got.recall == pytest.approx(ref["recall"])
    b = out["age_bucket_metrics"]
    tot = b[(b.run_id == rid) & (b.eval_split == "test") & (b.threshold_rule == "val_opt")].n.sum()
    assert tot == len(p)
    # nguong trong results.csv lech 1 ULP (bang tong hop cu) -> snap ve xac suat Val chinh xac, recheck van = 0
    rp = tmp_path / "reports/view1/baselines/results.csv"
    res = pd.read_csv(rp, float_precision="round_trip")
    res["threshold"] = np.nextafter(res.threshold.to_numpy(), 2.0)
    res.to_csv(rp, index=False)
    rc2 = evaluate_source(tmp_path, "reports/view1/baselines", "data/processed/view1/baselines")["tval_recheck"]
    assert rc2.max_abs_diff.max() <= 1e-9 and (rc2.thr_snap_abs > 0).any() and rc2.thr_snap_abs.max() < 1e-15


def test_snap_threshold():
    from src.view1_account.eval_thresholds import snap_threshold
    pv = np.array([0.2, 0.7000000000000001, 0.9])
    assert snap_threshold(np.nextafter(0.9, 1.0), pv) == 0.9
    assert snap_threshold(np.nextafter(0.2, 0.0), pv) == 0.2
    assert snap_threshold(0.75, pv) == 0.75                  # khong gan xac suat Val nao -> giu nguyen
    assert snap_threshold(1.0 + 1e-12, pv) == 1.0 + 1e-12    # nguong "khong du doan duong" cua best_threshold
    assert snap_threshold(0.5, []) == 0.5


def test_bootstrap_properties():
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.3).astype(int)
    p = np.round(rng.random(300), 2)
    g = np.repeat(np.arange(100), 3)
    assert SB.fast_roc_auc(y, p) == pytest.approx(M.roc_auc(y, p), abs=1e-12)
    r = SB.paired_group_bootstrap(y, p, p, g, M.pr_auc, n_boot=200)
    assert r["diff"] == 0 and r["diff_lo"] == 0 and r["diff_hi"] == 0 and not r["ci_excludes_0"]
    a1 = SB.group_bootstrap(y, p, g, M.pr_auc, n_boot=200, seed=1)
    a2 = SB.group_bootstrap(y, p, g, M.pr_auc, n_boot=200, seed=1)
    assert a1 == a2 and a1["lo"] <= a1["estimate"] <= a1["hi"]
    draw = SB._resample_index(g, np.random.default_rng(0))
    idx = draw()
    assert len(idx) % 3 == 0 and all(len(set(g[idx[i:i + 3]])) == 1 for i in range(0, len(idx), 3))


# ------------------------------------------------------------------ shortcut tuoi
def test_shortcut_tables_recheck(tmp_path):
    U.workspace(tmp_path)
    _baselines(tmp_path)
    out = SA.config_tables(tmp_path)
    assert out["tables_recheck"].max_abs_diff.iloc[0] <= 1e-12
    t = out["config_by_age"]
    assert {"macro_f1_no_age_rec", "macro_f1_full"} <= set(t.columns)
    assert "macro_f1_ge30_minus_lt30" in out["age_gap"].columns


def test_probe_ridge_on_known_signal():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(400, 8))
    yv = Z[:, 0] * 2 + 0.1 * rng.normal(size=400)
    g = np.array([f"G{i // 2}" for i in range(400)])
    lab = (rng.random(400) < 0.4).astype(int)
    age = np.exp(yv)
    r = SA.probe_representation(Z[:200], yv[:200], g[:200], Z[200:], yv[200:], lab[200:], (age[:200], age[200:]))
    assert r["r2_test"] > 0.95 and r["r2_test_P"] > 0.9 and r["r2_test_BE"] > 0.9
    noise = SA.probe_representation(rng.normal(size=(200, 8)), yv[:200], g[:200], rng.normal(size=(200, 8)), yv[200:],
                                    lab[200:], (age[:200], age[200:]))
    assert noise["r2_test"] < 0.2


# ------------------------------------------------------------------ PS
def test_ps_matched_feature_delta_and_ablation(tmp_path):
    U.workspace(tmp_path)
    _baselines(tmp_path)
    pairs = PS.matched_pairs(tmp_path)
    assert len(pairs) == 135 and not pairs.sample_id_a.duplicated().any()
    out = PS.matched_compare(tmp_path, n_boot=50)
    m = out["ps_matched_AB"]
    assert set(m.model) == {"lr"} and set(m.config) == {"no_age_rec", "full"}
    assert "address" not in out["matched_pairs"].columns
    fd = PS.feature_delta(tmp_path).set_index("feature")
    assert fd.loc["act_share_internal", "frac_changed_P_valtest"] == 1.0
    assert fd.loc["act_share_internal", "frac_changed_BE_valtest"] == 0.0
    assert fd.loc["act_n_events", "frac_changed_all"] == 0.0
    assert fd.loc["act_share_internal", "sep_A"] > fd.loc["act_share_internal", "sep_B"]
    assert len(PS.NOPS_COLS) == 35 and not set(PS.NOPS_COLS) & set(PS.PS_FEATURES)
    assert PS.main(["ablation", "--models", "lr", "--sets", "A", "B"], root=tmp_path) == 0
    r = pd.read_csv(tmp_path / "reports/view1/ps/ablation_lr_xgb/results.csv")
    assert set(r.n_features) == {35} and r.run_id.nunique() == 2
    assert PS.main(["ablation", "--models", "lr", "mlp"], root=tmp_path) == 2     # hai ho mo hinh -> hai lenh


# ------------------------------------------------------------------ negative control
def test_negative_control_permutation(tmp_path):
    U.workspace(tmp_path, sets=("A",))
    from src.view1_account.train_baselines import SetData
    sd = SetData("A", tmp_path)
    r = NC.plan(["A"], ["lr"], [1])[0]
    L = NC.permuted_labels(sd, r)
    o = ER.oracle_labels(sd, r)
    assert L["s_train"].sum() == o["s_train"].sum() and not L["s_train"].equals(o["s_train"])
    assert L["y_val"].equals(o["y_val"]) and L["y_test"].equals(o["y_test"])
    assert NC.main(["--models", "lr", "--sets", "A"], root=tmp_path) in (0, 1)
    g = pd.read_csv(tmp_path / NC.CHECK_OUT)
    assert set(g.columns) >= {"model", "set", "roc_auc_mean", "roc_auc_max", "null_sd", "null_q995", "status", "reason"}
    assert g.n_runs.iloc[0] == len(NC.PERM_SEEDS) == 10 and g.status.iloc[0] in ("PASS", "WARN", "FAIL")
    nr = pd.read_csv(tmp_path / NC.NULL_OUT)
    assert nr.n_directions.iloc[0] == 2 * NC.N_DIRECTIONS and abs(nr.null_mean.iloc[0] - 0.5) < 0.02


def test_negative_control_status_rule():
    """PASS = quy tac da thong nhat; FAIL = tren ngau nhien co he thong / vuot q99.5 null; con lai WARN."""
    from types import SimpleNamespace as R
    base = dict(n_runs=10, roc_auc_mean=0.50, roc_auc_max=0.58, null_sd=0.07, null_q995=0.70)
    st = lambda **k: NC._status(R(**{**base, **k}))[0]    # noqa: E731
    assert st() == "PASS"
    assert st(roc_auc_max=0.65) == "WARN"                  # trong pham vi null
    assert st(roc_auc_max=0.75) == "FAIL"                  # vuot q99.5 null
    assert st(roc_auc_mean=0.60) == "FAIL"                 # > 0.5 + max(0.05, 3*0.07/sqrt(10))
    assert st(roc_auc_mean=0.56) == "WARN"                 # ngoai 0.05 nhung trong dai 3SE (0.066)
    assert st(roc_auc_mean=0.42) == "WARN"                 # duoi ngau nhien
    assert st(n_runs=3) == "WARN"                          # qua it seed
    assert st(null_q995=0.55, roc_auc_max=0.59) == "PASS"  # nguong don le khong bao gio thap hon 0.60


# ------------------------------------------------------------------ tong hop
def test_summarize_snapshot_hash_and_criteria(tmp_path):
    U.workspace(tmp_path)
    _baselines(tmp_path)
    assert SV.main(["--snapshot-protected"], root=tmp_path) == 0
    assert SV.main(["--snapshot-protected"], root=tmp_path) == 2           # khong ghi de snapshot
    SV.main(["--final"], root=tmp_path)
    c = pd.read_csv(tmp_path / "reports/view1/final/success_criteria.csv").set_index("id")
    # 19: SHA256 dat nhung chua co log pytest / anh chup ket qua da freeze -> WARN (khong PASS chi vi co hash)
    assert c.loc[19, "status"] == "WARN" and "pytest" in c.loc[19, "reason"]
    assert c.loc[21, "status"] == "WARN" and c.loc[1, "status"] == "NOT_RUN"
    assert (tmp_path / "reports/view1/final/VIEW1_RESULTS.md").exists()
    f = tmp_path / "reports/view1/baselines/results.csv"
    f.write_text(f.read_text() + "\n", encoding="utf-8")                   # sua file cu
    SV.main(["--final"], root=tmp_path)
    c = pd.read_csv(tmp_path / "reports/view1/final/success_criteria.csv").set_index("id")
    assert c.loc[19, "status"] == "FAIL"
    assert any((tmp_path / "reports/view1/final/archive").rglob("success_criteria.csv"))   # ban truoc duoc luu lai
