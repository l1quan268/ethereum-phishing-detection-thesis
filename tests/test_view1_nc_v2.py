"""Negative Control v2: xao tron nhan, cau hinh co dinh, khong dung nhan Test/Val trong huan luyen, tai lap,
quy tac thong ke. Phan LR/XGB khong can PyTorch; phan MLP tu bo qua neu thieu torch."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import view1_testutil as U  # noqa: E402
from src.view1_account import exp_runner as ER  # noqa: E402
from src.view1_account import negative_control as NC1  # noqa: E402
from src.view1_account import negative_control_v2 as NC2  # noqa: E402
from src.view1_account import run_store as store  # noqa: E402
from src.view1_account import spec  # noqa: E402
from src.view1_account.train_baselines import SetData  # noqa: E402

CFG = spec.PRIMARY_CONFIG


PROT = ("reports/view1/baselines", "reports/view1/mlp/", "reports/view1/negative_control", "data/processed/pu_masks",
        "data/processed/view1/set_")


def _protected(root):
    return {k: v for k, v in U.snapshot(root).items() if k.startswith(PROT)}


def _spec(model, variant, seed, s="A"):
    return ER.RunSpec(set=s, config=CFG, model=model, regime=NC2.VARIANTS[variant], label_rate=1.0, seed=seed,
                      extra={"perm_seed": seed})


def _main_results(root, sets=("A", "B"), lr=None, xgb=None, mlp_epochs=3):
    """results.csv toi thieu cua run chinh PN-oracle s0 (chi de doc cau hinh)."""
    lr = lr or {"C": 1.0, "class_weight": None}
    xgb = xgb or {"max_depth": 3, "learning_rate": 0.1, "n_estimators": 300, "scale_pos_weight": 1}
    rows = [{"run_id": NC2.main_run_id(m, s), "model": m, "set": s, "selected_params": json.dumps(p),
             "eval_split": "test", "subset": "all"} for s in sets for m, p in (("lr", lr), ("xgb", xgb))]
    p = Path(root) / NC2.MAIN_RESULTS["lr"]
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(p, index=False)
    mrows = [{"run_id": NC2.main_run_id("mlp", s), "model": "mlp", "set": s, "best_epoch": mlp_epochs, "device": "cpu",
              "selected_params": json.dumps({"dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4, "pos_weight": 1}),
              "eval_split": "test", "subset": "all"} for s in sets]
    p = Path(root) / NC2.MAIN_RESULTS["mlp"]
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(mrows).to_csv(p, index=False)


@pytest.fixture()
def ws(tmp_path):
    U.workspace(tmp_path, sets=("A", "B"), n_groups=45)
    _main_results(tmp_path)
    return tmp_path


# ------------------------------------------------------------------ xao tron nhan
def test_permute_train_equals_v1_and_is_label_independent(ws):
    sd = SetData("A", ws)
    for seed in (0, 3, 7):
        r = _spec("lr", "v2a", seed)
        v1 = NC1.permuted_labels(sd, r)["s_train"]
        v2 = NC2.train_inputs(sd, r)["s_perm"]
        assert v1.equals(v2)                                    # cung hoan vi -> so sanh cap theo seed hop le
    s_true = sd.observed_train_labels(1.0, 0, sd.ids("train"))
    a, b = NC2.permute_train(s_true, 5), NC2.permute_train(s_true, 5)
    assert a.equals(b) and a.index.equals(s_true.index) and a.sum() == s_true.sum()
    assert not a.equals(NC2.permute_train(s_true, 6))
    corr = [np.corrcoef(s_true, NC2.permute_train(s_true, k))[0, 1] for k in range(300)]
    assert abs(np.mean(corr)) < 3 * np.std(corr) / np.sqrt(300) + 1e-3   # trung binh tuong quan ~ 0


def test_permute_val_independent_stream(ws):
    sd = SetData("A", ws)
    y = sd.y_eval.loc[sd.ids("val")]
    a = NC2.permute_val(y, 4)
    assert a.equals(NC2.permute_val(y, 4)) and a.sum() == y.sum() and a.index.equals(y.index)
    same_stream = pd.Series(np.random.default_rng(4).permutation(y.to_numpy()), index=y.index)
    assert not a.equals(same_stream)                            # khong dung chung luong voi hoan vi Train


def test_train_inputs_never_contain_test_labels(ws):
    sd = SetData("A", ws)
    a, b, i = (NC2.train_inputs(sd, _spec("lr", v, 0)) for v in ("v2a", "v2b", "init"))
    for inp in (a, b, i):
        assert set(inp) == {"train_ids", "val_ids", "test_ids", "s_perm", "y_val_perm"}
    assert a["y_val_perm"] is None and i["s_perm"] is None and i["y_val_perm"] is None
    assert b["y_val_perm"] is not None and b["y_val_perm"].index.equals(sd.ids("val"))


# ------------------------------------------------------------------ cau hinh co dinh
def test_main_run_params_reads_exact_row_and_refuses_missing(ws, tmp_path_factory):
    c = NC2.main_run_params(ws, "lr", "A")
    assert c["main_run_id"] == "temporal|A|no_age_rec|lr|pn_oracle|c1.0|s0" and c["params"]["C"] == 1.0
    m = NC2.main_run_params(ws, "mlp", "B")
    assert m["epochs"] == 3 and m["params"]["dropout"] == 0.1
    with pytest.raises(store.StoreError):
        NC2.main_run_params(ws, "lr", "C")                      # khong co run chinh cho set C
    empty = tmp_path_factory.mktemp("empty")
    with pytest.raises(store.StoreError):
        NC2.main_run_params(empty, "mlp", "A")
    _main_results(empty, mlp_epochs=0)
    with pytest.raises(store.StoreError):
        NC2.main_run_params(empty, "mlp", "A")


def test_v2a_fixed_params_are_used(ws, monkeypatch):
    from src.view1_account import train_baselines as TB
    seen = []
    real = TB.make_model
    monkeypatch.setattr(TB, "make_model", lambda name, params, seed, n_jobs: seen.append(dict(params)) or real(name, params, seed, n_jobs))
    sd = SetData("A", ws)
    r = _spec("lr", "v2a", 1)
    NC2.train_predict(sd, r, NC2.train_inputs(sd, r), NC2.main_run_params(ws, "lr", "A"), "cpu")
    assert seen == [{"C": 1.0, "class_weight": None}]           # dung mot cau hinh, khong co luoi


# ------------------------------------------------------------------ khong dung nhan Test / Val
@pytest.mark.parametrize("variant", ["v2a", "v2b"])
def test_predictions_invariant_to_test_labels(ws, variant):
    sd = SetData("A", ws)
    r = _spec("lr", variant, 2)
    cfg = NC2.main_run_params(ws, "lr", "A")
    p1 = NC2.train_predict(sd, r, NC2.train_inputs(sd, r), cfg, "cpu")["p_test"]
    te = sd.ids("test")
    sd.y_eval.loc[te] = 1 - sd.y_eval.loc[te]                   # dao nguoc toan bo nhan Test
    p2 = NC2.train_predict(sd, r, NC2.train_inputs(sd, r), cfg, "cpu")["p_test"]
    assert np.array_equal(p1, p2)


def test_v2a_invariant_to_val_labels(ws):
    sd = SetData("A", ws)
    r = _spec("xgb", "v2a", 0)
    cfg = NC2.main_run_params(ws, "xgb", "A")
    p1 = NC2.train_predict(sd, r, NC2.train_inputs(sd, r), cfg, "cpu")["p_test"]
    va = sd.ids("val")
    sd.y_eval.loc[va] = 1 - sd.y_eval.loc[va]
    p2 = NC2.train_predict(sd, r, NC2.train_inputs(sd, r), cfg, "cpu")["p_test"]
    assert np.array_equal(p1, p2)


def test_v2b_passes_permuted_val_and_dummy_test(ws, monkeypatch):
    from src.view1_account import train_baselines as TB
    got = {}
    real = TB.run_one

    def spy(sd, cols, model_name, s_train, val_ids, test_ids, y_val, y_test, seed, n_jobs, age_bucket):
        got.update(s_train=s_train.copy(), y_val=y_val.copy(), y_test=y_test.copy())
        return real(sd, cols, model_name, s_train, val_ids, test_ids, y_val, y_test, seed, n_jobs, age_bucket)
    monkeypatch.setattr(TB, "run_one", spy)
    sd = SetData("A", ws)
    r = _spec("lr", "v2b", 3)
    NC2.train_predict(sd, r, NC2.train_inputs(sd, r), NC2.main_run_params(ws, "lr", "A"), "cpu")
    va = sd.ids("val")
    assert got["y_val"].equals(NC2.permute_val(sd.y_eval.loc[va], 3))
    assert (got["y_test"] == 0).all()                           # nhan Test gia
    assert got["s_train"].equals(NC2.permute_train(sd.observed_train_labels(1.0, 0, sd.ids("train")), 3))


def test_test_labels_read_only_after_training(ws, monkeypatch):
    order = []
    real_tp, real_lt = NC2.train_predict, NC2.load_test_labels
    monkeypatch.setattr(NC2, "train_predict", lambda *a, **k: order.append("train") or real_tp(*a, **k))
    monkeypatch.setattr(NC2, "load_test_labels", lambda *a, **k: order.append("test_labels") or real_lt(*a, **k))
    sd = SetData("A", ws)
    out = NC2.make_train_fn("v2a", "cpu")(sd, _spec("lr", "v2a", 0), ws / "tmp_out", ws)
    assert order == ["train", "test_labels"]
    res = out["parts"]["results"]
    assert set(res.eval_split) == {"test"} and (res.threshold == 0.5).all()


# ------------------------------------------------------------------ thong ke
def test_holm():
    p = np.array([0.01, 0.04, 0.03, np.nan])
    h = NC2.holm(p)
    assert np.allclose(h[:3], [0.03, 0.06, 0.06]) and np.isnan(h[3])


def _row(x, holm_p=None):
    s = NC2.cell_stats(np.asarray(x))
    s["p_one_above_holm"] = s["p_one_above"] if holm_p is None else holm_p
    return pd.Series(s)


def test_status_rule():
    rng = np.random.default_rng(0)
    assert NC2.status_of(_row(0.5 + rng.normal(0, 0.03, 20)))[0] == "PASS"
    assert NC2.status_of(_row(0.62 + rng.normal(0, 0.03, 20)))[0] == "FAIL"
    assert NC2.status_of(_row(0.5 + rng.normal(0, 0.12, 10)))[0] == "WARN"       # khong du chung cu tuong duong
    assert NC2.status_of(_row(0.5 + rng.normal(0, 0.01, 5)))[0] == "WARN"        # K < 10
    assert NC2.status_of(_row(0.40 + rng.normal(0, 0.02, 20)))[0] == "WARN"      # duoi ngau nhien
    x = 0.58 + rng.normal(0, 0.03, 20)
    assert NC2.status_of(_row(x, holm_p=0.02))[0] == "WARN"                      # lon nhung chua du y nghia sau Holm
    assert NC2.DELTA == 0.05 and NC2.ALPHA_FAIL == 0.01 and NC2.ALPHA_TOST == 0.05 and NC2.MIN_SEEDS == 10


# ------------------------------------------------------------------ pipeline, resume, tai lap, thu muc bao ve
def test_pipeline_lr_xgb_resume_reproducible_protected(ws, tmp_path_factory):
    before = _protected(ws)
    args = ["--variant", "v2a", "--models", "lr", "xgb", "--sets", "A", "B", "--seeds", "0", "1", "2"]
    assert NC2.main(args, root=ws) in (0, 1)
    rep, dat = NC2.dirs("v2a", "lr_xgb")
    res = pd.read_csv(ws / rep / "results.csv")
    assert res.run_id.nunique() == 12 and set(res.eval_split) == {"test"} and (res.threshold == 0.5).all()
    assert (ws / NC2.CHECK_OUT).exists() and str(NC2.CHECK_OUT).startswith("reports/view1/diagnostics/")
    man = json.loads((ws / rep / "run_manifest.json").read_text())
    assert man["selection"]["validation_labels"] == "not used"
    assert man["n_runs_expected"] == 240 and not man["complete"]        # ke hoach dang ky: 3 set x 40 seed x 2 mo hinh
    assert NC2.main(args, root=ws) in (0, 1)                   # resume: bo qua toan bo
    exp = json.loads((ws / dat / "experiment.json").read_text())
    assert exp["sessions"][-1]["skipped"] == 12 and exp["sessions"][-1]["trained"] == 0
    assert _protected(ws) == before and len(before) > 0
    ws2 = tmp_path_factory.mktemp("ws2")                        # tai lap: workspace doc lap, cung ket qua
    U.workspace(ws2, sets=("A", "B"), n_groups=45)
    _main_results(ws2)
    assert NC2.main(args, root=ws2) in (0, 1)
    r2 = pd.read_csv(ws2 / rep / "results.csv")
    k = ["run_id", "subset"]
    pd.testing.assert_frame_equal(res.sort_values(k)[k + ["roc_auc", "pr_auc"]].reset_index(drop=True),
                                  r2.sort_values(k)[k + ["roc_auc", "pr_auc"]].reset_index(drop=True))
    assert NC2.main(["--variant", "init", "--models", "lr"], root=ws) == 2      # init chi cho mlp


def test_v2b_lr_and_check_and_paired(ws):
    assert NC2.main(["--variant", "v2b", "--models", "lr", "--sets", "A", "--seeds", "0", "1"], root=ws) in (0, 1)
    assert NC2.main(["--variant", "v2a", "--models", "lr", "--sets", "A", "--seeds", "0", "1"], root=ws) in (0, 1)
    g = pd.read_csv(ws / NC2.CHECK_OUT)
    assert set(g.variant) == {"v2a", "v2b"} and set(g.status) <= {"PASS", "WARN", "FAIL"}
    v1 = ws / NC2.V1_REP["lr_xgb"] / "results.csv"              # NC v1 gia de kiem so sanh cap
    v1.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"model": "lr", "set": "A", "seed": s, "roc_auc": 0.6 + 0.01 * s, "eval_split": "test", "subset": "all"}
                  for s in (0, 1)]).to_csv(v1, index=False)
    pv = NC2.paired_v1_v2a(ws)
    assert len(pv) == 1 and pv.n_pairs.iloc[0] == 2


def test_replay_check_lr_reproduces_main_baseline(tmp_path):
    """v2a voi nhan Train THAT + cau hinh run chinh phai tai tao dung predictions Test cua baseline da luu."""
    from src.view1_account import train_baselines as TB
    U.workspace(tmp_path, sets=("A",), n_groups=45)
    assert TB.main(["--sets", "A", "--configs", CFG, "--models", "lr", "xgb", "--protocols", "temporal",
                    "--rates", "0.5", "--seeds", "0"], root=tmp_path) == 0
    rc = NC2.replay_check(tmp_path, ["A"], ["lr", "xgb"], "cpu")
    assert (rc.status == "PASS").all(), rc.to_string()
    assert (rc.n_matched == rc.n_test).all()


def test_v2b_extension_is_preregistered_and_capped(ws):
    assert len(NC2.registered_plan("v2b", ["mlp"])) == 3 * 20 + 2 * 20
    assert len(NC2.registered_plan("v2b", ["lr", "xgb"])) == 3 * 2 * 20 + 2 * 20
    assert len(NC2.registered_plan("v2a", ["mlp"])) == 120
    ok = NC2.plan("v2b", ["B", "C"], ["mlp"], range(20, 40)) + NC2.plan("v2b", ["C"], ["lr", "xgb"], range(20, 40))
    NC2.check_registered("v2b", ok, ["mlp", "lr", "xgb"])
    for bad in (NC2.plan("v2b", ["A"], ["mlp"], [20]), NC2.plan("v2b", ["B"], ["lr"], [25]),
                NC2.plan("v2b", ["C"], ["mlp"], [40]), NC2.plan("v2a", ["A"], ["lr"], [40])):
        with pytest.raises(ValueError):
            NC2.check_registered(bad[0].regime == "nc2b_permval" and "v2b" or "v2a", bad, ["mlp", "lr", "xgb"])
    assert NC2.main(["--variant", "v2b", "--models", "lr", "--sets", "A", "--seeds", "20"], root=ws) == 2


def test_merge_replay_keeps_other_keys_and_replaces_same_key():
    old = pd.DataFrame([{"set": s, "model": "mlp", "max_abs_diff_prob": 0.0, "status": "PASS", "run_utc": "t0"}
                        for s in "ABC"])
    new = pd.DataFrame([{"set": s, "model": m, "max_abs_diff_prob": 0.0, "status": "PASS", "run_utc": "t1"}
                        for s in "ABC" for m in ("lr", "xgb")])
    m = NC2.merge_replay(old, new)
    assert len(m) == 9 and set(zip(m["set"], m.model)) == {(s, x) for s in "ABC" for x in ("lr", "xgb", "mlp")}
    again = NC2.merge_replay(m, new.assign(run_utc="t2", max_abs_diff_prob=1e-9))
    assert len(again) == 9 and (again[again.model != "mlp"].run_utc == "t2").all()
    assert (again[again.model == "mlp"].run_utc == "t0").all()
    assert list(again.model[:3]) == ["lr", "xgb", "mlp"]
    assert len(NC2.merge_replay(None, new)) == 6
    with pytest.raises(ValueError):
        NC2.merge_replay(None, pd.concat([new, new]))


def test_replay_cli_merges_successive_runs(tmp_path):
    """Chay replay LR roi XGB (hai lenh) -> file con du ca hai; chay lai LR -> thay dong, khong nhan doi."""
    from src.view1_account import train_baselines as TB
    U.workspace(tmp_path, sets=("A",), n_groups=45)
    assert TB.main(["--sets", "A", "--configs", CFG, "--models", "lr", "xgb", "--protocols", "temporal",
                    "--rates", "0.5", "--seeds", "0"], root=tmp_path) == 0
    assert NC2.main(["--replay-check", "--models", "lr", "--sets", "A"], root=tmp_path) == 0
    assert NC2.main(["--replay-check", "--models", "xgb", "--sets", "A"], root=tmp_path) == 0
    rc = pd.read_csv(tmp_path / NC2.REPLAY_OUT)
    assert sorted(rc.model) == ["lr", "xgb"] and (rc.status == "PASS").all() and "run_utc" in rc
    assert NC2.main(["--replay-check", "--models", "lr", "--sets", "A"], root=tmp_path) == 0
    assert len(pd.read_csv(tmp_path / NC2.REPLAY_OUT)) == 2


# ------------------------------------------------------------------ MLP (can PyTorch)
def test_fit_fixed_epochs_equals_fit_mlp_selected_checkpoint():
    pytest.importorskip("torch")
    from src.view1_account import mlp as MLP
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 8)).astype(np.float32)
    y = (X[:, 0] + rng.normal(0, 1, 300) > 0.5).astype(int)
    Xv = rng.normal(size=(120, 8)).astype(np.float32)
    yv = (Xv[:, 0] > 0.5).astype(int)
    p = {"dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-4, "pos_weight": "balanced"}
    fit = MLP.fit_mlp(X, y, Xv, yv, p, 7, "cpu", MLP.TrainConfig(max_epochs=8, patience=100))
    model, info = NC2.fit_fixed_epochs(X, y, p, 7, "cpu", fit.best_epoch)
    assert info["epochs_run"] == fit.best_epoch
    assert np.allclose(MLP.predict_proba(model, Xv), MLP.predict_proba(fit.model, Xv), atol=1e-6)
    m2, _ = NC2.fit_fixed_epochs(X, y, p, 7, "cpu", fit.best_epoch)
    assert np.array_equal(MLP.predict_proba(model, Xv), MLP.predict_proba(m2, Xv))   # tat dinh
    import inspect
    assert not {"X_val", "y_val", "y_test"} & set(inspect.signature(NC2.fit_fixed_epochs).parameters)


def test_mlp_pipeline_v2a_v2b_init(ws):
    pytest.importorskip("torch")
    for v in ("v2a", "init", "v2b"):
        assert NC2.main(["--variant", v, "--models", "mlp", "--sets", "A", "--seeds", "0", "1", "--device", "cpu"],
                        root=ws) in (0, 1)
        rep, dat = NC2.dirs(v, "mlp")
        res = pd.read_csv(ws / rep / "results.csv")
        assert res.run_id.nunique() == 2 and (res.threshold == 0.5).all()
        assert len(list((ws / dat / "checkpoints" / "set_A").glob("*.pt"))) == 2
    a = pd.read_csv(ws / NC2.dirs("v2a", "mlp")[0] / "results.csv")
    assert (a.epochs_run == 3).all()                            # so epoch co dinh tu run chinh


def test_mlp_v2_invariant_to_test_labels(ws):
    pytest.importorskip("torch")
    sd = SetData("A", ws)
    for v in ("v2a", "v2b"):
        r = _spec("mlp", v, 1)
        cfg = NC2.main_run_params(ws, "mlp", "A")
        p1 = NC2.train_predict(sd, r, NC2.train_inputs(sd, r), cfg, "cpu")["p_test"]
        sd2 = SetData("A", ws)
        te = sd2.ids("test")
        sd2.y_eval.loc[te] = 1 - sd2.y_eval.loc[te]
        p2 = NC2.train_predict(sd2, r, NC2.train_inputs(sd2, r), cfg, "cpu")["p_test"]
        assert np.array_equal(p1, p2)
