"""21 tieu chi (criteria_view1), CI bootstrap va bo bao cao (report_view1). Khong can PyTorch."""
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
from src.view1_account import criteria_view1 as C  # noqa: E402
from src.view1_account import metrics as M  # noqa: E402
from src.view1_account import report_view1 as RV  # noqa: E402
from src.view1_account import summarize_view1 as SV  # noqa: E402

NC2 = "reports/view1/diagnostics/negative_control_v2"
CELLS = [(m, s) for m in ("lr", "xgb", "mlp") for s in "ABC"]


def _w(root, rel, df):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)


def _junit(root, cases):
    """cases: list (module, test, status) -> pytest junit xml."""
    xs = []
    for mod, name, st in cases:
        inner = {"failed": "<failure message='x'/>", "error": "<error message='x'/>", "skipped": "<skipped/>"}.get(st, "")
        xs.append(f'<testcase classname="tests.{mod}" name="{name}" time="0.1">{inner}</testcase>')
    p = Path(root) / C.JUNIT
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f'<?xml version="1.0"?><testsuites><testsuite name="pytest">{"".join(xs)}</testsuite></testsuites>')


def _all_required_tests(status="passed"):
    cases = [(f, f"test_{i}", status) for f, n in C.C1_TESTS.items() for i in range(n)]
    cases += [(t.split("::")[0], t.split("::")[1], status) for t in C.C19_TESTS]
    return cases


def _nc2(root, a_status="PASS", b_statuses=None, replay_models=("lr", "xgb", "mlp"), replay_status="PASS"):
    b_statuses = b_statuses or {}
    rows = []
    for v in ("v2a", "v2b"):
        for m, s in CELLS:
            st = a_status if v == "v2a" else b_statuses.get((m, s), "PASS")
            rows.append({"variant": v, "model": m, "set": s, "n_seeds": 40 if v == "v2a" else 20, "roc_auc_mean": 0.5,
                         "status": st, "reason": ""})
    _w(root, f"{NC2}/nc_v2_check.csv", pd.DataFrame(rows))
    _w(root, f"{NC2}/replay_check.csv", pd.DataFrame([{"set": s, "model": m, "status": replay_status, "max_abs_diff_prob": 0.0}
                                                      for m in replay_models for s in "ABC"]))


# ------------------------------------------------------------------ tieu chi 15 (phuong an a)
def test_c15_rule_option_a(tmp_path):
    warn4 = {("lr", "C"): "WARN", ("xgb", "C"): "WARN", ("mlp", "B"): "WARN", ("mlp", "C"): "WARN"}
    _nc2(tmp_path, b_statuses=warn4)
    st, _, finding, reason = C.c15(tmp_path)
    assert st == "PASS" and "4 WARN" in finding and "mlp C" in finding     # WARN v2b giu nguyen, ghi ro
    assert "v2a = negative control chinh" in reason
    _nc2(tmp_path, b_statuses=warn4, replay_models=("lr", "xgb"))           # thieu replay MLP
    assert C.c15(tmp_path)[0] == "WARN"
    _nc2(tmp_path, b_statuses={("mlp", "C"): "FAIL"})
    assert C.c15(tmp_path)[0] == "FAIL"
    _nc2(tmp_path, a_status="WARN")
    assert C.c15(tmp_path)[0] == "WARN"
    _nc2(tmp_path, replay_status="FAIL")
    assert C.c15(tmp_path)[0] == "WARN"
    (tmp_path / NC2 / "nc_v2_check.csv").unlink()
    assert C.c15(tmp_path)[0] == "NOT_RUN"


# ------------------------------------------------------------------ pytest log (tieu chi 1, 19)
def _p0_smoke(root):
    _w(root, "reports/view1/mlp_nnpu_B_p0/p0_check.csv", pd.DataFrame([
        {"check": "dai so: R_B(c=1) toan Train = BCE pos_weight=1", "value": 3e-16, "pass_if": "<= 1e-10", "status": "PASS"},
        {"check": "P0 vs C0a (upu): max |delta prob|", "value": 0.0, "pass_if": "= 0", "status": "PASS"}]))
    _w(root, "reports/view1/mlp_nnpu_B_smoke/smoke_checks.csv",
       pd.DataFrame([{"check": "tai lap cung seed", "status": "PASS", "detail": ""}]))


def test_junit_parse_and_c1(tmp_path):
    _p0_smoke(tmp_path)
    assert C.c1(tmp_path, None)[0] == "WARN"                                 # thieu log pytest -> khong PASS
    _junit(tmp_path, _all_required_tests())
    ju = C.junit_results(tmp_path)
    assert set(ju.status) == {"passed"} and len(ju) == sum(C.C1_TESTS.values()) + len(C.C19_TESTS)
    assert C.c1(tmp_path, ju)[0] == "PASS"
    cases = _all_required_tests()
    cases[0] = (cases[0][0], cases[0][1], "failed")
    _junit(tmp_path, cases)
    assert C.c1(tmp_path, C.junit_results(tmp_path))[0] == "FAIL"
    cases[0] = (cases[0][0], cases[0][1], "skipped")
    _junit(tmp_path, cases)
    assert C.c1(tmp_path, C.junit_results(tmp_path))[0] == "WARN"


def test_c19_hash_and_tests(tmp_path):
    same = pd.DataFrame({"path": ["a", "b"], "before": ["1", "2"], "after": ["1", "2"], "status": ["SAME", "SAME"]})
    assert C.c19(tmp_path, None, same, same)[0] == "WARN"                    # thieu log pytest
    _junit(tmp_path, _all_required_tests())
    ju = C.junit_results(tmp_path)
    assert C.c19(tmp_path, ju, same, same)[0] == "PASS"
    assert C.c19(tmp_path, ju, same, None)[0] == "WARN"                      # chua co anh chup ket qua da freeze
    ch = same.assign(status=["SAME", "CHANGED"])
    assert C.c19(tmp_path, ju, same, ch)[0] == "FAIL"
    assert C.c19(tmp_path, ju, ch, same)[0] == "FAIL"


def test_no_pass_from_empty_or_header_only_files(tmp_path):
    """Khong tieu chi nao PASS chi vi file ton tai (file rong / chi co header)."""
    heads = {
        "reports/view1/mlp_nnpu_B_p0/p0_check.csv": "check,value,pass_if,status",
        "reports/view1/mlp_nnpu_B_smoke/smoke_checks.csv": "check,status,detail",
        f"{C.FINAL}/rq2_pn_vs_nnpu.csv": "set,label_rate,regime,subset,n_runs",
        f"{C.FINAL}/rq2_prior_sensitivity.csv": "set,label_rate,prior_source,prior_factor,prior_value,prior_oracle,ece",
        "reports/view1/shortcut_age/age_only/results.csv": "run_id,set,config,model,eval_split,subset,pr_auc",
        "reports/view1/shortcut_age/tables_recheck.csv": "n_cells,max_abs_diff",
        "reports/view1/shortcut_age/config_by_age.csv": "set,model,regime,subset",
        "reports/view1/shortcut_age/h1_age_probe.csv": "run_id,set,representation,r2_test",
        "reports/view1/ps/ps_matched_AB.csv": "model,config,metric,n_test_pairs,A,B,B_minus_A,lo,hi,ci_excludes_0",
        "reports/view1/ps/ps_cross_set.csv": "model_set,feature_set,config,pr_auc,recheck_max_abs_diff",
        "reports/view1/ps/ps_feature_delta.csv": "feature,sep_A,sep_B,indirect_ps_candidate",
        f"{C.FINAL}/rq1_random_vs_temporal.csv": "set,model,subset,protocol,pr_auc_mean,n_runs",
        f"{C.FINAL}/generalization_summary.csv": "model,protocol",
        f"{NC2}/nc_v2_check.csv": "variant,model,set,n_seeds,roc_auc_mean,status",
        "data/processed/view1/h1/h1_index.csv": "run_id,family,set,emb_dim,alignment_max_abs_diff,export_dir",
        "data/processed/view1/h1/analysis/insample_vs_oof.csv": "run_id,metric",
    }
    for src in C.EVAL_SOURCES:
        heads[f"reports/view1/eval_thresholds/{src}/tval_recheck.csv"] = "run_id,eval_split,subset,n_match,max_abs_diff"
        heads[f"reports/view1/eval_thresholds/{src}/results_fixed05.csv"] = "run_id,eval_split,subset"
        heads[f"reports/view1/eval_thresholds/{src}/age_bucket_metrics.csv"] = "run_id,eval_split,age_bucket,threshold_rule"
    for rel, h in heads.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(h + "\n")
    crit = C.criteria(tmp_path, pd.DataFrame(), None)
    assert len(crit) == 21 and sorted(crit.id) == list(range(1, 22))
    assert not (crit.status == "PASS").any(), crit[crit.status == "PASS"][["id", "reason"]].to_string()
    assert crit.set_index("id").status[21] == "WARN"


# ------------------------------------------------------------------ CI bootstrap
def test_ci_cell_matches_metrics_and_averages_seeds():
    rng = np.random.default_rng(0)
    n = 300
    y = (rng.random(n) < 0.35).astype(int)
    groups = np.repeat(np.arange(100), 3)
    p1 = np.clip(0.5 * y + rng.random(n) * 0.6, 0, 1)
    p2 = np.clip(0.4 * y + rng.random(n) * 0.7, 0, 1)
    d1 = RV.ci_cell(y, p1[:, None], [0.5], groups, n_boot=200).set_index("metric")
    assert d1.loc["pr_auc", "estimate"] == pytest.approx(M.pr_auc(y, p1))
    assert d1.loc["roc_auc", "estimate"] == pytest.approx(M.roc_auc(y, p1))
    assert d1.loc["ece", "estimate"] == pytest.approx(M.ece(y, p1))
    assert ((d1.ci_lo <= d1.estimate + 1e-12) & (d1.estimate <= d1.ci_hi + 1e-12)).all() and (d1.n_boot_valid == 200).all()
    d2 = RV.ci_cell(y, np.column_stack([p1, p2]), [0.5, 0.4], groups, n_boot=200).set_index("metric")
    assert d2.loc["pr_auc", "estimate"] == pytest.approx((M.pr_auc(y, p1) + M.pr_auc(y, p2)) / 2)
    assert np.isfinite(d2.loc["pr_auc", "seed_sd"])
    d3 = RV.ci_cell(y, np.column_stack([p1, p1]), [0.5, 0.5], groups, n_boot=200).set_index("metric")
    pd.testing.assert_series_equal(d3.ci_lo, d1.ci_lo)                     # cung mau nhom cho moi seed
    again = RV.ci_cell(y, p1[:, None], [0.5], groups, n_boot=200).set_index("metric")
    pd.testing.assert_frame_equal(again, d1)                               # tat dinh


def test_write_versioned_archives_old(tmp_path):
    p = tmp_path / "x.csv"
    SV.write_versioned(p, pd.DataFrame({"a": [1]}), tmp_path / "arch")
    SV.write_versioned(p, pd.DataFrame({"a": [1]}), tmp_path / "arch")      # giong het -> khong sao luu
    assert not (tmp_path / "arch").exists()
    SV.write_versioned(p, pd.DataFrame({"a": [2]}), tmp_path / "arch")
    assert pd.read_csv(tmp_path / "arch" / "x.csv").a.iloc[0] == 1 and pd.read_csv(p).a.iloc[0] == 2


def test_svg_is_valid_xml():
    import xml.etree.ElementTree as ET
    ET.fromstring(RV.svg_bars("t <&>", ["a", "b"], {"s1": [0.5, np.nan], "s2": [0.7, 0.9]}, "y", (0, 1),
                              {"s1": [(0.4, 0.6), None], "s2": [None, (0.8, 1.0)]}, ref=0.5))
    ET.fromstring(RV.svg_lines("t", [0.5, 1, 1.5], {"A": [0.1, 0.05, np.nan]}, "x", "y"))


# ------------------------------------------------------------------ toan bo: final -> ci -> build -> verify
def test_report_pipeline_end_to_end(tmp_path):
    from src.view1_account import train_baselines as TB
    U.workspace(tmp_path, sets=("A", "B", "C"), n_groups=45)
    assert TB.main(["--sets", "A", "B", "C", "--configs", "no_age_rec", "--models", "lr", "--protocols", "temporal"],
                   root=tmp_path) == 0
    assert SV.main(["--snapshot-protected"], root=tmp_path) == 0
    assert SV.main(["--snapshot-frozen"], root=tmp_path) == 0
    assert SV.main(["--snapshot-frozen"], root=tmp_path) == 2               # khong ghi de anh chup
    assert RV.main(["ci", "--n-boot", "60"], root=tmp_path) == 0
    ci = pd.read_csv(tmp_path / RV.CI_OUT)
    assert set(ci["set"]) == {"A", "B", "C"} and set(ci.subset) == {"all", "age_lt30d", "age_ge30d"}
    assert SV.main(["--final"], root=tmp_path) in (0, 1)
    crit = pd.read_csv(tmp_path / f"{C.FINAL}/success_criteria.csv")
    assert len(crit) == 21 and {"kind", "finding", "reason"} <= set(crit.columns)
    st = crit.set_index("id").status
    assert st[1] == "NOT_RUN" and st[21] == "WARN" and st[19] in ("WARN", "PASS")
    assert RV.main(["build"], root=tmp_path) == 0
    out = tmp_path / RV.REPORT
    for f in ("master_results.csv", "criteria_21.csv", "criteria_21.md", "VIEW1_REPORT.md", "SLIDE_OUTLINE.md",
              "build_manifest.json", "s09_ci.csv"):
        assert (out / f).exists(), f
    assert RV.main(["verify"], root=tmp_path) == 0
    man = json.loads((out / "build_manifest.json").read_text())
    (out / "s09_ci.csv").write_text("sua tay\n1\n")                         # sua dau ra -> verify phai FAIL
    assert RV.main(["verify"], root=tmp_path) == 1 and "reports/view1/final/report/s09_ci.csv" in man["outputs"]
    before = pd.read_csv(tmp_path / f"{C.FINAL}/frozen_hash_before.csv")
    assert not before.path.str.startswith("reports/view1/final").any()
    hc = SV.hash_check(tmp_path, "frozen_hash_before.csv", SV.snapshot_frozen)
    assert set(hc.status) <= {"SAME", "NEW"}                                # bao cao khong dong vao ket qua da freeze
