"""
Danh gia 21 tieu chi nghiem thu View 1 tu BANG CHUNG (khong bao gio PASS chi vi file ton tai).

Tieu chi (ten, thi nghiem) giu nguyen nhu da dang ky trong tai lieu thiet ke Giai doan 2 (20 tieu chi) + tieu chi 21.
Moi tieu chi co: kind (kiem_chung | phan_tich | quy_trinh), status (PASS | WARN | FAIL | NOT_RUN), evidence (file),
finding (so lieu chinh), reason (vi sao khong PASS / gioi han). Voi kind = phan_tich, PASS chi co nghia la phan tich
da chay du pham vi va cac kiem tra toan ven dat; KHONG phai ket luan khoa hoc thuan loi.

Tieu chi 15 (duyet 2026-12-05, phuong an a): v2a la negative control CHINH, v2b la kiem tra do ben BO SUNG.
  FAIL    : co o nao cua v2a hoac v2b FAIL
  NOT_RUN : chua co v2a
  PASS    : v2a 9/9 PASS va replay 9/9 PASS (3 set x lr, xgb, mlp) va v2b du 9 o, khong o nao FAIL
  WARN    : con lai. O WARN cua v2b duoc giu nguyen va ghi ro trong finding (khong doi thanh PASS).
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SETS = ("A", "B", "C")
RATES = (0.5, 0.25)
FINAL = "reports/view1/final"
JUNIT = "reports/view1/tests/pytest_view1.xml"
EVAL_SOURCES = ("baselines", "mlp", "mlp_nnpu_B", "mlp_nnpu_B_p0", "age_only", "ps_ablation_lr_xgb", "ps_ablation_mlp",
                "negative_control_lr_xgb", "negative_control_mlp")
C1_TESTS = {"test_view1_nnpu": 8, "test_view1_nnpu_pipeline": 6, "test_view1_prior": 5}
C19_TESTS = ("test_view1_baselines::test_train_reference_labels_and_test_labels_never_used_for_fitting",
             "test_view1_mlp::test_temporal_labels_come_from_masks_only",
             "test_view1_mlp::test_hidden_train_labels_and_test_labels_never_used_for_fitting",
             "test_view1_nnpu_pipeline::test_smoke_pilot_resume_and_label_lock",
             "test_view1_nnpu_pipeline::test_label_flip_invariance",
             "test_view1_validation::test_runner_refuses_protected_dirs",
             "test_pu_masks::test_mask_has_no_reference_labels_and_files_are_separate",
             "test_benchmark_loader::test_reference_labels_are_separate")
OOF_ALLOWED = {"sample_id", "fold", "v1_logit", "v1_prob"}
NAMES = {1: "nnPU cai dat dung phuong phap (prior B, rui ro khong am, beta = 0, gamma = 1)",
         2: "So sanh cong bang PN-oracle, PN-naive, nnPU", 3: "Prior trong dieu kien thuc te",
         4: "Hieu chuan va nguong co dinh", 5: "Age-only baseline", 6: "So sanh full, no_age, no_age_rec, no_time",
         7: "Danh gia theo nhom tuoi vi", 8: "Linear probe h1 -> tuoi vi", 9: "So sanh A va B tren mau khop",
         10: "Phu thuoc vao dau vet PS", 11: "Dac trung gian tiep mang dau vet PS", 12: "Kha nang phan biet tren Set C",
         13: "Random so voi temporal", 14: "Mean +- std qua seed, set, nhom tuoi (kem CI)", 15: "Negative control",
         16: "h1 Train/Val/Test, 64 chieu, dung sample_id va thu tu", 17: "Rui ro in-sample va out-of-fold",
         18: "Khong dung h1 out-of-fold nhu cung he toa do", 19: "Giu kiem soat leakage vong 2", 20: "Tai lap",
         21: "Hop dong h1 voi partner (Fusion)"}
KIND = {**{i: "phan_tich" for i in (2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17)},
        **{i: "kiem_chung" for i in (1, 4, 15, 16, 18, 19, 20)}, 21: "quy_trinh"}
ORDER = {"FAIL": 3, "WARN": 2, "NOT_RUN": 1, "PASS": 0}


# ------------------------------------------------------------------ doc file
def read_csv(root, rel) -> Optional[pd.DataFrame]:
    p = Path(root) / rel
    if not p.exists():
        return None
    try:
        return pd.read_csv(p, float_precision="round_trip")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def read_json(root, rel) -> Optional[dict]:
    p = Path(root) / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def junit_results(root) -> Optional[pd.DataFrame]:
    """pytest --junitxml -> (file, test, status). status: passed | failed | error | skipped."""
    p = Path(root) / JUNIT
    if not p.exists():
        return None
    rows = []
    for tc in ET.parse(p).getroot().iter("testcase"):
        cls = tc.get("classname", "")
        mod = cls.split(".")[-1] if cls else Path(tc.get("file", "")).stem
        st = "passed"
        for child, name in (("failure", "failed"), ("error", "error"), ("skipped", "skipped")):
            if tc.find(child) is not None:
                st = name
                break
        rows.append({"file": mod, "test": tc.get("name", "").split("[")[0], "name": tc.get("name", ""), "status": st})
    return pd.DataFrame(rows)


def worst(*s: str) -> str:
    return max(s, key=lambda x: ORDER[x]) if s else "NOT_RUN"


def f3(x) -> str:
    return "nan" if x is None or not np.isfinite(x) else f"{x:.3f}"


# ------------------------------------------------------------------ tieu chi
Result = Tuple[str, str, str, str]          # status, evidence, finding, reason


def c1(root, ju) -> Result:
    p0, sm = read_csv(root, "reports/view1/mlp_nnpu_B_p0/p0_check.csv"), read_csv(root, "reports/view1/mlp_nnpu_B_smoke/smoke_checks.csv")
    ev = "mlp_nnpu_B_p0/p0_check.csv; mlp_nnpu_B_smoke/smoke_checks.csv; " + JUNIT
    if p0 is None or sm is None or p0.empty or sm.empty:
        return "NOT_RUN", ev, "", "thieu p0_check.csv hoac smoke_checks.csv"
    alg = p0[p0.check.str.startswith("dai so")]
    st_exp = "FAIL" if (p0.status == "FAIL").any() or (sm.status == "FAIL").any() or alg.empty or (alg.status != "PASS").any() \
        else ("WARN" if (p0.status == "WARN").any() else "PASS")
    finding = (f"dai so P0 {float(alg.value.iloc[0]):.1e}; " if len(alg) else "") + \
        "; ".join(f"{r.check.split(':')[0]}={r.value:.4g}" for r in p0[p0.status.isin(["PASS", "WARN"])].itertuples()
                  if not r.check.startswith("dai so")) + f"; smoke {int((sm.status == 'PASS').sum())}/{len(sm)} PASS"
    if ju is None:
        return worst(st_exp, "WARN"), ev, finding, "thuc nghiem dat; thieu log pytest (bang chung dang ky: unit test)"
    why, st = [], st_exp
    for f, n in C1_TESTS.items():
        g = ju[ju.file == f]
        if (g.status.isin(["failed", "error"])).any():
            st = "FAIL"
            why.append(f"{f}: co test FAIL")
        elif len(g) < n or (g.status != "passed").any():
            st = worst(st, "WARN")
            why.append(f"{f}: {int((g.status == 'passed').sum())}/{n} passed")
    finding += "; unit test " + ", ".join(f"{f} {int((ju[ju.file == f].status == 'passed').sum())}/{n}" for f, n in C1_TESTS.items())
    return st, ev, finding, "; ".join(why)


def c2(root) -> Result:
    t, b = read_csv(root, f"{FINAL}/rq2_pn_vs_nnpu.csv"), read_csv(root, f"{FINAL}/bootstrap_pn_vs_nnpu.csv")
    ev = "final/rq2_pn_vs_nnpu.csv; final/bootstrap_pn_vs_nnpu.csv"
    if t is None or t.empty:
        return "NOT_RUN", ev, "", "chua co rq2_pn_vs_nnpu.csv"
    a = t[t.subset == "all"]
    miss = []
    for s in SETS:
        if a[(a["set"] == s) & (a.regime == "pn_oracle")].n_runs.sum() < 3:
            miss.append(f"{s}/pn_oracle")
        for c in RATES:
            for g in ("pn_naive", "nnpu_B_oracle", "nnpu_B_est"):
                if a[(a["set"] == s) & np.isclose(a.label_rate, c) & (a.regime == g)].n_runs.sum() < 3:
                    miss.append(f"{s}/c{c}/{g}")
    need_b = 3 * 2 * 3 * 2 * 6
    nb = 0 if b is None else int(((b.regime_b.isin(["nnpu_B_oracle", "nnpu_B_est"])) & (b.n_boot_valid >= 950)).sum())
    st = "PASS" if not miss and nb >= need_b else "WARN"
    finding = ""
    if b is not None and len(b):
        o = b[b.regime_b == "nnpu_B_oracle"]
        def d(m):
            x = o[o.metric == m]
            return f"{m} {x['diff'].mean():+.3f} (CI loai 0: {int(x.ci_excludes_0.sum())}/{len(x)})"
        finding = "nnPU-oracle - PN-naive: " + "; ".join(d(m) for m in ("pr_auc", "ece", "brier", "macro_f1_0.5"))
    why = (f"thieu {miss[:4]}" if miss else "") + (f"; bootstrap {nb}/{need_b} so sanh hop le" if nb < need_b else "")
    return st, ev, finding, why.strip("; ")


def c3(root) -> Result:
    man, ps = read_json(root, "reports/view1/mlp_nnpu_B/run_manifest.json"), read_csv(root, f"{FINAL}/rq2_prior_sensitivity.csv")
    ev = "mlp_nnpu_B/run_manifest.json; final/rq2_prior_sensitivity.csv"
    if man is None or ps is None or ps.empty:
        return "NOT_RUN", ev, "", "chua co ket qua nnPU / bang do nhay prior"
    why = []
    if not man.get("complete") or man.get("n_runs_done", 0) < 60:
        why.append(f"manifest {man.get('n_runs_done')}/{man.get('n_runs_expected')} run, complete={man.get('complete')}")
    for s in SETS:
        for c in RATES:
            g = ps[(ps["set"] == s) & np.isclose(ps.label_rate, c)]
            if set(np.round(g[g.prior_source == "sens"].prior_factor, 2)) != {0.5, 0.75, 1.25, 1.5} or \
                    not {"oracle", "est"} <= set(g.prior_source):
                why.append(f"{s}/c{c} thieu he so hoac oracle/est")
    est = ps[ps.prior_source == "est"]
    ratio = (est.prior_value / est.prior_oracle) if len(est) else pd.Series(dtype=float)
    best = ps.loc[ps.groupby(["set", "label_rate"]).ece.idxmin()] if "ece" in ps else pd.DataFrame()
    finding = (f"prior est / oracle = {ratio.min():.2f}-{ratio.max():.2f}" if len(ratio) else "") + \
        (f"; ECE thap nhat o he so 1 (oracle): {int((best.prior_source == 'oracle').sum())}/{len(best)} o" if len(best) else "")
    return ("WARN" if why else "PASS"), ev, finding, "; ".join(why)


def c4(root) -> Result:
    ev = "eval_thresholds/<9 nguon>/{tval_recheck, results_fixed05, summary_fixed05}.csv"
    found, why, st, snap = 0, [], "PASS", 0
    for src in EVAL_SOURCES:
        rc = read_csv(root, f"reports/view1/eval_thresholds/{src}/tval_recheck.csv")
        f5 = read_csv(root, f"reports/view1/eval_thresholds/{src}/results_fixed05.csv")
        if rc is None or f5 is None:
            why.append(f"{src}: chua co")
            st = worst(st, "WARN" if src not in ("baselines", "mlp", "mlp_nnpu_B") else "NOT_RUN")
            continue
        found += 1
        if rc.empty or rc.max_abs_diff.max() > 1e-9 or not rc.n_match.all():
            st = "FAIL"
            why.append(f"{src}: tval_recheck lech {rc.max_abs_diff.max() if len(rc) else 'rong'}")
        if set(f5.run_id) != set(rc.run_id):
            st = worst(st, "WARN")
            why.append(f"{src}: so run fixed05 khac recheck")
        snap += int((rc.get("thr_snap_abs", pd.Series(dtype=float)) > 0).sum())
    if found == 0:
        return "NOT_RUN", ev, "", "chua chay eval_thresholds"
    return st, ev, f"{found}/{len(EVAL_SOURCES)} nguon; t_val khoi phuc (lech <= 1e-12) o {snap} dong", "; ".join(why)


def c5(root) -> Result:
    r, man = read_csv(root, "reports/view1/shortcut_age/age_only/results.csv"), read_json(root, "reports/view1/shortcut_age/age_only/run_manifest.json")
    rc = read_csv(root, "reports/view1/eval_thresholds/age_only/tval_recheck.csv")
    ev = "shortcut_age/age_only/{results.csv, run_manifest.json}; eval_thresholds/age_only/tval_recheck.csv"
    if r is None or r.empty:
        return "NOT_RUN", ev, "", "chua co age-only"
    cells = set(zip(r["set"], r.config, r.model))
    need = {(s, c, m) for s in SETS for c in ("age4", "age_days") for m in ("lr", "xgb")}
    why = []
    if not need <= cells:
        why.append(f"thieu {sorted(need - cells)[:3]}")
    if not (man or {}).get("complete"):
        why.append("manifest chua complete")
    if rc is None or rc.max_abs_diff.max() > 1e-9:
        why.append("tval_recheck chua dat / chua co")
    t = r[(r.eval_split == "test") & (r.subset == "all") & (r.model == "xgb") & (r.config == "age4")]
    finding = "XGB chi 4 dac trung tuoi, PR-AUC Test: " + ", ".join(f"{s} {f3(t[t['set'] == s].pr_auc.mean())}" for s in SETS)
    return ("WARN" if why else "PASS"), ev, finding, "; ".join(why)


def c6(root) -> Result:
    tr, cb = read_csv(root, "reports/view1/shortcut_age/tables_recheck.csv"), read_csv(root, "reports/view1/shortcut_age/config_by_age.csv")
    ev = "shortcut_age/{config_by_age, age_gap, tables_recheck}.csv"
    if tr is None or cb is None or cb.empty:
        return "NOT_RUN", ev, "", "chua co bang cau hinh x nhom tuoi"
    if tr.empty or tr.max_abs_diff.max() > 1e-12:
        return "FAIL", ev, "", f"tables_recheck lech {tr.max_abs_diff.max() if len(tr) else 'rong'}"
    why = []
    if set(cb["set"]) < set(SETS) or not {"lr", "xgb", "mlp"} <= set(cb.model):
        why.append("thieu set hoac mo hinh")
    if not all(f"pr_auc_{c}" in cb for c in ("full", "no_age", "no_age_rec", "no_time")):
        why.append("thieu cot cau hinh")
    m = cb[(cb.model == "mlp") & (cb.regime == "pn_oracle") & (cb.subset == "all")]
    finding = f"recheck {int(tr.n_cells.iloc[0])} o, lech 0; MLP PN-oracle PR-AUC full -> no_age_rec: " + \
        ", ".join(f"{r['set']} {r.pr_auc_full:.3f}->{r.pr_auc_no_age_rec:.3f}" for _, r in m.iterrows())
    return ("WARN" if why else "PASS"), ev, finding, "; ".join(why)


def c7(root) -> Result:
    ev = "eval_thresholds/{baselines, mlp, mlp_nnpu_B}/age_bucket_metrics.csv"
    why, n = [], 0
    for src in ("baselines", "mlp", "mlp_nnpu_B"):
        a = read_csv(root, f"reports/view1/eval_thresholds/{src}/age_bucket_metrics.csv")
        if a is None or a.empty:
            why.append(f"{src}: chua co")
            continue
        t = a[a.eval_split == "test"]
        cnt = t[["run_id", "age_bucket", "threshold_rule"]].drop_duplicates().groupby("run_id").size()
        bad = int((cnt < 8).sum())
        n += len(cnt)
        if bad:
            why.append(f"{src}: {bad} run thieu nhom tuoi / nguong")
    if n == 0:
        return "NOT_RUN", ev, "", "chua co"
    return ("WARN" if why else "PASS"), ev, f"{n} run x 4 nhom tuoi x 2 nguong (Test)", \
        "; ".join(why) + ("; " if why else "") + "duong dan khac thiet ke (shortcut_age/age_bucket_metrics.csv)"


def c8(root) -> Result:
    p = read_csv(root, "reports/view1/shortcut_age/h1_age_probe.csv")
    ev = "shortcut_age/h1_age_probe.csv"
    if p is None or p.empty:
        return "NOT_RUN", ev, "", "chua co probe"
    reps = p.groupby("run_id").representation.apply(set)
    ok = reps.apply(lambda s: {"h1", "input_features", "random_encoder"} <= s)
    why = []
    if not ok.all() or len(reps) < 9 or set(p["set"]) < set(SETS):
        why.append(f"{int(ok.sum())}/{len(reps)} run du 3 bieu dien (can >= 9 run, 3 set)")
    if not np.isfinite(p.r2_test).all():
        why.append("R2 khong huu han")
    r = p.groupby("representation").r2_test.agg(["min", "max"])
    finding = "R2 Test log(1+tuoi): " + "; ".join(f"{k} {v['min']:.2f}-{v['max']:.2f}" for k, v in r.iterrows())
    return ("WARN" if why else "PASS"), ev, finding, "; ".join(why) + ("; " if why else "") + "chi run seed 0"


def c9(root) -> Result:
    m = read_csv(root, "reports/view1/ps/ps_matched_AB.csv")
    ev = "ps/ps_matched_AB.csv; ps/matched_pairs_counts.csv"
    if m is None or m.empty:
        return "NOT_RUN", ev, "", "chua co"
    why = []
    if not {"lr", "xgb", "mlp"} <= set(m.model) or not {"no_age_rec", "full"} <= set(m.config):
        why.append("thieu mo hinh/cau hinh")
    if not np.isfinite(m[["lo", "hi"]].to_numpy()).all() or (m.n_test_pairs <= 0).any():
        why.append("CI khong huu han hoac khong co cap")
    x = m[(m.metric == "pr_auc") & (m.config == "no_age_rec")]
    finding = f"{int(m.n_test_pairs.iloc[0])} cap Test; B - A PR-AUC (no_age_rec): " + \
        ", ".join(f"{k} {g.B_minus_A.mean():+.3f}" for k, g in x.groupby("model")) + \
        f"; CI loai 0: {int(x.ci_excludes_0.sum())}/{len(x)}"
    return ("WARN" if why else "PASS"), ev, finding, "; ".join(why)


def c10(root) -> Result:
    c = read_csv(root, "reports/view1/ps/ps_cross_set.csv")
    ev = "ps/ps_cross_set.csv"
    if c is None or c.empty:
        return "NOT_RUN", ev, "", "chua co"
    same = c[c.model_set == c.feature_set]
    if same.recheck_max_abs_diff.max() > 1e-5 or same.recheck_max_abs_diff.isna().any():
        return "FAIL", ev, "", f"tai tao predictions lech {same.recheck_max_abs_diff.max()}"
    why = [] if {("A", "B"), ("B", "A")} <= set(zip(c.model_set, c.feature_set)) else ["thieu mot chieu ap cheo"]
    g = c[c.config == "no_age_rec"].groupby(["model_set", "feature_set"]).pr_auc.mean()
    finding = "PR-AUC (no_age_rec, mo hinh->dac trung): " + ", ".join(f"{a}->{b} {v:.3f}" for (a, b), v in g.items())
    return ("WARN" if why else "PASS"), ev, finding, "; ".join(why)


def c11(root) -> Result:
    fd = read_csv(root, "reports/view1/ps/ps_feature_delta.csv")
    m1, m2 = read_json(root, "reports/view1/ps/ablation_lr_xgb/run_manifest.json"), read_json(root, "reports/view1/ps/ablation_mlp/run_manifest.json")
    ev = "ps/ps_feature_delta.csv; ps/ablation_{lr_xgb,mlp}/"
    if fd is None or (m1 is None and m2 is None):
        return "NOT_RUN", ev, "", "chua co"
    why = []
    if len(fd) < 62 or not {"sep_A", "sep_B", "indirect_ps_candidate"} <= set(fd.columns):
        why.append("bang feature delta thieu")
    for n, m in (("ablation_lr_xgb", m1), ("ablation_mlp", m2)):
        if not (m or {}).get("complete"):
            why.append(f"{n} chua complete")
    cand = fd[fd.indirect_ps_candidate.astype(str) == "True"].sort_values("sep_B", ascending=False)
    finding = f"{len(cand)} ung vien gian tiep (sep_B >= 0.6): " + ", ".join(f"{r.feature} {r.sep_B:.2f}" for r in cand.head(4).itertuples())
    return ("WARN" if why else "PASS"), ev, finding, "; ".join(why) + ("; " if why else "") + "khong ket luan B loai bo hoan toan PS"


def c12(root) -> Result:
    t = read_csv(root, f"{FINAL}/rq2_pn_vs_nnpu.csv")
    a1, a2 = read_csv(root, "reports/view1/ps/ablation_lr_xgb/results.csv"), read_csv(root, "reports/view1/ps/ablation_mlp/results.csv")
    ab = read_csv(root, "reports/view1/eval_thresholds/mlp/age_bucket_metrics.csv")
    ev = "final/rq2_pn_vs_nnpu.csv; ps/ablation_*/results.csv; eval_thresholds/mlp/age_bucket_metrics.csv"
    have = {"rq2": t is not None and len(t[(t["set"] == "C") & (t.regime == "pn_oracle")]) > 0,
            "ablation_lr_xgb": a1 is not None and "C" in set(a1["set"]),
            "ablation_mlp": a2 is not None and "C" in set(a2["set"]),
            "age_bucket": ab is not None and "C" in set(ab.run_id.str.split("|").str[1])}
    if not any(have.values()):
        return "NOT_RUN", ev, "", "chua co ket qua Set C"
    miss = [k for k, v in have.items() if not v]
    finding = ""
    if have["rq2"]:
        o = t[(t["set"] == "C") & (t.regime == "pn_oracle") & (t.subset == "all")].iloc[0]
        finding = f"MLP PN-oracle C: PR-AUC {o.pr_auc_mean:.3f} +- {o.pr_auc_std:.3f}, ROC-AUC {o.roc_auc_mean:.3f}"
    if have["ablation_mlp"]:
        x = a2[(a2["set"] == "C") & (a2.eval_split == "test") & (a2.subset == "all")]
        finding += f"; ablation 35 cot MLP C PR-AUC {x.pr_auc.mean():.3f}"
    return ("WARN" if miss else "PASS"), ev, finding, (f"thieu {miss}" if miss else "") + \
        ("; " if miss else "") + "khong co nguong dang ky: PASS = da danh gia du"


def c13(root) -> Result:
    r = read_csv(root, f"{FINAL}/rq1_random_vs_temporal.csv")
    ev = "final/rq1_random_vs_temporal.csv"
    if r is None or r.empty:
        return "NOT_RUN", ev, "", "chua co"
    a = r[r.subset == "all"]
    why = []
    for s in SETS:
        for m in ("lr", "xgb", "mlp"):
            g = a[(a["set"] == s) & (a.model == m)]
            if set(g.protocol) != {"random", "temporal"}:
                why.append(f"{s}/{m} thieu protocol")
            elif g[g.protocol == "random"].n_runs.iloc[0] < 3:
                why.append(f"{s}/{m} random < 3 seed")
    mm = a[a.model == "mlp"].pivot_table(index="set", columns="protocol", values="pr_auc_mean")
    finding = "MLP PR-AUC random - temporal: " + ", ".join(f"{s} {v['random'] - v['temporal']:+.3f}" for s, v in mm.iterrows())
    return ("WARN" if why else "PASS"), ev, finding, "; ".join(why) + ("; " if why else "") + \
        "LR/XGB temporal oracle chi 1 run (tat dinh), khong co std"


def c14(root) -> Result:
    g, ci = read_csv(root, f"{FINAL}/generalization_summary.csv"), read_csv(root, f"{FINAL}/ci_main_metrics.csv")
    ev = "final/generalization_summary.csv; final/ci_main_metrics.csv"
    if g is None or g.empty:
        return "NOT_RUN", ev, "", "chua co generalization_summary"
    if ci is None or ci.empty:
        return "WARN", ev, f"generalization_summary {len(g)} dong", \
            "chua co CI bootstrap cho metric chinh theo set va nhom tuoi (final/ci_main_metrics.csv)"
    why = []
    for s in SETS:
        for sub in ("all", "age_lt30d", "age_ge30d"):
            x = ci[(ci["set"] == s) & (ci.subset == sub)]
            if x.empty:
                why.append(f"CI thieu {s}/{sub}")
    low = ci.n_boot_valid < 0.95 * ci.n_boot
    if low.any():
        why.append(f"{int(low.sum())} dong CI < 95% mau bootstrap hop le")
    if (ci.n_boot < 1000).any():
        why.append(f"so lan bootstrap {int(ci.n_boot.min())} < 1000 da dang ky")
    x = ci[(ci.metric == "pr_auc") & (ci.subset == "all") & (ci.model == "mlp") & (ci.regime == "pn_oracle")]
    finding = f"{len(ci)} dong CI ({ci.n_boot.max()} lan bootstrap theo nhom); MLP PN-oracle PR-AUC: " + \
        ", ".join(f"{r['set']} {r.estimate:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]" for _, r in x.iterrows())
    return ("WARN" if why else "PASS"), ev, finding, "; ".join(why)


def c15(root) -> Result:
    base = "reports/view1/diagnostics/negative_control_v2"
    chk, rp, pv = read_csv(root, f"{base}/nc_v2_check.csv"), read_csv(root, f"{base}/replay_check.csv"), \
        read_csv(root, f"{base}/v1_vs_v2a_paired.csv")
    ev = "diagnostics/negative_control_v2/{nc_v2_check, replay_check, v1_vs_v2a_paired}.csv"
    if chk is None or chk.empty or "v2a" not in set(chk.variant):
        return "NOT_RUN", ev, "", "chua co NC v2a"
    a, b = chk[chk.variant == "v2a"], chk[chk.variant == "v2b"]
    cells = {(m, s) for m in ("lr", "xgb", "mlp") for s in SETS}
    fail = chk[chk.variant.isin(["v2a", "v2b"]) & (chk.status == "FAIL")]
    rp_ok = False
    if rp is not None and len(rp):
        rp_cells = list(zip(rp.model, rp["set"]))
        rp_ok = cells <= set(rp_cells) and (rp[[k in cells for k in rp_cells]].status == "PASS").all()
    a_ok = set(zip(a.model, a["set"])) >= cells and (a.status == "PASS").all()
    b_full = set(zip(b.model, b["set"])) >= cells
    bw = b[b.status == "WARN"]
    finding = f"v2a {int((a.status == 'PASS').sum())}/{len(a)} PASS (ROC-AUC {a.roc_auc_mean.min():.3f}-{a.roc_auc_mean.max():.3f}); " \
              f"v2b {int((b.status == 'PASS').sum())} PASS/{len(bw)} WARN/{int((b.status == 'FAIL').sum())} FAIL" + \
              (" [WARN giu nguyen: " + ", ".join(f"{r.model} {r.set} (K={r.n_seeds})" for r in bw.itertuples()) + "]" if len(bw) else "") + \
              (f"; replay {int((rp.status == 'PASS').sum())}/{len(rp)} PASS" if rp is not None else "; chua co replay") + \
              ("; v1 - v2a (MLP): " + ", ".join(f"{r.set} {r.diff_mean:+.3f}" for r in pv[pv.model == "mlp"].itertuples())
               if pv is not None and len(pv) else "")
    note = "v2a = negative control chinh; v2b = kiem tra do ben bo sung; v1 = chan doan do lac quan do chon theo Val"
    if len(fail):
        return "FAIL", ev, finding, "o FAIL: " + ", ".join(f"{r.variant}/{r.model}/{r.set}" for r in fail.itertuples())
    why = []
    if not a_ok:
        why.append("v2a chua du 9/9 PASS")
    if not rp_ok:
        why.append("replay chua du 9/9 PASS (3 set x lr, xgb, mlp)")
    if not b_full:
        why.append("v2b chua du 9 o")
    return ("WARN" if why else "PASS"), ev, finding, "; ".join(why + [note])


def c16(root) -> Result:
    h = read_csv(root, "data/processed/view1/h1/h1_index.csv")
    ev = "data/processed/view1/h1/h1_index.csv; <export_dir>/manifest.json"
    if h is None or h.empty:
        return "NOT_RUN", ev, "", "chua xuat h1"
    if not (h.emb_dim == 64).all() or (h.alignment_max_abs_diff > 1e-5).any():
        return "FAIL", ev, "", "emb_dim khac 64 hoac lech can chinh > 1e-5"
    why, nman, nbad = [], 0, 0
    for d in h.export_dir:
        m = read_json(root, f"{d}/manifest.json")
        if m is None:
            continue
        nman += 1
        if not all(bool(v) for v in (m.get("checks") or {}).values()):
            nbad += 1
    if nbad:
        return "FAIL", ev, "", f"{nbad} manifest co kiem tra khong dat"
    if len(h) < 39:
        why.append(f"{len(h)}/39 run")
    if nman < len(h):
        why.append(f"chi doc duoc {nman}/{len(h)} manifest.json")
    finding = f"{len(h)} run; emb_dim 64; lech can chinh max {h.alignment_max_abs_diff.max():.1e}; " \
              f"{h.groupby('family').size().to_dict()}"
    return ("WARN" if why else "PASS"), ev, finding, "; ".join(why)


def _oof_files(root):
    return sorted((Path(root) / "data/processed/view1/h1").glob("*/set_*/*/oof_v1_prob.parquet"))


def c17(root) -> Result:
    io = read_csv(root, "data/processed/view1/h1/analysis/insample_vs_oof.csv")
    ev = "data/processed/view1/h1/analysis/insample_vs_oof.csv; oof_v1_prob.parquet"
    if io is None or io.empty:
        return "NOT_RUN", ev, "", "chua co insample_vs_oof.csv"
    if not _oof_files(root):
        return "WARN", ev, f"{len(io)} dong", "co bang so sanh nhung khong thay oof_v1_prob.parquet"
    num = io.select_dtypes("number")
    return "PASS", ev, f"{len(io)} dong; " + ", ".join(f"{c}={v:.3f}" for c, v in num.iloc[0].items() if np.isfinite(v))[:300], ""


def c18(root) -> Result:
    ev = "data/processed/view1/h1/*/set_*/*/oof_v1_prob.parquet (cot)"
    files = _oof_files(root)
    if not files:
        return "NOT_RUN", ev, "", "chua co file OOF"
    bad = [f for f in files if set(pd.read_parquet(f).columns) - OOF_ALLOWED]
    if bad:
        return "FAIL", ev, "", f"{len(bad)} file OOF co cot ngoai {sorted(OOF_ALLOWED)}"
    return "PASS", ev, f"{len(files)} file OOF, cot = {sorted(OOF_ALLOWED)}", ""


def c19(root, ju, hc, fc) -> Result:
    ev = f"final/protected_hash_check.csv; final/frozen_hash_check.csv; {JUNIT}"
    if hc is None or hc.empty:
        return "WARN", ev, "", "chua co anh chup sha256 truoc thuc nghiem"
    changed = hc[hc.status.isin(["CHANGED", "DELETED"])]
    fchanged = fc[fc.status.isin(["CHANGED", "DELETED"])] if fc is not None and len(fc) else pd.DataFrame()
    if len(changed) or len(fchanged):
        return "FAIL", ev, "", f"{len(changed)} file bao ve + {len(fchanged)} file da freeze bi doi/xoa"
    finding = f"bao ve: {int((hc.status == 'SAME').sum())} SAME" + \
              (f"; da freeze: {int((fc.status == 'SAME').sum())} SAME" if fc is not None and len(fc) else "")
    why = [] if fc is not None and len(fc) else ["chua co frozen_hash_check (anh chup ket qua da freeze)"]
    if ju is None:
        return "WARN", ev, finding, "; ".join(why + ["thieu log pytest (bang chung dang ky: test khoa nhan, dao nhan)"])
    st = "PASS"
    for t in C19_TESTS:
        f, n = t.split("::")
        g = ju[(ju.file == f) & (ju.test == n)]
        if (g.status.isin(["failed", "error"])).any():
            return "FAIL", ev, finding, f"test {t} FAIL"
        if g.empty or (g.status != "passed").any():
            st = "WARN"
            why.append(f"test {t}: {'khong co' if g.empty else g.status.iloc[0]}")
    finding += f"; {len(C19_TESTS) - sum('test ' in w for w in why)}/{len(C19_TESTS)} test leakage passed"
    return ("WARN" if why else st), ev, finding, "; ".join(why)


def c20(root) -> Result:
    ev = "reports/view1/**/run_manifest.json; mlp/smoke/smoke_checks.csv; mlp_nnpu_B_smoke/smoke_checks.csv; replay_check.csv"
    mans = sorted((Path(root) / "reports/view1").glob("**/run_manifest.json"))
    if not mans:
        return "NOT_RUN", ev, "", "chua co manifest"
    why, new, old = [], 0, 0
    for p in mans:
        m = json.loads(p.read_text(encoding="utf-8"))
        rel = p.relative_to(root).as_posix()
        if "complete" not in m:
            old += 1
            continue
        new += 1
        sess = m.get("sessions") or []
        if not m["complete"]:
            why.append(f"{rel}: complete=false")
        if not sess or sess[-1].get("status") != "completed":
            why.append(f"{rel}: phien cuoi {sess[-1].get('status') if sess else 'khong co'}")
    det = []
    sm = read_csv(root, "reports/view1/mlp/smoke/smoke_checks.csv")
    if sm is not None and len(sm):
        k = sm[sm.check.str.contains("cung seed|nap lai checkpoint", regex=True)]
        det.append(("MLP smoke", len(k) > 0 and (k.status == "PASS").all()))
    sn = read_csv(root, "reports/view1/mlp_nnpu_B_smoke/smoke_checks.csv")
    if sn is not None and len(sn):
        k = sn[sn.check.str.contains("tai lap|nap lai", regex=True)]
        det.append(("nnPU smoke", len(k) > 0 and (k.status == "PASS").all()))
    rp = read_csv(root, "reports/view1/diagnostics/negative_control_v2/replay_check.csv")
    if rp is not None and len(rp):
        det.append((f"replay {len(rp)} dong", (rp.status == "PASS").all()))
    for name, ok in det:
        if not ok:
            why.append(f"{name} khong dat")
    if not det:
        why.append("khong co bang chung tat dinh")
    finding = f"{new} manifest moi (complete, phien completed) + {old} manifest dinh dang cu; " + \
              ", ".join(f"{n} {'PASS' if ok else 'FAIL'}" for n, ok in det)
    st = "FAIL" if any(not ok for _, ok in det) else ("WARN" if why else "PASS")
    return st, ev, finding, "; ".join(why)


def c21(root) -> Result:
    return "WARN", "docs/VIEW1_H1_EXPORT.md", "", "chua co xac nhan cua partner -> h1 chua duoc tuyen bo san sang cho Fusion"


def criteria(root: Path, hc: Optional[pd.DataFrame] = None, fc: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    root = Path(root)
    ju = junit_results(root)
    fns: Dict[int, Callable[[], Result]] = {
        1: lambda: c1(root, ju), 2: lambda: c2(root), 3: lambda: c3(root), 4: lambda: c4(root), 5: lambda: c5(root),
        6: lambda: c6(root), 7: lambda: c7(root), 8: lambda: c8(root), 9: lambda: c9(root), 10: lambda: c10(root),
        11: lambda: c11(root), 12: lambda: c12(root), 13: lambda: c13(root), 14: lambda: c14(root), 15: lambda: c15(root),
        16: lambda: c16(root), 17: lambda: c17(root), 18: lambda: c18(root), 19: lambda: c19(root, ju, hc, fc),
        20: lambda: c20(root), 21: lambda: c21(root)}
    rows = []
    for i, fn in fns.items():
        try:
            st, ev, finding, reason = fn()
        except Exception as e:                                    # loi doc bang chung -> khong bao gio PASS
            st, ev, finding, reason = "WARN", "", "", f"loi khi danh gia: {type(e).__name__}: {e}"
        rows.append({"id": i, "criterion": NAMES[i], "kind": KIND[i], "status": st, "evidence": ev, "finding": finding,
                     "reason": reason})
    return pd.DataFrame(rows)
