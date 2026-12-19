"""Ma tran 180 lan chay, file chia theo cua so, Bang 0-6 tren du lieu mot phan, (x/3), va PR-AUC tinh lai tu du doan."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from scripts.benchmark.build_fixed_eval_splits import WINDOW_SPLITS, make_window_split, verify_window_split
from src.analysis.experiment_plan import (
    COMBO_LABELS,
    SUBGROUPS,
    WINDOW_MONTHS,
    build_matrix,
    normalize_key,
)
from src.analysis.make_tables import DASH, build_plan_t3, run_plan_tables, wins_str


# ------------------------------------------------------------------ ma tran
def test_matrix_has_180_unique_runs():
    runs = build_matrix()
    keys = [r.key() for r in runs]
    assert len(runs) == 180 and len(set(keys)) == 180
    by_part = Counter(r.part for r in runs)
    assert by_part == {"rq1": 90, "rq2": 54, "rq3": 36}
    assert sum(1 for r in runs if r.part == "rq1" and r.set == "A") == 84
    assert all(r.split_mode == "random" for r in runs if r.cutoff.startswith("random_seed"))
    assert not any(r.loss == "nnpu" and r.c >= 1.0 for r in runs)
    # o dung chung: 123 / A / 10m_full / c=1 / PN chi xuat hien 1 lan moi seed
    assert sum(1 for r in runs if (r.set, r.cutoff, r.combo, r.loss, r.c) == ("A", "10m_full", "123", "pn", 1.0)) == 3
    assert len(build_matrix(sets=["B"])) == 27 and len(build_matrix(parts=("rq2",), sets=["A"])) == 48


def test_normalize_key_matches_result_row():
    r = next(r for r in build_matrix() if r.combo == "123")
    row = {"set": r.set, "cutoff": r.cutoff, "split_mode": r.split_mode, "view_combination": 123.0, "loss": "pn",
           "pn_weight": "count", "c": 1, "seed": 0.0, "prior_mode": "formula", "feature_setting": "no_age_rec",
           "v3_tag": "B_k64", "v3_drop_truncated": "True", "v3_drop_popularity": True}
    assert normalize_key(row) == r.key()
    r1 = next(r for r in build_matrix() if r.combo == "1")
    row1 = {**r1.as_row(), "v3_tag": np.nan, "v3_drop_truncated": np.nan}
    assert normalize_key(row1) == r1.key()


# ------------------------------------------------------------------ file chia theo cua so
def _fake_temporal_default() -> pd.DataFrame:
    months = ["2023-03", "2023-05", "2023-07", "2023-08", "2023-09", "2023-12", "2024-01", "2024-03", "2024-04", "2024-07"]
    rows = []
    for g, m in enumerate(months * 3):
        sp = "test" if m >= "2024-04" else ("val" if m >= "2024-01" else "train")
        for suf in ("P", "BE1"):
            rows.append({"sample_id": f"G{g:03d}_{suf}", "group_id": f"G{g:03d}", "t_star_month": m, "split": sp})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("name,t_start,t_end", WINDOW_SPLITS)
def test_window_split_keeps_val_test_and_window(name, t_start, t_end):
    base = _fake_temporal_default()
    df = make_window_split(base, t_start, t_end, name)
    assert (t_start, t_end) == WINDOW_MONTHS[name]
    for sp in ("val", "test"):
        assert set(df.loc[df.split == sp, "sample_id"]) == set(base.loc[base.split == sp, "sample_id"])
    tr = df.loc[df.split == "train", "t_star_month"]
    assert len(tr) and tr.between(t_start, t_end).all()
    out = df.loc[(base.split == "train") & ~base.t_star_month.between(t_start, t_end), "split"]
    assert (out == "drop").all()
    assert (df.groupby("group_id")["split"].nunique() == 1).all()
    bad = df.copy()
    bad.loc[bad.index[0], "split"] = "val"                    # tach group_id + lech Val
    with pytest.raises(AssertionError):
        verify_window_split(bad, base, t_start, t_end, name)


# ------------------------------------------------------------------ Bang 0-6 voi du lieu mot phan
def _row(s, cutoff, combo, loss, c, seed, pr, **kw):
    has3 = "3" in combo
    r = {"set": s, "cutoff": cutoff, "split_mode": "random" if cutoff.startswith("random") else "temporal",
         "view_combination": combo, "loss": loss, "pn_weight": "count" if loss == "pn" else "-", "c": c, "seed": seed,
         "prior_mode": "formula", "feature_setting": "no_age_rec", "feature_config": "no_age_rec",
         "v3_tag": "B_k64" if has3 else np.nan, "v3_drop_truncated": True if has3 else np.nan,
         "v3_drop_popularity": True if has3 else np.nan,
         "pr_auc": pr, "val_pr_auc": pr + 0.01, "macro_f1_tval": 0.9, "recall_p_tval": 0.8,
         "precision_p_tval": 0.85, "ece": 0.05, "preds_file": f"combo{combo}_{loss}_c{c}_s{seed}.parquet"}
    r.update(kw)
    return r


EXPECTED_COLUMNS = {
    "T0_data_sizes": ["Tập / Cửa sổ", "Thời gian", "Bộ A (Tổng / P)", "Bộ B (Tổng / P)", "Bộ C (Tổng / P)"],
    "T1_rq1_pr_auc_windows": ["Mô hình", "Random", "10m_full", "6m_recent", "4m_recent", "4m_early", "Δ_random", "Δ_decay"],
    "T2_rq1_fusion_threshold_sets": ["Bộ", "PR-AUC (Val)", "PR-AUC (Test)", "Δ (Test − Val)", "Macro-F1 (t_val)",
                                     "Recall_P (t_val)", "ECE ↓"],
    "T3_rq2_pn_vs_nnpu": ["Mô hình", "c = 1.0", "c = 0.5 PN / nnPU", "c = 0.25 PN / nnPU", "Tụt PN (0.25 − 1.0)",
                          "Δ (nnPU − PN) @ 0.25"],
    "T4_rq2_decision_calibration": ["Bộ", "Cấu hình", "PR-AUC", "Recall_P", "Precision_P", "ECE ↓"],
    "T5_rq3_ablation": ["Tổ hợp", "Vai trò", "A: PR-AUC", "A: Δ vs 123", "B: PR-AUC", "B: Δ vs 123",
                        "A (c=0.25, nnPU): PR-AUC"],
    "T6_rq3_subgroups": ["Nhóm ví", "Số P / n", "View 1", "View 2", "View 3", "Fusion 123", "Δ (123 − tốt nhất đơn lẻ)"],
}


def test_make_tables_partial_data(tmp_path):
    rep = tmp_path / "rep"
    (rep / "fusion").mkdir(parents=True)
    rows = [_row("A", "10m_full", "123", "pn", 1.0, sd, 0.90 + 0.01 * sd) for sd in range(3)]
    rows += [_row("A", "10m_full", "1", "pn", 1.0, sd, 0.85 + 0.01 * sd) for sd in range(3)]
    rows += [_row("A", "4m_early", "123", "pn", 1.0, 0, 0.70)]
    # dong cu (khong co preds_file) va ablation truncated -> khong tinh
    rows += [_row("A", "4m_recent", "123", "pn", 1.0, 0, 0.99, preds_file=np.nan),
             _row("A", "4m_recent", "123", "pn", 1.0, 1, 0.99, v3_drop_truncated=False)]
    df = pd.DataFrame(rows)
    df[df.cutoff == "10m_full"].to_csv(rep / "fusion" / "fusion_A_10m_full.csv", index=False)
    df[df.cutoff == "4m_early"].to_csv(rep / "fusion" / "fusion_A_4m_early.csv", index=False)
    df[df.cutoff == "4m_recent"].to_csv(rep / "fusion" / "fusion_A_4m_recent.csv", index=False)

    created = run_plan_tables(rep, data_root=tmp_path / "no_data", preds_root=tmp_path / "no_preds")
    out = rep / "results" / "tables"
    assert len(created) == 21
    for name, cols in EXPECTED_COLUMNS.items():
        for ext in ("csv", "md", "tex"):
            assert (out / f"{name}.{ext}").exists()
        t = pd.read_csv(out / f"{name}.csv", dtype=str, keep_default_na=False)
        assert list(t.columns) == cols, name

    t0 = pd.read_csv(out / "T0_data_sizes.csv", dtype=str, keep_default_na=False)
    assert t0["Tập / Cửa sổ"].tolist() == ["Train 10m_full", "Train 6m_recent", "Train 4m_recent", "Train 4m_early", "Val", "Test"]
    assert (t0.iloc[:, 2:] == DASH).all().all()
    t1 = pd.read_csv(out / "T1_rq1_pr_auc_windows.csv", dtype=str, keep_default_na=False).set_index("Mô hình")
    assert t1.index.tolist() == ["View 1 (1)", "View 2 (2)", "View 3 (3)", "Fusion 123"]
    assert t1.loc["Fusion 123", "10m_full"] == "0.910 ± 0.010"
    assert t1.loc["Fusion 123", "4m_early"] == "0.700"
    assert t1.loc["Fusion 123", "4m_recent"] == DASH                  # dong cu / ablation bi loai
    assert t1.loc["View 2 (2)", "10m_full"] == DASH and t1.loc["Fusion 123", "Random"] == DASH
    assert t1.loc["Fusion 123", "Δ_decay"] == DASH
    t2 = pd.read_csv(out / "T2_rq1_fusion_threshold_sets.csv", dtype=str, keep_default_na=False)
    assert t2["Bộ"].tolist() == ["A — Random (mốc)", "A", "B", "C"]
    assert t2.loc[1, "Δ (Test − Val)"] == "-0.010 ± 0.000" and t2.loc[2, "PR-AUC (Test)"] == DASH
    t4 = pd.read_csv(out / "T4_rq2_decision_calibration.csv", dtype=str, keep_default_na=False)
    assert list(zip(t4["Bộ"], t4["Cấu hình"])) == [(s, c) for s in "AB" for c in
                                                   ("c = 1.0 · PN", "c = 0.25 · PN", "c = 0.25 · nnPU")]
    t5 = pd.read_csv(out / "T5_rq3_ablation.csv", dtype=str, keep_default_na=False)
    assert t5["Tổ hợp"].tolist() == ["1", "2", "3", "12", "13", "23", "123"]
    assert t5.loc[0, "A: Δ vs 123"] == "-0.050 ± 0.000" and t5.loc[6, "A: Δ vs 123"] == "0.000"
    assert t5.loc[6, "B: Δ vs 123"] == DASH
    t6 = pd.read_csv(out / "T6_rq3_subgroups.csv", dtype=str, keep_default_na=False)
    assert t6["Nhóm ví"].tolist() == list(SUBGROUPS) and (t6.iloc[:, 1:] == DASH).all().all()
    md = (out / "T1_rq1_pr_auc_windows.md").read_text(encoding="utf-8")
    assert "| Fusion 123 | — | 0.910 ± 0.010 |" in md
    assert "$\\Delta$" in (out / "T1_rq1_pr_auc_windows.tex").read_text(encoding="utf-8")


def test_wins_x_of_3():
    from src.analysis.collect_results import load_plan_runs  # noqa: F401  (cung duong nap)
    pn = [0.80, 0.82, 0.84]
    nn = [0.81, 0.81, 0.86]                                   # chenh lech +0.01, -0.01, +0.02 -> 2/3
    rows = [_row("A", "10m_full", "123", "pn", 1.0, sd, 0.9) for sd in range(3)]
    rows += [_row("A", "10m_full", "123", "pn", 0.25, sd, v) for sd, v in enumerate(pn)]
    rows += [_row("A", "10m_full", "123", "nnpu", 0.25, sd, v) for sd, v in enumerate(nn)]
    runs = pd.DataFrame(rows).assign(window="10m_full", in_plan=True)
    t3 = build_plan_t3(runs).set_index("Mô hình")
    cell = t3.loc[COMBO_LABELS["123"], "Δ (nnPU − PN) @ 0.25"]
    assert cell.endswith("(2/3)") and cell.startswith("+0.007 ± 0.015")
    assert t3.loc[COMBO_LABELS["123"], "Tụt PN (0.25 − 1.0)"] == "-0.080 ± 0.020"
    assert t3.loc[COMBO_LABELS["1"], "Δ (nnPU − PN) @ 0.25"] == DASH
    assert wins_str(pd.Series([0.1, 0.0, -0.2])) == "(1/3)"


# ------------------------------------------------------------------ du doan -> PR-AUC
def test_pr_auc_recomputed_from_predictions_matches(tmp_path):
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    from src.analysis.make_tables import average_precision
    from src.fusion.dataset import MultiViewDataset, fusion_collate_fn
    from src.fusion.encoders import View1MLPEncoder
    from src.fusion.evaluator import sigmoid
    from src.fusion.model import FusionClassifier
    from src.fusion.train_fusion import make_pred_frame
    from src.fusion.trainer import PUTrainer, TrainConfig

    rng = np.random.default_rng(0)

    def mk(n, tag):
        y = rng.integers(0, 2, n)
        x = rng.normal(size=(n, 55)).astype(np.float32) + y[:, None] * 0.6
        ids = [f"{tag}{i}" for i in range(n)]
        return ids, x, y

    (tr_i, tr_x, tr_y), (va_i, va_x, va_y), (te_i, te_x, te_y) = mk(120, "tr"), mk(80, "va"), mk(90, "te")
    loader = lambda i, x, y, sh: DataLoader(MultiViewDataset(i, x1=x, labels=y), batch_size=32, shuffle=sh,  # noqa: E731
                                            collate_fn=fusion_collate_fn, generator=torch.Generator().manual_seed(0))
    torch.manual_seed(0)
    model = FusionClassifier(combo="1", v1_encoder=View1MLPEncoder(55, hidden_dim=16), dim=16)
    res = PUTrainer(TrainConfig(max_epochs=3, patience=2, device="cpu")).fit_eval(
        model, loader(tr_i, tr_x, tr_y, True), loader(va_i, va_x, va_y, False), loader(te_i, te_x, te_y, False),
        y_val=va_y, y_test=te_y, prior=0.0, prior_source="none_pn")
    keys = {"set": "A", "cutoff": "10m_full", "split_mode": "temporal", "view_combination": "1", "loss": "pn",
            "pn_weight": "count", "c": 1.0, "seed": 0, "prior_mode": "formula", "feature_config": "no_age_rec",
            "v3_tag": np.nan, "v3_drop_truncated": np.nan}
    preds = pd.concat([make_pred_frame(va_i, "val", va_y, res["z_val"], res["alpha_val"], keys),
                       make_pred_frame(te_i, "test", te_y, res["z_test"], res["alpha_test"], keys)])
    p = tmp_path / "p.parquet"
    preds.to_parquet(p, index=False)
    back = pd.read_parquet(p)
    assert {"sample_id", "split", "y_true", "s", "logit", "prob", "alpha_v1", "alpha_v2", "alpha_v3",
            "has_v2", "has_v3", "c", "seed", "view_combination"} <= set(back.columns)
    te = back[back.split == "test"]
    va = back[back.split == "val"]
    assert abs(average_precision(te.y_true.to_numpy(), te.prob.to_numpy()) - res["metrics"]["pr_auc"]) < 1e-9
    assert abs(average_precision(te.y_true.to_numpy(), sigmoid(te.logit.to_numpy())) - res["metrics"]["pr_auc"]) < 1e-9
    assert abs(average_precision(va.y_true.to_numpy(), va.prob.to_numpy()) - res["metrics"]["val_pr_auc"]) < 1e-9


def test_v2_split_mismatch_raises(tmp_path):
    from src.fusion.train_fusion import check_v2_split
    ev = pd.DataFrame({"sample_id": ["a", "b", "c"], "split": ["train", "val", "drop"]})
    check_v2_split(pd.DataFrame({"sample_id": ["a", "b", "c"], "split": ["train", "val", "drop"]}), ev, tmp_path)
    with pytest.raises(ValueError, match="khong khop"):
        check_v2_split(pd.DataFrame({"sample_id": ["a", "b", "c"], "split": ["train", "val", "train"]}), ev, tmp_path)


def test_bootstrap_ci_by_group():
    from src.analysis.make_tables import bootstrap_ci
    rng = np.random.default_rng(1)
    n = 200
    y = rng.integers(0, 2, n)
    a = pd.DataFrame({"sample_id": [f"s{i}" for i in range(n)], "group_id": [f"g{i // 2}" for i in range(n)],
                      "y_true": y, "prob": np.clip(y * 0.4 + rng.random(n) * 0.6, 0, 1)})
    b = a.assign(prob=rng.random(n))
    r = bootstrap_ci(a, "pr_auc", n=200, by="group_id")
    assert r["lo"] <= r["estimate"] <= r["hi"] and r["n_groups"] == 100
    d = bootstrap_ci(a, "pr_auc", n=200, by="group_id", preds_b=b)
    assert d["lo"] > 0                                         # mo hinh a tot hon ngau nhien ro rang


def test_key_contains_v3_drop_popularity_and_variants_differ():
    from dataclasses import replace
    from src.analysis.experiment_plan import RUN_KEY
    assert "v3_drop_popularity" in RUN_KEY
    r = next(r for r in build_matrix() if r.combo == "123")
    assert all(x.v3_drop_popularity for x in build_matrix())               # ma tran 180 = ban chinh
    v = replace(r, v3_drop_popularity=False)
    assert r.key() != v.key() and r.key()[:-1] == v.key()[:-1]
    assert r.key()[-1] == "True" and v.key()[-1] == "False"
    # combo khong co View 3: co nay de trong, khong lam khac khoa
    r1 = next(r for r in build_matrix() if r.combo == "1")
    assert r1.key()[-1] == "" and replace(r1, v3_drop_popularity=False).key() == r1.key()
    # dong ket qua cu (chua co cot) khong khop ban chinh -> se duoc chay lai
    old = {k: v for k, v in r.as_row().items() if k != "v3_drop_popularity"}
    assert normalize_key(old) != r.key()


def test_pop_variant_rows_not_in_plan_tables(tmp_path):
    from src.analysis.collect_results import _primary_mask, load_plan_runs
    rep = tmp_path / "rep"
    (rep / "fusion").mkdir(parents=True)
    rows = [_row("A", "10m_full", "123", "pn", 1.0, 0, 0.90, v3_drop_popularity=True),
            _row("A", "10m_full", "123", "pn", 1.0, 0, 0.99, v3_drop_popularity=False)]
    pd.DataFrame(rows).to_csv(rep / "fusion" / "fusion_A_10m_full.csv", index=False)
    runs = load_plan_runs(rep)
    assert len(runs) == 2                                                     # khong bi coi la trung
    assert runs.loc[runs["in_plan"], "pr_auc"].tolist() == [0.90]
    m = pd.DataFrame({"model": ["Fusion"] * 3, "feature_config": ["no_age_rec"] * 3,
                      "v3_drop_truncated": ["True"] * 3, "v3_drop_popularity": ["True", "False", ""]})
    assert _primary_mask(m).tolist() == [True, False, True]


def test_run_log_upgrades_old_header_without_misalignment(tmp_path):
    """run_log tu ban cu (thieu v3_drop_popularity): them dong moi khong lam lech cot."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("rx_log", Path(__file__).resolve().parents[1] / "scripts" / "run_experiments.py")
    rx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rx)
    old_cols = [c for c in rx.LOG_COLUMNS if c != "v3_drop_popularity"]
    path = tmp_path / "run_log.csv"
    old = {c: "" for c in old_cols}
    old.update({"view_combination": "13", "v3_drop_truncated": "True", "status": "ok", "pr_auc": "0.9"})
    pd.DataFrame([old], columns=old_cols).to_csv(path, index=False)
    rec = {c: "" for c in rx.LOG_COLUMNS}
    rec.update({"view_combination": "123", "v3_drop_truncated": "True", "v3_drop_popularity": "True", "status": "ok", "pr_auc": "0.98"})
    rx.append_log(path, rec)
    out = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(out.columns) == rx.LOG_COLUMNS
    assert out.status.tolist() == ["ok", "ok"]
    assert out.v3_drop_popularity.tolist() == ["", "True"]
    assert out.pr_auc.tolist() == ["0.9", "0.98"]
    assert out.view_combination.tolist() == ["13", "123"]
