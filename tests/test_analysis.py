"""Unit tests cho src/analysis/ (collect_results, make_tables, make_figures) tren du lieu gia lap."""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis import MANDATORY_COLUMNS, RQ1_TEMPORAL_CUTOFFS, RQ3_COMBOS  # noqa: E402
from src.analysis.collect_results import collect_master_runs, run_collect  # noqa: E402
from src.analysis.make_figures import run_figures  # noqa: E402
from src.analysis.make_tables import run_tables  # noqa: E402


def _build_synthetic_workspace(root: Path, include_v3: bool = True) -> None:
    rng = np.random.default_rng(7)
    months = [f"2023-{m:02d}" for m in range(3, 13)] + [f"2024-{m:02d}" for m in range(1, 8)]

    # 1. EDA + Splits + eval_labels + view indexes
    bdir = root / "reports/benchmark_daas"
    bdir.mkdir(parents=True)
    m_rows = []
    for s in ("A", "B", "C"):
        for i, mo in enumerate(months):
            m_rows.append({
                "set": s, "month": mo, "n_total": 300, "n_p": 100, "n_be": 200, "p_rate": 0.3333,
                "cum_pct": round(100 * (i + 1) / len(months), 1),
                "method_overlap_vocab": 0.5 + 0.01 * i, "method_overlap_ev": 0.85 + 0.005 * i,
                "token_overlap_vocab": 0.2 + 0.01 * i, "token_overlap_ev": 0.65 + 0.01 * i,
                "ks_n_events": 0.05, "psi_n_events": 0.04 + (0.15 if s == "C" else 0.0),
                "ks_share_erc20": 0.08 + 0.003 * i, "ks_share_internal": 0.05,
            })
    pd.DataFrame(m_rows).to_csv(bdir / "eda_17months_monthly.csv", index=False)

    c_rows = []
    for s in ("A", "B", "C"):
        for cut, t1, t2 in [
            ("cut_2023_10_2024_01", "2023-10", "2024-01"),
            ("cut_2023_11_2024_02", "2023-11", "2024-02"),
            ("temporal_default", "2024-01", "2024-04"),
            ("cut_2024_03_2024_05", "2024-03", "2024-05"),
        ]:
            c_rows.append({
                "set": s, "scenario": cut, "T1": t1, "T2": t2, "desc": cut,
                "n_train": 300, "n_val": 100, "n_test": 200,
                "pct_train": 50.0, "pct_val": 16.7, "pct_test": 33.3,
                "p_train": 100, "p_val": 33, "p_test": 67,
                "method_overlap_vocab_te_in_tr": 0.3, "method_overlap_ev_te_in_tr": 0.9,
                "token_overlap_vocab_te_in_tr": 0.25, "token_overlap_ev_te_in_tr": 0.75,
                "psi_events_tr_vs_te": 0.03 if s != "C" else 0.20, "ks_events_tr_vs_te": 0.05,
                "ks_erc20_tr_vs_te": 0.08,
            })
    pd.DataFrame(c_rows).to_csv(bdir / "eda_17months_cutoffs.csv", index=False)
    pd.DataFrame([
        {"set": "A", "scenario": "temporal_default", "kind": "temporal",
         "n_train": 300, "n_val": 100, "n_test": 200, "p_train": 100, "p_val": 33, "p_test": 67, "path": "x"}
    ]).to_csv(bdir / "shared_splits_summary.csv", index=False)

    # Sample IDs & split CSVs
    n_tot = 60
    sids = [f"S{i:03d}" for i in range(n_tot)]
    y_all = np.array([1 if i % 3 == 0 else 0 for i in range(n_tot)], dtype=int)
    buckets = ["<1d", "1-7d", "7-30d", ">=30d"]
    age_b = [buckets[i % 4] for i in range(n_tot)]
    te_months = ["2024-04" if i % 2 == 0 else "2024-05" for i in range(n_tot)]

    pm_dir = root / "data/processed/pu_masks/set_A"
    pm_dir.mkdir(parents=True)
    pd.DataFrame({"sample_id": sids, "group_id": range(n_tot), "split": "test", "y_true": y_all, "age_bucket": age_b}).to_csv(
        pm_dir / "eval_labels.csv", index=False
    )
    sp_dir = root / "data/processed/splits/set_A"
    sp_dir.mkdir(parents=True)
    for cut in ("temporal_default", "cut_2023_10_2024_01"):
        pd.DataFrame({
            "sample_id": sids, "group_id": range(n_tot), "t_star_month": te_months, "split": "test"
        }).to_csv(sp_dir / f"{cut}.csv", index=False)

    v2_idx_dir = root / "data/processed/view2/extended_dup1/temporal_default/set_A"
    v2_idx_dir.mkdir(parents=True)
    pd.DataFrame({"sample_id": sids, "split": "test", "seq_len": rng.integers(1, 50, size=n_tot)}).to_csv(
        v2_idx_dir / "view2_index.csv", index=False
    )
    if include_v3:
        v3_idx_dir = root / "data/processed/view3/B_k64/set_A"
        v3_idx_dir.mkdir(parents=True)
        n_nb = np.array([0 if i % 5 == 0 else int(rng.integers(1, 20)) for i in range(n_tot)])
        pd.DataFrame({"sample_id": sids, "split": "test", "n_neighbors": n_nb}).to_csv(
            v3_idx_dir / "view3_index.csv", index=False
        )

    # 2. View 1 baselines (LR, XGB) + v02 MLP_V1
    b_dir = root / "reports/view1/baselines"
    b_dir.mkdir(parents=True)
    b_rows = []
    for m in ("lr", "xgb"):
        for cut_proto, sd_list in [("temporal", [0]), ("random", [0, 1, 2])]:
            for sd in sd_list:
                for ev_sp in ("val", "test"):
                    rid = f"{cut_proto}|A|no_age_rec|{m}|pn_oracle|c1.0|s{sd}"
                    b_rows.append({
                        "run_id": rid, "set": "A", "protocol": cut_proto, "config": "no_age_rec",
                        "n_features": 55, "model": m, "regime": "pn_oracle", "label_rate": 1.0,
                        "seed": sd, "threshold": 0.5, "n_train": 300, "n_train_pos_observed": 100,
                        "eval_split": ev_sp, "subset": "all", "n": 200, "n_pos": 67,
                        "roc_auc": 0.96, "pr_auc": 0.93 if m == "xgb" else 0.91,
                        "precision": 0.88, "recall": 0.89, "f1_pos": 0.885, "macro_f1": 0.90,
                        "ece": 0.03, "brier": 0.05, "pos_rate": 0.33,
                    })
    pd.DataFrame(b_rows).to_csv(b_dir / "results.csv", index=False)

    # View 1 v02 (MLP_V1) + duplicate old/new to test deduplication
    v1_rows = []
    for cut in RQ1_TEMPORAL_CUTOFFS + ["random_seed0", "random_seed1", "random_seed2"]:
        sp_m = "random" if cut.startswith("random") else "temporal"
        sds = [int(cut[-1])] if sp_m == "random" else [0, 1, 2]
        rates = [1.0, 0.5, 0.25] if cut == "temporal_default" else [1.0]
        for c in rates:
            for sd in sds:
                for ls in (["pn"] if c == 1.0 else ["pn", "nnpu"]):
                    v1_rows.append({
                        "set": "A", "model": "mlp", "view_combination": 1, "split_mode": sp_m,
                        "cutoff": cut, "feature_setting": "no_age_rec", "loss": ls,
                        "pn_weight": "count" if ls == "pn" else "-", "c": c, "seed": sd,
                        "prior_mode": "A_formula" if ls == "nnpu" else "none_pn", "prior_value": 0.2 if ls == "nnpu" else 0.0,
                        "prior_source": "formula", "best_epoch": 20, "epochs_run": 40, "nnpu_back_steps": 10 if ls == "nnpu" else 0,
                        "secs": 5.0, "pr_auc": 0.94 - (1 - c) * 0.03 + 0.002 * sd, "roc_auc": 0.97,
                        "ece": 0.04 if ls == "nnpu" else 0.15, "brier": 0.05, "t_val": 0.45, "base_rate": 0.33,
                        "macro_f1_tval": 0.90, "f1_p_tval": 0.88, "recall_p_tval": 0.89, "precision_p_tval": 0.87,
                        "macro_f1_05": 0.89, "f1_p_05": 0.87, "recall_p_05": 0.88, "precision_p_05": 0.86,
                        "val_pr_auc": 0.95, "val_roc_auc": 0.975, "val_macro_f1_tval": 0.91,
                    })
    old_p = root / "reports/view1/v02_A_old_dup.csv"
    new_p = root / "reports/view1/v02_A.csv"
    old_df = pd.DataFrame(v1_rows[:2]).assign(pr_auc=0.111)
    old_df.to_csv(old_p, index=False)
    pd.DataFrame(v1_rows).to_csv(new_p, index=False)
    now = time.time()
    os.utime(old_p, (now - 100, now - 100))
    os.utime(new_p, (now, now))

    # 3. View 2 GRU_V2
    v2_dir = root / "reports/view2"
    v2_dir.mkdir(parents=True)
    v2_rows = []
    for c in (1.0, 0.5, 0.25):
        for sd in (0, 1, 2):
            for ls in (["pn"] if c == 1.0 else ["pn", "nnpu"]):
                v2_rows.append({
                    "set": "A", "tag": "extended_dup1", "split_mode": "temporal", "c": c, "seed": sd,
                    "loss": ls, "prior": 0.2 if ls == "nnpu" else 0.0, "thr_rule": "macro_f1",
                    "threshold": 0.42, "best_epoch": 25, "nnpu_back_steps": 5, "val_pr_auc": 0.94,
                    "pr_auc": 0.555, "roc_auc": 0.96,
                    "f1_p": 0.87, "macro_f1": 0.89, "recall_p": 0.88, "precision_p": 0.86,
                    "ece": 0.05 if ls == "nnpu" else 0.16, "brier": 0.06, "secs": 10.0,
                })
    pd.DataFrame(v2_rows).to_csv(v2_dir / "v02_extended_dup1_A.csv", index=False)

    # 4. View 3 GAT_V3 (if include_v3: both level B and level A for R3-5)
    if include_v3:
        v3_dir = root / "reports/view3"
        v3_dir.mkdir(parents=True)
        for lv, bonus in [("B", 0.02), ("A", 0.0)]:
            v3_rows = []
            for c in (1.0, 0.5, 0.25):
                for sd in (0, 1, 2):
                    for ls in (["pn"] if c == 1.0 else ["pn", "nnpu"]):
                        v3_rows.append({
                            "view_combination": "3", "set": "A", "level": lv, "k": 64, "split_mode": "temporal",
                            "cutoff": "temporal_default", "c": c, "seed": sd, "loss": ls,
                            "pn_weight": "count" if ls == "pn" else "-",
                            "prior_mode": "formula" if ls == "nnpu" else "none_pn",
                            "prior_value": 0.2 if ls == "nnpu" else 0.0, "prior_source": "formula",
                            "best_epoch": 22, "nnpu_back_steps": 0, "secs": 8.0,
                            "pr_auc": 0.90 + bonus + 0.002 * sd, "roc_auc": 0.95,
                            "ece": 0.04 if ls == "nnpu" else 0.12, "brier": 0.06, "t_val": 0.45, "base_rate": 0.33,
                            "macro_f1_tval": 0.88, "f1_p_tval": 0.86, "recall_p_tval": 0.86, "precision_p_tval": 0.86,
                            "macro_f1_05": 0.87, "f1_p_05": 0.85, "recall_p_05": 0.85, "precision_p_05": 0.85,
                            "val_pr_auc": 0.92 + bonus, "val_roc_auc": 0.96, "val_macro_f1_tval": 0.89,
                        })
            pd.DataFrame(v3_rows).to_csv(v3_dir / f"v02_{lv}_k64_A_temporal_default.csv", index=False)

    # 5. Fusion + smoke/ (must be ignored)
    f_dir = root / "reports/fusion"
    (f_dir / "smoke").mkdir(parents=True)
    pd.DataFrame([{"set": "A", "view_combination": "123", "split_mode": "temporal", "cutoff": "temporal_default",
                   "c": 1.0, "feature_setting": "no_age_rec", "loss": "pn", "pn_weight": "count", "seed": 0,
                   "pr_auc": 0.01}]).to_csv(f_dir / "smoke/fusion_A_temporal_default.csv", index=False)

    combos = RQ3_COMBOS if include_v3 else ["1", "2", "12"]
    for cut in RQ1_TEMPORAL_CUTOFFS + ["random_seed0", "random_seed1", "random_seed2"]:
        sp_m = "random" if cut.startswith("random") else "temporal"
        sds = [int(cut[-1])] if sp_m == "random" else [0, 1, 2]
        cmbs = combos if cut == "temporal_default" else (["2", "123"] if include_v3 else ["2", "12"])
        f_rows = []
        for cmb in cmbs:
            rates = [1.0, 0.5, 0.25] if (cut == "temporal_default" and cmb in ("2", "123", "12")) else [1.0]
            for c in rates:
                for sd in sds:
                    for ls in (["pn"] if c == 1.0 else ["pn", "nnpu"]):
                        base_ap = 0.965 if cmb == "123" else (0.955 if cmb == "12" else (0.935 if cmb == "2" else 0.93))
                        f_rows.append({
                            "set": "A", "model": "fusion_mlp_gru_gat", "view_combination": cmb, "split_mode": sp_m,
                            "cutoff": cut, "c": c, "feature_setting": "no_age_rec", "n_train": 300, "n_labeled": 100,
                            "v1_in_dim": 55, "loss": ls, "pn_weight": "count" if ls == "pn" else "-", "seed": sd,
                            "prior_mode": "formula" if ls == "nnpu" else "none_pn",
                            "prior_value": 0.2 if ls == "nnpu" else 0.0, "prior_source": "formula",
                            "best_epoch": 30, "epochs_run": 50, "nnpu_back_steps": 10 if ls == "nnpu" else 0,
                            "secs": 12.0, "val_pr_auc": base_ap + 0.005, "val_roc_auc": 0.985, "val_macro_f1_tval": 0.93,
                            "pr_auc": base_ap - (1 - c) * 0.02 + 0.001 * sd, "roc_auc": 0.98,
                            "ece": 0.03 if ls == "nnpu" else (0.20 if c < 1.0 else 0.025),
                            "brier": 0.04, "t_val": 0.48, "base_rate": 0.33,
                            "macro_f1_tval": 0.92 + 0.005 * (ls == "nnpu"), "f1_p_tval": 0.90,
                            "recall_p_tval": 0.91, "precision_p_tval": 0.89,
                            "macro_f1_05": 0.91, "f1_p_05": 0.89, "recall_p_05": 0.90, "precision_p_05": 0.88,
                            "alpha_v1_mean": 0.45, "alpha_v2_mean": 0.35, "alpha_v3_mean": 0.20 if "3" in cmb else 0.0,
                        })
        pd.DataFrame(f_rows).to_csv(f_dir / f"fusion_A_{cut}.csv", index=False)

    # 6. Predictions (Fusion parquet + View 1 XGB CSV) for R1-2, R1-5, R2-4, R3-3, R3-4, T8
    for cut in ("temporal_default", "cut_2023_10_2024_01"):
        p_rows = []
        cmbs_p = ["123", "12", "3"] if (include_v3 and cut == "temporal_default") else (["123"] if include_v3 else ["12"])
        for cmb in cmbs_p:
            c_ls = [(1.0, "pn"), (0.25, "pn"), (0.25, "nnpu")] if cut == "temporal_default" else [(1.0, "pn")]
            for c, ls in c_ls:
                for sd in (0, 1):
                    scores = np.where(y_all == 1, 2.0 + rng.normal(0, 0.3, n_tot), -2.0 + rng.normal(0, 0.3, n_tot))
                    p_rows.append(pd.DataFrame({
                        "sample_id": sids, "split": "test", "y_true": y_all, "score": scores,
                        "alpha_v1": 0.45, "alpha_v2": 0.35, "alpha_v3": 0.20 if "3" in cmb else 0.0,
                        "c": c, "seed": sd, "loss": ls, "pn_weight": "count" if ls == "pn" else "-",
                        "view_combination": cmb, "split_mode": "temporal", "cutoff": cut, "feature_setting": "no_age_rec",
                    }))
        fp = root / f"data/processed/fusion/set_A/{cut}/predictions.parquet"
        fp.parent.mkdir(parents=True)
        pd.concat(p_rows, ignore_index=True).to_parquet(fp, index=False)

        v1_pdir = root / f"data/processed/view1/v02/{cut}/set_A/preds"
        v1_pdir.mkdir(parents=True)
        probs = np.where(y_all == 1, 0.85, 0.15)
        pd.DataFrame({
            "sample_id": sids, "split": "test", "y_true": y_all, "prob": probs,
            "model": "xgb", "loss": "pn", "pn_weight": "count", "c": 1.0, "seed": 0,
        }).to_csv(v1_pdir / "xgb_pn_count_c1.0_s0.csv", index=False)


def test_collect_tables_and_figures_full_synthetic(tmp_path):
    _build_synthetic_workspace(tmp_path, include_v3=True)

    master, warns = collect_master_runs(tmp_path)
    assert any("Trung khoa" in w for w in warns)
    assert set(MANDATORY_COLUMNS) <= set(master.columns)
    assert not master["source_file"].str.contains("smoke").any()
    # Deduplicated newer file kept pr_auc=0.94 rather than old 0.111
    mlp_s0 = master[(master["model"] == "MLP_V1") & (master["cutoff"] == "cut_2023_10_2024_01") & (master["seed"] == 0)]
    assert float(mlp_s0["pr_auc"].iloc[0]) > 0.9
    # GRU_V2 is sourced from Fusion combo 2 (not legacy reports/view2 0.555)
    gru_s0 = master[(master["model"] == "GRU_V2") & (master["cutoff"] == "temporal_default") & (master["c"] == 1.0) & (master["seed"] == 0)]
    assert (gru_s0["feature_config"] == "fusion_combo2").all() and float(gru_s0["pr_auc"].iloc[0]) > 0.9
    master_leg, _ = collect_master_runs(tmp_path, gru_from_fusion=False)
    gru_leg = master_leg[(master_leg["model"] == "GRU_V2") & (master_leg["cutoff"] == "temporal_default") & (master_leg["c"] == 1.0) & (master_leg["seed"] == 0)]
    assert (gru_leg["feature_config"] == "extended_dup1").all() and abs(float(gru_leg["pr_auc"].iloc[0]) - 0.555) < 1e-6

    master, coverage, preds_idx = run_collect(tmp_path, tmp_path / "reports/results")
    assert not coverage.empty and not preds_idx.empty

    t_dir = tmp_path / "reports/results/tables"
    created_t = run_tables(tmp_path, master, preds_idx, "A", t_dir, bootstrap=50)
    for stem in [
        "T0_dataset_stats", "T1_eda_cutoffs", "T2_rq1_pr_auc_set_A", "T2b_rq1_macro_f1_set_A",
        "T3_rq1_val_test_gap_set_A", "T4_rq2_pr_auc_set_A", "T5_rq2_nnpu_vs_pn_paired_set_A",
        "T6_rq2_calibration_set_A", "T7_rq3_ablation_set_A", "T8_subgroup_pr_auc_set_A", "T2_bootstrap_ci_set_A",
    ]:
        assert (t_dir / f"{stem}.csv").exists()
        assert (t_dir / f"{stem}.md").exists()
        assert (t_dir / f"{stem}.tex").exists()
    assert len(created_t) >= 33

    # Verify exact arithmetic in T2, T4, T7
    t2 = pd.read_csv(t_dir / "T2_rq1_pr_auc_set_A.csv")
    fus_row = t2[t2["Model"] == "Fusion 123"].iloc[0]
    assert fus_row["temporal_default"] == "0.966 ± 0.001"
    t5 = pd.read_csv(t_dir / "T5_rq2_nnpu_vs_pn_paired_set_A.csv")
    fus_t5 = t5[(t5["Model"] == "Fusion 123") & (t5["c"] == 0.5)].iloc[0]
    assert "(3/3)" in str(fus_t5["dECE (lower=win)"])
    t7 = pd.read_csv(t_dir / "T7_rq3_ablation_set_A.csv", dtype={"Combo": str})
    assert len(t7) == 7 and t7[t7["Combo"] == "123"].iloc[0]["Role"] == "Full"

    f_dir = tmp_path / "reports/results/figures"
    created_f, missing_f = run_figures(tmp_path, master, preds_idx, {"eda", "rq1", "rq2", "rq3"}, "A", f_dir, lang="en")
    assert len(missing_f) == 0

    # Verify CLI CSV round-trip preserves string view_combination matching
    from src.analysis import make_figures as mf_mod, make_tables as mt_mod
    t_cli = tmp_path / "reports/results/tables_cli"
    f_cli = tmp_path / "reports/results/figures_cli"
    assert mt_mod.main(["--legacy", "--set", "A", "--root", str(tmp_path), "--out-dir", str(t_cli)]) == 0
    assert mf_mod.main(["--legacy", "--only", "rq1,rq2,rq3", "--set", "A", "--root", str(tmp_path), "--out-dir", str(f_cli)]) == 0
    assert (t_cli / "T8_subgroup_pr_auc_set_A.csv").exists()
    assert (f_cli / "rq1/R1-2_monthly_test.png").exists()
    assert (f_cli / "rq2/R2-4_reliability_c025.png").exists()
    assert (f_cli / "rq3/R3-3_attention_weights.png").exists()
    for rel in [
        "eda/E1_monthly_volume", "eda/E2_feature_overlap", "eda/E3_monthly_drift",
        "eda/E4_temporal_cutoffs", "eda/E5_cutoff_drift_sets", "eda/E6_view2_view3_distributions",
        "rq1/R1-1_pr_auc_cutoffs", "rq1/R1-2_monthly_test", "rq1/R1-3_temporal_vs_random_dumbbell",
        "rq1/R1-4_val_vs_test_fusion", "rq1/R1-5_age_bucket",
        "rq2/R2-1_pr_auc_by_c", "rq2/R2-2_nnpu_minus_pn_paired", "rq2/R2-3_calibration_ece_brier",
        "rq2/R2-4_reliability_c025",
        "rq3/R3-1_ablation_combos", "rq3/R3-2_drop_one_view", "rq3/R3-3_attention_weights",
        "rq3/R3-4_by_v3_neighbors", "rq3/R3-5_v3_level_ablation",
    ]:
        assert (f_dir / f"{rel}.png").stat().st_size > 1000
        assert (f_dir / f"{rel}.pdf").stat().st_size > 1000


def test_partial_workspace_skips_missing_without_error(tmp_path):
    _build_synthetic_workspace(tmp_path, include_v3=False)
    master, coverage, preds_idx = run_collect(tmp_path, tmp_path / "reports/results")
    assert (coverage[coverage["model"] == "GAT_V3"]["status"] == "MISSING").all()

    f_dir = tmp_path / "reports/results/figures"
    created_f, missing_f = run_figures(tmp_path, master, preds_idx, {"eda", "rq1", "rq2", "rq3"}, "A", f_dir, lang="en")
    assert len(created_f) > 0
    assert (f_dir / "MISSING.txt").exists()
    miss_txt = (f_dir / "MISSING.txt").read_text(encoding="utf-8")
    assert "R3-2 skipped" in miss_txt and "R3-3 skipped" in miss_txt and "R3-5 skipped" in miss_txt
