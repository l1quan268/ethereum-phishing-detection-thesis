"""Chuan hoa ket qua, sinh bang so lieu va ve bieu do (EDA + RQ1-RQ3)."""
from __future__ import annotations

MANDATORY_COLUMNS = [
    "set",
    "model",
    "view_combination",
    "feature_config",
    "split_mode",
    "cutoff",
    "c",
    "seed",
    "loss",
    "pn_weight",
    "prior_mode",
    "prior_value",
    "prior_source",
    "best_epoch",
    "nnpu_back_steps",
    "secs",
    "pr_auc",
    "roc_auc",
    "ece",
    "brier",
    "t_val",
    "base_rate",
    "macro_f1_tval",
    "f1_p_tval",
    "recall_p_tval",
    "precision_p_tval",
    "macro_f1_05",
    "f1_p_05",
    "recall_p_05",
    "precision_p_05",
    "source_file",
    "run_id",
]

EXTRA_COLUMNS = [
    "val_pr_auc",
    "val_roc_auc",
    "val_macro_f1_tval",
    "alpha_v1_mean",
    "alpha_v2_mean",
    "alpha_v3_mean",
    "v3_level",
    "v3_drop_truncated",   # True = bo dac trung nut truncated (mac dinh); False = ablation; NaN = khong dung do thi V3
    "v3_drop_popularity",  # True = bo 6 dac trung do pho bien doi tac (mac dinh); False = bien the _v3pop
]

KEY_COLUMNS = [
    "set",
    "model",
    "view_combination",
    "feature_config",
    "split_mode",
    "cutoff",
    "c",
    "seed",
    "loss",
    "pn_weight",
    "v3_drop_truncated",   # ablation View 3 co/khong truncated khong bi coi la trung khoa
    "v3_drop_popularity",  # bien the giu / bo do pho bien doi tac la 2 lan chay khac nhau
]

ALL_COLUMNS = MANDATORY_COLUMNS + EXTRA_COLUMNS

RQ1_TEMPORAL_CUTOFFS = [
    "cut_2023_10_2024_01",
    "cut_2023_11_2024_02",
    "temporal_default",
    "cut_2024_03_2024_05",
]

RQ1_FIXED_EVAL_CUTOFFS = [
    "fixed_eval_train_10m_full",
    "fixed_eval_train_6m_recent",
    "fixed_eval_train_4m_recent",
    "fixed_eval_train_4m_early",
]

RQ2_RATES = [1.0, 0.5, 0.25]
RQ3_COMBOS = ["1", "2", "3", "12", "13", "23", "123"]
SEEDS = [0, 1, 2]
