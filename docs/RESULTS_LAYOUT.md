# Bố Trí Lưu Kết Quả, Schema Chung & Đồng Bộ Kaggle (`RESULTS_LAYOUT`)

> **Mục đích:** Tài liệu kiểm kê toàn bộ đầu ra thực nghiệm hiện có của repo, chuẩn hóa schema gộp về `reports/results/master_runs.csv`, và quy định chính xác những file cần tải từ Kaggle về để chạy `src/analysis/`.

---

## 1. Kiểm Kê Đầu Ra Các Trainer & EDA

### 1.1. View 1 (`src/view1_account/v02_train.py`)
- **File kết quả cấp lần chạy:** `reports/view1/v02_<SET>[_<suffix>].csv` (`""` cho `temporal_default`, `_random`, `_fixed_eval_*`, `_cut_*`). Ngoài ra có bảng tóm tắt `*_summary.csv` và theo tháng `*_months.csv`.
- **Cột hiện có (39 cột):** `set, model, view_combination, split_mode, cutoff, feature_setting, loss, pn_weight, c, seed, prior_mode, prior_value, prior_source, n_train, n_labeled, params, grid_index, best_epoch, epochs_run, nnpu_back_steps, quick, secs, pr_auc, roc_auc, ece, brier, t_val, base_rate, macro_f1_tval, f1_p_tval, recall_p_tval, precision_p_tval, macro_f1_05, f1_p_05, recall_p_05, precision_p_05, val_pr_auc, val_roc_auc, val_macro_f1_tval`.
- **Khóa tự nhiên (`RESULT_KEY`):** `(model, split_mode, cutoff, feature_setting, loss, pn_weight, c, seed)` (cùng `set`).
- **Predictions:** `data/processed/view1/v02/<split>/set_<SET>/preds/<model>_<loss>[_<pn_weight>]_c<c>_s<seed>.csv` (cột: `sample_id, split, y_true, prob, model, loss, pn_weight, c, seed`).
- **Metadata:** Đầy đủ (`MLP_V1` / `XGB`).

### 1.2. View 1 Legacy Baselines (`reports/view1/baselines/results.csv`)
- **Nguồn:** Bộ chạy baseline `lr` và `xgb` trên 4 cấu hình (`full, no_age, no_age_rec, no_time`), 2 chế độ (`temporal`, `random`), 2 split đánh giá (`val`, `test`), 3 subset (`all, age_lt30d, age_ge30d`).
- **Cột hiện có:** `run_id, set, protocol, config, n_features, model, regime, label_rate, seed, selected_params, threshold, val_macro_f1_at_thr, n_train, n_train_pos_observed, eval_split, subset, n, n_pos, roc_auc, pr_auc, precision, recall, f1_pos, macro_f1, ece, brier, pred_pos_rate, pos_rate, tp, fp, fn, tn`.
- **Ánh xạ vào `master_runs`:** Lọc `subset == "all"`, ghép chỉ số `eval_split == "val"` (`val_pr_auc`, `val_roc_auc`, `val_macro_f1_tval`) theo `run_id` vào dòng `eval_split == "test"`, đặt `view_combination = "1"`, `feature_config = config`, `split_mode = protocol`, `cutoff = "temporal_default"` (khi `temporal`) hoặc `f"random_seed{seed}"` (khi `random`), `loss = "pn"`, `pn_weight = "count"`. *(Lưu ý: ngưỡng cố định 0.5 `*_05` không có trong file cũ nên để trống.)*

### 1.3. View 2 (`src/view2_sequence/v02_train_gru.py`)
- **File kết quả cấp lần chạy:** `reports/view2/v02_<tag>_<SET>[_<suffix>].csv` (cùng `_summary.csv`, `_groups.csv`, `_months.csv`).
- **Cột trước đây:** `set, tag, split_mode, c, seed, loss, prior, thr_rule, threshold, best_epoch, nnpu_back_steps, val_pr_auc, pr_auc, roc_auc, f1_p, macro_f1, recall_p, precision_p, ece, brier, ece_platt, brier_platt, base_rate, secs`.
- **Metadata bổ sung (additive, không đổi tên cũ):** Thêm `cutoff`, `pn_weight` (`"balanced"` cho PN, `"-"` cho nnPU), `prior_mode`, `prior_value`, và `macro_f1_05, f1_p_05, recall_p_05, precision_p_05`. Với các file CSV đã chạy trước khi bổ sung, `collect_results.py` suy ra `cutoff` từ hậu tố tên file và để trống các cột `*_05` còn thiếu.
- **Index & Predictions:** `data/processed/view2/<tag>/[<split>/]set_<SET>/view2_index.csv` (cột `sample_id, split, seq_len, ...`) và `preds*/predictions.csv` (cột `sample_id, seq_len, y_true, age_bucket, month, split, score, c, seed, loss`).

### 1.4. View 3 (`src/view3_egograph/v02_train_gat.py`)
- **File kết quả cấp lần chạy:** `reports/view3/v02_<level>_k<K>_<SET>_<cutoff>.csv`.
- **Cột hiện có + bổ sung:** `view_combination, set, level, k, split_mode, cutoff, c, seed, loss, pn_weight, prior, prior_source, best_epoch, nnpu_back_steps, secs, pr_auc, roc_auc, ece, brier, t_val, base_rate, macro_f1_tval, f1_p_tval, recall_p_tval, precision_p_tval, macro_f1_05, f1_p_05, recall_p_05, precision_p_05` + **bổ sung**: `prior_mode, prior_value, val_pr_auc, val_roc_auc, val_macro_f1_tval`.
- **Index & Predictions:** `data/processed/view3/<level>_k<K>/set_<SET>/view3_index.csv` (có `n_neighbors`) và `preds/<cutoff>/predictions.csv` (cột `sample_id, split, y_true, score_logit, score_prob, c, seed, loss, cutoff, view_combination`).

### 1.5. Fusion (`src/fusion/train_fusion.py`)
- **File kết quả cấp lần chạy:** `reports/fusion/fusion_<SET>_<CUTOFF>.csv`. *(Bỏ qua `reports/fusion/smoke/`).*
- **Cột (40 cột):** `set, model, view_combination, split_mode, cutoff, c, feature_setting, n_train, n_labeled, v1_in_dim, loss, pn_weight, seed, prior_mode, prior_value, prior_source, best_epoch, epochs_run, nnpu_back_steps, secs, val_pr_auc, val_roc_auc, val_macro_f1_tval, pr_auc, roc_auc, ece, brier, t_val, base_rate, macro_f1_tval, f1_p_tval, recall_p_tval, precision_p_tval, macro_f1_05, f1_p_05, recall_p_05, precision_p_05, alpha_v1_mean, alpha_v2_mean, alpha_v3_mean`.
- **Predictions:** `data/processed/fusion/set_<SET>/<CUTOFF>/predictions.parquet` (cột `sample_id, split, y_true, score, alpha_v1, alpha_v2, alpha_v3, c, seed, loss, pn_weight, view_combination, split_mode, cutoff, feature_setting`) + `run_manifest.jsonl`.

### 1.6. EDA & Shared Splits (`reports/benchmark_daas/`)
- `eda_17months_monthly.csv`: thống kê 17 tháng (`n_total, n_p, n_be, p_rate, method_overlap_*, token_overlap_*, ks_n_events, psi_n_events, ks_share_erc20, ...`).
- `eda_17months_cutoffs.csv`: 4 kịch bản temporal × 3 bộ (`T1, T2, pct_train/val/test, *_te_in_tr, psi_events_tr_vs_te, ks_erc20_tr_vs_te`).
- `shared_splits_summary.csv` & `fixed_eval_splits_summary.csv`: số mẫu `train/val/test/(drop)` và `P` theo từng file split.
- `data/processed/pu_masks/set_<SET>/eval_labels.csv`: nhãn `y_true`, `group_id`, `age_bucket` của mọi `sample_id`.

---

## 2. Schema Chung (`reports/results/master_runs.csv` & `.parquet`)

Sinh bởi `python -m src.analysis.collect_results`:

- **32 cột bắt buộc:**
  `set, model, view_combination, feature_config, split_mode, cutoff, c, seed, loss, pn_weight, prior_mode, prior_value, prior_source, best_epoch, nnpu_back_steps, secs, pr_auc, roc_auc, ece, brier, t_val, base_rate, macro_f1_tval, f1_p_tval, recall_p_tval, precision_p_tval, macro_f1_05, f1_p_05, recall_p_05, precision_p_05, source_file, run_id`
- **Cột mở rộng giữ thêm (không bắt buộc):** `val_pr_auc, val_roc_auc, val_macro_f1_tval, alpha_v1_mean, alpha_v2_mean, alpha_v3_mean, v3_level`.
- **Giá trị chuẩn hóa:**
  - `model` ∈ `{LR, XGB, MLP_V1, GRU_V2, GAT_V3, Fusion}`
  - `view_combination` ∈ `{"1", "2", "3", "12", "13", "23", "123"}`
  - `split_mode` ∈ `{temporal, random}`
- **Khóa duy nhất (10 cột):** `(set, model, view_combination, feature_config, split_mode, cutoff, c, seed, loss, pn_weight)`.
  - Nếu trùng khóa giữa nhiều file, **giữ bản có thời gian sửa file (`mtime`) mới nhất** và in cảnh báo.
- **Các file phụ đi kèm trong `reports/results/`:**
  - `coverage.csv`: ma trận độ phủ (`COMPLETE` / `PARTIAL` / `MISSING`) cho từng RQ1, `RQ1_fixed_eval`, RQ2, RQ3 trên A/B/C.
  - `predictions_index.csv`: chỉ mục đường dẫn tương đối các file predictions hiện có (không chép dữ liệu prediction vào `reports/`).

---

## 3. Đồng Bộ Từ Kaggle Về Máy Local

1. Trên Kaggle, đóng gói kết quả bằng:
   ```bash
   python scripts/kaggle_prepare_env.py pack --repo-dir /kaggle/working/repo --out-root /kaggle/working/outputs --zip-path /kaggle/working/kaggle_results.zip
   ```
2. Những file cần có trong gói tải về (ngoài toàn bộ `reports/{view1,view2,view3,fusion}/*.csv`):
   - **Bắt buộc cho hình `R1-2`, `R2-4`, `R3-3`, `R3-4` và bảng `T8`:**
     - Fusion: `data/processed/fusion/set_<SET>/<cutoff>/predictions.parquet` (đặc biệt `temporal_default`, `cut_2023_10_2024_01`, gồm `alpha_v1/v2/v3` và mọi `combo` / `loss` / `c`).
     - View 1 XGB / MLP (cho `R1-2`, `R1-5`): `data/processed/view1/v02/<cutoff>/set_<SET>/preds/*.csv`.
     - View 2 / View 3 (đối chiếu `T8`, `R3-4`): `data/processed/view2/**/predictions.csv`, `data/processed/view3/**/predictions.csv`, và `data/processed/view3/<tag>/set_<SET>/view3_index.csv` (kèm `view2_index.csv` cho `E6`).
3. Giải nén `kaggle_results.zip` vào thư mục gốc repo trên máy local (tuyệt đối không ghi đè `data/interim/benchmark_daas/samples_*.csv`), sau đó chạy:
   ```powershell
   .\.venv\Scripts\python.exe -m scripts.run --name results_collect --outputs reports/results/master_runs.csv -- src.analysis.collect_results
   .\.venv\Scripts\python.exe -m scripts.run --name results_tables  --outputs reports/results/tables -- src.analysis.make_tables --set A
   .\.venv\Scripts\python.exe -m scripts.run --name results_figures --outputs reports/results/figures -- src.analysis.make_figures --only eda,rq1,rq2,rq3 --set A
   ```
