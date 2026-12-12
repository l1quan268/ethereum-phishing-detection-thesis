# Bối cảnh & Đồng bộ Code Mới Nhất (09/12/2026)

> File này tổng hợp trạng thái mới nhất của dự án (View 1, View 2, Fusion, EDA 17 tháng & kế hoạch bổ sung `2a–2f`) theo giao thức thống nhất ngày **09/12/2026** (`max_epochs=200, patience=20`, `pn_weight="count"`, `View1Inputs` 55 cột không `__missing`, `StratifiedPUBatchSampler`).

---

## 1. Tổng quan các thành phần đã có trong dự án

### A. Phía Benchmark, EDA & Shared Splits (đã có trên đĩa)
* **`scripts/benchmark/eda_17months.py` & `plot_eda_17months.py`**:
  * Chạy EDA 17 tháng (`2023-03` – `2024-07`) trên cả **Set A (6.583), Set B (5.011), Set C (2.366)** qua `load_benchmark()`.
* **Phát hiện EDA & Phản biện (09/12/2026):**
  * `2023-12` (`method_overlap_ev = 0.7771`) chỉ tụt 1 tháng rồi hồi lại (`0.9538` ở `01/24`), còn `method_overlap_vocab` biến động nhẹ — nghi do vài ví gọi nhiều hợp đồng mới (cần kiểm chứng `2a, 2b`).
  * `KS(share_erc20)` đã tiệm cận `0.11` từ giữa 2023 (`0.1106` ở `06/23`) trước khi lên `0.1497` (`01/24`); `2023-03` (`n=42`) không đại diện làm mốc nền; `PSI(n_events)` trên Bộ A (`0.016–0.034`) & Bộ B (`0.036–0.067`) ở mức nhẹ/ổn định, chỉ **Bộ C (`0.164–0.293`)** trôi rõ rệt.
  * Cần chạy bổ sung EDA **`2a–2f`** (đặc biệt `2e` Adversarial Validation bằng 55 cột `no_age_rec`, và `2f` cố định Test `04–07/2024` + Val `01–03/2024` cho RQ1).
  * Báo cáo & hình ảnh: `reports/benchmark_daas/eda_17months.md`, `eda_17months_monthly.csv`, `eda_17months_cutoffs.csv`, `figures/eda_17months_{overview,cutoffs}.png`, và `note.md`.
* **`scripts/benchmark/build_shared_splits.py`**:
  * Bảo toàn SHA-256 của `samples_{A,B,C}.csv`; xuất 7 file split/set tại `data/processed/splits/set_{A,B,C}/`:
    * `random_seed0.csv`, `random_seed1.csv`, `random_seed2.csv` (chia theo `group_id`, 0 group chồng chéo).
    * 4 mốc temporal: `cut_2023_10_2024_01`, `cut_2023_11_2024_02`, `temporal_default` (`2024-01`/`2024-04`), `cut_2024_03_2024_05`.

### B. Phía View 2 (`src/view2_sequence/`) (đã có trên đĩa)
* **`v01_build_sequences.py`**: Đã thêm `--split-file`, `--split-col`, `--split-tag` để `fit_spec()` (`token_edges_log10`, `method_vocab`) **chỉ fit trên tập `train` của split được truyền vào**. Đã build sẵn cho Set A ở `temporal_default`, `cut_2023_10_2024_01`, `random_seed0` (`0,0%` chuỗi rỗng).
* **`encoder.py`**: Tách `View2SequenceEncoder` (GRU + attention pooling + `LayerNorm(64)` trả về `[B, 64]`), `View2Dataset` và `collate_fn` (căn chỉnh theo `sample_id`, trả thêm tensor `has_v2 = (mask.sum(1) > 0)`).
* **`v02_train_gru.py`**: Refactor dùng `View2SequenceEncoder`.

### C. Phía Khung Fusion (`src/fusion/`) (đã có trên đĩa, đã smoke test Set A)
* **`encoders.py`**: `View1MLPEncoder` (`no_age_rec` $\rightarrow$ `[B, 64]` qua `LayerNorm(64)`), `View2SequenceEncoder` (`[B, 64]`), và slot `View3GraphEncoder` (`[B, 64]`).
* **`model.py`**: `AttentionFusion` cài đặt $\alpha_v = \text{softmax}(q^\top \tanh(W h_v))$, $h = \sum_v \alpha_v h_v$ có `view_mask` trước `softmax`, chạy thống nhất 7 cấu hình `1, 2, 3, 12, 13, 23, 123` với cùng dung lượng mô hình; ép `view_mask[:, 1] &= has_v2` để khóa $\alpha_2 = 0$ khi `seq_len == 0`.
* **`trainer.py` & `evaluator.py`**: Hỗ trợ `pn` và `nnpu` ($\pi_U = \frac{(1-c)\pi}{1-c\pi}$), lưu metadata đầy đủ, tính `pr_auc`, `roc_auc`, `ece` (10 bins trên xác suất thô), `brier` tại cả `t_val` (tối ưu Macro-F1 trên Val) và `0.5`.
* **`train_fusion.py`**: Hỗ trợ `--split-file` (tính `make_pu_masks()` động trên split mới để tránh lỗi `NA` khi `val/test` cũ sang `train` mới), lưu `alpha_v1/v2/v3` vào `predictions.parquet` và trung bình vào `reports/fusion/fusion_*.csv`.
* **Kiểm thử & Smoke test**: `23/23` tests pass (`test_fusion.py`, `test_view2_v01.py`, `test_view2_v02.py`, `test_shared_splits.py`). Các file smoke test 2-epoch đã tách riêng vào `reports/fusion/smoke/` (`fusion_A_temporal_default.csv`, `fusion_A_random_seed0.csv`) để không lẫn kết quả chính thức. Kế hoạch **RQ1 & RQ2 sẽ chạy Fusion 123** (hiện tạm chạy trước **View 1, View 2, Fusion 12** trong lúc chờ chốt baseline cho View 3).

### D. Phía View 1 mở rộng mới trong `source_dump.txt` (của Partner View 1)
Trong `source_dump.txt` (bản mới 3,33 MB) có thêm loạt module View 1 hoàn chỉnh:
* **`src/view1_account/protocol.py`**: Bản chốt giao thức đồng bộ ngày `2026-12-07` giữa View 1 $\leftrightarrow$ View 2 $\leftrightarrow$ Fusion.
* **`src/view1_account/prior.py`**: Cài đặt 3 nguồn prior cho nnPU (`oracle_prior`, `formula_prior` dùng $\pi_U = \frac{(1-c)\pi}{1-c\pi}$, và `estimate_prior_elkan_noto` 5-fold theo `group_id`).
* **`src/view1_account/shared_split.py`**: Đọc/kiểm tra `data/processed/splits/set_<X>/random_seed<k>.csv` và đối chiếu thuật toán chia random giữa View 1 và View 2.
* **`src/view1_account/mlp.py`, `train_mlp.py`, `smoke_mlp.py`, `nnpu.py`, `train_nnpu.py`**: Pipeline train MLP-PN và MLP-nnPU hoàn chỉnh cho View 1 (dùng `MLPEncoder` 64 chiều, `stratified_batches`, resume qua `run_store.py`).
* **Các phân tích độ vững View 1**: `negative_control_v2.py`, `ps_circularity.py`, `shortcut_age.py`, `criteria_view1.py`, `stats_bootstrap.py`, `summarize_view1.py`, `report_view1.py`, cùng bộ test `tests/test_protocol_sync.py`, `test_view1_*.py`.

---

## 2. Giao thức Huấn luyện Thống nhất (Đã chốt – 09/12/2026)

1. **`PN-count` tham chiếu:** BCE không trọng số (`pos_weight = 1`), trung bình theo toàn bộ batch $n$; `balanced` chỉ dùng cho phân tích độ nhạy.
2. **View 1 đầu vào & Encoder:** `View1Inputs` dùng đúng **55 cột `no_age_rec`** (`missing_indicators = False`, fit Preprocessor chỉ trên Train); `View1MLPEncoder` (`55 → 128 → ReLU → Dropout → 64`, không `LayerNorm`).
3. **Early Stopping & nnPU:** `PR-AUC Val`, **`max_epochs = 200`, `patience = 20`** (khớp giữa `v02_train.py`, `v02_train_gru.py`, `train_fusion.py`); `nnPU` dùng `StratifiedPUBatchSampler` với $\pi_U = \frac{(1-c)\pi_{\text{full}}}{1 - c\pi_{\text{full}}}$; ngưỡng chính `t_val` tối đa Macro-F1 trên Val (báo cáo thêm `0.5`).

---

## 3. Việc cần làm tiếp theo

1. **Chạy EDA bổ sung `2a–2f`** (đặc biệt `2e` Adversarial Validation bằng 55 cột `no_age_rec` và `2f` cố định Test `04–07/2024` + Val `01–03/2024`).
2. **Tích hợp View 3** (qua `--v3-npz` hoặc thay `View3GraphEncoder` bằng GCN/GAT).
3. **Chạy full ma trận thực nghiệm RQ1–RQ3** (trước mắt là `1, 2, 12` nếu chưa có View 3) với chuẩn `max_epochs=200, patience=20`.
