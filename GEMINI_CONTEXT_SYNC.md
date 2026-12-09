# Bối cảnh & Đồng bộ Code Mới Nhất (Đọc từ Repo + `source_dump.txt` – 08/12/2026)

> File này tổng hợp toàn bộ thay đổi mới nhất trong workspace và `source_dump.txt` để Gemini (hoặc cộng tác viên) nắm nhanh trạng thái hiện tại, các module đã có, và **3 điểm cần đồng bộ giao thức** giữa **View 1** và **Fusion (`src/fusion/`)** trước khi chạy full ma trận **RQ1–RQ3**.

---

## 1. Tổng quan các thành phần đã có trong dự án

### A. Phía Benchmark, EDA & Shared Splits (đã có trên đĩa)
* **`scripts/benchmark/eda_17months.py` & `plot_eda_17months.py`**:
  * Chạy EDA 17 tháng (`2023-03` – `2024-07`) trên cả **Set A (6.583), Set B (5.011), Set C (2.366)** qua `load_benchmark()`.
  * Phát hiện 2 điểm chuyển pha: `2023-12` (`method_id` overlap tụt xuống `77,7%`, 22,3% hàm mới) và `2024-01` (đỉnh 581 mẫu, `KS(share_erc20)` nhảy lên `0,150`), kèm `PSI(n_events)` tăng ở cuối 2024 (lên tới `0,293` trên Set C).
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
* **Kiểm thử & Smoke test**: `23/23` tests pass (`test_fusion.py`, `test_view2_v01.py`, `test_view2_v02.py`, `test_shared_splits.py`). Smoke test Set A (`fixed_epochs=2`, `seed=0`): `temporal_default` (`combo=12, c=1.0, pn` $\rightarrow$ PR-AUC `0,954`, Macro-F1 `0,911`); `random_seed0` (`combo=12, c=1.0, pn` $\rightarrow$ PR-AUC `0,959`, Macro-F1 `0,926`).

### D. Phía View 1 mở rộng mới trong `source_dump.txt` (của Partner View 1)
Trong `source_dump.txt` (bản mới 3,33 MB) có thêm loạt module View 1 hoàn chỉnh:
* **`src/view1_account/protocol.py`**: Bản chốt giao thức đồng bộ ngày `2026-12-07` giữa View 1 $\leftrightarrow$ View 2 $\leftrightarrow$ Fusion.
* **`src/view1_account/prior.py`**: Cài đặt 3 nguồn prior cho nnPU (`oracle_prior`, `formula_prior` dùng $\pi_U = \frac{(1-c)\pi}{1-c\pi}$, và `estimate_prior_elkan_noto` 5-fold theo `group_id`).
* **`src/view1_account/shared_split.py`**: Đọc/kiểm tra `data/processed/splits/set_<X>/random_seed<k>.csv` và đối chiếu thuật toán chia random giữa View 1 và View 2.
* **`src/view1_account/mlp.py`, `train_mlp.py`, `smoke_mlp.py`, `nnpu.py`, `train_nnpu.py`**: Pipeline train MLP-PN và MLP-nnPU hoàn chỉnh cho View 1 (dùng `MLPEncoder` 64 chiều, `stratified_batches`, resume qua `run_store.py`).
* **Các phân tích độ vững View 1**: `negative_control_v2.py`, `ps_circularity.py`, `shortcut_age.py`, `criteria_view1.py`, `stats_bootstrap.py`, `summarize_view1.py`, `report_view1.py`, cùng bộ test `tests/test_protocol_sync.py`, `test_view1_*.py`.

---

## 2. Phát hiện quan trọng: 3 điểm cần đồng bộ giữa `src/view1_account/protocol.py` và `src/fusion/`

Khi đối chiếu `src/view1_account/protocol.py` (trong `source_dump.txt`) với `src/fusion/` hiện tại, có **3 điểm lệch** cần thống nhất/sửa trước khi chạy full thí nghiệm RQ1–RQ3:

1. **Định nghĩa `PN` loss (`PN-count` vs `balanced`):**
   * `protocol.py` (và Đề xuất thống nhất RQ2) chốt **`PN-count`** là chuẩn tham chiếu: BCE **không trọng số** (`pos_weight = 1`), trung bình trên toàn bộ batch $n$:
     $$\mathcal{L}_{\text{PN-count}} = \frac{1}{n}\left[\sum_{s=1}\text{softplus}(-z) + \sum_{s=0}\text{softplus}(z)\right]$$
   * Hiện tại `src/fusion/trainer.py` (và `v02_train_gru.py`) cho nhánh `pn` đang tính `mean_P softplus(-z) + mean_U softplus(z)`, tương đương **`balanced`** (`pos_weight = n_U / n_L`), không phải `PN-count`.
   * **Cần làm:** Cập nhật `pu_loss()` trong `src/fusion/trainer.py` để `pn` dùng `F.binary_cross_entropy_with_logits(z, s.float())` (`PN-count`), và tách `pn_balanced` thành chế độ phụ (sensitivity).

2. **Cột chỉ báo thiếu (`__missing`) ở View 1 `Preprocessor`:**
   * `protocol.py` chốt cấu hình chính View 1 là **`no_age_rec` đúng `55` đặc trưng, `missing_indicators = False`** (không thêm cột `__missing`).
   * Hiện tại `src/fusion/train_fusion.py` gọi `Preprocessor(..., mode="linear")` mặc định vẫn tự sinh thêm cột `__missing` nếu cột có `NaN > 5%`.
   * **Cần làm:** Đồng bộ `train_fusion.py` tắt `missing_indicators` (hoặc dùng đúng tùy chọn giống `train_mlp.py`) để đầu vào View 1 là đúng 55 cột chuẩn.

3. **Cấu hình Early Stopping & đồng bộ `MLPEncoder` / `stratified_batches`:**
   * `protocol.py` chốt Early Stopping: `PR-AUC Val`, `patience = 20`, `max_epochs = 200`, `restore_best = True` (`> best + 1e-12`).
   * `src/fusion/trainer.py` hiện đang đặt mặc định `max_epochs = 30`, `patience = 5`. Nên đồng bộ tham số hoặc cho phép cấu hình khớp `protocol.py`, đồng thời cân nhắc dùng `stratified_batches` (từ `nnpu.py`) để mọi mini-batch trong `nnPU` luôn có ít nhất 1 mẫu `L`.

---

## 3. Việc cần làm tiếp theo

1. **Merge code View 1 mới** (từ nhánh partner / `source_dump.txt`) vào nhánh làm việc chính để có `protocol.py`, `prior.py`, `shared_split.py`, `mlp.py`, `nnpu.py` trên đĩa.
2. **Đồng bộ 3 điểm ở Mục 2** trong `src/fusion/` (`PN-count`, `missing_indicators=False`, `EarlyStopping` / `stratified_batches`).
3. **Tích hợp View 3** (qua `--v3-npz` hoặc thay `View3GraphEncoder` bằng GCN/GAT).
4. **Chạy full ma trận thực nghiệm RQ1–RQ3** (ước tính sau khi có Fusion 123: ~69–87 lần chạy Fusion + 34 lần chạy baseline LR/XGB).
