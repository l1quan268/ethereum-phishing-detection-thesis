# Worklog 09/12 – 10/12/2026

> **Phạm vi:** Đồng bộ giao thức thực nghiệm, EDA bổ sung `2a–2f`, tích hợp View 3 (`src/view3_egograph/`) vào `src/fusion/`, chạy hoàn chỉnh Task 4 trên CPU (View 1 MLP, View 2 GRU, Fusion 12 cho A/B/C), và chuẩn bị chạy trên Kaggle GPU.

---

## 1. Các Đầu Việc Đã Hoàn Thành

### 1.1. Đồng bộ giao thức & dọn dữ liệu smoke test (09/12)
- Rà soát và thống nhất toàn bộ `v02_train.py`, `v02_train_gru.py`, `train_fusion.py`:
  - `max_epochs=200`, `patience=20` (chọn theo PR-AUC Val).
  - `pn_weight="count"` (BCE không trọng số), `nnPU` dùng `StratifiedPUBatchSampler` và $\pi_U = \frac{(1-c)\pi_{\text{full}}}{1 - c\pi_{\text{full}}}$.
  - Ngưỡng `t_val` tối ưu Macro-F1 trên Val (bằng nhau giữ gần `0.5`), kèm báo cáo tại `0.5` và ECE 10-bin trên xác suất thô.
  - View 1 dùng đúng 55 cột `no_age_rec` qua `View1Inputs` (fit chỉ trên Train, không cột `__missing`).
- Tách các file smoke test `epochs_run=2` cũ sang `reports/fusion/smoke/` để CSV chính thức sạch hoàn toàn.
- Đồng bộ các file tài liệu (`PROGRESS.md`, `PROGRESS_vi.md`, `PROTOCOL_SYNC.md`, `note.md`, `GEMINI_CONTEXT_SYNC.md`).

### 1.2. EDA bổ sung `2a–2f` & 4 split `fixed_eval_*`
- Viết `src/eda/eda_followups.py` chạy trên cả 3 bộ A, B, C xuất bảng thống kê vào `reports/eda/` (tỷ lệ họ DaaS theo tháng `2a`, `method_id` overlap sau khi loại top 1% ví nhiều sự kiện `2b`, cửa sổ tham chiếu trượt `2c`, drift riêng trên tập P `2d`, và Adversarial Validation chỉ dùng 55 cột `no_age_rec` `2e`).
- Viết `scripts/benchmark/build_fixed_eval_splits.py` tạo 4 split mới cố định `Val = 03–04/2024` và `Test = 05–07/2024` (`fixed_eval_train_12m_full`, `fixed_eval_train_6m_recent`, `fixed_eval_train_4m_recent`, `fixed_eval_train_4m_early`) cho cả 3 bộ A, B, C, đánh dấu `drop` cho mẫu ngoài cửa sổ Train (và cập nhật kiểm tra hợp lệ nhãn `drop` trong `v02_train.py` & `v02_train_gru.py`).

### 1.3. View 3 Ego-Graph (`src/view3_egograph/`) & Nối End-to-End vào Fusion (`src/fusion/`)
- Hoàn thiện module **View 3** (`src/view3_egograph/`):
  - `common.py`, `neighbor_store.py`, `v00_list_neighbors.py`, `v00_collect_neighbors.py`, `v01_build_graphs.py`, `dataset.py`, `encoder.py`, `v02_train_gat.py`.
  - Đồ thị 1-hop mức B với `K=64` đối tác gần `t*` nhất, 3 kênh (gửi / nhận / tất cả, có cạnh hai chiều & cạnh giữa các đối tác mức B), 2 lớp GATv2-style edge attention, đầu ra `h3 ∈ ℝ⁶⁴` qua `LayerNorm(64)`.
  - Quy tắc chống rò rỉ: lọc `ts < t*` của ví tâm, bỏ mọi giao dịch có ví tâm tham gia trong lịch sử đối tác (bảo vệ bộ B khỏi rò rỉ PS), và `View3GraphStore.fit_scaler(train_ids)` chỉ fit trên Train.
  - Kiểm thử `tests/test_view3_egograph.py`: **12/12 passed**.
- Nối dây `View3GraphEncoder` trực tiếp vào `src/fusion/` (`encoders.py`, `dataset.py`, `model.py`, `train_fusion.py`):
  - Hỗ trợ train **end-to-end** cho cả 7 tổ hợp (`1, 2, 3, 12, 13, 23, 123`) với đồ thị View 3 (`--v3-graphs` / `--v3-tag B_k64`) đồng thời giữ tương thích `--v3-npz` (`View3EmbeddingEncoder`).
  - Khóa `alpha_v3 = 0` qua `view_mask` khi `has_v3 == False`.
  - Kiểm thử `tests/test_fusion.py`, `tests/test_fusion_sync.py`, `tests/test_view3_egograph.py`: **35/35 passed**.

### 1.4. Thực nghiệm Task 4 trên CPU (View 1 MLP, View 2 GRU, Fusion `1,2,12`)
- Đã build đủ `view2_sequences.npz` cho tất cả split trên A, B, C (`0.0%` chuỗi rỗng).
- Đã chạy chính thức (`max_epochs=200`, `patience=20`) View 1 (`--models mlp`), View 2 (`gru`), và Fusion (`--combos 1,2,12`) trên `temporal_default` (`c=1.0,0.5,0.25`, `pn` & `nnpu`), `random_seed0/1/2` (`c=1.0`, `pn`), và 4 split `fixed_eval_*` (`c=1.0`, `pn`) cho cả **A, B, C**.
- Audit toàn bộ CSV chính thức xác nhận `0` dòng có `epochs_run=2` hay `best_epoch <= 2`; đã đóng gói vào `reports/task4_results.zip` (`76` files).
- **Hạn chế môi trường local khi chạy CPU:** chưa có GPU CUDA và `.venv` chưa cài `xgboost` (nên View 1 mới chạy `--models mlp`), và chưa chạy View 3 thật (cần thu dữ liệu đối tác Etherscan + GPU).

### 1.5. Chuẩn bị chạy trên Kaggle GPU (T4/P100, Linux) (10/12)
- Thêm `--device auto|cpu|cuda` (mặc định `auto`) và `--out-dir` ghi ra ngoài `/kaggle/input` cho `src/fusion/trainer.py`, `src/fusion/train_fusion.py`, `src/view2_sequence/v02_train_gru.py`, `src/view3_egograph/v02_train_gat.py`.
- Viết `scripts/kaggle_prepare_env.py` (`setup` symlink dữ liệu từ `/kaggle/input` & `pack` nén `kaggle_results.zip` khớp cấu trúc `src/analysis/`) và `docs/EXPERIMENTS_RUNBOOK_VI.md`.
- Viết `tests/test_kaggle_and_device.py` và chạy xác nhận **52/52 passed** cho toàn bộ cụm kiểm thử Kaggle, Device, Fusion và View 2/3.
