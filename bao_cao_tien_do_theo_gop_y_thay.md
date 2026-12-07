# Báo Cáo Tiến Độ Thực Hiện Theo Góp Ý Giảng Viên Hướng Dẫn

**Đề tài:** Learning Unified Graph Representations for Ethereum Phishing Detection under Incomplete Labels and Temporal Shifts  
**Cập nhật:** 07/12/2026  
**Mục đích:** Ghi nhận các hạng mục đã hoàn thành và các phần còn lại cần triển khai sau buổi báo cáo tiến độ ngày 05/12/2026, làm cơ sở đối chiếu khi merge code View 1 – View 2 – View 3.

## 1. Tổng hợp theo từng góp ý của thầy

| Hạng mục góp ý | Trạng thái | Tóm tắt đã làm | Phần chưa thực hiện |
|---|---|---|---|
| **1. Đưa mô hình đề xuất (Fusion 123) vào trực tiếp RQ1, RQ2 & ablation RQ3** | Đang triển khai (xong khung Fusion + View 1 & 2) | Dựng xong `src/fusion/` hỗ trợ đủ 7 cấu hình `1, 2, 3, 12, 13, 23, 123` với cùng `AttentionFusion` và head; tách `View2SequenceEncoder`; pass `23/23` tests; smoke test Set A (`1, 2, 12`) | Ghép **View 3 (`h3`)**; partner View 1 xác nhận Mục 8 trong đề xuất thống nhất & merge code; chạy full 7 cấu hình RQ3 |
| **2. EDA 17 tháng để chọn nhiều mốc temporal có cơ sở (RQ1)** | Đã xong phần EDA & sinh split; chưa chạy full train | EDA 17 tháng (`2023-03` – `2024-07`); chốt 4 mốc temporal cutoff + 3 file `random_seed0/1/2.csv` dùng chung; `v01_build_sequences.py` và `train_fusion.py` nhận `--split-file` không leakage | Đồng bộ `train_baselines.py` (View 1 LR/XGB) đọc chung `data/processed/splits/`; chạy full 4 mốc temporal × 3 random seeds |
| **3. Đánh giá PU Learning (RQ2: PN vs. nnPU) & Hiệu chuẩn** | Đã xong code & smoke test | Cài `PUTrainer` (`pn`, `nnpu` với $\pi_U = \frac{(1-c)\pi}{1-c\pi}$), sửa lỗi `pu_masks` theo `--split-file`; `Evaluator` tính `PR-AUC`, `ROC-AUC`, `Macro-F1`, `Recall`, `ECE` (10 bins), `Brier` tại `t_val` & `0.5` | Chạy full RQ2 (`c = 1.0, 0.5, 0.25`, `seeds 0,1,2`) cho Fusion 123; cài đặt protocol phụ **Val-PU** (ngưỡng Lee–Liu) |
| **4. Sơ đồ kiến trúc hệ thống (Hình 4) & lý giải baseline LR/XGB** | Đã xong sơ đồ; chưa cập nhật chữ đề cương | Đã vẽ lại sơ đồ kiến trúc hệ thống theo dạng thực thể – kết nối – luồng dữ liệu (`Multi-view fusion detector` end-to-end) | Bổ sung đoạn giải thích lý do chọn `LR` và `XGB` làm baseline vào tài liệu đề cương/báo cáo |

## 2. Chi tiết những việc đã thực hiện

### 2.1. Thống nhất lại câu hỏi nghiên cứu (RQ1–RQ3)
- Soạn thảo tài liệu `De_xuat_thong_nhat_RQ1_RQ2_RQ3_Fusion123.md` đặt **Fusion 123** làm mô hình trung tâm cho cả RQ1 và RQ2, đồng thời chuẩn hóa ma trận ablation 7 cấu hình (`1, 2, 3, 12, 13, 23, 123`) cho RQ3.
- Thống nhất chỉ số chính (`PR-AUC` trên Test) và bộ chỉ số phụ (`ROC-AUC`, `Macro-F1`, `Recall`, `ECE` 10 bins trên xác suất thô, `Brier`) tại cả 2 ngưỡng `t_val` (tối ưu Macro-F1 trên Val) và `0.5`.

### 2.2. EDA 17 tháng và bộ Split dùng chung (`RQ1`)
- Viết và chạy `scripts/benchmark/eda_17months.py` (kết quả tại `reports/benchmark_daas/eda_17months_monthly.csv`, `eda_17months_cutoffs.csv` và `eda_17months.md`) trên 17 tháng dữ liệu (`2023-03` – `2024-07`):
  - Phát hiện điểm gãy từ vựng `method_id` vào `2023-12` (chồng lấn tụt xuống `77,7%`, tức `22,3%` hàm mới).
  - Phát hiện dịch chuyển tỷ trọng ERC-20 từ `2024-01` (`KS(share_erc20) = 0,1497`) và `PSI(n_events)` tăng về cuối `2024-04` – `2024-07` (`0,164–0,293` trên Bộ C).
- Tạo `scripts/benchmark/build_shared_splits.py` sinh bộ split dùng chung tại `data/processed/splits/set_<X>/` (giữ nguyên SHA-256 của `samples_{A,B,C}.csv`):
  - **4 mốc temporal:** `cut_2023_10_2024_01`, `cut_2023_11_2024_02`, `temporal_default` (`2024-01`/`2024-04`), `cut_2024_03_2024_05`.
  - **3 file random:** `random_seed0.csv`, `random_seed1.csv`, `random_seed2.csv` chia theo `group_id`.
- Cập nhật `src/view2_sequence/v01_build_sequences.py` hỗ trợ `--split-file` và `--split-col`, đảm bảo `fit_spec()` (`token_edges_log10`, `method_vocab`) chỉ fit trên tập `train` sau khi override.

### 2.3. Tái cấu trúc View 2 và xây dựng khung Fusion (`src/fusion/`)
- **View 2 (`src/view2_sequence/encoder.py`, `v02_train_gru.py`):**
  - Tách `View2SequenceEncoder(nn.Module)` (không chứa head) trả về $h_2 \in \mathbb{R}^{B \times 64}$ qua `LayerNorm(64)`.
  - Xây dựng `View2Dataset` và `collate_fn` căn chỉnh đúng theo `sample_id`, cắt động độ dài batch và trả về cờ `has_v2 = (mask.sum(1) > 0)`.
- **Khung Fusion (`src/fusion/`):**
  - `encoders.py`: `View1MLPEncoder` (bọc `Preprocessor` cấu hình `no_age_rec`, fit riêng trên Train từng split), `View2SequenceEncoder`, và slot `View3GraphEncoder` ($h_3 \in \mathbb{R}^{B \times 64}$).
  - `model.py`: `AttentionFusion` ($\alpha_v = \text{softmax}(q^\top \tanh(W h_v))$) có `view_mask` trước `softmax` (ép $\alpha_2 = 0$ khi `has_v2 == False` ngay cả khi `LayerNorm.bias != 0`) và `FusionClassifier` giữ nguyên dung lượng mô hình cho cả 7 cấu hình RQ3.
  - `trainer.py` & `evaluator.py`: cài `PN-count` và `nnPU` ($\pi_U = \frac{(1-c)\pi}{1-c\pi}$), ghi nhận đầy đủ metadata (`prior_mode`, `prior_value`, `prior_source`, `best_epoch`, `nnpu_back_steps`, `cutoff`, `view_combination`).
  - `train_fusion.py`: căn chỉnh `MultiViewDataset` theo `sample_id`, tự động gọi `make_pu_masks()` theo đúng tập `train` của `--split-file` (tránh lệch `pu_masks.csv` gốc), lưu `alpha_v1/v2/v3` vào `predictions.parquet` và `fusion_<SET>_<CUTOFF>.csv`.
- **Kiểm thử & Smoke test:**
  - `23/23` unit tests pass (`test_fusion.py`, `test_view2_v01.py`, `test_view2_v02.py`, `test_shared_splits.py`).
  - Smoke test thành công trên Bộ A (`temporal_default` với `combos 1, 2, 12`, `c = 1.0, 0.5`, `pn` & `nnpu`; và `random_seed0` với `combo 12`, `c = 1.0`).

## 3. Những việc chưa thực hiện (Kế hoạch tiếp theo)

### 3.1. Phối hợp & Merge với View 1
- Chốt 7 điểm thống nhất ở Mục 8 trong `De_xuat_thong_nhat_RQ1_RQ2_RQ3_Fusion123.md` với partner.
- Cập nhật `src/view1_account/train_baselines.py` để khi chạy `LR` và `XGB` đối chiếu RQ1 sẽ đọc chung file split từ `data/processed/splits/set_<X>/` thay vì tự chia ngẫu nhiên nội bộ.

### 3.2. Xây dựng và tích hợp View 3 (`Ego-graph`)
- Xây pipeline trích xuất 1-hop ego-graph (cắt theo `timestamp < t*`, bỏ giao dịch profit-sharing ở Bộ B) và encoder `GCN` / `GAT` trả về $h_3 \in \mathbb{R}^{B \times 64}$ qua `LayerNorm(64)`.
- Kết nối View 3 vào `View3GraphEncoder` (hoặc truyền qua `--v3-npz` để kiểm thử nhanh trước khi ghép end-to-end).

### 3.3. Chạy thực nghiệm chính thức (Full Runs) & Phân tích phụ
- Chạy `v01_build_sequences.py` cho đầy đủ các kịch bản temporal/random trên Bộ A, B, C.
- Chạy `src/fusion/train_fusion.py` với cấu hình hội tụ đầy đủ (bỏ `--fixed-epochs 2`, dùng `--max-epochs 30 --patience 5`, `seeds 0,1,2`):
  - **RQ1:** Fusion 123 trên 4 mốc temporal và 3 random splits (+ đối chiếu `LR`, `XGB`).
  - **RQ2:** Fusion 123 với `pn` và `nnpu` tại `c = 1.0, 0.5, 0.25`.
  - **RQ3:** Đủ 7 cấu hình `1, 2, 3, 12, 13, 23, 123` trên Bộ A (chính) và kiểm tra độ vững trên Bộ B, Bộ C.
- Triển khai thí nghiệm phụ **Val-PU** (dùng ngưỡng Lee–Liu không cần `y_true` trên Val, tách riêng bảng báo cáo).
- Cập nhật phần văn bản đề cương/báo cáo (lý do chọn `LR` và `XGB` baselines, bảng số liệu & biểu đồ phân tích trọng số $\alpha$).
