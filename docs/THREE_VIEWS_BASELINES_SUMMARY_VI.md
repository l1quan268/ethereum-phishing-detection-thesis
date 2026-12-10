# Tóm Tắt Baseline & Encoder Của Cả 3 View và Fusion

> **Cập nhật:** 2026-12-10  
> **Phạm vi:** Tổng hợp kiến trúc, đầu vào, vai trò (Baseline đối chiếu vs Nhánh Encoder trong Fusion), giao thức huấn luyện và kết quả hiện có của **View 1, View 2, View 3** và **Fusion** trên benchmark DaaS.

---

## 1. Bảng Đối Chiếu Nhanh 3 View & Fusion

| Thành phần | Thư mục code | Đầu vào | Baseline / Mô hình độc lập (đối chiếu RQ1/RQ2) | Nhánh Encoder trong Fusion ($h_v \in \mathbb{R}^{64}$) | Hỗ trợ `nnPU` |
|---|---|---|---|---|---|
| **View 1** | `src/view1_account/` | 55 đặc trưng tổng hợp cấp ví (`no_age_rec`) | **XGBoost** (*baseline bảng chính*), **LR** (*baseline phụ*), **MLP** (`PN`/`nnPU`) | **MLP** (`View1MLPEncoder`, không `LayerNorm`) | **MLP** |
| **View 2** | `src/view2_sequence/` | Chuỗi giao dịch trước $t^*$ (8 token rời rạc/bước) | **GRU + Attention Pooling** (`GRU_V2`, lấy từ `Fusion combo 2`) | **GRU + Attention Pooling** (`View2SequenceEncoder` + `LayerNorm(64)`) | Có |
| **View 3** | `src/view3_egograph/` | Ego-graph 1-hop mức B ($K=64$ đối tác, 3 kênh) | **GAT Edge-Attention** (`GAT_V3`) | **GAT Edge-Attention** (`View3GraphEncoder` + `LayerNorm(64)`) | Có |
| **Fusion** | `src/fusion/` | Gộp `[h1, h2, h3]` theo 7 tổ hợp `1..123` | `AttentionFusion` ($\alpha_v = \text{softmax}(q^\top \tanh(W h_v))$) + MLP head | Dùng chung encoder thật của 3 View | Có |

---

## 2. Chi Tiết Từng View & Lý Do Thiết Kế

### 2.1. View 1 — Đặc trưng cấp tài khoản (`src/view1_account/`)
- **Dữ liệu đầu vào:** 55 cột thuộc cấu hình chính `no_age_rec` trong `src/view1_account/spec.py` (loại bỏ các cột tuổi/độ gần thời điểm để tránh đường tắt "ví mới"). `Preprocessor` chỉ được fit trên tập **Train** của từng split/cutoff.
- **Hai nhóm mô hình với 2 vai trò rõ ràng:**
  1. **XGBoost & LR (`v02_train.py`, `reports/view1/baselines/results.csv`) — Baselines dạng bảng:**
     - **XGBoost (`mode="tree"`, giữ nguyên `NaN`, không chuẩn hóa) — Baseline dạng bảng chính:** baseline mạnh thường dùng cho dữ liệu bảng [Grinsztajn et al., NeurIPS 2022], dùng làm đối thủ chính để so sánh với Fusion đề xuất trong **RQ1** và **RQ2** (cố định `subsample=1.0, colsample_bytree=1.0` nên tất định trên cùng một split).
     - **LR (Logistic Regression) — Baseline tuyến tính phụ:** mô hình tuyến tính đơn giản (`55 -> 1`), dùng làm mốc tham chiếu cơ sở.
  2. **MLP (`View1MLPEncoder` trong `src/view1_account/encoder.py`) — Nhánh View 1 bên trong Fusion & `nnPU`:**
     - Kiến trúc: `55 -> Linear(55, 128) -> ReLU -> Dropout -> Linear(128, 64) = h1` (không `LayerNorm`; `View1Inputs` không thêm cột `__missing`).
     - **Lý do dùng MLP thay cho LR/XGB trong Fusion:** XGBoost không lan truyền ngược được cùng PyTorch và LR/XGB không xuất vector nhúng 64 chiều để ghép end-to-end với GRU (View 2) và GAT (View 3); MLP cũng tối ưu trực tiếp hàm mất mát `nnPU` theo mini-batch.

### 2.2. View 2 — Chuỗi giao dịch theo thời gian (`src/view2_sequence/`)
- **Dữ liệu đầu vào:** Chuỗi sự kiện trước $t^*$ gộp 3 nguồn `normal + internal + erc20` (`v01_build_sequences.py`), mỗi bước biểu diễn bằng 8 token rời rạc (`dir, src, amt, cnt, dt, newcp, err, method`). `vocab` và `quantiles` (`token_edges_log10`) chỉ fit trên **Train** của từng `--split-file`.
- **Kiến trúc duy nhất (`View2SequenceEncoder` trong `src/view2_sequence/encoder.py`):**
  - Cộng embedding của 8 token + positional embedding $\to$ **GRU 1 chiều (`emb=32 -> hidden=64`)** $\to$ **Attention Pooling có mask** $\to$ **`LayerNorm(64) = h2`**.
  - Trả thêm cờ `has_v2 = (mask.sum(1) > 0)` để `AttentionFusion` khóa $\alpha_2 = 0$ cho ví có chuỗi rỗng.
  - Dùng chung một encoder cho cả nhánh View 2 trong Fusion lẫn mô hình đơn `GRU_V2`. Để đồng bộ hoàn toàn giao thức (`PN-count`, `random_seed*.csv`, `StratifiedPUBatchSampler`, `prior_mode="formula"`, `max_epochs=200/patience=20`, tie-break `> best + 1e-12`), hàng **`GRU_V2`** trong các bảng `T2`/`T4` của `src/analysis/` được lấy từ kết quả **`Fusion` tổ hợp `2`** (`train_fusion.py --combos 2`), thay cho số cũ từ `v02_train_gru.py` (`PN-balanced`, shuffle batch).

### 2.3. View 3 — Đồ thị Ego-Graph 1-hop (`src/view3_egograph/`)
- **Dữ liệu đầu vào:** Đồ thị ego-graph 1-hop mức B (`v01_build_graphs.py`), giữ tối đa $K=64$ đối tác gần $t^*$ nhất; 3 kênh cạnh (`0: gửi`, `1: nhận`, `2: tất cả` kèm cạnh giữa các đối tác mức B), 14 đặc trưng nút + 12 đặc trưng cạnh (+ cột `rev` khi dựng cạnh 2 chiều).
  - Chống rò rỉ: cắt `ts < t*` của ví tâm, loại bỏ mọi giao dịch có ví tâm tham gia trong lịch sử đối tác (bảo vệ bộ B), và `View3GraphStore.fit_scaler(train_ids)` chỉ fit trên Train.
- **Kiến trúc duy nhất (`View3GraphEncoder` trong `src/view3_egograph/encoder.py`):**
  - Mỗi kênh chạy 2 lớp attention có đặc trưng cạnh (kiểu GATv2, gộp `max` theo ý tưởng TGAT-MPGCN) $\to$ đọc ra `[h_center || max_pool]` cho cả 3 kênh $\to$ `Linear` $\to$ **`LayerNorm(64) = h3`**.
  - Trả thêm cờ `has_v3 = (n_neighbors > 0)` để `AttentionFusion` khóa $\alpha_3 = 0$ khi ví không có đối tác.
  - Dùng chung cho cả chạy độc lập (`v02_train_gat.py`, `GAT_V3`) lẫn nhánh View 3 trong Fusion (`--v3-graphs` / `--v3-tag B_k64`).

### 2.4. Fusion 123 (`src/fusion/`)
- **Kiến trúc hợp nhất (`model.py`):**
  - Chiếu $h_1, h_2, h_3 \in \mathbb{R}^{64}$ qua `AttentionFusion`: $\alpha_v = \text{softmax}(q^\top \tanh(W h_v))$ có `view_mask` trước `softmax` để chạy đồng nhất cả **7 tổ hợp ablation (`1, 2, 3, 12, 13, 23, 123`)** với cùng dung lượng mô hình $\to$ classifier head `Linear(64, 64) -> ReLU -> Dropout -> Linear(64, 1)`.

---

## 3. Giao Thức Huấn Luyện Thống Nhất

- **Dừng sớm & Epoch:** `max_epochs = 200`, `patience = 20` (chọn checkpoint theo `PR-AUC` trên Val; Fusion/View 1/View 3 dùng tie-break `ap > best + 1e-12`).
- **Hàm mất mát (RQ2):**
  - `pn`: BCE không trọng số (`pn_weight = "count"`).
  - `nnpu` (Kiryo et al., 2017): batch phân tầng L/U (`StratifiedPUBatchSampler`), $\pi_U = \frac{(1-c)\pi_{\text{full}}}{1 - c\pi_{\text{full}}}$.
  - *(Lưu ý: `GRU_V2` dùng trong `T2/T4` lấy từ `Fusion` combo `2` nên tuân thủ đúng 100% `PN-count`, `StratifiedPUBatchSampler`, `formula` và `random_seed*.csv`.)*
- **Ngưỡng & Chỉ số:** Chính: `PR-AUC`; phụ: `ROC-AUC`, `Macro-F1`, `F1_P`, `Recall_P`, `Precision_P`, `ECE` (10 bins trên xác suất thô), `Brier` tại 2 ngưỡng `t_val` (tối ưu Macro-F1 trên Val) và `0.5`.
- **Seed & Bộ dữ liệu:** `seeds = 0, 1, 2`. Bộ **A** là bộ chính; **B** (bỏ giao dịch PS) và **C** (cắt trước `evidence_time`) để kiểm tra độ vững.

---

## 4. Ảnh Chụp Nhanh Kết Quả Hiện Có Trên Bộ A (`2026-12-10`)

*(Trích từ `reports/results/tables/` sau khi chạy `collect_results` & `make_tables` — hiện chưa có `GAT_V3` và `Fusion 123` đầy đủ trên dữ liệu thật.)*

### 4.1. RQ1 — `PR-AUC` trên `temporal_default` vs `Random (3 splits)` (`T2_rq1_pr_auc_set_A.csv`)
| Mô hình | `temporal_default` | `Random (3 splits)` | `n` | Ghi chú |
|---|---:|---:|---|---|
| **XGB** (*baseline chính*) | `0.969` | `0.971 ± 0.002` | `1, 3` | Từ `baselines/results.csv` |
| **LR** (*baseline phụ*) | `0.941` | `0.956 ± 0.005` | `1, 3` | Từ `baselines/results.csv` |
| **MLP_V1** | `0.966 ± 0.003` | `0.974 ± 0.002` | `3` | Đã chạy chính thức CPU |
| **GRU_V2** | `0.958 ± 0.001` | `0.968 ± 0.002` | `3` | Lấy từ `Fusion combo 2` (đúng giao thức) |
| **GAT_V3** | `—` | `—` | `0` | Chờ thu dữ liệu đối tác + Kaggle GPU |
| **Fusion 12 (no V3)** | `0.965 ± 0.005` | `0.978 ± 0.002` | `3` | Bản tạm 2 view trên CPU |
| **Fusion 123** | `—` | `—` | `0` | Chờ View 3 + Kaggle GPU |

### 4.2. RQ2 — `PR-AUC` trên `temporal_default` theo tỷ lệ nhãn `c` (`T4_rq2_pr_auc_set_A.csv`)
| Mô hình | Loss | `c = 1.00` | `c = 0.50` | `c = 0.25` |
|---|---|---:|---:|---:|
| **XGB** (*baseline chính*) | PN | `0.969` | `0.946 ± 0.005` | `0.919 ± 0.015` |
| **LR** (*baseline phụ*) | PN | `0.941` | `0.928 ± 0.008` | `0.921 ± 0.019` |
| **MLP_V1** | PN / nnPU | `0.966 ± 0.003` | `0.958 ± 0.008` / `0.955 ± 0.009` | `0.959 ± 0.006` / `0.951 ± 0.013` |
| **GRU_V2** (`Fusion combo 2`) | PN / nnPU | `0.958 ± 0.001` | `0.933 ± 0.013` / `0.935 ± 0.013` | `0.910 ± 0.028` / `0.914 ± 0.017` |
| **Fusion 12 (no V3)** | PN / nnPU | `0.965 ± 0.005` | `0.956 ± 0.008` / `0.952 ± 0.010` | `0.957 ± 0.005` / `0.947 ± 0.012` |

### 4.3. RQ3 — Ablation hiện có trên `temporal_default`, `c = 1.0`, `PN` (`T7_rq3_ablation_set_A.csv`)
- Combo `1` (`MLP_V1` trong Fusion): PR-AUC `0.961 ± 0.003`, ROC-AUC `0.980 ± 0.001`, Macro-F1 `0.922 ± 0.004`, ECE `0.032 ± 0.001`.
- Combo `2` (`GRU_V2` trong Fusion): PR-AUC `0.958 ± 0.001`, ROC-AUC `0.975 ± 0.001`, Macro-F1 `0.907 ± 0.003`, ECE `0.039 ± 0.005`.
- Combo `12` (`drop V3`): PR-AUC `0.965 ± 0.005`, ROC-AUC `0.982 ± 0.001`, Macro-F1 `0.927 ± 0.004`, ECE `0.030 ± 0.007`.
- Các tổ hợp `3, 13, 23, 123`: đang chờ View 3 (`—`).

---

## 5. Lệnh Chạy Đại Diện Từng View (Local / Kaggle GPU)

```bash
# View 1 (XGB + MLP)
python -m src.view1_account.v02_train --set A --split temporal_default --models xgb,mlp --device auto

# View 2 (GRU)
python -m src.view2_sequence.v02_train_gru --set A --split temporal --device auto

# View 3 (GAT 1-hop, muc B, K=64)
python -m src.view3_egograph.v02_train_gat --set A --split-file data/processed/splits/set_A/temporal_default.csv --cutoff temporal_default --device auto

# Fusion (7 to hop ablation RQ3; doi --combos 123 cho RQ1/RQ2)
python -m src.fusion.train_fusion --set A --combos 1,2,3,12,13,23,123 --split-file data/processed/splits/set_A/temporal_default.csv --split-mode temporal --cutoff temporal_default --device auto
```

Xem ma trận lệnh đầy đủ (kể cả kịch bản Kaggle `/kaggle/working/outputs` và bước gom bảng/vẽ hình `src/analysis/`) tại [EXPERIMENTS_RUNBOOK_VI.md](EXPERIMENTS_RUNBOOK_VI.md) và [RESULTS_LAYOUT.md](RESULTS_LAYOUT.md).
