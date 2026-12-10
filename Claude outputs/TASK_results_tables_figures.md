# TASK cho Claude Code: lưu kết quả, sinh bảng số liệu và biểu đồ (EDA + RQ1–RQ3)

> **Repo:** `ethereum-phishing-detection-thesis` (nhánh hiện tại).
> **Mục tiêu:** trước khi đưa code lên Kaggle, chuẩn hóa **nơi lưu số liệu** của mọi lần chạy, và viết code **sinh bảng** + **vẽ biểu đồ** cho EDA dataset và 3 RQ. Code phải chạy được cả ở máy local lẫn trên Kaggle, và chạy lại được sau khi tải `reports/` từ Kaggle về.
> **Không được:** bịa số liệu, sinh dữ liệu giả để "lấp" biểu đồ, sửa `samples_{A,B,C}.csv`, đọc `.env`, ghi vào `data/raw/` hay `data/interim/`, commit dữ liệu.

---

## 0. Bối cảnh (đọc trước khi code)

- Đọc: `README.md`, `PROGRESS.md`, `De_xuat_thong_nhat_RQ1_RQ2_RQ3_Fusion123.md` (giao thức RQ), `reports/benchmark_daas/eda_17months.md`, `docs/VIEW3_BASELINE_VI.md`, `src/view3_egograph/README.md`.
- Các RQ:
  - **RQ1:** Fusion 123 duy trì hiệu năng thế nào qua 4 kịch bản temporal (`cut_2023_10_2024_01`, `cut_2023_11_2024_02`, `temporal_default`, `cut_2024_03_2024_05`); random (`random_seed0/1/2`) chỉ là **một cột đối chiếu** (trung bình ± SD qua 3 phép chia). So với LR, XGB và các View đơn.
  - **RQ2:** Fusion 123 với PN-count và nnPU, c ∈ {1.0, 0.5, 0.25}, kịch bản `temporal_default`; so với baseline.
  - **RQ3:** ablation 7 tổ hợp `1, 2, 3, 12, 13, 23, 123` trên cùng split/mask/seed; Δ so với 123.
- Chỉ số: PR-AUC (chính), ROC-AUC, Macro-F1, F1 lớp P, recall/precision lớp P, ECE (10 bin, xác suất thô), Brier; ngưỡng `t_val` và 0.5.
- Seed 0, 1, 2. Bộ A là chính; B (bỏ giao dịch PS) và C (trước evidence) là kiểm tra độ vững.

## 1. Bước 1: kiểm kê đầu ra hiện có (KHÔNG sửa gì ở bước này)

Tìm và liệt kê mọi file kết quả mà các script huấn luyện đang ghi, kèm cột của từng loại. Tối thiểu kiểm tra:

| Nguồn | File (cần xác nhận lại trong code) |
|---|---|
| View 1 (LR, XGB, MLP PN/nnPU) | `src/view1_account/v02_train.py`, `v04_rq_tables.py` → `reports/view1/...` |
| View 2 (GRU) | `src/view2_sequence/v02_train_gru.py`, `v04_rq_tables.py` → `reports/view2/...` |
| View 3 (GAT) | `src/view3_egograph/v02_train_gat.py` → `reports/view3/v02_<level>_k<K>_<SET>_<cutoff>.csv`, `data/processed/view3/.../preds/<cutoff>/predictions.csv` |
| Fusion | `src/fusion/train_fusion.py` → `reports/fusion/fusion_<SET>_<CUTOFF>.csv`, `predictions.parquet` (xác nhận đường dẫn) |
| EDA | `reports/benchmark_daas/eda_17months_monthly.csv`, `eda_17months_cutoffs.csv`, `shared_splits_summary.csv` |
| Đồ thị / chuỗi | `data/processed/view2/<tag>/<split>/set_X/view2_index.csv`, `data/processed/view3/<tag>/set_X/view3_index.csv` |

Ghi kết quả kiểm kê vào `docs/RESULTS_LAYOUT.md`: file nào, ai ghi, cột nào, khóa nào, thiếu metadata gì.

## 2. Bước 2: chuẩn hóa nơi lưu số liệu

### 2.1. Bảng tổng hợp mọi lần chạy (master)

Viết `src/analysis/collect_results.py`:
- Đọc **mọi** file kết quả cấp lần chạy ở bước 1, ánh xạ về **một schema chung**, gộp, khử trùng theo khóa, ghi `reports/results/master_runs.csv` (và `.parquet`).
- Schema bắt buộc (thiếu cột thì để trống, không đoán):

```text
set, model, view_combination, feature_config, split_mode, cutoff, c, seed, loss, pn_weight,
prior_mode, prior_value, prior_source, best_epoch, nnpu_back_steps, secs,
pr_auc, roc_auc, ece, brier, t_val, base_rate,
macro_f1_tval, f1_p_tval, recall_p_tval, precision_p_tval,
macro_f1_05, f1_p_05, recall_p_05, precision_p_05,
source_file, run_id
```

- `model` ∈ {`LR`, `XGB`, `MLP_V1`, `GRU_V2`, `GAT_V3`, `Fusion`}; `view_combination` ∈ {`1`,`2`,`3`,`12`,`13`,`23`,`123`} (LR/XGB ghi `1`).
- `split_mode` ∈ {`temporal`, `random`}; `cutoff` = tên file chia (`temporal_default`, `random_seed0`, …).
- Khóa duy nhất: `(set, model, view_combination, feature_config, split_mode, cutoff, c, seed, loss, pn_weight)`. Trùng khóa → giữ bản **mới nhất** theo thời gian sửa file, và in cảnh báo.
- In bảng **độ phủ**: ma trận cấu hình nào đã có / còn thiếu so với giao thức (RQ1, RQ2, RQ3). Ghi `reports/results/coverage.csv`.

### 2.2. Chỉ mục predictions

Ghi `reports/results/predictions_index.csv`: mỗi dòng một file predictions (đường dẫn tương đối từ repo, set, model, combo, cutoff, c, seed, loss, số dòng). Không chép predictions vào `reports/` (dung lượng lớn), chỉ trỏ tới.

### 2.3. Thống nhất đầu ra (nếu cần sửa trainer)

Nếu trainer nào **thiếu metadata** để điền schema (ví dụ thiếu `cutoff`, `pn_weight`, `prior_value`), sửa trainer đó để ghi thêm cột, **không đổi tên file hay cột cũ** (chỉ thêm), và cập nhật test tương ứng.

## 3. Bước 3: sinh bảng số liệu

Viết `src/analysis/make_tables.py`, đọc `master_runs.csv` (+ CSV EDA). Mỗi bảng xuất ra 3 định dạng: `reports/results/tables/<tên>.csv`, `.md`, `.tex` (LaTeX `booktabs`). Số hiển thị: 3 chữ số thập phân, dạng `mean ± sd` qua seed; ghi rõ `n` (số seed hoặc số phép chia).

| Mã | Bảng | Nội dung |
|---|---|---|
| T0 | Thống kê bộ dữ liệu | Theo bộ A/B/C: số P, BE, train/val/test cho từng file chia (lấy từ `shared_splits_summary.csv`) |
| T1 | Kịch bản temporal (EDA) | 4 kịch bản × 3 bộ: tỷ lệ train/val/test, `token_overlap_ev`, `method_overlap_ev`, `PSI(n_events)`, `KS(share_erc20)` |
| T2 | RQ1 chính | Hàng: mô hình (LR, XGB, MLP_V1, GRU_V2, GAT_V3, Fusion 123). Cột: 4 kịch bản temporal + **1 cột Random (mean ± sd qua 3 phép chia)**. Giá trị: PR-AUC. Bộ A |
| T2b | RQ1 phụ | Như T2 cho Macro-F1 (`t_val`), và cho bộ B, C (nếu có) |
| T3 | RQ1 suy giảm | Fusion: PR-AUC Val, PR-AUC Test, chênh lệch Val − Test cho từng kịch bản |
| T4 | RQ2 chính | Hàng: mô hình × loss (PN, nnPU). Cột: c = 1.0 / 0.5 / 0.25. PR-AUC, `temporal_default`, bộ A (và B) |
| T5 | RQ2 ghép cặp | nnPU − PN theo seed: chênh lệch trung bình, số seed nnPU thắng (ECE, Brier: thấp hơn là thắng), cho Fusion và các mô hình neural |
| T6 | RQ2 hiệu chỉnh | ECE, Brier theo c × loss |
| T7 | RQ3 ablation | 7 tổ hợp: PR-AUC, ROC-AUC, Macro-F1, ECE (mean ± sd) và Δ so với 123; đánh dấu tổ hợp "bỏ 1 View" (12 = bỏ V3, 13 = bỏ V2, 23 = bỏ V1) |
| T8 | Theo nhóm | PR-AUC theo nhóm tuổi ví (`age_bucket`) và theo nhóm số đối tác của View 3 (0, 1–2, 3–10, > 10), tính từ predictions |

Thống kê: so sánh hai cấu hình luôn **ghép cặp theo seed**. Thêm tùy chọn `--bootstrap 1000` để tính khoảng tin cậy 95% của PR-AUC trên tập test từ file predictions (lấy mẫu lại theo ví, seed cố định). Ghi chú dưới bảng: "n = 3 seed, chưa kiểm định thống kê" khi không bootstrap.

## 4. Bước 4: vẽ biểu đồ

Viết `src/analysis/make_figures.py` (matplotlib, không seaborn bắt buộc). Xuất **PNG 300 dpi + PDF** vào `reports/results/figures/<nhóm>/<mã>_<tên>.png|pdf`. Tham số `--only eda,rq1,rq2,rq3`, `--set A`, `--lang en|vi` (mặc định `en` cho paper).

### 4.1. Quy tắc trình bày (bắt buộc)

- Bảng màu **cố định theo đối tượng**, không đổi theo thứ tự xuất hiện: `Fusion 123` = `#257de0`, `XGB` = `#f47230`, `LR` = `#00b894`, `GRU_V2` = `#f2a600`, `GAT_V3` = `#6a4ce2`, `MLP_V1` = `#ee7fac`. P = `#ec4647`, BE = `#257de0`. PN = `#257de0`, nnPU = `#f47230`. Định nghĩa một chỗ trong `src/analysis/style.py`.
- **Không dùng trục y kép.** Hai đại lượng khác thang đo → hai panel.
- Thanh sai số = ±1 SD qua seed (ghi rõ trong chú thích).
- Tiêu đề hoặc chú thích nêu chỉ số và bộ dữ liệu; nhãn trục có đơn vị; chữ ≥ 9 pt khi in khổ cột.
- Đường dọc đánh dấu mốc T1/T2 dùng cùng kiểu cho mọi hình EDA.
- Hình đủ đọc khi in đen trắng (thêm marker khác nhau cho mỗi chuỗi).
- Thiếu dữ liệu (ví dụ chưa có View 3) → **bỏ chuỗi đó và in cảnh báo**, không vẽ số 0 hay số giả.

### 4.2. Danh sách hình

**EDA (`figures/eda/`)**

| Mã | Hình | Dữ liệu |
|---|---|---|
| E1 | Số ví P / BE theo tháng t\* (cột chồng), kèm tỷ lệ P | `eda_17months_monthly.csv` |
| E2 | Độ chồng lấn `method_id` và `token_address` với quá khứ (theo lượt và theo từ vựng) theo tháng, có đường dọc các mốc | như trên |
| E3 | Độ trôi theo tháng: `KS(share_erc20)` và `PSI(n_events)` (2 panel, không trục kép) | như trên |
| E4 | Sơ đồ 4 kịch bản temporal: dải Train/Val/Test trên trục thời gian, ghi % mẫu và độ chồng lấn token | `eda_17months_cutoffs.csv` |
| E5 | Độ trôi Train–Test theo kịch bản (PSI, KS) cho 3 bộ | như trên |
| E6 | Phân phối độ dài chuỗi View 2 và số đối tác View 3 theo nhãn (P/BE), thang log | `view2_index.csv`, `view3_index.csv` + `eval_labels.csv` (chỉ để tô màu) |

**RQ1 (`figures/rq1/`)**

| Mã | Hình |
|---|---|
| R1-1 | PR-AUC theo kịch bản (trục x: 4 kịch bản temporal theo thứ tự thời gian + cột Random tách riêng), mỗi mô hình một chuỗi điểm có thanh sai số; Fusion nổi bật |
| R1-2 | PR-AUC theo **tháng test** của Fusion và XGB trên `temporal_default` và `cut_2023_10_2024_01` (đường + dải ±SD) – cần predictions và `t_star_month` |
| R1-3 | Quả tạ Temporal (`temporal_default`) vs Random cho từng mô hình, PR-AUC và Macro-F1 (2 panel) |
| R1-4 | Val → Test: PR-AUC Val và Test của Fusion theo kịch bản |
| R1-5 | PR-AUC theo nhóm tuổi ví, Fusion vs XGB, `temporal_default` |

**RQ2 (`figures/rq2/`)**

| Mã | Hình |
|---|---|
| R2-1 | PR-AUC theo c (1.0, 0.5, 0.25), PN vs nnPU, mỗi mô hình neural một panel (Fusion, MLP_V1, GRU_V2, GAT_V3) |
| R2-2 | Chênh lệch nnPU − PN ghép cặp theo seed (dot plot), 3 cột PR-AUC / Macro-F1 / ECE (ECE đảo dấu để "phải = nnPU tốt hơn"), nhãn số seed thắng |
| R2-3 | ECE và Brier theo c × loss (2 panel) |
| R2-4 | Reliability diagram của Fusion ở c = 0.25, PN vs nnPU (từ predictions) |

**RQ3 (`figures/rq3/`)**

| Mã | Hình |
|---|---|
| R3-1 | PR-AUC của 7 tổ hợp (sắp theo giá trị), thanh sai số; 123 nổi bật |
| R3-2 | Δ PR-AUC khi bỏ từng View (123 − 12, 123 − 13, 123 − 23), có thanh sai số ghép cặp theo seed |
| R3-3 | Phân phối trọng số chú ý α₁, α₂, α₃ của Fusion 123 trên test, tách theo nhãn và theo nhóm tuổi (từ predictions có `alpha_v1/v2/v3`) |
| R3-4 | PR-AUC theo nhóm số đối tác View 3 cho các tổ hợp có / không có View 3 |
| R3-5 | (Nếu có) Ablation mức A vs mức B của View 3 |

## 5. Bước 5: kiểm thử và bằng chứng

- `tests/test_analysis.py` với **dữ liệu giả lập nhỏ đặt trong thư mục tạm của test** (không ghi vào `reports/`): kiểm tra ánh xạ schema, khử trùng khóa, độ phủ, bảng T2/T4/T7 đúng giá trị mean ± sd, mỗi hàm vẽ tạo được file PNG và bỏ qua chuỗi thiếu mà không lỗi.
- Chạy qua bộ ghi bằng chứng:

```powershell
python -m scripts.run --name results_collect --outputs reports/results/master_runs.csv -- src.analysis.collect_results
python -m scripts.run --name results_tables  --outputs reports/results/tables -- src.analysis.make_tables --set A
python -m scripts.run --name results_figures --outputs reports/results/figures -- src.analysis.make_figures --only eda,rq1,rq2,rq3 --set A
```

- Toàn bộ test cũ vẫn pass.

## 6. Tương thích Kaggle

- Mọi đường dẫn tính từ `ROOT` của repo; không dùng đường dẫn tuyệt đối của Windows.
- Không phụ thuộc thư viện ngoài `numpy`, `pandas`, `matplotlib`, `pyarrow` (đã có trên Kaggle).
- Quy trình dự kiến: train trên Kaggle → tải `reports/` (và predictions cần cho R1-2, R2-4, R3-3, R3-4, T8) về máy → chạy 3 lệnh ở mục 5 tại máy. Ghi rõ trong `docs/RESULTS_LAYOUT.md` những file predictions nào cần tải về.

## 7. Tiêu chí hoàn thành

1. `docs/RESULTS_LAYOUT.md` mô tả đầy đủ nơi lưu số liệu, schema, khóa, và cách tải từ Kaggle về.
2. `reports/results/master_runs.csv` + `coverage.csv` sinh được từ các kết quả hiện có (kể cả khi mới có một phần).
3. Bảng T0–T8 và hình E1–E6, R1-1 … R3-5 sinh được (hình thiếu dữ liệu thì bỏ qua có cảnh báo, ghi vào `reports/results/figures/MISSING.txt`).
4. `tests/test_analysis.py` pass; test cũ pass.
5. Không có file nào trong `data/`, `.env`, zip bị thêm vào git.
6. Cuối cùng in tóm tắt: số lần chạy đã gộp, cấu hình còn thiếu theo từng RQ, danh sách bảng và hình đã tạo.
