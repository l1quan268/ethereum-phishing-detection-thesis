<!-- File: PROGRESS.md -->
# Tiến Độ Dự Án Khóa Luận Tốt Nghiệp

> **Đề tài:** Learning Unified Graph Representations for Ethereum Phishing Detection under Incomplete Labels and Temporal Shifts  
> **Cập nhật:** 09/12/2026  
> **Trạng thái tổng thể:** Đã hoàn thiện **Benchmark & PU Masks** (bộ A/B/C), **View 1** (`src/view1_account/`), **EDA 17 tháng & Shared Splits** (`data/processed/splits/`), **View 2** (`src/view2_sequence/`), và **khung Fusion end-to-end** (`src/fusion/`) đồng bộ theo giao thức **`max_epochs=200, patience=20`**, `pn_weight="count"`, `StratifiedPUBatchSampler`, `View1Inputs` (55 cột `no_age_rec`, không `__missing`). Kiểm thử đạt **23/23 passed**. Kế hoạch **RQ1 & RQ2 sẽ chạy Fusion 123** (hiện tạm chạy trước **View 1, View 2, Fusion 12** trong lúc chờ chốt baseline cho View 3); đồng thời triển khai bổ sung EDA **`2a–2f`** (cố định Test `05–07/2024`).

Cách cài đặt và tái lập từng bước: [`README.md`](README.md) mục 4–5.

---

## 1. Các cột mốc

### 1.1. Giai đoạn cấp hợp đồng (đã đóng)

| STT | Hạng mục | Trạng thái | Kết quả |
|:---:|---|:---:|---|
| 1 | Kiểm toán dữ liệu SIGMETRICS 2025 | ✅ | 37.654 hợp đồng, 211.319 giao dịch, 35 từ khóa; `reports/audit/dataset_audit.md` |
| 2 | Đặc tả schema nhãn và 3 View | ✅ | `configs/label_schema.csv`, `docs/three_views_spec.md` |
| 3 | Kế hoạch thu thập on-chain | ✅ | `docs/data_collection_plan.md` |
| 4–9 | Pipeline Etherscan, pilot 10 P + 10 U, lọc point-in-time | ✅ | 2.965 giao dịch sạch trước cutoff; `reports/pilot/` |
| 10 | View 1 pilot 20 (32 đặc trưng) | ✅ | `src/build_view1.py`, `tests/test_view1.py` |
| 11 | Mở rộng 400 hợp đồng | ⏸️ Thay thế | Chuyển sang 6.141 ví P của DaaS |
| 12 | View 2 pilot 20 | ✅, dừng theo tiêu chí | Chuỗi P có trung vị 1, tối đa 2 giao dịch → kích hoạt tiêu chí dừng (trung vị ≤ 3) |

### 1.2. Giai đoạn cấp tài khoản (đang làm)

| STT | Hạng mục | Trạng thái | Kết quả |
|:---:|---|:---:|---|
| 13 | Chọn nguồn nhãn cấp tài khoản | ✅ | DaaS: 56 operator + 6.087 affiliate; tác giả kiểm tra thủ công 44,8% giao dịch, không thấy dương tính giả. SIGMETRICS chỉ dùng kiểm chứng chéo (1.209/1.910 hợp đồng chia lợi nhuận trùng; 6/6 địa chỉ suy từ dòng tiền khớp vai trò DaaS) |
| 14 | Hạ tầng bằng chứng chạy | ✅ | `scripts/run.py` lưu `stdout.txt` + `meta.json` vào `reports/runs/`; quy ước ở `reports/README.md`; `tests/test_evidence_scripts.py` |
| 15 | **S00–S03**: tải DaaS, lọc EOA, thu lịch sử, `evidence_time` | ✅ (28–29/10/2026) | 6.141 ví P (210 có mã EIP-7702, loại 2 hợp đồng); 6.141/6.141 có `evidence_time` |
| 16 | **S04–S07**: thống kê và kiểm tra dữ liệu | ✅ (29/10/2026) | Xem mục 2 |
| 17 | Thiết kế benchmark (t\*, Δ, bộ A/B/C, T1/T2, cách lấy U) | ✅ Đã chốt | Xem mục 3 |
| 18 | **Benchmark & PU Masks**: `dataset_loader.py`, `pu_masks.py`, audit SHA-256 | ✅ | Hoàn thành cho Set A, B, C (`samples_{A,B,C}.csv` khóa SHA-256; `pu_masks.csv` dùng chung) |
| 19 | **View 1** (`src/view1_account/`) | ✅ | 62 đặc trưng (`spec.py`: `full` & `no_age_rec`), `Preprocessor`, baselines LR & XGBoost |
| 20 | **EDA 17 tháng & Shared Splits** (RQ1) | ✅ (07/12/2026) | `scripts/benchmark/eda_17months.py` + `build_shared_splits.py` sinh 4 mốc temporal (`cut_2023_10_2024_01`, `cut_2023_11_2024_02`, `temporal_default`, `cut_2024_03_2024_05`) và 3 file `random_seed0/1/2.csv` theo `group_id` tại `data/processed/splits/set_<X>/` |
| 21 | **View 2** (`src/view2_sequence/`) | ✅ (07/12/2026) | `v01_build_sequences.py` hỗ trợ `--split-file`/`--split-col` (chỉ fit vocab/quantiles trên `train`), tách `View2SequenceEncoder` & `View2Dataset` vào `src/view2_sequence/encoder.py`, cập nhật `v02_train_gru.py` |
| 22 | **Khung Fusion** (`src/fusion/`) | ✅ (07/12/2026) | `encoders.py` (`View1MLPEncoder` `no_age_rec`, `View2SequenceEncoder`, slot `View3GraphEncoder`), `model.py` (`AttentionFusion` có `view_mask` cho 7 cấu hình `1, 2, 3, 12, 13, 23, 123`, khóa `alpha_2=0` khi `has_v2=False`), `trainer.py` (PN & nnPU với $\pi_U = \frac{(1-c)\pi}{1-c\pi}$), `evaluator.py` (PR-AUC, ROC-AUC, ECE 10-bin thô, Brier tại `t_val` & `0.5`), `train_fusion.py` (`--split-file` dùng `make_pu_masks` động, lưu `alpha_v1/v2/v3`) |
| 23 | **Kiểm thử & Smoke test** | ✅ (07/12/2026) | **23/23 tests pass** (`test_fusion.py`, `test_view2_v01.py`, `test_view2_v02.py`, `test_shared_splits.py`); smoke test Set A (`temporal_default` & `random_seed0`) đạt `[OK]` |
| 24 | Tích hợp **View 3** & chạy full **RQ1–RQ3** | ⬜ | Đang chờ encoder/embedding View 3 và chạy full ma trận thực nghiệm |

---

## 2. Kết quả mới nhất: Task 1–3 (07/12/2026)

### Task 1 – EDA 17 tháng & Shared Splits (`RQ1`)
* **EDA 17 tháng (`2023-03` – `2024-07`):** Chạy `scripts/benchmark/eda_17months.py` trên Set A, B, C ([eda_17months.md](reports/benchmark_daas/eda_17months.md)).
  * `2023-12`: chồng lấn `method_id` giảm từ `91–96%` xuống **`77,7%`** (22,3% hàm mới).
  * `2024-01`: đỉnh mẫu (`581` ví) và `KS(share_erc20)` nhảy vọt lên **`0,1497`**.
* **Shared Splits (không sửa `samples_*.csv`):** Chạy `scripts/benchmark/build_shared_splits.py` sinh 7 file/set tại `data/processed/splits/set_{A,B,C}/` ([shared_splits_summary.csv](reports/benchmark_daas/shared_splits_summary.csv)): `random_seed0/1/2.csv` (0 group chồng chéo) + 4 mốc temporal (`cut_2023_10_2024_01`, `cut_2023_11_2024_02`, `temporal_default`, `cut_2024_03_2024_05`).
* **Chuỗi View 2 (`v01_build_sequences.py`):** Đã build xong cho Set A ở `temporal_default` (`3.299 / 1.561 / 1.723`), `cut_2023_10_2024_01` (`2.073 / 1.226 / 3.284`), và `random_seed0` (`3.287 / 1.574 / 1.722`), `0,0%` chuỗi rỗng.

### Task 2 – Tái cấu trúc View 2 Encoder & Build View 1
* Tách `View2SequenceEncoder` (`[B, 64]` qua `LayerNorm(64)`), `View2Dataset` và `collate_fn` (trả `has_v2`) vào `src/view2_sequence/encoder.py`; cập nhật `v02_train_gru.py`.
* Đã build View 1 Set A (`src.view1_account.build_features --sets A`): **6.583 mẫu × 62 đặc trưng** (`data/processed/view1/set_A/features.parquet`, `[OK]`).

### Task 3 – Khung `src/fusion/` & Smoke test Set A (`fixed_epochs=2`, `seed=0`)
* Sửa `train_fusion.py` dùng `make_pu_masks()` động khi có `--split-file` (tránh lỗi `NA` ở `val/test` cũ chuyển sang `train` mới) và lưu trọng số chú ý `alpha_v1/v2/v3`.
* Kiểm thử unit test: **23/23 passed** (`tests/test_fusion.py`, `test_view2_v01.py`, `test_view2_v02.py`, `test_shared_splits.py`).
* **Kết quả smoke test kỹ thuật Set A (`fixed_epochs=2`, `seed=0`):** Đã kiểm chứng pipeline chạy thông suốt đầu-cuối cho cả `temporal_default` (`combos 1, 2, 12`, `c=1.0, 0.5`, `pn/nnpu` -> `reports/fusion/smoke/fusion_A_temporal_default.csv`) và `random_seed0` (`combo=12`, `c=1.0`, `pn` -> `reports/fusion/smoke/fusion_A_random_seed0.csv`). *(Lưu ý: đã tách riêng vào `reports/fusion/smoke/`; số liệu 2-epoch chỉ dùng kiểm tra kỹ thuật, **không** dùng làm kết quả báo cáo.)*
* **Giao thức huấn luyện thống nhất (09/12/2026):** `PR-AUC Val`, `max_epochs=200`, `patience=20`, `pn_weight="count"` (BCE chuẩn `pos_weight=1`), `nnPU` dùng `StratifiedPUBatchSampler` với $\pi_U = \frac{(1-c)\pi_{\text{full}}}{1 - c\pi_{\text{full}}}$, ngưỡng `t_val` tối đa Macro-F1 trên Val (báo cáo thêm `0.5`).

---

## 3. Phương pháp EDA Dataset 17 Tháng, Kết quả & Phân tích

> **Script, Hình & Báo cáo:** `scripts/benchmark/eda_17months.py` · `plot_eda_17months.py` · [`eda_17months.md`](reports/benchmark_daas/eda_17months.md) · [`eda_17months_overview.png`](reports/benchmark_daas/figures/eda_17months_overview.png) · [`eda_17months_cutoffs.png`](reports/benchmark_daas/figures/eda_17months_cutoffs.png)

### 3.1. Phương pháp thực hiện
Trên toàn bộ 17 tháng (`2023-03` – `2024-07`) của 3 bộ A (6.583 mẫu), B (5.011 mẫu), C (2.366 mẫu) đọc qua `load_benchmark()`, hệ thống đo 3 nhóm chỉ số theo từng tháng `t*` và cho từng cặp `(Train, Test)` ứng viên:
1. **Phân bố mẫu theo thời gian:** Số lượng $P$, $BE$, tỷ lệ $P$ (`p_rate`) và phần trăm tích lũy (`cum_pct`).
2. **Độ chồng lấn & tỷ lệ xuất hiện mới của từ vựng (`method_id`, `token_address`):** Tỷ lệ hàm/token ở tháng $m$ đã xuất hiện trong các tháng trước `[2023-03 .. m-1]`, tính cả theo danh mục duy nhất (`vocab`) và theo số lượt giao dịch (`ev`).
3. **Dịch chuyển phân phối hành vi (`PSI`, `KS`):** Tính **Population Stability Index (PSI)** trên `n_events` và **Kolmogorov–Smirnov (KS)** trên `share_erc20`, `share_internal`, `n_events` so với giai đoạn đầu kỳ (`2023-03` – `2023-05`), cũng như giữa `Train` và `Test` của từng mốc cutoff.

### 3.2. Kết quả & Phân tích định lượng

![EDA 17 tháng trên Bộ A](reports/benchmark_daas/figures/eda_17months_overview.png)

* **Panel A – Phân bố mẫu theo tháng (`n_p`, `n_be`):** Đếm số tài khoản `P` và `BE` theo tháng `t*`. Tháng `2023-03` chỉ có `42` mẫu (không đại diện; `med_age_p = 10,45` ngày trong khi các tháng sau `~1,0` ngày), từ `2023-06` trở đi lượng ví ổn định (`354–527`/tháng) và đạt đỉnh `581` mẫu tại `2024-01`.
* **Panel B – Độ chồng lấn từ vựng so với quá khứ (`method_overlap`, `token_overlap`):** `method_overlap_ev` giảm 1 tháng tại `2023-12` (`0,9510` -> `0,7771` -> `0,9538`) trong khi `method_overlap_vocab` biến động rất nhẹ (`0,5801 -> 0,5522 -> 0,6120`) — nghi do một số ít ví gọi nhiều lần hợp đồng mới kéo xuống (cần kiểm chứng mục `2a, 2b`). Độ chồng lấn `token_overlap_ev` tăng đều theo thời gian (`67,4% -> 79,8%`).
* **Panel C – Dịch chuyển phân phối hành vi (`KS(share_erc20)`, `PSI(n_events)`):** `KS(share_erc20)` đã tiệm cận mức `0,11` từ giữa 2023 (`0,1106` ở `06/23`, `0,1065` ở `07/23`) trước khi lên `0,1497` (`01/24`), nên `01/24` chỉ là tăng nhẹ chứ không phải cú nhảy đột biến. Theo ngưỡng chuẩn `PSI < 0,1`, độ trôi `PSI(n_events)` giữa `Train` và `Test` ở **Bộ A (`0,016–0,034`)** và **Bộ B (`0,036–0,067`)** ở mức nhẹ/ổn định; chỉ **Bộ C (`0,164–0,293`)** có dịch chuyển phân phối rõ rệt.

**Kế hoạch EDA bổ sung (`2a–2f`) để chốt mốc RQ1 chuẩn:**
* `2a–2d`: Đo tỷ lệ từng họ DaaS theo tháng (`2a`), kiểm tra `method_id` overlap sau khi bỏ top 1% ví gọi nhiều (`2b`), đổi mốc nền thành Train từng kịch bản hoặc 3 tháng liền trước (`2c`), và đo drift riêng trên tập ví `P` (`2d`).
* `2e` (**Adversarial Validation**): Tính AUC phân biệt Train vs Test chỉ bằng **55 cột `no_age_rec`** (tuyệt đối không đưa `age/rec/t_star`).
* `2f` (**Cố định tập Test `05–07/2024` + Val `03–04/2024`**): Thay đổi độ dài cửa sổ Train trên cùng tập Test/Val cố định để tách bạch *khoảng cách thời gian* khỏi *độ khó tập Test* cho RQ1.

### 3.3. Các mốc Temporal Cutoff đề xuất cho RQ1 (thay cho chia cứng 50/30/20)

![4 kịch bản Temporal Cutoff trên Bộ A](reports/benchmark_daas/figures/eda_17months_cutoffs.png)

| Kịch bản | `T1` (Val) | `T2` (Test) | Tỷ lệ A (Tr / Va / Te) | Chồng lấn `token` (Te $\cap$ Tr) | `PSI(n_events)` A / C | Ý nghĩa phân tích |
|---|---|---|---:|---:|---:|---|
| `cut_2023_10_2024_01` | `2023-10` | `2024-01` | 31.5% / 18.6% / 49.9% | 67.4% | 0.034 / **0.293** | Tổng quát hóa **dài hạn** (train 7 tháng đầu, test toàn bộ năm 2024) |
| `cut_2023_11_2024_02` | `2023-11` | `2024-02` | 37.2% / 21.7% / 41.1% | 69.3% | 0.029 / **0.293** | Cắt ngay trước biến động `method_id` tháng `2023-12` |
| `temporal_default` | `2024-01` | `2024-04` | 50.1% / 23.7% / 26.2% | 74.2% | 0.016 / 0.164 | Mốc **chuẩn** Benchmark v1 (train trọn 2023, val Q1/2024, test Q2–Q3/2024) |
| `cut_2024_03_2024_05` | `2024-03` | `2024-05` | 65.8% / 15.0% / 19.2% | 79.8% | 0.030 / 0.179 | Kịch bản **mở rộng lịch sử train** (12 tháng train, 3 tháng test) |

**Lưu ý chọn kịch bản & đối chiếu giữa 4 mốc cũ:**  
4 mốc trên khác nhau chủ yếu ở **độ dài Train** và **độ xa Test** (`method_overlap_ev_te_in_tr` gần như phẳng `0,904–0,916` ở Bộ A; `token_overlap` tăng đều `0,674 -> 0,798`). Vì `pct_test` co từ `49,9%` xuống `19,2%`, việc so sánh trực tiếp hiệu năng giữa 4 kịch bản sẽ bị trộn lẫn giữa *độ khó tập Test* và *khoảng cách thời gian* — đó là lý do cần bổ sung thiết kế **`2f` (cố định Test `05–07/2024` + Val `03–04/2024`)**.

---

## 4. Quy trình phối hợp & Lưu ý khi Merge cho Partner View 1

* **Bảo toàn dữ liệu gốc:** Tuyệt đối **không sửa** `samples_{A,B,C}.csv` (`dataset_loader.py` kiểm tra SHA-256). Mọi kịch bản split mới phải đọc từ `data/processed/splits/set_<X>/` (gồm `random_seed0/1/2.csv` và 4 file temporal).
* **Đồng bộ Baseline LR/XGB (RQ1):** Khi chạy lại `src/view1_account/train_baselines.py` để đối chiếu RQ1, cần đọc chung split từ `random_seed0/1/2.csv` và 4 file temporal tại `data/processed/splits/set_<X>/` thay vì tự chia random nội bộ.
* **Interface View 1 trong Fusion:** `src/fusion/` đang dùng `Preprocessor(no_age_rec, mode="linear")` fit riêng trên `train` + `View1MLPEncoder` trả về tensor `[B, 64]` qua `LayerNorm(64)`. Nếu View 1 chỉnh sửa feature hoặc MLP, cần giữ nguyên contract đầu ra `[B, 64]`.

### Việc cần làm tiếp theo

1. Partner xác nhận **7 điểm chốt protocol** ở Mục 8 trong `De_xuat_thong_nhat_RQ1_RQ2_RQ3_Fusion123.md`.
2. ~~Chạy smoke test `src/fusion/train_fusion.py` trên **Set A** (`combos 1, 2, 12` trên `temporal_default` và `random_seed0`).~~ ✅ **Đã xong (07/12/2026)**.
3. Tích hợp **View 3** (qua `--v3-npz` hoặc thay `View3GraphEncoder` bằng GCN/GAT).
4. Chạy full ma trận thực nghiệm **RQ1 $\rightarrow$ RQ2 $\rightarrow$ RQ3** và tổng hợp bảng/biểu đồ báo cáo.

---

## 5. Rủi ro đã biết

| Rủi ro | Cách kiểm soát |
|---|---|
| Vòng lặp nhãn (đầu vào chứa giao dịch dùng để gán nhãn) | Bộ B |
| Đường tắt "ví mới" (68% ví P có `gap_days` < 1 ngày) | So tuổi ví P/U; thêm bản U khớp tuổi ví |
| Ví P có lịch sử ngắn hơn U | Báo cáo theo nhóm độ dài |
| Ví cùng nhóm lừa đảo ở cả train và test | Chia thêm theo nhóm (gom theo operator) |
| Chỉ một loại hình lừa đảo (DaaS; hơn 80% affiliate thuộc Angel và Inferno) | Nêu rõ phạm vi kết luận |
| Nhãn DaaS lan từ tập hạt giống, không thỏa giả định SCAR | Ghi nhận là giới hạn |
| `evidence_time` là thời điểm hành vi, không phải thời điểm bị phát hiện | Nêu là mốc muộn nhất có thể |
