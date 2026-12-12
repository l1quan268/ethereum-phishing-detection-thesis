# EDA 17 Tháng Dữ Liệu DaaS Benchmark (2023-03 – 2024-07)

> **Mục tiêu:** Phân tích phân bố theo tháng, độ chồng lấn từ vựng đặc trưng (`method_id`, `token_address`) và mức dịch chuyển phân phối hành vi (`PSI`, `KS`) trên 17 tháng (`2023-03` .. `2024-07`) để làm cơ sở định lượng chọn các mốc **Temporal Cutoff** cho **RQ1**, thay vì chia cứng 50/30/20.  
> **Nguồn số liệu:** `reports/benchmark_daas/eda_17months_monthly.csv`, `reports/benchmark_daas/eda_17months_cutoffs.csv` (sinh bởi `scripts/benchmark/eda_17months.py`).  
> **Bảo toàn dữ liệu gốc:** `samples_{A,B,C}.csv` được giữ nguyên SHA-256; mọi split mới được xuất ra `data/processed/splits/set_<X>/` bởi `scripts/benchmark/build_shared_splits.py`.

---

## 1. Diễn biến theo tháng trên Bộ A (6.583 mẫu: 2.290 P / 4.293 BE)

![EDA 17 tháng trên Bộ A](figures/eda_17months_overview.png)

| Tháng `t*` | Tổng | P | BE | Tích lũy (%) | Chồng lấn `method_id` (theo event) | Chồng lấn `token` (theo event) | `PSI(n_events)` vs đầu kỳ | `KS(share_erc20)` vs đầu kỳ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2023-03 | 42 | 14 | 28 | 0.6% | — | — | 0.0783 | 0.1966 |
| 2023-04 | 179 | 60 | 119 | 3.4% | 0.7124 | 0.4856 | 0.0386 | 0.0673 |
| 2023-05 | 352 | 119 | 233 | 8.7% | 0.8348 | 0.5737 | 0.0112 | 0.0437 |
| 2023-06 | 397 | 136 | 261 | 14.7% | 0.9110 | 0.7595 | 0.0632 | 0.1106 |
| 2023-07 | 379 | 131 | 248 | 20.5% | 0.9365 | 0.5606 | 0.0559 | 0.1065 |
| 2023-08 | 370 | 131 | 239 | 26.1% | 0.9582 | 0.8804 | 0.1178 | 0.0747 |
| 2023-09 | 354 | 126 | 228 | 31.5% | 0.9509 | 0.8546 | 0.0792 | 0.0502 |
| 2023-10 | 378 | 131 | 247 | 37.2% | 0.9415 | 0.8883 | 0.0783 | 0.0400 |
| 2023-11 | 440 | 152 | 288 | 43.9% | 0.9510 | 0.7837 | 0.0700 | 0.0794 |
| 2023-12 | 408 | 146 | 262 | 50.1% | **0.7771** | 0.7531 | 0.0877 | 0.0657 |
| 2024-01 | 581 | 202 | 379 | 58.9% | 0.9538 | 0.7813 | 0.0978 | **0.1497** |
| 2024-02 | 453 | 159 | 294 | 65.8% | 0.9605 | 0.7869 | 0.1223 | 0.1151 |
| 2024-03 | 527 | 184 | 343 | 73.8% | 0.9523 | 0.7828 | 0.0980 | 0.1314 |
| 2024-04 | 459 | 159 | 300 | 80.8% | 0.9550 | 0.8222 | 0.0945 | 0.1154 |
| 2024-05 | 512 | 178 | 334 | 88.6% | 0.9358 | 0.8495 | 0.1018 | 0.1079 |
| 2024-06 | 409 | 143 | 266 | 94.8% | 0.9159 | 0.8843 | **0.1483** | 0.0531 |
| 2024-07 | 343 | 119 | 224 | 100.0% | 0.9561 | 0.8599 | 0.1257 | 0.0916 |

### Nhận xét chính từ EDA 17 tháng (đối chiếu phản biện 09/12/2026)
1. **Giai đoạn đầu `2023-03` (`n=42`):** Số lượng mẫu rất nhỏ (`med_age_p = 10,45` ngày trong khi các tháng sau `~1,0` ngày), không đại diện để làm mốc nền so sánh.
2. **Biến động `2023-12` chỉ tụt 1 tháng theo lượt gọi:** `method_overlap_ev` giảm từ `0,9510` (`11/23`) xuống **`0,7771` (`12/23`)** rồi hồi lại ngay **`0,9538` (`01/24`)**, trong khi `method_overlap_vocab` biến động rất nhẹ (`0,5801 → 0,5522 → 0,6120`) — xác nhận ở Mục 3 (`2b`) là do top 1% ví heavy-caller kéo xuống.
3. **Dịch chuyển `KS(share_erc20)` & `PSI(n_events)`:** `KS(share_erc20)` đã tiệm cận `0,11` từ giữa 2023 (`0,1106` ở `06/23`, `0,1065` ở `07/23`) trước khi lên `0,1497` (`01/24`), nên `01/24` chỉ là tăng nhẹ. Theo ngưỡng `PSI < 0,1`, độ trôi `Train` vs `Test` ở **Bộ A (`0,016–0,034`)** và **Bộ B (`0,036–0,067`)** ở mức nhẹ/ổn định; chỉ **Bộ C (`0,164–0,293`)** trôi rõ rệt.

---

## 2. Đề xuất các mốc Temporal Cutoff cho RQ1

![4 kịch bản Temporal Cutoff trên Bộ A](figures/eda_17months_cutoffs.png)

Dựa trên các điểm gãy phân phối ở trên, hệ thống sinh 4 kịch bản temporal (ngoài `random_seed0/1/2.csv` chia theo `group_id`):

| Kịch bản | `T1` (Val) | `T2` (Test) | Tỷ lệ A (Train/Val/Test) | Chồng lấn `token` (Te $\cap$ Tr) | `PSI(n_events)` A / C | Ý nghĩa thực nghiệm |
|---|---|---|---|---:|---:|---|
| `cut_2023_10_2024_01` | `2023-10` | `2024-01` | 31.5% / 18.6% / 49.9% | 67.4% | 0.034 / **0.293** | Tổng quát hóa **dài hạn** (train 7 tháng đầu, test toàn bộ năm 2024) |
| `cut_2023_11_2024_02` | `2023-11` | `2024-02` | 37.2% / 21.7% / 41.1% | 69.3% | 0.029 / **0.293** | Cắt ngay trước biến động `method_id` tháng 12/2023 |
| `temporal_default` | `2024-01` | `2024-04` | 50.1% / 23.7% / 26.2% | 74.2% | 0.016 / 0.164 | Mốc **chuẩn** Benchmark v1 (train trọn 2023, test Q2–Q3/2024) |
| `cut_2024_03_2024_05` | `2024-03` | `2024-05` | 65.8% / 15.0% / 19.2% | 79.8% | 0.030 / 0.179 | Kịch bản **mở rộng lịch sử train** (12 tháng train, 3 tháng test) |

### Lưu ý khi đối chiếu 4 kịch bản trên

4 kịch bản trên khác nhau chủ yếu ở **độ dài Train** (`31,5% → 65,8%`) và **độ xa Test** (`49,9% → 19,2%`), trong khi `method_overlap_ev_te_in_tr` gần như phẳng (`0,904–0,916` ở Bộ A) và `token_overlap_ev_te_in_tr` tăng đều (`0,674 → 0,798`). Vì `pct_test` co lại qua các mốc, việc so sánh trực tiếp hiệu năng giữa 4 kịch bản sẽ bị trộn lẫn *độ khó tập Test* với *khoảng cách thời gian* — khắc phục bằng thiết kế cố định tập đánh giá ở **Mục 4 (`2f`)**.

---

## 3. Kết quả EDA bổ sung (`2a–2e`, `reports/eda/`)

| Mục | Phát hiện chính từ số liệu thực tế | File CSV |
|---|---|---|
| **2a (Cụm họ DaaS)** | Cụm lớn nhất `cluster_1_0x000037` chiếm `50,0–70,2%` số ví P ở `09–11/2023`, tụt xuống `8,90%` (`12/2023`) và `7,43%` (`01/2024`), trong khi `cluster_2_0x0000d1` nổi lên từ `01/2024` (`10 → 68` ví ở `04/2024`). | [`eda_2a_daas_clusters.csv`](../eda/eda_2a_daas_clusters.csv) |
| **2b (Lọc top 1% ví heavy-caller)** | Tại `2023-12` (Bộ A): `method_overlap_ev_all = 0,7771`, nhưng sau khi loại top 1% ví nhiều sự kiện nhất thì `method_overlap_ev_no_top1pct` vẫn giữ **`0,9297`** (và trung bình theo ví `0,9031`) $\rightarrow$ cú tụt `12/2023` chỉ do vài ví gọi nhiều kéo xuống. | [`eda_2b_method_overlap_filtered.csv`](../eda/eda_2b_method_overlap_filtered.csv) |
| **2c & 2d (Cửa sổ trượt 3 tháng & tách `P` vs `BE`)** | So với 3 tháng liền trước (`prev3m`) trên Bộ A: `BE_only` ổn định (`KS(share_internal) = 0,0538`, `PSI = 0,0582`), còn **`P_only`** trôi gấp đôi (`KS = 0,1309`, `PSI = 0,1138`). | [`eda_2c_sliding_prev3m.csv`](../eda/eda_2c_sliding_prev3m.csv), [`eda_2d_drift_p_vs_be.csv`](../eda/eda_2d_drift_p_vs_be.csv) |
| **2e (Adversarial Validation — 55 cột `no_age_rec`)** | `random_seed0` đạt `0,4622` (A), `0,5036` (B), `0,4834` (C) (không rò rỉ). Temporal trên Bộ A giảm dần `0,6078 → 0,5695` (`P_only: 0,6422 → 0,5550`), Bộ B `0,6405 → 0,5995` (`P_only` tới `0,7030`), Bộ C `0,6699–0,7096`. | [`eda_2e_adversarial_validation.csv`](../eda/eda_2e_adversarial_validation.csv) |

---

## 4. Thiết kế Split cố định tập đánh giá (`2f`) cho RQ1

Để tách bạch ảnh hưởng độ dài & khoảng cách cửa sổ Train khỏi độ khó tập Test, sinh thêm 4 file split cố định **`Val = 01–03/2024`** và **`Test = 04–07/2024`** tại `data/processed/splits/set_{A,B,C}/`. Khung Val/Test này **trùng với `temporal_default`** (`T1 = 2024-01`, `T2 = 2024-04`), nên RQ1, RQ2 và RQ3 cùng đánh giá trên một tập duy nhất; riêng `fixed_eval_train_10m_full` khớp 100% cột `split` với `temporal_default.csv` trên cả 3 bộ. Mẫu ngoài cửa sổ Train giữ nguyên dòng với `split = "drop"`, 0 `group_id` rò rỉ; báo cáo [`fixed_eval_splits_summary.csv`](fixed_eval_splits_summary.csv):

| Kịch bản | Cửa sổ Train | Bộ A (`Tr / Va / Te / Drop`) | Bộ B (`Tr / Va / Te / Drop`) | Bộ C (`Tr / Va / Te / Drop`) |
|---|---|---:|---:|---:|
| `fixed_eval_train_10m_full` | `2023-03..2023-12` | `3.299 / 1.561 / 1.723 / 0` | `2.561 / 1.219 / 1.231 / 0` | `1.191 / 580 / 595 / 0` |
| `fixed_eval_train_6m_recent` | `2023-07..2023-12` | `2.329 / 1.561 / 1.723 / 970` | `1.726 / 1.219 / 1.231 / 835` | `724 / 580 / 595 / 467` |
| `fixed_eval_train_4m_recent` | `2023-09..2023-12` | `1.580 / 1.561 / 1.723 / 1.719` | `1.132 / 1.219 / 1.231 / 1.429` | `494 / 580 / 595 / 697` |
| `fixed_eval_train_4m_early` | `2023-03..2023-06` | `970 / 1.561 / 1.723 / 2.329` | `835 / 1.219 / 1.231 / 1.726` | `467 / 580 / 595 / 724` |
