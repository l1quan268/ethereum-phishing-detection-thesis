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

### Nhận xét chính từ EDA 17 tháng
1. **Đợt xuất hiện `method_id` mới cuối 2023:** Từ `2023-06` đến `2023-11`, tỷ lệ chồng lấn `method_id` ổn định trên `91–96%`. Đến **`2023-12`**, tỷ lệ này tụt mạnh xuống **`77,7%`** (tức **22,3%** lượt gọi hàm là `method_id` mới chưa xuất hiện trước đó).
2. **Dịch chuyển tỷ trọng ERC-20 từ đầu 2024:** Từ **`2024-01`** (cũng là tháng đạt đỉnh số lượng mẫu: 581 ví), chỉ số dịch chuyển `KS(share_erc20)` tăng vọt từ `0,0657` (`2023-12`) lên **`0,1497`** (`2024-01`) và duy trì cao trong Q1/2024 (`0,115–0,131`).
3. **Dịch chuyển quy mô hoạt động (`PSI(n_events)`) tăng dần về cuối 2024:** Từ mức thấp đầu kỳ (`0,01–0,06`) tăng lên `0,10–0,15` ở giai đoạn `2024-04` – `2024-07` (đặc biệt trên Bộ C, `PSI` giữa Train và Test lên tới `0,164–0,293`).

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

### Giải thích dễ hiểu: Tại sao lại chọn 4 kịch bản này thay vì chia cứng 50/30/20?

1. **Nguyên tắc chọn mốc dựa trên "điểm gãy" của dữ liệu:**
   * Từ biểu đồ EDA 17 tháng, dữ liệu không đứng yên mà có **2 điểm chuyển pha rõ rệt**:
     * **Tháng `2023-12`:** Tỷ lệ dùng lại `method_id` cũ tụt từ `91–96%` xuống **`77,7%`** (xuất hiện 22,3% hàm gọi hợp đồng mới).
     * **Tháng `2024-01`:** Số lượng ví đạt đỉnh (**581** ví) và hành vi dùng token ERC-20 (`KS(share_erc20)`) nhảy vọt lên **`0,1497`**.
   * Do đó, thay vì cắt đại một tỷ lệ cố định 50/30/20, ta đặt các mốc `T1` (bắt đầu Val) và `T2` (bắt đầu Test) **xoay quanh 2 điểm chuyển pha này** để kiểm tra mô hình ở cả **4 mức độ khó** tăng/giảm dần của dữ liệu tương lai:
2. **Ý nghĩa từng kịch bản:**
   * **`cut_2023_10_2024_01` (Bài test khắc nghiệt nhất — Dự đoán xa 7 tháng):** Mô hình chỉ được học **7 tháng đầu 2023** (trước khi có biến động `2023-12` và `2024-01`), dùng `Q4/2023` làm Val, rồi phải dự đoán **toàn bộ nửa đầu năm 2024** (gần 50% dữ liệu, nơi ~33% lượt chuyển token là token mới chưa gặp trong Train). Nếu mô hình vẫn giữ điểm tốt ở đây, chứng tỏ nó học được bản chất hành vi chứ không học vẹt.
   * **`cut_2023_11_2024_02` (Kiểm chứng qua điểm gãy `2023-12`):** Đẩy `Val` sang `2023-11 .. 2024-01` để ôm trọn cú sốc hàm mới tháng `2023-12` vào bước chọn ngưỡng/dừng sớm, rồi test từ `2024-02` trở đi. Giúp xem việc `Val` nhìn thấy chuyển pha mới có giúp mô hình thích nghi tốt hơn kịch bản 1 hay không.
   * **`temporal_default` (`2024-01` / `2024-04` — Mốc cân bằng chuẩn):** Đây là ranh giới tự nhiên theo năm: Train trọn **năm 2023** (~50% mẫu), Val trên **Q1/2024** (giai đoạn chuyển pha ERC-20), Test trên **Q2–Q3/2024** (giai đoạn cuối kỳ có `PSI` cao). Dùng làm mốc chính cho RQ2 & RQ3.
   * **`cut_2024_03_2024_05` (Kịch bản nhiều lịch sử nhất):** Cho mô hình học **12 tháng** (gồm cả đầu năm 2024, khi `token` chồng lấn lên tới ~80%) rồi đánh giá trên **3 tháng cuối (`2024-05..07`)**. Giúp trả lời câu hỏi thực tế: *"Nếu hệ thống được cập nhật/huấn luyện lại với dữ liệu gần nhất thì hiệu năng phục hồi được bao nhiêu?"*
