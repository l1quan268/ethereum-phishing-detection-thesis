# Ghi chú Giải thích EDA 17 Tháng & Các Mốc Temporal Cutoff (RQ1)

> Tài liệu tổng hợp ngắn gọn để trình bày và giải thích với giảng viên dựa trên số liệu thực tế từ [`eda_17months.md`](reports/benchmark_daas/eda_17months.md), [`eda_17months_monthly.csv`](reports/benchmark_daas/eda_17months_monthly.csv), và [`eda_17months_cutoffs.csv`](reports/benchmark_daas/eda_17months_cutoffs.csv).

---

## 1. Giải thích chi tiết 3 Panel trên hình EDA (`eda_17months_overview.png`)

![EDA 17 tháng trên Bộ A](reports/benchmark_daas/figures/eda_17months_overview.png)

### Giải thích các đường trên hình
* **3 đường nét chấm dọc xuyên suốt cả 3 Panel** đánh dấu các mốc chuyển pha & cắt thời gian chính:
  * **Đường dọc xám (`2023-10`):** Mốc `T1` của kịch bản dài hạn `cut_2023_10_2024_01`.
  * **Đường dọc tím (`2024-01`):** Ranh giới chuyển năm 2024 (đỉnh mẫu & cú nhảy `KS`), đồng thời là `T2` của `cut_2023_10_2024_01` và `T1` của `temporal_default`.
  * **Đường dọc xanh lá (`2024-04`):** Mốc `T2` của `temporal_default` (bắt đầu tập `Test` chuẩn Q2–Q3/2024).

### Panel A: Phân bố số lượng mẫu `P` và `BE` theo tháng
* **Nó đo cái gì?** Đếm số ví Phishing (`P`, màu cam) và ví nền (`BE`, màu xanh) theo tháng của mốc thời gian $t^*$ (`t_star_month`), từ `2023-03` đến `2024-07`.
* **Căn cứ & Ý nghĩa:**
  * Giai đoạn đầu (`2023-03` – `2023-05`) dữ liệu rất thưa (`42`, `179`, `352` ví, tổng cộng chỉ **8,7%** toàn bộ tập), không đủ dày để dùng làm tập Train độc lập.
  * Từ `2023-06` trở đi lượng ví ổn định (`354–527`/tháng) và đạt đỉnh **`581` ví** vào **`2024-01`**.
  * Tỷ lệ `P / (P + BE)` mỗi tháng luôn giữ ổn định quanh **~34,8%** (do mỗi ví `P` được ghép tỷ lệ cố định `BE` cùng cửa sổ 24h), đảm bảo khi chia theo tháng thì không bị lệch tỷ lệ nhãn.

### Panel B: Độ chồng lấn đặc trưng so với quá khứ (`method_id` & `token_address`)
* **Nó tính như thế nào?**
  * Với từng tháng $m$, gom toàn bộ các hàm gọi hợp đồng (`method_id`) và địa chỉ token ERC-20 (`token_address`) **đã từng xuất hiện từ tháng đầu tiên đến tháng $m-1$**.
  * Kiểm tra xem trong tháng $m$ có bao nhiêu % giao dịch (`by event`) hoặc bao nhiêu % loại hàm/token (`unique vocab`) là đồ "cũ" (chồng lấn với quá khứ); phần còn lại chính là **tỷ lệ đặc trưng mới**.
* **Ý nghĩa từng đường & cách giải thích với giảng viên:**
  * **Đường xanh dương liền nét (`method_id overlap (by event %)` — chấm tròn):** Tính trên **tổng số lượt gọi hàm** trong tháng $m$, có bao nhiêu % lượt rơi vào các `method_id` đã gặp ở quá khứ. Vì các hàm phổ biến (`transfer`, `approve`...) được gọi lặp lại rất nhiều nên đường này thường cao (`91–96%`). Đúng vào **`2023-12`**, nó **rơi đột ngột xuống `77,7%`** — nghĩa là **22,3% lượt gọi hàm trong tháng 12 là hàm hoàn toàn mới**, báo hiệu sự đổi mới công cụ/hợp đồng lừa đảo.
  * **Đường xanh dương nét đứt (`method_id overlap (unique vocab %)` — tam giác):** Tính trên **số loại hàm phân biệt** (mỗi `method_id` chỉ tính 1 lần, không nhân theo số lượt gọi). Đường này thấp hơn hẳn (`49–74%`) vì mỗi tháng luôn phát sinh nhiều hàm ngách mới gọi ít lần — giải thích vì sao `v01_build_sequences.py` chỉ giữ từ vựng phổ biến trên `train` và gán `<unk>` cho hàm hiếm.
  * **Đường xanh lá liền nét (`token_address overlap (by event %)` — ô vuông):** Tính trên **tổng số lượt chuyển ERC-20**, có bao nhiêu % lượt rơi vào các token đã thấy trước đó. Đường này dao động `48–88%`, cho thấy mỗi tháng vẫn có `12–25%` lượt chuyển là token mới $\rightarrow$ mô hình không được phép học thuộc định danh token mà phải học hành vi.

### Panel C: Dịch chuyển phân phối hành vi (`KS` và `PSI`) so với đầu kỳ
* **Nó tính như thế nào? (Căn cứ thống kê kiểm định Data Drift)**
  * Lấy 3 tháng đầu (`2023-03` – `2023-05`) làm **phân phối nền (baseline)**, rồi so sánh từng tháng sau đó với nền này bằng 2 chỉ số:
    1. **`KS(share_erc20)` (Kolmogorov–Smirnov):** Đo **khoảng cách lớn nhất** giữa 2 đường phân phối tích lũy của *tỷ trọng giao dịch ERC-20 trên mỗi ví* (`share_erc20 = số tx ERC-20 / tổng số tx`). `KS` càng lớn nghĩa là thói quen dùng ERC-20 ở tháng đó càng khác xa đầu kỳ.
    2. **`PSI(n_events)` (Population Stability Index):** Đo mức độ thay đổi phân phối *tổng số giao dịch mỗi ví* (`n_events`), tính bằng $\sum (Q_i - P_i) \ln(Q_i / P_i)$ qua 10 khoảng phân vị. Quy ước chuẩn: $\text{PSI} < 0{,}1$ là ổn định, **$0{,}1 \le \text{PSI} < 0{,}25$ là dịch chuyển trung bình**, **$\ge 0{,}25$ là dịch chuyển mạnh**.
* **Ý nghĩa từng đường & cách giải thích với giảng viên:**
  * **Đường tím (`KS(share_erc20) vs early baseline` — chấm tròn):** Theo dõi mức khác biệt phân phối của *tỷ trọng giao dịch ERC-20* qua từng tháng so với đầu 2023 (tháng `2023-03` chỉ có 42 mẫu nên dao động thống kê lớn). Từ mức thấp `0,066` ở `2023-12`, đường tím **nhảy vọt gấp hơn 2 lần lên `0,150` vào `2024-01`** và giữ cao suốt quý 1/2024 (`0,115–0,131`) $\rightarrow$ chứng minh cơ cấu dòng tiền dịch chuyển mạnh sang ERC-20 từ đầu 2024.
  * **Đường cam (`PSI(n_events) vs early baseline` — hình thoi):** Theo dõi mức trôi dạt phân phối của *tổng số giao dịch mỗi ví*. Đường cam nằm dưới `0,10` trong hầu hết năm 2023 (ổn định), rồi vượt ngưỡng **`0,10–0,15`** trong giai đoạn `2024-04` – `2024-07` trên Bộ A (và đạt **`0,164–0,293`** khi so Train với Test trên Bộ C) — khẳng định hiện tượng **temporal distribution shift** là có thật trên dữ liệu của đề tài.

> **Câu chốt ngắn gọn:** *"Dựa trên 3 thước đo định lượng qua 17 tháng, chúng em phát hiện 2 điểm gãy rõ rệt: tháng `2023-12` xuất hiện 22,3% `method_id` mới (`overlap` tụt xuống 77,7%), và tháng `2024-01` có cú dịch chuyển mạnh về tỷ trọng ERC-20 (`KS` nhảy lên 0,150) kèm mức tăng `PSI` vượt ngưỡng 0,10 ở các tháng cuối 2024. Vì vậy thay vì chia cứng 50/30/20, chúng em đặt 4 mốc cutoff xoay quanh 2 điểm chuyển pha này để kiểm chứng toàn diện khả năng tổng quát hóa theo thời gian của mô hình Fusion."*

---

## 2. Tại sao lại chọn 4 kịch bản Temporal Cutoff này?

![4 kịch bản Temporal Cutoff trên Bộ A](reports/benchmark_daas/figures/eda_17months_cutoffs.png)

1. **`cut_2023_10_2024_01` (Khắc nghiệt nhất — dự đoán xa 7 tháng):** Chỉ train 7 tháng đầu 2023 (trước mọi biến động), Val trên Q4/2023, rồi Test trên **toàn bộ năm 2024** (~50% mẫu, ~33% token mới) để đo khả năng tổng quát hóa dài hạn.
2. **`cut_2023_11_2024_02` (Ôm điểm gãy `2023-12` vào Val):** Đưa cú sốc hàm mới tháng `2023-12` vào `Val` (`2023-11..2024-01`), Test từ `2024-02` trở đi để kiểm tra tác dụng của việc hiệu chỉnh ngưỡng/dừng sớm qua điểm chuyển pha.
3. **`temporal_default` (`2024-01` / `2024-04` — Mốc chuẩn cân bằng):** Train trọn năm 2023 (~50%), Val trên Q1/2024 (chuyển pha ERC-20), Test trên Q2–Q3/2024 (cuối kỳ); dùng làm mốc chính cho RQ2 & RQ3.
4. **`cut_2024_03_2024_05` (Mở rộng lịch sử train):** Train 12 tháng (chồng lấn token ~80%), Test 3 tháng cuối (`2024-05..07`) để đo mức phục hồi hiệu năng khi hệ thống được cập nhật dữ liệu gần nhất.

---

## 3. Áp dụng chung cho cả Bộ A, Bộ B và Bộ C

4 mốc thời gian `T1, T2` ở trên **được dùng chung cho cả 3 bộ A, B và C** (vì cả 3 bộ đều trải trên cùng 17 tháng `2023-03` – `2024-07` và cần chung mốc thời gian để so sánh công bằng). Toàn bộ file split đã được sinh sẵn tại `data/processed/splits/set_A/`, `set_B/`, `set_C/`.

| Bộ | Kịch bản (`T1` / `T2`) | Train / Val / Test (mẫu) | Tỷ lệ (%) | `token` overlap (Te $\cap$ Tr) | `PSI(n_events)` | `KS(share_erc20)` |
|---|---|---:|---:|---:|---:|---:|
| **A** | `cut_2023_10_2024_01` | 2.073 / 1.226 / 3.284 | 31.5 / 18.6 / 49.9 | 67.4% | 0.034 | 0.118 |
| **A** | `cut_2023_11_2024_02` | 2.451 / 1.429 / 2.703 | 37.2 / 21.7 / 41.1 | 69.3% | 0.029 | 0.104 |
| **A** | `temporal_default` (`2024-01`/`04`) | 3.299 / 1.561 / 1.723 | 50.1 / 23.7 / 26.2 | 74.2% | 0.016 | 0.079 |
| **A** | `cut_2024_03_2024_05` | 4.333 / 986 / 1.264 | 65.8 / 15.0 / 19.2 | 79.8% | 0.030 | 0.052 |
| **B** | `cut_2023_10_2024_01` | 1.681 / 880 / 2.450 | 33.5 / 17.6 / 48.9 | 67.2% | 0.066 | 0.095 |
| **B** | `cut_2023_11_2024_02` | 1.962 / 1.082 / 1.967 | 39.2 / 21.6 / 39.3 | 69.1% | 0.067 | 0.098 |
| **B** | `temporal_default` (`2024-01`/`04`) | 2.561 / 1.219 / 1.231 | 51.1 / 24.3 / 24.6 | 73.9% | 0.036 | 0.086 |
| **B** | `cut_2024_03_2024_05` | 3.389 / 722 / 900 | 67.6 / 14.4 / 18.0 | 79.6% | 0.061 | 0.083 |
| **C** | `cut_2023_10_2024_01` | 810 / 381 / 1.175 | 34.2 / 16.1 / 49.7 | 66.8% | **0.293** | 0.108 |
| **C** | `cut_2023_11_2024_02` | 906 / 508 / 952 | 38.3 / 21.5 / 40.2 | 69.2% | **0.293** | 0.110 |
| **C** | `temporal_default` (`2024-01`/`04`) | 1.191 / 580 / 595 | 50.3 / 24.5 / 25.1 | 74.1% | **0.164** | 0.096 |
| **C** | `cut_2024_03_2024_05` | 1.588 / 321 / 457 | 67.1 / 13.6 / 19.3 | 79.6% | **0.179** | 0.080 |

* **Set B** có tỷ lệ chia và độ chồng lấn gần giống Set A (`~34–68%` Train, `token overlap 67–80%`), `PSI` cao hơn Set A một chút (`0,036–0,067`).
* **Set C** có tỷ lệ chia tương đương, nhưng **`PSI(n_events)` dịch chuyển rất mạnh (`0,164–0,293`)** — đặc biệt ở 2 mốc đầu (`0,293 > 0,25`), cho thấy lịch sử trước `evidence_time` của năm 2024 khác biệt rất lớn về quy mô giao dịch so với năm 2023.
