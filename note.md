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
  * Tháng đầu `2023-03` chỉ có **`42` mẫu** (`med_age_p = 10,45` ngày trong khi các tháng sau `~1,0` ngày), nên giai đoạn `2023-03` – `2023-05` (8,7% dữ liệu) **không đủ đại diện** để làm mốc nền so sánh hay làm tập Train độc lập.
  * Từ `2023-06` trở đi lượng ví ổn định (`354–527`/tháng) và đạt đỉnh **`581` ví** vào **`2024-01`**.
  * Tỷ lệ `P / (P + BE)` mỗi tháng luôn giữ ổn định quanh **~34,8%** (do cơ chế ghép `BE` theo `P`), đảm bảo khi chia theo tháng thì không bị lệch tỷ lệ nhãn.

### Panel B: Độ chồng lấn đặc trưng so với quá khứ (`method_id` & `token_address`)
* **Nó tính như thế nào?**
  * Với từng tháng $m$, gom toàn bộ các hàm gọi hợp đồng (`method_id`) và địa chỉ token ERC-20 (`token_address`) **đã từng xuất hiện từ tháng đầu tiên đến tháng $m-1$**.
  * Kiểm tra xem trong tháng $m$ có bao nhiêu % giao dịch (`by event`) hoặc bao nhiêu % loại hàm/token (`unique vocab`) là đồ cũ (chồng lấn với quá khứ); phần còn lại là **tỷ lệ đặc trưng mới**.
* **Ý nghĩa & Cách trình bày trung thực với giảng viên:**
  * **Đường xanh dương liền nét (`method_id overlap (by event %)` — chấm tròn):** Giữ mức `0,911–0,958` từ `06/23` đến `11/23`, tụt **duy nhất 1 tháng** ở `2023-12` xuống **`0,7771`** rồi hồi lại ngay **`0,9538`** ở `01/24`. Không kết luận `2023-12` là "điểm gãy chế độ" vì đường nét đứt `unique vocab` chỉ biến động rất nhẹ (`0,5801 → 0,5522 → 0,6120`) — nghi do vài ví gọi nhiều lần hợp đồng mới kéo xuống (cần kiểm chứng bằng mục `2a`, `2b`).
  * **Đường xanh dương nét đứt (`method_id overlap (unique vocab %)` — tam giác):** Tính trên **số loại hàm phân biệt** (không nhân theo số lượt gọi), dao động `49–74%` vì mỗi tháng phát sinh nhiều hàm ngách gọi ít lần — giải thích vì sao `v01_build_sequences.py` dùng `<unk>` cho hàm hiếm.
  * **Đường xanh lá liền nét (`token_address overlap (by event %)` — ô vuông):** Tăng đều theo thời gian (`67,4% → 79,8%` qua các cutoff), nhưng vẫn luôn có `12–25%` lượt chuyển mỗi tháng là token mới $\rightarrow$ mô hình không được phép học thuộc định danh token.

### Panel C: Dịch chuyển phân phối hành vi (`KS` và `PSI`)
* **Nó tính như thế nào?**
  1. **`KS(share_erc20)` (Kolmogorov–Smirnov):** Khoảng cách lớn nhất giữa 2 hàm phân phối tích lũy của *tỷ trọng giao dịch ERC-20 trên mỗi ví*.
  2. **`PSI(n_events)` (Population Stability Index):** Đo mức thay đổi phân phối *tổng số giao dịch mỗi ví* qua 10 khoảng phân vị ($\text{PSI} < 0{,}1$: ổn định; $0{,}1 \le \text{PSI} < 0{,}25$: dịch chuyển trung bình; $\ge 0{,}25$: mạnh).
* **Ý nghĩa & Cách trình bày trung thực với giảng viên:**
  * **Lưu ý mốc nền trên hình:** Hình hiện tại đang so với `2023-03..05` (chứa tháng `2023-03` chỉ có 42 mẫu nên không đại diện). Hơn nữa, **`KS(share_erc20)` đã tiệm cận mức `0,11` từ giữa năm 2023** (`0,1106` ở `06/23`, `0,1065` ở `07/23`) trước khi lên `0,1497` (`01/24`) và `0,1314` (`03/24`) — tức `01/24` chỉ là tăng nhẹ, **không phải** "nhảy vọt đột biến".
  * **Độ trôi thực tế giữa `Train` và `Test`:** Theo bảng `eda_17months_cutoffs.csv`, `psi_events_tr_vs_te` ở **Bộ A (`0,0161–0,0335`)** và **Bộ B (`0,0359–0,0665`)** đều `< 0,1` (nhẹ/ổn định); **chỉ Bộ C (`0,1642–0,2927`)** mới có dịch chuyển phân phối rõ rệt.

> **Tóm tắt trung thực để trình bày:** *"Trên Bộ A và B, phân phối số sự kiện giữa Train và Test khá ổn định (`PSI < 0,07`), mức chồng lấn `method_id` giữ phẳng quanh `90–92%`, còn `token` overlap tăng dần từ `67,4%` lên `79,8%`; riêng Bộ C mới thể hiện độ trôi mạnh (`PSI = 0,16–0,29`). Để không trộn lẫn độ khó tập Test với khoảng cách thời gian, nhóm sẽ bổ sung bộ phân tích `2a–2f` (đặc biệt là Adversarial Validation `2e` và thiết kế cố định tập Test `05–07/2024` ở `2f`)."*

---

## 2. Đánh giá 4 kịch bản Temporal Cutoff hiện có & Kế hoạch `2f`

![4 kịch bản Temporal Cutoff trên Bộ A](reports/benchmark_daas/figures/eda_17months_cutoffs.png)

4 kịch bản trên khác nhau chủ yếu ở **độ dài Train** (`31,5% → 65,8%`) và **độ xa Test** (`49,9% → 19,2%`), trong khi `method_overlap_ev_te_in_tr` gần như phẳng (`0,904–0,916` ở Bộ A) và `token_overlap_ev_te_in_tr` tăng đều (`0,674 → 0,798`).

* **Hạn chế khi so sánh trực tiếp 4 kịch bản:** Vì `pct_test` co từ `49,9%` (7 tháng) xuống `19,2%` (3 tháng), tập Test thay đổi làm trộn lẫn *độ khó tập Test* với *khoảng cách thời gian*.
* **Hướng khắc phục (`2f`):** Thiết kế thêm bộ split **cố định tập Test (`05–07/2024`)** và **cố định tập Val (`03–04/2024`)** tương ứng `cut_2024_03_2024_05`, chỉ thay đổi độ dài/vị trí cửa sổ Train ở quá khứ để đo thuần túy ảnh hưởng của khoảng cách thời gian trong RQ1.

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
