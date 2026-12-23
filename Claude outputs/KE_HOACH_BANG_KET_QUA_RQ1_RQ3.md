# Kế hoạch bảng và biểu đồ kết quả thực nghiệm (RQ1–RQ3)

> Chốt trước khi chạy đồng loạt. Mọi bảng và biểu đồ lấy số từ `reports/results/` do `src/analysis/` sinh ra.

## Quy ước chung

- **Mô hình:** các dòng "View 1/2/3" là tổ hợp `1`, `2`, `3` chạy trong **cùng khung Fusion** (`src/fusion/train_fusion.py`) với `123`: cùng đầu phân loại, cùng giao thức. Không dùng số từ các script View chạy riêng.
- **Thống kê:** `mean ± std` qua 3 seed (`0, 1, 2`), làm tròn 3 chữ số. Cột Random là 3 lần chia (`random_seed0/1/2`) × 3 seed.
- **Ngưỡng:** `t_val` = ngưỡng cho Macro-F1 cao nhất trên **Val cố định (01–03/2024)**. Mọi chỉ số được chấm trên **Test cố định (04–07/2024)**, trừ khi ghi rõ là Val.
- **Giao thức huấn luyện:**
  - loss PN-count (BCE không trọng số) hoặc nnPU (π_U = (1−c)π/(1−cπ), batch phân tầng L/U);
  - tối đa 200 epoch, patience 20, chọn checkpoint theo PR-AUC trên Val (`> best + 1e-12`);
  - View 3: `B_k64`, bỏ đặc trưng `truncated` (mặc định).
- **Bộ dữ liệu:** A là bộ chính. B (bỏ giao dịch chia lợi nhuận) và C (cắt trước bằng chứng) dùng để kiểm tra độ vững.
- **Mốc mặc định:** `10m_full` = `temporal_default` (Train 03–12/2023).

| Cửa sổ | Train | Val | Test |
|---|---|---|---|
| `10m_full` | 03–12/2023 | 01–03/2024 | 04–07/2024 |
| `6m_recent` | 07–12/2023 | 01–03/2024 | 04–07/2024 |
| `4m_recent` | 09–12/2023 | 01–03/2024 | 04–07/2024 |
| `4m_early` | 03–06/2023 | 01–03/2024 | 04–07/2024 |
| `random_seed0/1/2` | chia ngẫu nhiên theo `group_id`, cùng kích thước với `10m_full` | | |

---

## Bảng 0 — Quy mô dữ liệu (trình bày trước các RQ)

| Tập / Cửa sổ | Thời gian | Bộ A (Tổng / P) | Bộ B (Tổng / P) | Bộ C (Tổng / P) |
|---|---|---:|---:|---:|
| Train `10m_full` | 03–12/2023 | — | — | — |
| Train `6m_recent` | 07–12/2023 | — | — | — |
| Train `4m_recent` | 09–12/2023 | — | — | — |
| Train `4m_early` | 03–06/2023 | — | — | — |
| Val | 01–03/2024 | — | — | — |
| Test | 04–07/2024 | — | — | — |

---

## RQ1 — Học từ quá khứ có phát hiện được ví lừa đảo về sau không?

### Bảng 1 — PR-AUC theo cách chia và cửa sổ huấn luyện (Bộ A, `c = 1.0`, PN-count)

| Mô hình | Random | `10m_full` | `6m_recent` | `4m_recent` | `4m_early` | `Δ_random` | `Δ_decay` |
|---|---:|---:|---:|---:|---:|---:|---:|
| View 1 (`1`) | — | — | — | — | — | — | — |
| View 2 (`2`) | — | — | — | — | — | — | — |
| View 3 (`3`) | — | — | — | — | — | — | — |
| **Fusion `123`** | — | — | — | — | — | — | — |

*`Δ_random` = 10m_full − Random; `Δ_decay` = 4m_recent − 4m_early.*

**Trả lời:**
- Học từ quá khứ có phát hiện tốt ở tương lai không? Xem cột `10m_full` so với mức đoán mò (tỉ lệ P trong Test).
- Chia ngẫu nhiên đẹp giả tạo bao nhiêu? Xem `Δ_random`.
- Dữ liệu cũ làm hiệu năng giảm bao nhiêu? Xem `Δ_decay`.
- Nên học lịch sử dài hay dữ liệu gần? So `10m_full`, `6m_recent`, `4m_recent`.
- Fusion có bền hơn các góc nhìn đơn lẻ trước drift không? So `Δ_random` và `Δ_decay` của `123` với `1`, `2`, `3`.

### Bảng 2 — Fusion 123 tại ngưỡng thực tế và qua 3 bộ (`10m_full`, `c = 1.0`, PN-count)

| Bộ | `PR-AUC (Val)` | `PR-AUC (Test)` | `Δ (Test − Val)` | `Macro-F1 (t_val)` | `Recall_P (t_val)` | `ECE ↓` |
|---|---:|---:|---:|---:|---:|---:|
| A — Random (mốc) | — | — | — | — | — | — |
| A | — | — | — | — | — | — |
| B | — | — | — | — | — | — |
| C | — | — | — | — | — | — |

**Trả lời:**
- Sang giai đoạn mới thì hiệu năng tụt bao nhiêu? Xem `Δ (Test − Val)` so với dòng Random.
- Drift làm hỏng xếp hạng hay làm hỏng ngưỡng và xác suất? So PR-AUC với Macro-F1, Recall_P và ECE.
- Kết luận có đứng vững trên B và C không?

---

## RQ2 — Khi thiếu nhãn, nnPU có giúp giữ hiệu năng không?

### Bảng 3 — PR-AUC của PN-count và nnPU theo tỉ lệ giữ nhãn (Bộ A, `10m_full`)

| Mô hình | `c = 1.0` | `c = 0.5` PN / nnPU | `c = 0.25` PN / nnPU | Tụt PN (`0.25 − 1.0`) | `Δ (nnPU − PN) @ 0.25` |
|---|---:|---:|---:|---:|---:|
| View 1 (`1`) | — | — / — | — / — | — | — (x/3) |
| View 2 (`2`) | — | — / — | — / — | — | — (x/3) |
| View 3 (`3`) | — | — / — | — / — | — | — (x/3) |
| **Fusion `123`** | — | — / — | — / — | — | — (x/3) |

*Ở `c = 1.0`, nnPU trùng PN (π_U = 0). (x/3) là số seed nnPU thắng PN.*

**Trả lời:**
- Thiếu nhãn gây hại bao nhiêu? Xem cột "Tụt PN".
- nnPU có bù lại được không, và có ổn định không? Xem cột Δ và số seed thắng.
- Kết hợp nhiều góc nhìn có chịu thiếu nhãn tốt hơn không? So mức tụt của `123` với các góc nhìn đơn lẻ.

### Bảng 4 — Ảnh hưởng lên quyết định và xác suất của Fusion 123 (`10m_full`, Bộ A và B)

| Bộ | Cấu hình | `PR-AUC` | `Recall_P` | `Precision_P` | `ECE ↓` |
|---|---|---:|---:|---:|---:|
| A | `c = 1.0` · PN | — | — | — | — |
| A | `c = 0.25` · PN | — | — | — | — |
| A | `c = 0.25` · nnPU | — | — | — | — |
| B | `c = 1.0` · PN | — | — | — | — |
| B | `c = 0.25` · PN | — | — | — | — |
| B | `c = 0.25` · nnPU | — | — | — | — |

**Trả lời:**
- Coi ví chưa gắn nhãn là âm có làm bỏ sót ví lừa đảo nhiều hơn không? Xem Recall_P.
- nnPU có khắc phục được ở mức ngưỡng và xác suất không? Xem Recall_P và ECE.
- Kết luận có giữ nguyên trên bộ B không?

---

## RQ3 — Mỗi góc nhìn đóng góp bao nhiêu?

### Bảng 5 — Ablation 7 tổ hợp (`10m_full`)

| Tổ hợp | Vai trò | A: `PR-AUC` | A: `Δ vs 123` | B: `PR-AUC` | B: `Δ vs 123` | A (`c=0.25`, nnPU): `PR-AUC` |
|---|---|---:|---:|---:|---:|---:|
| `1` | Chỉ thống kê | — | — | — | — | — |
| `2` | Chỉ chuỗi | — | — | — | — | — |
| `3` | Chỉ đồ thị | — | — | — | — | — |
| `12` | Bỏ đồ thị | — | — | — | — | — |
| `13` | Bỏ chuỗi | — | — | — | — | — |
| `23` | Bỏ thống kê | — | — | — | — | — |
| **`123`** | **Đầy đủ** | — | 0.000 | — | 0.000 | — |

*Cột A và B tính ở `c = 1.0`, PN-count.*

**Trả lời:**
- Bỏ mỗi góc nhìn thì mất bao nhiêu? Xem các dòng `12`, `13`, `23`.
- Kết hợp có hơn góc nhìn đơn lẻ mạnh nhất không?
- Đóng góp có còn đúng khi bỏ tín hiệu chia lợi nhuận không? So cột A với cột B.
- Kết hợp có quan trọng hơn khi nhãn ít không? Xem cột `c = 0.25`.

### Bảng 6 — PR-AUC theo nhóm ví trên Test (Bộ A, `10m_full`, `c = 1.0`, PN-count)

| Nhóm ví | Số P / `n` | View 1 | View 2 | View 3 | **Fusion `123`** | `Δ (123 − tốt nhất đơn lẻ)` |
|---|---:|---:|---:|---:|---:|---:|
| Chuỗi `≤ 2` sự kiện | — | — | — | — | — | — |
| Chuỗi `> 2` sự kiện | — | — | — | — | — | — |
| Đối tác `1–2` | — | — | — | — | — | — |
| Đối tác `> 2` | — | — | — | — | — | — |

*Chỉ so các mô hình trong cùng một dòng. Nhóm có dưới 30 ví P được đánh dấu "ít mẫu". Ranh giới nhóm được chốt trước khi chạy.*

**Trả lời:** Fusion hơn các góc nhìn đơn lẻ ở loại ví nào? Bảng này giải thích **vì sao** kết hợp có lợi.

---

## Biểu đồ

| Mã | Biểu đồ | RQ | Nguồn |
|---|---|---|---|
| F1 | PR-AUC (Test) theo cửa sổ huấn luyện, mỗi mô hình một đường; Random là điểm riêng | RQ1 | Bảng 1 |
| F2 | PR-AUC của Fusion 123 theo **từng tháng t\*** trong Test (04–07/2024), so `10m_full` với `4m_early` | RQ1 | predictions |
| F3 | Biểu đồ hiệu chỉnh (reliability diagram) của Fusion 123: Random so với `10m_full` | RQ1 | predictions |
| F4 | PR-AUC theo `c` (1.0, 0.5, 0.25), PN nét liền và nnPU nét đứt, mỗi mô hình một màu | RQ2 | Bảng 3 |
| F5 | Recall_P theo `c` của Fusion 123, PN so với nnPU, bộ A và B | RQ2 | Bảng 4 |
| F6 | Cột `Δ PR-AUC vs 123` của 6 tổ hợp, bộ A cạnh bộ B | RQ3 | Bảng 5 |
| F7 | Cột nhóm theo nhóm ví (Bảng 6), 4 mô hình | RQ3 | Bảng 6 |
| F8 | Phân bố trọng số attention α theo góc nhìn, tách P/BE, Val/Test (minh họa) | RQ3 | alpha |

## Ma trận chạy

| Phần | Bộ | Tổ hợp | Cửa sổ | Loss × c | Seed | Số lần chạy |
|---|---|---|---|---|---|---:|
| RQ1 | A | 1, 2, 3, 123 | 4 cửa sổ + 3 random | PN × 1.0 | 3 | 84 |
| RQ1 | B, C | 123 | `10m_full` | PN × 1.0 | 3 | 6 |
| RQ2 | A | 1, 2, 3, 123 | `10m_full` | {PN, nnPU} × {0.5, 0.25} | 3 | 48 |
| RQ2 | B | 123 | `10m_full` | {PN, nnPU} × 0.25 | 3 | 6 |
| RQ3 | A | 12, 13, 23 | `10m_full` | PN × 1.0 | 3 | 9 |
| RQ3 | A | 12, 13, 23 | `10m_full` | nnPU × 0.25 | 3 | 9 |
| RQ3 | B | 1, 2, 3, 12, 13, 23 | `10m_full` | PN × 1.0 | 3 | 18 |
| **Tổng** | | | | | | **180** |

Các ô dùng chung giữa các RQ chỉ chạy một lần. Ví dụ: `123` ở A, `10m_full`, c = 1.0 dùng cho cả Bảng 1, 2, 3, 4, 5 và 6.
