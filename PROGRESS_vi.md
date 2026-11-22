<!-- File: PROGRESS.md -->
# Tiến Độ Dự Án Khóa Luận Tốt Nghiệp

> **Đề tài:** Learning Unified Graph Representations for Ethereum Phishing Detection under Incomplete Labels and Temporal Shifts  
> **Cập nhật:** 22/11/2026  
> **Trạng thái tổng thể:** Đã chuyển sang **cấp tài khoản** với nhãn DaaS (IMC 2025). Pipeline dữ liệu xong **S00–S07**: 6.141 ví P, lịch sử giao dịch đầy đủ, `evidence_time`, và các bước kiểm tra dữ liệu. **Đang chuẩn bị tập U** (S08, S09 đã viết, chưa đưa vào repo). Chưa dựng 3 View cấp tài khoản, chưa có baseline.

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
| 18 | **S08** (đếm tập) và **S09** (lấy mẫu U) | 🟡 Đã viết và test offline, **chưa đưa vào repo, chưa chạy** | Kèm sửa `src/view2/etherscan_client.py` và `scripts/run.py` |
| 19 | S10–S13: lịch sử U, gộp và cắt dữ liệu, View 1, View 2 | ⬜ | |
| 20 | Baseline View 1 / View 2 | ⬜ | |
| 21 | View 3, hợp nhất, nnPU vs PN, hiệu chỉnh, đánh giá | ⬜ | |

---

## 2. Kết quả S00–S07

Nguồn: `reports/daas/*.csv`, `reports/runs/`.

**S00:** bộ DaaS ở commit `fcbd9db2…`, đủ 56 / 6.087 / 1.910 / 87.077 dòng. Kích thước tệp trên Windows lớn hơn bản gốc do git đổi xuống dòng sang CRLF; số dòng không đổi.

**S01:** 1.910/1.910 hợp đồng chia lợi nhuận được tạo từ 02/2023 đến 04/2025. Hai đỉnh: 12/2023–01/2024 và 12/2024–03/2025.

**S02:** 6.143 địa chỉ → 5.931 EOA + 210 EOA có mã EIP-7702 + 2 hợp đồng (loại).

**S03:** 6.141/6.141 ví có `evidence_time`. Nguồn giao dịch bằng chứng: nội bộ 3.146, ERC-20 2.985, thường 10. Trung vị 55 sự kiện mỗi ví. Lần chạy cuối gần như đọc hết từ cache (1.513 lượt gọi mạng, 17.580 lượt đọc cache).

**S04:**

| Số giao dịch trước `evidence_time` | 0 | 1–2 | 3–9 | 10–99 | 100+ |
|---|---|---|---|---|---|
| Số ví | 3.225 | 1.006 | 838 | 901 | 171 |

`evidence_time` tích lũy 51,6% đến hết 03/2024 và 80,7% đến hết 09/2024.

**S05 (2.916 ví có lịch sử):** giao dịch đầu tiên luôn là nhận tiền (token 55,2%, ETH 44,8%). 31,4% số ví có đủ mọi loại hoạt động; 27,6% chỉ nhận token. Hàm hay gọi: `approve`, `transfer`, `execute`, `swap`, `setApprovalForAll`. Giả thuyết **chưa kiểm chứng**: nhóm "chỉ nhận token" có thể là tiền lừa từ những lần trước không có trong danh sách DaaS.

**S06:**

| Δ | % giao dịch chia lợi nhuận còn lại sau t\* | Trung vị mỗi ví | % ví đã "xong việc" |
|---|---|---|---|
| 1 giờ | 95,1 | 75 | 26,2 |
| **1 ngày** | **89,8** | **60** | **33,2** |
| 7 ngày | 70,7 | 20 | 47,1 |
| 30 ngày | 38,8 | 0 | 67,7 |

→ Giữ Δ = 1 ngày làm thiết lập chính. Bên vận hành hoạt động lâu hơn hẳn (trung vị 33 ngày, 964 giao dịch chia lợi nhuận) so với bên thuê dịch vụ (9 ngày, 4 giao dịch).

**S07:** 1.499 ví (toàn bộ thuộc nhóm dùng một lần, chiếm 46,5% nhóm này) không còn giao dịch nào trước t\* khi xóa giao dịch chia lợi nhuận → **bộ B có 4.642 ví P**.

**Ghi chú về bằng chứng:** mọi lần chạy ghi `git_dirty: true` do lỗi của `scripts/run.py` (thư mục `reports/runs/` vừa tạo bị tính là thay đổi). Các lần chạy cùng commit `b012964c` nên vẫn truy được code. Bản sửa nằm trong mục 18. Các lần chạy hỏng (bị ngắt, thiếu pandas) được giữ lại làm bằng chứng quá trình.

---

## 3. Thiết kế đã chốt

| Bộ | Δ | Ví P | Vai trò |
|---|---|---|---|
| A | 1 ngày | 6.141 | Chính |
| B | 1 ngày, xóa mọi giao dịch chia lợi nhuận trước t\* ở P và U, cả 3 View | 4.642 | Kiểm tra vòng lặp nhãn |
| C | 0 | 2.916 (≥ 1 giao dịch trước `evidence_time`) | Phát hiện trước lần lừa đầu |

- **Mốc chia** theo tháng của t\*: T1 = 01/04/2024, T2 = 01/10/2024; dùng chung cho A, B, C.

  | Tập | Giai đoạn | Số ví P (bộ A) |
  |---|---|---:|
  | Train | đến hết 03/2024 | 3.169 |
  | Validation | 04/2024 – 09/2024 | 1.784 |
  | Test | 10/2024 – 04/2025 | 1.188 |

  (Tính theo tháng `evidence_time`; S08 sẽ tính lại chính xác.)
- **Tập U:** ví người dùng ngẫu nhiên không thuộc DaaS, lấy ngược từ t\* của từng ví P (cửa sổ 24 giờ trước t\*), gán cùng t\* và cùng tập. Trước mắt dùng một phương pháp thu thập (Etherscan API). Chạy k = 2 trước; sau đó k = 10 (giữ nguyên 2 ví đầu).
- **Quy tắc chung:** giữ ví có ≥ 1 giao dịch trước t\*; mọi xử lý giống nhau cho P và U; không dùng đặc trưng suy ra từ nhãn hoặc trạng thái hiện tại.
- **Câu hỏi nghiên cứu** (chi tiết: [`docs/RESEARCH_DESIGN_VI.md`](docs/RESEARCH_DESIGN_VI.md)):
  - **RQ1 – Khái quát hóa theo thời gian:** chia ngẫu nhiên vs chia theo thời gian, cùng đặc trưng và mô hình.
  - **RQ2 – Nhãn không đầy đủ:** PN vs nnPU, cùng bộ mã hóa và bộ dữ liệu, nhiều mức thiếu nhãn, đặc biệt khi đánh giá ngoài khoảng thời gian huấn luyện.
  - **RQ3 – Biểu diễn đa góc nhìn hợp nhất:** View 1, View 2, View 3 vs hợp nhất, cùng giao thức đánh giá.

---

## 4. Việc cần làm tiếp (theo thứ tự)

1. **Đưa S08, S09 vào repo** cùng bản sửa `scripts/run.py` và `src/view2/etherscan_client.py`; chạy test; commit.
2. **Chạy S08** để có số ví mỗi tập cho bộ A và C (không gọi API).
3. **Chạy thử S09** với 20 ví P (`--limit-p 20 --k 2`), kiểm tra kết quả, rồi chạy toàn bộ bộ A với k = 2 (khoảng 25 nghìn lượt gọi).
4. **Viết S10**: thu lịch sử U giống hệt P, có quy tắc loại ví hoạt động cực nhiều áp dụng cho cả P và U.
5. **Viết S11**: `samples.csv` + bảng giao dịch đã cắt tại t\* cho bộ A, B, C.
6. **Viết S12, S13**: đặc trưng View 1 cấp tài khoản; chuỗi View 2 (bỏ `is_pre_deploy`, thêm `is_new_counterparty`, `log_cum_net_eth`).
7. **Baseline**: LR / XGBoost trên View 1, GRU trên View 2; chia ngẫu nhiên vs theo thời gian.
8. View 3, hợp nhất 3 View, nnPU vs PN, hiệu chỉnh xác suất, đánh giá theo bộ A/B/C và theo nhóm (vai trò, độ dài lịch sử).

**Dọn repo:** thêm `.venv-*/`, `source_dump.txt`, `daas_results.zip` vào `.gitignore` (hiện đang nằm ở thư mục gốc và chưa bị ignore).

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
