<!-- File: PROGRESS.md -->
# Tiến Độ Dự Án Khóa Luận Tốt Nghiệp

> **Đề tài:** Learning Unified Graph Representations for Ethereum Phishing Detection under Incomplete Labels and Temporal Shifts  
> **Cập nhật:** 07/12/2026  
> **Trạng thái tổng thể:** Đã hoàn thiện **Benchmark & PU Masks** (bộ A/B/C), **View 1** (`src/view1_account/`), **EDA 17 tháng & Shared Splits** (`data/processed/splits/`), **View 2** (`src/view2_sequence/` tách `View2SequenceEncoder` & hỗ trợ `--split-file`), và **khung Fusion end-to-end** (`src/fusion/` hỗ trợ đủ 7 cấu hình ablation + PN/nnPU). Kiểm thử đạt **23/23 passed**; đã smoke test thành công trên Bộ A (`combos 1, 2, 12`). Đang chờ ghép **View 3** và chạy full ma trận thực nghiệm **RQ1–RQ3**.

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
| 23 | **Kiểm thử & Smoke test** | ✅ (07/12/2026) | **23/23 tests pass** (`test_fusion.py`, `test_view2_v01.py`, `test_view2_v02.py`, `test_shared_splits.py`); smoke test Bộ A (`combos 1, 2, 12`, `temporal_default`) đạt `[OK]` |
| 24 | Tích hợp **View 3** & chạy full **RQ1–RQ3** | ⬜ | Đang chờ encoder/embedding View 3 và chạy full ma trận thực nghiệm |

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

## 4. Quy trình phối hợp & Lưu ý khi Merge cho Partner View 1

* **Bảo toàn dữ liệu gốc:** Tuyệt đối **không sửa** `samples_{A,B,C}.csv` (`dataset_loader.py` kiểm tra SHA-256). Mọi kịch bản split mới phải đọc từ `data/processed/splits/set_<X>/` (gồm `random_seed0/1/2.csv` và 4 file temporal).
* **Đồng bộ Baseline LR/XGB (RQ1):** Khi chạy lại `src/view1_account/train_baselines.py` để đối chiếu RQ1, cần đọc chung split từ `random_seed0/1/2.csv` và 4 file temporal tại `data/processed/splits/set_<X>/` thay vì tự chia random nội bộ.
* **Interface View 1 trong Fusion:** `src/fusion/` đang dùng `Preprocessor(no_age_rec, mode="linear")` fit riêng trên `train` + `View1MLPEncoder` trả về tensor `[B, 64]` qua `LayerNorm(64)`. Nếu View 1 chỉnh sửa feature hoặc MLP, cần giữ nguyên contract đầu ra `[B, 64]`.

### Việc cần làm tiếp theo

1. Partner xác nhận **7 điểm chốt protocol** ở Mục 8 trong `De_xuat_thong_nhat_RQ1_RQ2_RQ3_Fusion123.md`.
2. Chạy smoke test `src/fusion/train_fusion.py` trên **Set A** (`combos 1, 2, 12` trên `temporal_default` và `random_seed0`).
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
