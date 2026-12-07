# View 1 – Nhật ký triển khai nnPU, kiểm chứng và h1 (2026-12-05)

Tài liệu này ghi rõ phần nào **đã kiểm chứng thật**, phần nào chỉ chạy với module giả, và phần nào **chỉ kiểm được trên máy có PyTorch và dữ liệu thật**. Không có số liệu thực nghiệm nào trong tài liệu này đến từ dữ liệu thật.

## 1. Mức độ kiểm chứng trước khi bàn giao

Môi trường kiểm thử của Claude là Linux, Python 3.13, **không có PyTorch, không có pyarrow** (parquet được thay bằng pickle trong một shim chỉ dùng cho kiểm thử), và không có dữ liệu thật.

| Hạng mục | Cách kiểm | Kết quả |
|---|---|---|
| 7 file test không cần torch (benchmark_loader, pu_masks, view1_baselines, view1_features, view1_run_store, view1_prior, view1_validation) | pytest thật | **70 passed** |
| `test_view1_nnpu_pipeline.py` | pytest, thay `mlp`/`nnpu` bằng module giả không cần torch | 5/6 passed; `test_p0_check` cần `torch.from_numpy` thật |
| Chuỗi lệnh 0–9 (snapshot → eval → age → PS → negctl → nnPU → h1 → OOF → probe → bootstrap → final) | Workspace giả lập A/B/C (60 nhóm/set), `mlp`/`nnpu` giả | mọi bước rc = 0; `success_criteria`: 18 PASS, 2 WARN (15 negative control trên dữ liệu rất nhỏ; 21 hợp đồng h1), 1 NOT_RUN (P0, cần torch) |
| Không lộ address / nhãn trong đầu ra mới | Quét 501 file CSV/JSON/MD/parquet trong các thư mục mới | 0 address dạng `0x…40 hex`; không có cột cấm |
| `test_view1_nnpu.py` (toán học nnPU, P0 đại số, batch phân tầng, bước đi ngược, tất định CPU/GPU) | **Chưa chạy được** (cần torch) | Đã rà soát code thủ công; **phải chạy trên máy có torch** |
| `test_view1_mlp.py`, `test_view1_mlp_resume.py` | Cần torch; không đổi so với bản đã đạt trên máy người dùng | — |
| Huấn luyện nnPU thật, checkpoint, h1, số liệu | Chỉ chạy được trên máy người dùng (RTX 3060) | — |

## 2. Lỗi phát hiện và đã sửa trong đợt này

1. **Ngưỡng t_val lệch 1 ULP khi đọc lại CSV.**
   - Nguyên nhân: `run_store.collect` đọc file thành phần bằng `pd.read_csv` mặc định. Bộ phân tích số thực nhanh của pandas không bảo đảm khứ hồi chính xác, nên có thể lệch bit cuối. Vì t_val là một xác suất Val, mẫu nằm đúng tại ngưỡng có thể bị lật nhãn khi tính lại.
   - Biểu hiện: `tval_recheck` FAIL ở 2/186 run baseline và một số run LR/XGB mới trong sandbox.
   - Sửa:
     - `run_store.collect` dùng `float_precision="round_trip"`;
     - `eval_thresholds`, `stats_bootstrap`, `ps_circularity` đọc `results.csv` bằng `round_trip`;
     - `eval_thresholds.snap_threshold` khôi phục t_val chính xác từ predictions Val, nếu lệch ≤ 1e-12 tương đối. Việc này cần cho các bảng tổng hợp cũ như 117 run MLP-PN, vốn được tổng hợp trước khi sửa. Cột `thr_snap_abs` trong `tval_recheck.csv` ghi lại mức lệch đã khôi phục.
   - Test hồi quy: `test_collect_float_roundtrip_exact`, `test_snap_threshold`, và phần ngưỡng lệch 1 ULP trong `test_eval_thresholds_recheck_fixed05_and_buckets`. Cả ba **thất bại khi bỏ bản sửa**, **đạt khi có bản sửa**.
   - Ảnh hưởng tới kết quả đã có: **không có**. Metric trong `results.csv` được tính trong bộ nhớ với ngưỡng chính xác, trước khi ghi CSV. Bản sửa chỉ ảnh hưởng tới việc tính lại về sau. Không file nào trong thư mục được bảo vệ bị ghi lại.

2. **Quy tắc negative control cũ báo FAIL dù không có leakage.**
   - Quy tắc cũ: 3 seed, "không run nào > 0.60".
   - Thực tế: với LR trên dữ liệu giả lập, 40 seed hoán vị cho mean AUC 0.509 (A) và 0.479 (C), SD 0.09–0.11, max 0.775. Nghĩa là phân phối null vẫn quanh 0.5 nhưng rộng. Giải thích chi tiết ở `VIEW1_VALIDATION.md` §5.
   - Sửa:
     - tăng lên 10 seed;
     - thêm null tham chiếu là các hướng tuyến tính ngẫu nhiên, không dùng nhãn Train;
     - chia trạng thái PASS/WARN/FAIL. PASS vẫn đúng quy tắc đã thống nhất. FAIL dành cho tín hiệu trên mức ngẫu nhiên có hệ thống hoặc vượt q99.5 của null.
   - Test: `test_negative_control_status_rule`.

## 3. Sai khác so với kế hoạch thiết kế cuối

| Điểm | Kế hoạch | Code | Lý do |
|---|---|---|---|
| Thư mục pilot | — | Ghi vào thư mục chính `mlp_nnpu_B`; khi chạy ma trận thì resume bỏ qua | Pilot thuộc ma trận chính, tránh huấn luyện hai lần |
| Thư mục P0 | — | `mlp_nnpu_B_p0` riêng | P0 dùng c = 1, không thuộc ma trận chính |
| Ablation / negative control | một thư mục | Tách `lr_xgb` và `mlp` (`ps/ablation_lr_xgb`, `ps/ablation_mlp`, `negative_control/lr_xgb`, `negative_control/mlp`) | Mỗi thư mục có một dấu vân tay; LR/XGB không cần torch |
| Cột nguồn embedding | `h1_source` | `emb_source` | Tên bắt đầu bằng `h1_` bị nhận nhầm là cột embedding (65 cột) |
| Negative control | 3 seed, PASS/FAIL | 10 seed, null tham chiếu, PASS/WARN/FAIL | Xem mục 2.2 |
| `run_store.py` (đã bàn giao trước) | không đổi | Một dòng: `float_precision="round_trip"` | Xem mục 2.1; không làm đổi kết quả đã có |

## 4. Việc còn phải làm trên máy người dùng

1. Chạy `pytest` cho cả 11 file test, gồm `test_view1_nnpu.py` (8 test) và `test_view1_nnpu_pipeline.py` (6 test) với torch thật.
2. Chạy chuỗi lệnh trong `docs/VIEW1_RUNBOOK_NNPU.md`: smoke → pilot → P0 → ma trận → kiểm chứng → h1 → tổng hợp.
3. Gửi lại các file `smoke_checks.csv`, `p0_check.csv`, `negative_control_check.csv`, `success_criteria.csv`, `protected_hash_check.csv` để đối chiếu.
4. Xác nhận hợp đồng h1 với partner. Cho tới lúc đó, tiêu chí 21 vẫn là WARN.
