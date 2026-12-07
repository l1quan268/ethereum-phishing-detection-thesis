# View 1 – Mục lục tài liệu (2026-12-05)

Tài liệu cũ được giữ nguyên, không xoá, không di chuyển, không sửa. Khi hai tài liệu mâu thuẫn, ưu tiên theo thứ tự: **tài liệu hiện hành mới nhất trong bảng 1 → kế hoạch thiết kế → tài liệu lịch sử**.

## 1. Tài liệu hiện hành

| File | Phạm vi | Phiên bản |
|---|---|---|
| `docs/VIEW1_FEATURE_SPEC.md` | 62 đặc trưng, 4 cấu hình (full 62, no_age 58, no_age_rec 55, no_time 49) | view1-v1.0 |
| `docs/VIEW1_BASELINES.md` | LR/XGB, protocol temporal/random, PN-oracle/PN-naive | view1-baselines-v1.0 |
| `docs/VIEW1_MLP.md` | MLP-PN (PN-oracle/PN-naive), 117 run, resume | view1-mlp-v1.1 |
| `docs/VIEW1_NNPU.md` | MLP-nnPU phương án B, prior oracle/est/độ nhạy, P0 | view1-nnpu-v1.0 |
| `docs/VIEW1_VALIDATION.md` | Ngưỡng 0.5, Age Shortcut, PS Circularity, Generalization, Negative Control, tổng hợp 21 tiêu chí | view1-validation-v1.0 |
| `docs/VIEW1_H1_EXPORT.md` | Định dạng h1, phạm vi 39 run, OOF, đề xuất hợp đồng (chưa xác nhận) | view1-h1-v1 |
| `docs/VIEW1_NC_V2.md` | Negative Control v2 (v2a chính, v2b bổ sung), replay, mở rộng K = 40 cho 4 ô, quy tắc tiêu chí 15 (phương án a) | view1-nc-v2 (cập nhật 2026-12-05) |
| `docs/VIEW1_FINAL_RUNBOOK.md` | Giai đoạn 2–3: replay, v2b K = 40, ảnh chụp freeze, CI bootstrap, 21 tiêu chí, bộ báo cáo và verify | view1-final-v1 |
| `docs/VIEW1_RUNBOOK_NNPU.md` | Lệnh PowerShell theo thứ tự, đầu ra mong đợi, điều kiện PASS/FAIL, điểm dừng | 2026-12-05 |
| `docs/VIEW1_IMPLEMENTATION_LOG.md` | Những gì đã kiểm chứng ở đâu, lỗi đã sửa, sai khác so với kế hoạch thiết kế | 2026-12-05 |
| Kế hoạch thiết kế cuối (Claude Docs) | Quyết định đã chốt cho nnPU, kiểm chứng, h1 | bản cuối trước triển khai |

## 2. Tài liệu dùng chung với partner (không sửa)

| File | Ghi chú |
|---|---|
| `docs/three_views_spec.md` | Đặc tả ba view và ràng buộc thời gian (`block_timestamp < feature_cutoff_at`). Vẫn có hiệu lực |
| `docs/VIEW_HANDOFF_VI.md` | Hướng dẫn dùng benchmark chung. **§4 dòng 93 cần cập nhật** (xem mục 4). Khi sửa thì sửa trên branch chung, có partner đồng ý |

## 3. Tài liệu lịch sử, giai đoạn pilot (giữ làm hồ sơ)

| File | Vì sao là lịch sử |
|---|---|
| `docs/VIEW1_PIPELINE_VI.md` | Phiên bản 1.0, pilot 20 hợp đồng, bảng 32 đặc trưng. Đã được thay bằng `VIEW1_FEATURE_SPEC.md` (62 đặc trưng) |
| `docs/README_NEXT_STEPS_VI.md` | Kế hoạch pilot 10 unlabeled + 20 địa chỉ, trước khi có benchmark DaaS/Real-CATS |
| `docs/pipeline_view1_latest.pdf` | Sơ đồ của pipeline pilot |

## 4. Câu cần cập nhật trong `VIEW_HANDOFF_VI.md` (đề xuất, chưa sửa file)

Câu hiện tại (§4): "`pi_U` là tỷ lệ P ẩn trong U, không tự dùng nó thay class prior của nnPU trên toàn bộ train. … Chốt cách dùng class prior với nhóm trước khi train."

Câu này vẫn đúng với phương án B, nhưng đã lỗi thời ở hai điểm: (1) cách dùng prior nay đã chốt; (2) câu chưa nói rõ π_U là prior **đúng** của phương án A. Đề xuất thay bằng:

> View 1 dùng nnPU phương án B: U = toàn bộ Train, prior π = n_P/n của Train (oracle từ `mask_summary.csv`, hoặc ước lượng Elkan–Noto chỉ từ s trên Train). `pi_U` = (n_P − n_L)/(n − n_L) là tỉ lệ P ẩn trong phần không nhãn; nó chỉ là prior đúng khi U = phần không nhãn (phương án A) và suy biến khi c = 1. Không trộn hai phương án. View 2/3 dùng phương án nào thì cần ghi rõ để so sánh công bằng.
