# View 1 – Runbook hoàn thiện: Giai đoạn 2 (Negative Control) và Giai đoạn 3 (21 tiêu chí, báo cáo)

> **Phiên bản:** view1-final-v1 (2026-12-05) · **Đã duyệt:** tiêu chí 15 theo phương án (a); v2b thêm seed 20–39 chỉ cho LR C, XGB C, MLP B, MLP C; không chạy init.
> **Code mới:**
> - `src/view1_account/criteria_view1.py`: 21 tiêu chí, không có tiêu chí nào PASS chỉ vì file tồn tại;
> - `src/view1_account/report_view1.py`: CI bootstrap, bộ báo cáo, kiểm chứng.
>
> **Code sửa:**
> - `negative_control_v2.py`: replay gộp theo khoá (set, model); chặn run ngoài kế hoạch đã đăng ký;
> - `summarize_view1.py`: thêm `--snapshot-frozen`, lưu bản cũ vào `final/archive/`, dùng `criteria_view1`.
>
> **Test:** `tests/test_view1_report.py` (8), `tests/test_view1_nc_v2.py` (21; 3 test cần torch), `tests/test_view1_validation.py` (11).
>
> **Không làm:** không huấn luyện lại LR / XGB / MLP / nnPU chính; không ghi vào thư mục kết quả đã có; không sửa main, code partner hay benchmark.

Chạy tuần tự trong PowerShell (Antigravity), tại thư mục gốc repo. **Bước nào FAIL thì dừng**, gửi nguyên văn đầu ra.

## Bước 0 – Kiểm tra repo trước khi giải nén

```powershell
cd "D:\KHÓA LUẬN\thesis-view1-daas"
git branch --show-current
git status --short
git log -1 --oneline
Test-Path reports\view1\final\protected_hash_before.csv
Test-Path reports\view1\diagnostics\negative_control_v2\v2b\mlp\results.csv
Test-Path reports\view1\final\frozen_hash_before.csv
```

| Kiểm tra | Mong đợi |
|---|---|
| Nhánh | Không phải `main`. Nếu đang ở `main`: `git switch -c view1-final-report` (chưa commit) |
| `git status` | Ghi lại để so sánh sau khi giải nén |
| Test-Path | `True`, `True`, `False` (chưa có ảnh chụp kết quả đã freeze) |

## Bước 1 – Giải nén và chạy unit test (log JUnit làm bằng chứng cho tiêu chí 1 và 19)

```powershell
Expand-Archive -Path "$env:USERPROFILE\Downloads\view1_final_phase23.zip" -DestinationPath . -Force
git status --short
New-Item -ItemType Directory -Force reports\view1\tests | Out-Null
python -m pytest -q tests/test_benchmark_loader.py tests/test_pu_masks.py tests/test_view1_features.py tests/test_view1_baselines.py tests/test_view1_mlp.py tests/test_view1_mlp_resume.py tests/test_view1_run_store.py tests/test_view1_prior.py tests/test_view1_nnpu.py tests/test_view1_nnpu_pipeline.py tests/test_view1_validation.py tests/test_view1_nc_v2.py tests/test_view1_report.py --junitxml=reports/view1/tests/pytest_view1.xml
```

**`git status` mong đợi:**
- `M` cho 6 file: `src/view1_account/negative_control_v2.py`, `src/view1_account/summarize_view1.py`, `tests/test_view1_nc_v2.py`, `tests/test_view1_validation.py`, `docs/VIEW1_NC_V2.md`, `docs/VIEW1_DOCS_INDEX.md`;
- `??` cho 4 file mới: `criteria_view1.py`, `report_view1.py`, `tests/test_view1_report.py`, `docs/VIEW1_FINAL_RUNBOOK.md`.

**pytest:** mong đợi **139 passed**, 0 failed, 0 skipped. Số test theo file: benchmark_loader 10, pu_masks 7, features 14, baselines 11, mlp 14, mlp_resume 12, run_store 12, prior 5, nnpu 8, nnpu_pipeline 6, validation 11, nc_v2 21, report 8.

File `reports/view1/tests/pytest_view1.xml` được tạo. Có test FAIL thì **dừng**. Có test bị skip thì tiêu chí 1 hoặc 19 sẽ là WARN.

## Bước 2 – Replay đầy đủ (Giai đoạn 2)

```powershell
python -m src.view1_account.negative_control_v2 --replay-check --models mlp --device cuda
python -m src.view1_account.negative_control_v2 --replay-check --models lr xgb
Import-Csv reports\view1\diagnostics\negative_control_v2\replay_check.csv | Format-Table set, model, n_test, n_matched, max_abs_diff_prob, status, run_utc
```

- **Đầu vào:** cấu hình của run PN-oracle s0 (chỉ đọc) và predictions Test đã lưu.
- **Đầu ra:** `replay_check.csv`, gộp theo khoá (set, model).
- **Thành công:** **9 dòng** (A/B/C × lr, xgb, mlp), `n_matched` = `n_test`, `status` PASS; lệnh thứ hai báo `giu tu lan truoc` 3 dòng.
- Có dòng FAIL thì **dừng**, không làm bước 3.

## Bước 3 – v2b thêm seed 20–39 cho đúng 4 ô (K = 40, chạy một lần)

```powershell
python -m src.view1_account.negative_control_v2 --variant v2b --models mlp --device cuda --sets B C --seeds 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 --plan-only
python -m src.view1_account.negative_control_v2 --variant v2b --models mlp --device cuda --sets B C --seeds 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39
python -m src.view1_account.negative_control_v2 --variant v2b --models lr xgb --sets C --seeds 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39
python -m src.view1_account.negative_control_v2 --check
```

| Lệnh | Mong đợi |
|---|---|
| `--plan-only` | `set B: 20 run \| da xong 0 \| se chay 20`, tương tự cho set C, và dòng `KHONG huan luyen, KHONG ghi file` |
| v2b MLP | `phien nay chay 40, bo qua 0` (khoảng 8 phút, theo thời gian đo ở lần chạy 60 run trước) |
| v2b LR/XGB | 40 run (khoảng 1 phút) |
| `--check` | `nc_v2_check.csv`: 4 ô MLP B, MLP C, LR C, XGB C có `n_seeds` = 40, 14 ô còn lại giữ K cũ (v2a 40, v2b 20); in PASS / WARN / FAIL kèm lý do |

Nếu lỡ gõ sai seed hoặc set, code từ chối với mã 2 và báo `run ngoai ke hoach da dang ky`.

**Ghi nhận kết quả đúng như in ra.** Ô nào vẫn WARN thì giữ WARN. **Không** chạy thêm seed nào nữa.

## Bước 4 – Ảnh chụp SHA256 kết quả đã freeze (sau khi xong mọi thực nghiệm)

```powershell
python -m src.view1_account.summarize_view1 --snapshot-frozen
```

- **Mong đợi:** `[OK] <N> file ket qua da freeze -> reports/view1/final/frozen_hash_before.csv`.
- Ảnh chụp bao gồm `reports/view1` và `data/processed/view1` (trừ `final/`, `tests/`), cùng `pu_masks` và benchmark.
- **Sau bước này không chạy thêm lệnh thực nghiệm nào.** Nếu chạy, tiêu chí 19 sẽ phát hiện file thay đổi và báo FAIL.

## Bước 5 – CI bootstrap và 21 tiêu chí (Giai đoạn 3)

```powershell
python -m src.view1_account.report_view1 ci
python -m src.view1_account.summarize_view1 --final
```

**`ci`:**
- **Đầu vào:** predictions đã lưu của baselines, mlp, mlp_nnpu_B; nhãn đánh giá; `group_id`; nhóm tuổi.
- **Đầu ra:** `reports/view1/final/ci_main_metrics.csv`.
- **Mong đợi:** `[OK] 702 dong CI (39 o)`, tức 39 ô × 3 nhóm × 6 metric, mỗi ô 1000 lần bootstrap. Ước tính vài phút trên CPU.

**`--final`:**
- in bảng 21 tiêu chí và dòng `[OK] 21 tieu chi: PASS x, WARN y, FAIL z, NOT_RUN w`;
- ghi `success_criteria.csv` (có cột `kind`, `finding`, `reason`), `protected_hash_check.csv`, `frozen_hash_check.csv`, `VIEW1_RESULTS.md`;
- bản cũ có nội dung khác được lưu vào `final/archive/<thời điểm>/`.

**Cách đọc kết quả** (đúng theo bằng chứng, không suy đoán):

| Tiêu chí | Điều kiện để PASS |
|---|---|
| 1 | `p0_check` và `smoke_checks` đạt, và đủ 19 test nnPU/prior passed trong `pytest_view1.xml` |
| 14 | `ci_main_metrics.csv` phủ 3 set × 3 nhóm, ≥ 95% mẫu bootstrap hợp lệ, 1000 lần |
| 15 | v2a 9/9 PASS, replay 9/9 PASS, v2b không có FAIL. Ô WARN của v2b ghi trong `finding` |
| 16 | Đọc được 39/39 `manifest.json` của h1 và mọi `checks` đều đúng |
| 17, 18 | Có `insample_vs_oof.csv` và các file `oof_v1_prob.parquet` chỉ chứa `sample_id`, `fold`, `v1_logit`, `v1_prob` |
| 19 | `protected_hash_check` và `frozen_hash_check` không có dòng CHANGED/DELETED, và 8 test leakage passed |
| 21 | **Luôn WARN** cho tới khi partner xác nhận hợp đồng h1 |

## Bước 6 – Bộ báo cáo và kiểm chứng đầu ra

```powershell
python -m src.view1_account.report_view1 build
python -m src.view1_account.report_view1 verify
Import-Csv reports\view1\final\frozen_hash_check.csv | Group-Object status | Format-Table Name, Count
Import-Csv reports\view1\final\success_criteria.csv | Format-Table id, status, kind, criterion -AutoSize
```

**`build` ghi vào `reports/view1/final/report/`:**
- `master_results.csv`;
- `criteria_21.csv`, `criteria_21.md`;
- các bảng cho slide `s01_overview` … `s09_ci` (kèm `s06b_nc_v1_minus_v2a`, `s06c_replay`);
- `figures/*.svg` (khoảng 10 biểu đồ);
- `VIEW1_REPORT.md`, `SLIDE_OUTLINE.md` (14 slide);
- `build_manifest.json` (sha256 đầu vào và đầu ra).

**`verify`:** mở lại từng đầu ra, kiểm tra:
- sha256 khớp `build_manifest.json`;
- `criteria_21` đủ 21 dòng, trạng thái hợp lệ, khớp `success_criteria.csv`;
- tiêu chí 21 không PASS;
- mọi tiêu chí PASS đều có số liệu ở cột `finding`;
- SVG là XML hợp lệ;
- CSV không rỗng;
- đề cương có 14 slide;
- `master_results` không trùng dòng;
- CI hợp lệ.

**Thành công:**
- `[PASS] verify: n/n kiem tra dat`;
- `frozen_hash_check` chỉ có `SAME` (có thể thêm `NEW` nếu có file mới ngoài phạm vi ảnh chụp), không có `CHANGED`/`DELETED`.

Các lệnh `ci`, `--final`, `build`, `verify` chạy lại bao nhiêu lần cũng được, vì chúng không ghi vào thư mục kết quả thực nghiệm.

## Bước 7 – Gửi lại để audit

```powershell
Compress-Archive -Force -DestinationPath view1_final_review.zip -Path reports\view1\final\report, reports\view1\final\success_criteria.csv, reports\view1\final\ci_main_metrics.csv, reports\view1\final\frozen_hash_check.csv, reports\view1\final\protected_hash_check.csv, reports\view1\tests\pytest_view1.xml, reports\view1\diagnostics\negative_control_v2\nc_v2_check.csv, reports\view1\diagnostics\negative_control_v2\replay_check.csv, reports\view1\diagnostics\negative_control_v2\v1_vs_v2a_paired.csv, reports\view1\diagnostics\negative_control_v2\v2b\mlp\run_manifest.json, reports\view1\diagnostics\negative_control_v2\v2b\lr_xgb\run_manifest.json
Get-FileHash view1_final_review.zip -Algorithm SHA256
```

Kèm theo đầu ra console của các bước 1–6. Chỉ sau khi audit lại các file này mới tuyên bố View 1 hoàn thiện. Tiêu chí 21 vẫn WARN nếu chưa có xác nhận của partner.
