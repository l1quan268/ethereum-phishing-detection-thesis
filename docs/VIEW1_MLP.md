# View 1 – MLP Encoder, PN-oracle và PN-naive (giai đoạn G1)

> **Phiên bản:** view1-mlp-v1.1 (2026-12-04, thêm chạy tiếp/resume) · **Code:** `src/view1_account/{mlp,train_mlp,smoke_mlp,run_store}.py` · **Test:** `tests/test_view1_{mlp,mlp_resume,run_store}.py`
> **Đầu vào:** `features.parquet` (view1-v1.0) và PU mask dùng chung (`benchmark_daas_v1`, đã freeze). Không sửa benchmark, đặc trưng, PU mask hay baseline LR/XGB.
> **Không thuộc phạm vi:** nnPU (G2), bảng tổng hợp (G3), xuất h1 cho Fusion (G4).

## 1. Kiến trúc

```
x (d) → Linear(d,128) → ReLU → Dropout(p) → Linear(128,64) = h1 → ReLU → Linear(64,1) = logit
```

- d là số đặc trưng của cấu hình: `no_age_rec` 55 (cấu hình chính), `no_time` 49, `no_age` 58, `full` 62.
- h1 là đầu ra của Linear(128, 64), **lấy trước ReLU**, gồm 64 chiều. Lấy embedding bằng `mlp.embed(model, X)`, ở chế độ eval nên không có dropout. Hợp đồng h1 với partner **chưa chốt**: chưa xuất file nào ở giai đoạn này.
- Không dùng BatchNorm, để kết quả không phụ thuộc thành phần batch.
- Với d = 55, mô hình có 15.489 tham số.

**Đầu vào không có cột chỉ báo thiếu.** Mặc định, đầu vào gồm đúng d đặc trưng, không thêm cột `__missing`. `Preprocessor(mode="linear")` của LR thêm 14 cột chỉ báo trên Set A/C (các cột có NaN > 5% trên Train). Tuy nhiên, các ô NaN đó đều suy ra được từ đặc trưng đếm đã có sẵn:
- nhóm `eth_*` bị NaN khi `eth_n_in = 0`;
- nhóm `exe_*` khi `act_n_tx_initiated = 0`;
- nhóm `rhy_*` khi có dưới 2 giao dịch;
- `tok_share_stable_events` khi `act_n_erc20_events = 0`.

Vì vậy giữ đúng 55 chiều như đã thống nhất. Muốn bật lại cột chỉ báo thì dùng cờ `--missing-indicators` (ghi vào manifest). Các bước tiền xử lý còn lại giống hệt LR và **chỉ fit trên Train**: log1p, điền trung vị, z-score, cắt về [−10, 10].

## 2. Huấn luyện

| Thành phần | Giá trị |
|---|---|
| Loss | BCEWithLogits, `pos_weight` = 1 hoặc *balanced* = n_âm / n_dương tính trên **nhãn Train quan sát** |
| Tối ưu | AdamW, batch 256, trộn dữ liệu bằng `torch.Generator` có seed |
| Dừng sớm | tối đa 200 epoch; patience 20 theo **PR-AUC Val**; khôi phục trọng số của epoch tốt nhất (nếu bằng nhau thì lấy epoch sớm hơn) |
| Lưới (16 tổ hợp, cố định trước) | dropout {0,1; 0,3} × lr {1e-3; 3e-4} × weight_decay {1e-4; 1e-3} × pos_weight {1; balanced} |
| Chọn | tổ hợp có PR-AUC Val cao nhất (nếu bằng nhau thì lấy tổ hợp đứng trước trong lưới); ngưỡng tối đa Macro-F1 trên Val; Test chỉ đánh giá một lần |
| Tái lập | `CUBLAS_WORKSPACE_CONFIG=:4096:8` (đặt khi import `mlp.py`), `torch.use_deterministic_algorithms(True)`, cuDNN deterministic, không dùng TF32 |

Chạy cùng thiết bị và cùng seed cho kết quả giống hệt (smoke S6 kiểm tra). GPU và CPU có thể lệch nhau rất nhỏ. Thiết bị dùng để chạy được ghi trong `results.csv`, checkpoint và manifest.

## 3. Chế độ nhãn và ma trận thực nghiệm

| Chế độ | Nhãn Train | Seed |
|---|---|---|
| `pn_oracle` | PU mask c = 1,0 (mask seed 0): mọi P = 1 | khởi tạo 0, 1, 2 |
| `pn_naive` | `s_observed`, c ∈ {0,5; 0,25}: **P bị ẩn = 0** | mask seed = seed khởi tạo ∈ {0, 1, 2} |

- **Temporal:** 4 cấu hình × (3 oracle + 6 naive) = 36 lần chạy mỗi set.
- **Random (RQ1):** chỉ cấu hình chính × 3 seed = 3 lần chạy mỗi set.
- **Tổng:** 39 × 3 set = **117 lần chạy**, mỗi lần thử 16 tổ hợp.

**Nhãn ẩn.** Ở giao thức temporal, `resolve_run_labels` lấy nhãn Train **chỉ** từ `pu_masks.csv`, còn Val/Test lấy từ `y_eval` (không chứa Train). Hàm này không gọi `reference_labels`. Có hai cách kiểm chứng:
- smoke S3–S8 khoá `reference_labels` (mọi lần gọi đều báo lỗi) trong lúc chạy;
- test đảo nhãn thật của Train và Test: tổ hợp được chọn, epoch tốt nhất, ngưỡng và metric Val đều không đổi.

**Lưu ý giao thức (giống B01/B02).** Val dùng nhãn tham chiếu đầy đủ (PU mask tạo với `mask_val=False`) để dừng sớm, chọn siêu tham số và chọn ngưỡng. Như vậy là thuận lợi hơn một kịch bản PU thực tế, vốn chỉ có nhãn P một phần ở Val. Hạn chế này cần ghi rõ trong luận văn, và sẽ bàn lại khi làm nnPU (G2).

## 4. Đầu ra

| File | Nội dung |
|---|---|
| `reports/view1/mlp/results.csv` | mỗi lần chạy × {val, test} × {all, age_lt30d, age_ge30d}: metric, tham số được chọn, epoch tốt nhất, thiết bị, đường dẫn checkpoint |
| `reports/view1/mlp/summary.csv` | trung bình và độ lệch chuẩn qua seed (cùng khoá với baseline) |
| `reports/view1/mlp/hparam_search.csv` | 16 tổ hợp mỗi lần chạy: PR-AUC Val, epoch tốt nhất, số epoch đã chạy, thời gian |
| `reports/view1/mlp/training_history.csv` | loss và PR-AUC theo từng epoch của tổ hợp được chọn |
| `reports/view1/mlp/run_manifest.json` | tham số, lưới, phiên bản torch/CUDA/GPU, sha256 đầu vào, commit |
| `data/processed/view1/mlp/predictions_set_X.parquet` | xác suất Val/Test theo `run_id` |
| `data/processed/view1/mlp/checkpoints/set_X/<run>.pt` | trọng số, cấu hình mô hình, Preprocessor, cột đầu vào, ngưỡng, meta. Đọc bằng `torch.load(weights_only=True)`, hoặc `train_mlp.load_run_checkpoint(path)` → (model, preprocessor, input_columns, meta) |
| `reports/view1/mlp/smoke/*`, `data/processed/view1/mlp/smoke/*` | kết quả smoke test |
| `data/processed/view1/mlp/experiment.json` | dấu vân tay thực nghiệm, hash đầu vào từng set, lịch sử các phiên chạy |
| `data/processed/view1/mlp/_runs/set_X/<run>/` | kết quả thành phần của từng run và `done.json` (đánh dấu run đã hoàn thành) |
| `*_quick_v2` | chạy `--quick` (2 tổ hợp, tối đa 40 epoch), **không phải kết quả chính thức**. Thư mục `mlp_quick` cũ (đã duyệt) được bảo vệ, không ghi vào |

## 5. Nguy cơ shortcut tuổi ví (từ `feature_report_set_A/C.csv`)

| Set | Phát hiện | Hệ quả cho MLP |
|---|---|---|
| C | `rhy_gap_in_mean_h` và `rhy_gap_out_mean_h` có AUC 0,37 / 0,36 trên toàn Train, nhưng chỉ 0,52 / 0,51 trên nhóm ví < 30 ngày. Spearman với tuổi là 0,76 / 0,69. Trung vị: P khoảng 27 giờ, BE khoảng 130 giờ | Khả năng phân biệt của hai đặc trưng này **gần như hoàn toàn đến từ lệch tuổi trong nhóm ≥ 30 ngày**. Chúng nằm trong `no_age_rec` |
| C | 29/55 đặc trưng chính có \|ρ_tuổi\| ≥ 0,5 (chủ yếu là đặc trưng đếm) | Mô hình phi tuyến có thể ghép "số giao dịch × khoảng cách trung bình" để suy ra khoảng hoạt động, tức là suy ra tuổi gián tiếp. Điều này khớp với XGB ở set C: 0,930 trên nhóm ≥ 30 ngày so với 0,838 trên nhóm < 30 ngày, trong khi LR không có chênh lệch này |
| A | `age_days` gần như không phân biệt được (AUC 0,58; trung vị khoảng 1 ngày ở cả hai lớp) | Shortcut tuổi ở set A yếu |
| A | `eth_share_internal_in` có AUC 0,946; `act_share_internal` 0,891; `act_n_internal_events` 0,823 (nhãn rủi ro PS) | Set A có chứa chính giao dịch profit-sharing (t\* = evidence + 1 ngày). Kết quả trên A đo khả năng "phát hiện sau khi đã có PS", không phải phát hiện sớm. Set B là bản đối chứng đã bỏ PS |
| A | `rec_share_events_24h`: trung vị P 0,99, BE 0,65 | REC ở set A phản ánh đúng cửa sổ PS. Điều này khẳng định quyết định loại REC khỏi cấu hình chính là đúng |

Cột `shortcut_flag` bằng False ở mọi dòng, kể cả `age_days`. Vì vậy cờ này **không đủ** để kết luận, nên bảng trên dùng thêm AUC theo nhóm tuổi.

Không đổi cấu hình chính (`no_age_rec` đã chốt trước thực nghiệm). Khi báo cáo:
1. luôn kèm `no_time` (loại cả RHY) làm kiểm tra độ vững;
2. với set C, coi kết quả trên nhóm < 30 ngày là con số đáng tin hơn;
3. ở G3/G4, đo lượng thông tin tuổi còn lại trong h1 bằng một probe tuyến tính h1 → log(tuổi), tính R² trên Val/Test. Tuổi là đặc trưng, không phải nhãn, nên làm được.

## 6. Chạy tiếp (resume) và bảo vệ dữ liệu

Toàn bộ phần này nằm ở `run_store.py` và hàm `main()` của `train_mlp.py`. Kiến trúc, loss, lưới, giao thức nhãn và quy tắc chọn **không đổi**.

| Cơ chế | Cách làm |
|---|---|
| Ghi từng run | Ngay khi xong một run: ghi checkpoint, rồi `results.csv`, `search.csv`, `history.csv`, `preds.parquet`, cuối cùng mới ghi `done.json` (chứa sha256 các file thành phần và checkpoint) |
| Chạy tiếp (mặc định) | Chạy lại đúng lệnh cũ. Run có `done.json` hợp lệ được bỏ qua. Run dở dang (chưa có `done.json`) được huấn luyện lại từ đầu; kết quả giống hệt nhờ tính tất định, vì mỗi run tự đặt seed và tự fit tiền xử lý |
| Ghi sau mỗi set | Sau mỗi set, khi bị ngắt (Ctrl+C) và khi kết thúc, các file tổng hợp được dựng lại từ **mọi** run đã xong trong thư mục, theo thứ tự cố định. Chạy riêng `--sets B` không làm mất kết quả set A |
| Ghi an toàn | Mọi file được ghi vào file tạm rồi `os.replace`, nên không bao giờ còn lại file ghi dở. Nếu file tổng hợp đang mở (ví dụ trong Excel), chương trình chỉ cảnh báo; sau đó chạy `--aggregate-only` |
| Không trộn kết quả | Dấu vân tay gồm kiến trúc, lưới, `TrainConfig`, `missing_indicators`, phiên bản đặc trưng, mask seed của oracle, **thiết bị**, **phiên bản torch**, `quick`. Ngoài ra lưu sha256 của `features.parquet`, `pu_masks.csv`, `eval_labels.csv` cho từng set. Có bất kỳ khác biệt nào thì chương trình từ chối chạy và không ghi gì |
| Toàn vẹn | `done.json` có nhưng file thành phần hoặc checkpoint sai hash: **dừng và báo lỗi**, không tự huấn luyện lại hay xoá |
| Run trùng | Đối số trùng (ví dụ `--seeds 0 0`, `--sets A A`) được loại bỏ. Ngoài ra còn kiểm tra run_id duy nhất trong kế hoạch, giữa các thư mục run và khoá duy nhất trong từng bảng tổng hợp |
| Khoá | `experiment.lock` (tạo độc quyền) ngăn hai tiến trình cùng ghi vào một thư mục. Khoá được nhả cả khi Ctrl+C. Nếu terminal bị đóng đột ngột, khoá còn lại: chương trình in lệnh `Remove-Item` để bạn tự xoá sau khi chắc chắn không còn tiến trình nào |
| Bảo vệ thư mục | Từ chối ghi vào thư mục baseline, smoke, `mlp_quick` cũ, dữ liệu đầu vào. Chạy đầy đủ không được ghi vào thư mục quick, và ngược lại. Thư mục đã có kết quả nhưng không có `experiment.json` cũng bị từ chối. Mọi kiểm tra diễn ra **trước** khi tạo thư mục hay khoá. Code không bao giờ xoá thư mục kết quả |
| GPU | `--device cuda` mà không thấy GPU thì dừng (mã 2), không tự chuyển sang CPU |
| Mã thoát | 0: xong · 2: từ chối hoặc lỗi bảo vệ dữ liệu · 130: bị ngắt (chạy lại đúng lệnh để tiếp tục) |

Muốn chạy lại từ đầu với cùng cấu hình: tự đổi tên thư mục cũ, hoặc dùng `--report-dir`/`--data-out` mới.

## 7. Lệnh chạy (PowerShell, tại thư mục gốc repo)

```powershell
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe -m pytest tests/test_view1_run_store.py tests/test_view1_mlp.py tests/test_view1_mlp_resume.py -v
.\.venv\Scripts\python.exe -m src.view1_account.smoke_mlp --set A --device cuda
.\.venv\Scripts\python.exe -m src.view1_account.train_mlp --device cuda --plan-only   # chỉ kiểm tra, không ghi gì
.\.venv\Scripts\python.exe -m src.view1_account.train_mlp --device cuda               # toàn bộ ma trận; bị ngắt thì chạy lại đúng lệnh
.\.venv\Scripts\python.exe -m src.view1_account.train_mlp --device cuda --aggregate-only   # chỉ tổng hợp lại
```
