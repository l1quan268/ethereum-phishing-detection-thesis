# View 1 – Negative Control v2 (chẩn đoán)

> **Phiên bản:** view1-nc-v2 (2026-12-05) · **Code:** `src/view1_account/negative_control_v2.py` · **Test:** `tests/test_view1_nc_v2.py` (18 test; 15 không cần torch, 3 cần torch)
> **Không đụng tới:** Negative Control v1 (`reports/view1/negative_control/`), 117 run MLP-PN, baseline LR/XGB, dữ liệu gốc. Các thư mục này được khai báo là "bảo vệ"; code từ chối ghi vào đó.
> **Đầu ra:** `reports/view1/diagnostics/negative_control_v2/` và `data/processed/view1/diagnostics/negative_control_v2/`.

## 1. Vì sao cần v2: kết quả audit NC v1 trên dữ liệu thật

Số liệu lấy từ `reports/view1/diagnostics/negative_control_audit/` (script `nc_audit_existing.py`, chạy trên máy của bạn):

| Mô hình | Set | ROC-AUC Test (mean ± sd, 10 seed) | t so với 0.5 | ROC-AUC Val của mô hình được chọn | Số ứng viên được xét theo Val | best_epoch (trung vị) |
|---|---|---|---:|---:|---:|---:|
| MLP | A | 0.564 ± 0.059 | 3.5 | 0.580 | 484 | 2 |
| MLP | B | 0.619 ± 0.059 | 6.4 | 0.631 | 506 | 5 |
| MLP | C | 0.711 ± 0.084 | 8.0 | 0.669 | 525 | 2.5 |
| LR | A/B/C | 0.500 / 0.502 / 0.522 | ≤ 0.5 | ≈ 0.51 | 12 | – |
| XGB | A/B/C | 0.508 / 0.501 / 0.558 | ≤ 2.5 | ≈ 0.50–0.55 | 8 | – |

`checks.csv`: số mẫu Val/Test không đổi giữa các seed và `run_id` không trùng ở cả 9 ô. Đọc code xác nhận ba điều:

- nhãn Train được xáo trộn đúng (`default_rng(perm_seed).permutation`, giữ index và số P);
- Test không tham gia quyết định nào;
- epoch/checkpoint (`fit_mlp`: PR-AUC Val mỗi epoch, patience 20) và tổ hợp (`run_one_mlp`: 16 tổ hợp) đều được chọn theo **nhãn Val thật**.

**Kết luận audit.** Bằng chứng nhất quán với giả thuyết "kênh chọn theo nhãn Val thật", nhưng chưa phải chứng minh cuối cùng:

1. **Ủng hộ.** Chỉ MLP lệch, đúng mô hình có không gian chọn lớn nhất (khoảng 500 ứng viên so với 8–12). Chọn epoch làm ROC-AUC Val tăng thêm 0.035–0.090. Mô hình được chọn gần như là "hàm khởi tạo ngẫu nhiên cộng 1–5 epoch học nhãn nhiễu", được chọn ra trong khoảng 500 ứng viên vì khớp nhãn Val.
2. **Không phải bằng chứng.** Tương quan Val–Test 0.94–0.99 qua các seed **không** chứng minh việc chọn: LR (0.94–0.98) và XGB (0.74–0.88) cũng có tương quan cao trong khi trung bình quanh 0.5. Tương quan này chỉ cho thấy Val và Test là hai mẫu giống nhau, nên mọi hàm điểm cố định cho AUC gần nhau trên cả hai.
3. **Giải thích còn bỏ ngỏ.** ROC-AUC Val ngay ở epoch 1 của tổ hợp được chọn đã là 0.52 / 0.54 / 0.63. Một phần là do chọn tổ hợp, nhưng cũng có thể kiến trúc MLP tự sinh điểm số tương quan với nhãn mà không cần nhãn. Biến thể `init` và `v2a` dưới đây tách được hai khả năng này.
4. **Phương sai chung theo hoán vị.** Cùng một seed hoán vị có thể đẩy cả ba mô hình lên (ví dụ Set C seed 4: LR 0.69, XGB 0.70, MLP 0.71). Lý do: một hoán vị ngẫu nhiên tình cờ tương quan nhẹ với nhãn thật. Đây là phương sai hợp lệ của phân phối null (trung bình bằng 0). v2 ghi cột `perm_true_corr_train` để theo dõi.

## 2. Các biến thể

Các điểm chung:

- split, 55 đặc trưng `no_age_rec`, Preprocessor (fit chỉ trên Train), kiến trúc MLP và vòng huấn luyện giữ nguyên;
- ngưỡng **cố định 0.5**;
- Test chỉ được đọc ở bước đánh giá (`load_test_labels`), sau khi đã có xác suất.

| Biến thể | Vai trò | Nhãn Train | Nhãn Val | Cấu hình / epoch |
|---|---|---|---|---|
| **v2a** (`nc2a_fixed`) | Chính | Xáo trộn, **cùng hoán vị với v1** (so sánh theo cặp được) | **Không dùng** | Cố định = `selected_params` và `best_epoch` của run PN-oracle `temporal\|X\|no_age_rec\|<model>\|pn_oracle\|c1.0\|s0` (chỉ đọc). Không dừng sớm; lấy trọng số ở epoch cuối |
| **v2b** (`nc2b_permval`) | Phụ | Xáo trộn (như v1) | Xáo trộn **độc lập** (`SeedSequence([perm_seed, 2026])`) | Giữ nguyên quy trình chọn của pipeline chính: MLP 16 tổ hợp, dừng sớm PR-AUC Val, patience 20; LR/XGB chọn trên lưới |
| **init** (`nc2_init`) | Chẩn đoán, không tính vào kết luận | Không dùng | Không dùng | MLP khởi tạo ngẫu nhiên, không huấn luyện. Đo độ rộng phân phối AUC của "hàm ngẫu nhiên" của kiến trúc |

Ở v2b, `run_one_mlp` và `run_one` nhận **nhãn Test giả (toàn 0)**. Các dòng metric Test mà hai hàm này tự tính bị bỏ qua, nên về cấu trúc, nhãn Test thật không thể vào bước chọn.

**Hạn chế của từng biến thể:**

- **v2a.** Cấu hình cố định (4 siêu tham số và số epoch) lấy từ run PN-oracle, vốn đã được chọn bằng nhãn Val thật trên nhãn Train thật. Đó là khoảng vài bit thông tin: nó chỉnh mức điều chuẩn và độ dài huấn luyện, tức ảnh hưởng tới **độ rộng** phân phối AUC, nhưng không thể mã hoá một **hướng** trong không gian 55 chiều. Ảnh hưởng gián tiếp lên trung bình vì vậy không đáng kể. Thêm vào đó, seed khởi tạo bằng `perm_seed` (như v1), khác seed 0 của run chính. Cấu hình được chọn cho seed 0, có thể không tối ưu cho seed khác, nhưng điều đó không đưa nhãn vào.
- **v2b.** Kênh nhãn Val thật bị cắt hẳn, nên v2b **không** kiểm được rò rỉ chỉ xảy ra qua nhãn Val thật. Việc chọn trên nhãn Val nhiễu sẽ khớp nhiễu của Val; kỳ vọng ROC-AUC Test vẫn là 0.5, nhưng phương sai có thể khác v2a. Chi phí xấp xỉ NC v1 (đủ lưới).
- **Chung cho cả hai.** NC xáo nhãn chỉ phát hiện **nhãn rò qua pipeline** (lệch index, nhãn lọt vào đặc trưng hoặc vào Train). Nó **không** phát hiện được một đặc trưng tự mã hoá nhãn, vì phần đó cần các kiểm chứng PS circularity, age shortcut và age-only (đã có).
- **Macro-F1 tại 0.5.** Khi nhãn xáo trộn có tỉ lệ dương 0.345 (và `pos_weight` có thể là balanced), mô hình có thể dự đoán gần như toàn một lớp, khiến Macro-F1 tại 0.5 suy biến. ROC-AUC là chỉ số chính; PR-AUC, Macro-F1@0.5 và `pred_pos_rate` chỉ để tham khảo.

## 3. Tiêu chí PASS / WARN / FAIL (đăng ký trước khi có kết quả)

Với mỗi (biến thể, mô hình, set): x_i là ROC-AUC Test của seed i, K là số seed, δ = 0.05 (dung sai đã thống nhất từ trước, không đổi). Phép kiểm t một mẫu so với 0.5 (các seed hoán vị độc lập); hiệu chỉnh Holm trên các ô của cùng biến thể. Wilcoxon được báo cáo để đối chiếu.

| Trạng thái | Điều kiện | Ý nghĩa |
|---|---|---|
| **FAIL** | mean − 0.5 > δ **và** p một phía ("mean > 0.5") sau Holm < 0.01 | Tín hiệu trên ngẫu nhiên có hệ thống → dừng, điều tra |
| **PASS** | Tương đương (TOST, α = 0.05): khoảng tin cậy 90% của mean nằm trong [0.45, 0.55], **và** K ≥ 10 | Có bằng chứng dương rằng kết quả gần ngẫu nhiên |
| **WARN** | Các trường hợp còn lại (lý do ghi ở cột `reason`) | Chưa kết luận được: chưa chứng minh được tương đương, lệch nhỏ nhưng có ý nghĩa, dưới ngẫu nhiên, hoặc K < 10 |

PASS đòi hỏi chứng minh tương đương (không có bằng chứng lệch thì chưa phải là bằng chứng không lệch), nên khả năng PASS phụ thuộc vào K và phương sai giữa các seed. Ước lượng xác suất PASS khi null đúng hoàn toàn:

| sd giữa các seed | K = 10 | K = 20 | K = 40 |
|---|---:|---:|---:|
| 0.04 (như XGB A/B) | 0.97 | 1.00 | 1.00 |
| 0.06 (như MLP A/B) | 0.58 | 0.95 | 1.00 |
| 0.09 (như LR A/B) | ≈ 0 | 0.55 | 0.93 |
| 0.13 (như LR C) | ≈ 0 | ≈ 0 | 0.55 |

Vì vậy số seed mặc định là **40 cho v2a và init** (rẻ: một tổ hợp, vài epoch) và **20 cho v2b** (đủ lưới, đắt). Ô nào vẫn WARN vì "chưa chứng minh tương đương" thì xử lý bằng cách **thêm seed** (chạy tiếp, run đã xong được giữ), **không đổi ngưỡng**.

## 4. Đọc kết quả

| v2a | v2b | Diễn giải |
|---|---|---|
| PASS | PASS | NC v1 FAIL là do chọn theo nhãn Val thật; không có bằng chứng rò rỉ nhãn qua pipeline. Giữ NC v1 làm số đo "sức chọn lựa của Val" (xem `v1_vs_v2a_paired.csv`) |
| PASS | FAIL | Bộ máy chọn tìm được tín hiệu dù nhãn Val đã xáo → nghi lỗi ghép Val (index hoặc đặc trưng) → dừng, điều tra |
| FAIL | bất kỳ | Có tín hiệu mà không cần kênh Val → nghi rò rỉ ở đường nhãn Train hoặc đặc trưng/tiền xử lý → dừng, điều tra. Xem `init`: nếu `init` cũng lệch một phía có hệ thống thì đó là thiên lệch của kiến trúc (về lý thuyết không xảy ra, vì dấu lớp cuối đối xứng), không phải rò rỉ |
| WARN | WARN | Chưa đủ bằng chứng; xem `reason`, thêm seed |

`v1_vs_v2a_paired.csv`: chênh lệch v1 − v2a theo cặp (cùng hoán vị Train, seed 0–9). Đây là số đo trực tiếp mức tín hiệu mà việc chọn theo Val thật đưa vào. `replay_check.csv`: chạy v2a với **nhãn Train thật** phải tái tạo đúng predictions Test của run chính (max \|Δprob\| ≤ 1e-6 trên cùng loại thiết bị), chứng minh v2a dùng đúng pipeline chính và chỉ khác ở nhãn Train.

## 5. Lệnh PowerShell (tại thư mục gốc repo)

```powershell
cd "D:\KHÓA LUẬN\thesis-view1-daas"
Expand-Archive -Path "$env:USERPROFILE\Downloads\view1_nc_v2.zip" -DestinationPath . -Force
git status --short          # mong đợi: sửa exp_runner.py; mới negative_control_v2.py, test_view1_nc_v2.py, docs/VIEW1_NC_V2.md
python -m pytest -q tests/test_view1_nc_v2.py tests/test_view1_validation.py tests/test_view1_nnpu_pipeline.py tests/test_view1_run_store.py
```

Mong đợi: `test_view1_nc_v2.py` 18 passed (có torch). Các file test cũ vẫn đạt.

```powershell
# 1. Replay: v2a với nhãn thật phải tái tạo run chính (bắt buộc PASS trước khi tin v2a)
python -m src.view1_account.negative_control_v2 --replay-check --models mlp --device cuda
python -m src.view1_account.negative_control_v2 --replay-check --models lr xgb

# 2. v2a (chính)
python -m src.view1_account.negative_control_v2 --variant v2a --models mlp --device cuda --plan-only
python -m src.view1_account.negative_control_v2 --variant v2a --models mlp --device cuda
python -m src.view1_account.negative_control_v2 --variant v2a --models lr xgb

# 3. init (chẩn đoán)
python -m src.view1_account.negative_control_v2 --variant init --models mlp --device cuda

# 4. v2b (phụ, đắt; có thể chạy 10 seed trước rồi thêm 10–19 bằng resume)
python -m src.view1_account.negative_control_v2 --variant v2b --models mlp --device cuda --seeds 0 1 2 3 4 5 6 7 8 9
python -m src.view1_account.negative_control_v2 --variant v2b --models mlp --device cuda
python -m src.view1_account.negative_control_v2 --variant v2b --models lr xgb

# 5. Tổng hợp lại bất cứ lúc nào (không huấn luyện)
python -m src.view1_account.negative_control_v2 --check
```

| Bước | Mong đợi |
|---|---|
| replay | `replay_check.csv`, mọi dòng PASS. MLP: chạy trên cùng loại thiết bị với 117 run (`cuda`). Nếu FAIL thì **không** chạy tiếp v2a mà gửi file này |
| v2a MLP | 120 run (3 set × 40 seed); `epochs_run` = `best_epoch` của run chính từng set |
| v2a LR/XGB | 240 run |
| init | 120 run, `epochs_run` = 0 |
| v2b MLP | 30 run (10 seed), sau đó thêm 30 run khi chạy với 20 seed mặc định |
| `--check` | In bảng (variant, model, set, mean, sd, CI90, p Holm, status) cùng lý do cho mỗi dòng không PASS; ghi `nc_v2_check.csv` và `v1_vs_v2a_paired.csv`. Mã thoát 1 nếu v2a hoặc v2b có FAIL |

**Gửi lại để đối chiếu:** `replay_check.csv`, `nc_v2_check.csv`, `v1_vs_v2a_paired.csv`.

## 6. Cập nhật 2026-12-05 (sau khi có kết quả thật)

**Sửa lỗi replay ghi đè.**
- Lỗi: bản đầu ghi đè toàn bộ `replay_check.csv` mỗi lần chạy, nên chạy `--models lr xgb` sau `--models mlp` làm mất 3 dòng MLP.
- Sửa: kết quả nay được **gộp theo khoá (set, model)**. Dòng mới thay dòng cũ cùng khoá; dòng khác khoá được giữ nguyên. Mỗi dòng có thêm cột `run_utc`.
- Test: `test_merge_replay_keeps_other_keys_and_replaces_same_key`, `test_replay_cli_merges_successive_runs`.
- Kết quả replay MLP trước khi sửa (A/B/C, max |Δprob| = 0, đủ số mẫu khớp) chỉ có bằng chứng console do người chạy cung cấp. Cần chạy lại sau khi sửa để có file kết quả đầy đủ.

**Mở rộng v2b (đã duyệt, đăng ký trước khi chạy).**
- Chỉ 4 ô WARN của lần chạy 20 seed được thêm seed 20–39, thành K = 40: LR C, XGB C, MLP B, MLP C.
- Chạy một lần, chấp nhận kết quả, không thêm seed sau K = 40. Ngưỡng PASS / WARN / FAIL giữ nguyên.
- Code từ chối (mã thoát 2) mọi run ngoài kế hoạch đã đăng ký: seed ≥ 40, hoặc seed 20–39 cho ô khác (`check_registered`).
- `run_manifest.json` của v2b dùng toàn bộ kế hoạch đã đăng ký làm `expected`: MLP 100 run, LR/XGB 160 run.
- Ô vẫn WARN sau K = 40 được giữ nguyên là WARN ("chưa chứng minh tương đương"), không đổi thành PASS.
- Biến thể init không chạy: v2a đã cho thấy MLP không lệch khỏi 0.5 khi bỏ chọn theo Val, nên không còn lý do phương pháp bắt buộc.

**Tiêu chí 15 (phương án a, đã duyệt).** v2a là negative control chính; v2b là kiểm tra độ bền bổ sung.

| Trạng thái | Điều kiện |
|---|---|
| PASS | v2a 9/9 PASS **và** replay 9/9 PASS (3 set × LR, XGB, MLP) **và** v2b đủ 9 ô, không ô nào FAIL |
| FAIL | có ô FAIL ở v2a hoặc v2b |
| NOT_RUN | chưa có v2a |
| WARN | các trường hợp còn lại |

Các ô WARN của v2b được liệt kê trong cột `finding` của tiêu chí 15.

## 7. Liên hệ với các phần khác

- NC v1 và `null_reference.csv` được giữ nguyên. Từ nay vai trò của chúng là: v1 là chẩn đoán độ lạc quan do chọn theo Val; `null_reference` chỉ để tham khảo, không còn là ngưỡng.
- Từ 2026-12-05, tiêu chí 15 trong `summarize_view1 --final` (qua `criteria_view1.py`) đọc `nc_v2_check.csv` và `replay_check.csv` theo phương án (a) ở mục 6. NC v1 chỉ còn là chẩn đoán.
- Một thay đổi nhỏ trong `exp_runner.py`: `Experiment` có thêm trường tuỳ chọn `selection`, để `run_manifest.json` của v2 mô tả đúng quy trình chọn. Không có trường này thì mô tả mặc định giữ nguyên như trước, nên không ảnh hưởng thí nghiệm nào đã chạy.
