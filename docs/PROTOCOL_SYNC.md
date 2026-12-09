# Đồng bộ giao thức View 1 ↔ View 2 ↔ Fusion (phía View 1)

> **Phiên bản:** protocol-sync-v2 (cập nhật 2026-12-09) · **Phạm vi:** đồng bộ View 1, View 2 và Fusion theo chuẩn `max_epochs=200, patience=20`, `PN-count`, `View1Inputs` (55 cột), `StratifiedPUBatchSampler`. **Không sửa** `src/benchmark/pu_masks.py`, `samples_*.csv` hay các kết quả cũ đã freeze.
> **Hằng số giao thức:** `src/view1_account/protocol.py` · **Test:** `tests/test_protocol_sync.py` (15 test: 10 không cần torch, 5 cần torch).

## 1. Giao thức đã chốt

| Hạng mục | Quy định | Nơi thực hiện ở View 1 |
|---|---|---|
| Đặc trưng | `no_age_rec`, **55 cột**, không có cột `__missing` | `spec.py` (giữ nguyên), `fusion_adapter.View1Inputs` |
| PN tham chiếu (PN-count) | BCE **không trọng số**: `(1/n)[Σ_{s=1} softplus(−z) + Σ_{s=0} softplus(z)]`, pos_weight = 1 | `--pn-weight count` |
| Độ nhạy | `balanced`: pos_weight = n_U / n_L | `--pn-weight balanced` |
| nnPU | U = {s = 0}; `π_U = (1−c)π/(1−cπ)`, π = n_P/n của Train (số đếm tổng hợp), c danh nghĩa | `train_nnpu --prior-mode A` (mặc định `--prior-source formula`) |
| Encoder View 1 | Linear(55,128) → ReLU → Dropout → Linear(128,64) = h1 (trước ReLU), **không LayerNorm** | `encoder.View1MLPEncoder` |
| Encoder View 2 | GRU + Attention + LayerNorm → 64 chiều | Code partner, giữ nguyên |
| Dừng sớm | PR-AUC Val, patience 20, tối đa 200 epoch, khôi phục epoch tốt nhất | `mlp.TrainConfig` (giữ nguyên) |
| Ngưỡng | `t_val` = argmax Macro-F1 trên Val (xét mọi xác suất, hoà thì chọn gần 0.5); báo cáo thêm 0.5 | `metrics.best_threshold`, `eval_thresholds.py` |
| Split | Temporal của benchmark; random đọc từ `data/processed/splits/set_<X>/random_seed<k>.csv` | `shared_split.py` |
| PU mask | Temporal: `pu_masks.csv`. Random: `make_pu_masks` trên đúng split (cùng hàm hash) | `shared_split.masks_for_split` |

**Vì sao PN của View 2/Fusion hiện tại không phải PN-count.** Công thức `mean_P softplus(−z) + mean_U softplus(z)` chia mỗi lớp cho số mẫu của lớp đó. Viết lại thành tổng theo mẫu, trọng số của U là n_P/n_U so với P. Nghĩa là nó tương đương BCE với pos_weight = n_U/n_P, chỉ khác một hằng số tỉ lệ, tức là **balanced**. Theo giao thức, công thức này là phân tích độ nhạy.

**π_U theo công thức và theo số đếm.** Hai cách lệch nhau vì `n_keep` được làm tròn. Ví dụ Set A Train (n = 3299, n_P = 1146):

| c | công thức | số đếm |
|---|---:|---:|
| 0.5 | 0.210198 | 0.210198 |
| 0.25 | 0.285311 | 0.285193 |

Trên cả ba Set, độ lệch lớn nhất là 3.3e-4 (Set C, c = 0.25: 0.282499 so với 0.282169). View 1 dùng giá trị theo công thức và lưu kèm giá trị theo số đếm (`prior_formula_minus_counts`) để đối chiếu.

## 2. Những gì thay đổi ở View 1

| File | Loại | Thay đổi |
|---|---|---|
| `src/view1_account/protocol.py` | mới | Hằng số giao thức; `filter_grid` (lọc lưới theo PN, giữ thứ tự); `prior_u_formula`; `describe()` ghi vào manifest |
| `src/view1_account/shared_split.py` | mới | `check` (chỉ đọc) và `create` (chỉ tạo file **còn thiếu**, không ghi đè) cho `random_seed{k}.csv`; kiểm tra rò rỉ `group_id`; mask theo split |
| `src/view1_account/encoder.py` | mới (torch) | `View1MLPEncoder` đúng kiến trúc gốc, chữ ký giống encoder của Fusion, nạp checkpoint View 1 (`from_checkpoint`) |
| `src/view1_account/fusion_adapter.py` | mới | `View1Inputs` (Preprocessor + 55 cột, lưu/nạp được); `contract`; `check-fusion-input` (chỉ đọc) |
| `src/view1_account/pn_reference_audit.py` | mới | Chỉ đọc `hparam_search.csv`, báo run nào giữ được khi đổi PN tham chiếu |
| `src/view1_account/prior.py` | sửa | Thêm `formula_prior` (chỉ dùng cho phương án A). Các hàm cũ giữ nguyên |
| `src/view1_account/train_nnpu.py` | sửa | Nguồn prior `formula`; ma trận chính A = 18 run formula; bảo vệ thư mục B. **Phương án B giữ nguyên fingerprint, nguồn prior và ma trận 60 run** |
| `src/view1_account/train_mlp.py` | sửa | `--pn-weight {grid,count,balanced}`, `--random-split {auto,legacy,shared}`, `--split-dir`. Mặc định `grid`: fingerprint, thư mục, kết quả giống hệt trước |
| `src/view1_account/train_baselines.py` | sửa | Như trên cho LR/XGB. Chế độ mới không được ghi vào thư mục baseline cũ |
| `src/view1_account/eval_thresholds.py` | sửa | Đăng ký các nguồn mới để báo cáo ngưỡng 0.5 |

**Khi giữ mặc định thì không có gì đổi.** Lệnh cũ (không có `--pn-weight`) vẫn dùng lưới 16 tổ hợp, split random cũ, thư mục và fingerprint cũ. Vì vậy resume và aggregate trên thư mục cũ vẫn khớp. Cột mới (`pn_weight`, `split_mode`, `split_file`, `split_sha256`) chỉ xuất hiện ở chế độ mới.

## 3. Hợp đồng View 1 → Fusion

- **Đầu vào:** `View1Inputs(config="no_age_rec").fit(X_train)` rồi `.transform(X)` trả `(n, 55)` float32, đúng thứ tự `spec.feature_names("no_age_rec")`.
  - Xử lý missing: inf → NaN, điền trung vị của Train, không thêm cột chỉ báo thiếu.
  - Biến đổi: log1p / signed_log1p theo đặc trưng, z-score theo Train, cắt ±10.
- **Encoder:** `View1MLPEncoder(55, hidden_dim=64, dropout=p)` trả h1 `(B, 64)`, gradient đi qua bình thường.
  - Tên tham số `encoder.0.*`, `encoder.3.*` trùng với checkpoint View 1.
  - `View1MLPEncoder.from_checkpoint(path)` trả `(encoder, View1Inputs, meta)`, dùng đúng Preprocessor đã lưu trong checkpoint.
  - Encoder nạp từ checkpoint ở chế độ **eval** (giống `mlp.load_checkpoint`). Khi fine-tune, gọi `.train()` như mọi module. `freeze=True` khoá luôn ở eval và tắt gradient, nên h1 trùng View 1 kể cả khi Fusion gọi `model.train()`.
  - `View1Inputs` chỉ fit một lần trên Train. Khi nạp từ checkpoint thì không fit lại, và `fingerprint()` chứng minh đang dùng đúng bộ tiền xử lý của run.
- **Kiểm tra bằng dữ liệu dựng lại trong sandbox:** Fusion hiện tạo **71 cột** cho cả ba Set (55 + 16 cột `__missing`). 55 cột hợp đồng trùng khớp tuyệt đối (thứ tự và giá trị). Chạy `python -m src.view1_account.fusion_adapter check-fusion-input` trên máy bạn để xác nhận với dữ liệu thật.
- **Rủi ro cần owner Fusion quyết định:** h1 không có LayerNorm, còn h2 có. Thang giá trị hai view vì vậy khác nhau trước attention. Nếu cần chuẩn hoá, nên làm ở tầng fusion cho mọi view như nhau, không đặt riêng trong encoder View 1.

## 4. Đề xuất cho partner (chỉ là văn bản, code partner giữ nguyên)

| File partner | Hiện tại | Đề xuất để khớp giao thức |
|---|---|---|
| `src/fusion/encoders.py` | `View1MLPEncoder` có LayerNorm, dropout 0.2, tên `net.*` | Một dòng: `from src.view1_account.encoder import View1MLPEncoder` |
| `src/fusion/train_fusion.py` (khoảng dòng 107–111) | `x1 = pre.transform(X1_raw)` (71 cột) | `View1Inputs().fit(X1_raw.loc[train])` rồi `.transform(X1_raw)` (55 cột) |
| `src/fusion/train_fusion.py` (dòng 153) | `s_map.get(sid, 0)` | Báo lỗi khi thiếu mẫu |
| `src/fusion/train_fusion.py` (dòng 240) | Ghi đè `fusion_{set}_{cutoff}.csv` | Tên theo combo/loss hoặc ghi nối, kèm `run_id` |
| `src/fusion/trainer.py` `pu_loss` (nhánh PN) | mean_P + mean_U (= balanced) | PN tham chiếu = `BCEWithLogits(z, s)` trung bình theo mẫu; giữ công thức cũ dưới tên `pn_balanced` |
| `src/fusion/trainer.py` `TrainConfig`, CLI | Đã đồng bộ sang `200 / 20`, `pn_weight="count"`, `StratifiedPUBatchSampler` | Khớp chuẩn `protocol.py` (2026-12-09) |
| `src/fusion/trainer.py` `resolve_prior` | π = mean(y_train) (giá trị đúng nhưng giữ nhãn Train trong bộ nhớ) | π = n_P/n từ `mask_summary.csv` |
| `src/fusion/evaluator.py` | Chưa xem được | `best_threshold_macro_f1` phải xét mọi xác suất (hoà thì gần 0.5); thêm chỉ số ở ngưỡng 0.5 |
| `src/view2_sequence/v02_train_gru.py` `best_threshold` | 99 điểm phân vị | Xét mọi xác suất; thêm chỉ số ở ngưỡng 0.5 |
| `v02_train_gru.py` `pu_loss`, prior | PN = balanced; π_U = mean y thật trong U | PN-count; π_U theo công thức |
| `v02_train_gru.py` random | `random_group_split` (rng(1000+seed), giữ số mẫu) + `resample_labels` (RNG riêng) | `v01 --split-file data/processed/splits/set_X/random_seed<k>.csv` + mask từ `make_pu_masks` |
| `v02_train_gru.py` CLI | Đã đồng bộ sang `200 / 20` | Khớp chuẩn `protocol.py` (2026-12-09) |

**Cần thêm để hoàn tất phân tích interface:**
- `src/fusion/model.py`: cách dùng `hidden_dim`, attention, có chuẩn hoá nào không;
- `src/fusion/evaluator.py`: quy tắc ngưỡng, số bin ECE, các khoá của `evaluate_logits`;
- `tests/test_fusion.py`: có test nào giả định LayerNorm hay 71 chiều không.

## 5. Lệnh chạy (PowerShell, thư mục repo, `.venv` đã kích hoạt)

```powershell
# 0. Test (không huấn luyện)
python -m pytest -q tests\test_protocol_sync.py tests\test_view1_baselines.py tests\test_view1_mlp.py tests\test_view1_nnpu.py tests\test_view1_nnpu_pipeline.py tests\test_pu_masks.py

# 1. Kiểm tra split chung (CHỈ ĐỌC). Có file thì dùng file đó; chưa có thì báo chia theo View 1 sẽ trùng split cũ hay không
Get-ChildItem data\processed\splits\set_*\random_seed*.csv -ErrorAction SilentlyContinue
python -m src.view1_account.shared_split check
# 1b. CHỈ KHI nhóm đồng ý và file còn thiếu (lệnh không ghi đè file đã có)
python -m src.view1_account.shared_split create

# 2. Audit chỉ đọc
python -m src.view1_account.pn_reference_audit --sources mlp baselines
python -m src.view1_account.fusion_adapter contract
python -m src.view1_account.fusion_adapter check-fusion-input

# 3. Xem kế hoạch, chưa huấn luyện
python -m src.view1_account.train_mlp --device cuda --pn-weight count --configs no_age_rec --plan-only
python -m src.view1_account.train_nnpu --prior-mode A --device cuda --plan-only
```

Các lệnh huấn luyện thật (`train_baselines --pn-weight count`, `train_mlp --pn-weight count --configs no_age_rec`, `train_nnpu --prior-mode A`) chỉ chạy sau khi bạn duyệt.

## 6. Kết quả nào giữ, kết quả nào chạy lại

| Khối | Giữ | Chạy lại (thư mục mới) |
|---|---|---|
| MLP-PN cũ (117 run, `reports/view1/mlp`) | Giữ nguyên làm kết quả "grid". Audit trên `hparam_search` thật: 45/117 run trùng tổ hợp với PN-count (riêng `no_age_rec`: 20/36), 72/117 trùng với balanced | `mlp_pn_count` cho `no_age_rec`: 36 run × 8 tổ hợp. Run trùng tổ hợp phải cho ra cùng số, dùng làm kiểm tra tất định |
| LR/XGB cũ | Giữ | `baselines_pn_count` (vài phút CPU). Script audit cho biết run nào trùng |
| MLP-nnPU B (60 run) | Giữ làm phân tích phương án B | `mlp_nnpu_A`: 18 run × 8 tổ hợp (prior formula) |
| Random cũ của View 1 | **Giữ được** nếu `shared_split check` báo `n_diff_vs_view1 = 0` (file tạo theo cách View 1 luôn trùng) | Nếu file chung có sẵn mà khác thì chạy lại các run random |
| Random cũ của View 2 | Giữ được chỉ khi `n_diff_vs_view2 = 0` | Ngược lại thì partner chạy lại |
| NC v1/v2, H1, criteria cũ | Giữ, không xoá. Chúng gắn với pipeline "grid" | Có làm NC cho cấu hình count hay không là quyết định riêng |
