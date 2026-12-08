# Báo cáo: tổ chức lại View 1 và đồng bộ Fusion

**Nhánh:** `fusion-view_1_2` (tách từ `integration/view1-view2-fusion`, commit `ef83895`)
**Căn cứ:** `De_xuat_thong_nhat_RQ1_RQ2_RQ3_Fusion123.md`, các điểm H1–H6, tin nhắn hợp đồng View 1 (protocol-sync-v1)
**Phạm vi thay đổi:** `src/view1_account/`, `src/fusion/`, `tests/` (View 1 + Fusion), thêm 2 file trong `docs/`.
Không sửa `src/view2_sequence/`, `src/benchmark/`, dữ liệu, split, PU mask.

---

## 1. Tóm tắt

| | Trước | Sau |
|---|---|---|
| Số file Python của View 1 | 32 file, 8.246 dòng | **5 file**, 1.578 dòng (View 2: 4 file, 878 dòng) |
| Cách chạy | nhiều runner (`train_baselines`, `train_mlp`, `train_nnpu`, `smoke_mlp`, `exp_runner`…) | **3 lệnh**: `v01_build_features` → `v02_train` → `v04_rq_tables` |
| Baseline View đơn | LR + XGB + MLP | **XGB + MLP** (theo H5) |
| Fusion dùng View 1 | encoder riêng trong `src/fusion` (có LayerNorm) + 69–71 cột (có `__missing`) | **import encoder của View 1** (giống View 2) + đúng **55 cột** |
| PN trong Fusion | `mean_P + mean_U` (thực chất là balanced) | **PN-count** (BCE không trọng số); công thức cũ giữ thành `--pn-weight balanced` |
| Dừng sớm Fusion | patience 5, tối đa 30 | **patience 20, tối đa 200**, hòa → giữ epoch sớm hơn |

Kết quả: View 1 tự chạy độc lập như View 2, và Fusion dùng **đúng cùng đầu vào, encoder, loss, dừng sớm, ngưỡng** với MLP View 1.

---

## 2. Đối chiếu với tin nhắn hợp đồng View 1 (protocol-sync-v1)

| Ý trong tin nhắn | Trạng thái | Ở đâu |
|---|---|---|
| `View1Inputs(config="no_age_rec")`, đúng 55 cột, không `__missing`, fit một lần trên Train | ✅ Giữ nguyên | `encoder.py` → `View1Inputs` |
| Encoder: Linear(55,128) → ReLU → Dropout → Linear(128,64), h1 lấy trước ReLU, không LayerNorm | ✅ Giữ nguyên (tên tham số trùng checkpoint cũ) | `encoder.py` → `View1MLPEncoder`, `View1MLP` |
| Split đọc `random_seed<k>.csv` từ `data/processed/splits/set_<X>/` | ✅ Vẫn đọc đúng file đó; bỏ `shared_split.py`, thay bằng `load_split()` ngắn hơn (kiểm tra không có group nằm ở 2 tập) | `v02_train.py` |
| nnPU phương án A, `π_U = (1−c)π/(1−cπ)` | ✅ Giữ nguyên | `v02_train.py` → `nnpu_prior`, `mlp_loss` |
| Kiểm chứng & xuất h1 (`export_h1`, `negative_control_v2`, `criteria_view1`, sửa round-trip t_val) | ⚠️ Đã chạy xong từ trước, kết quả nằm trong `reports/view1/`. Code **bỏ khỏi nhánh này** để gọn (xem mục 6). Xuất h1 nay dùng `v02_train --save-emb`, checkpoint dùng `--save-ckpt` | — |
| **Lệch 1 – Loss PN:** Fusion / View 2 tính `mean_P + mean_U` = balanced → chuyển sang PN-count, tách công thức cũ thành balanced | ✅ **Fusion đã sửa.** ⏳ `v02_train_gru.py` (View 2 đơn) chưa sửa — việc của owner View 2 (H1) | `src/fusion/trainer.py` |
| **Lệch 2 – Số chiều View 1 trong Fusion:** 71 (hoặc 69) cột → phải 55 | ✅ Đã sửa: Fusion dùng `View1Inputs`, kiểm tra thực tế ra `v1_in_dim = 55` | `src/fusion/train_fusion.py` |
| **Lệch 3 – Dừng sớm & batch:** 30/5 → 200/20, `> best + 1e-12`; cân nhắc batch phân tầng cho nnPU | ✅ Đã sửa cả hai: thêm `StratifiedPUBatchSampler` (cho ra **đúng cùng batch** với View 1) | `src/fusion/trainer.py`, `dataset.py` |
| Chuẩn hóa thang h1/h2 (h2 có LayerNorm, h1 không) | ❓ **Chưa làm — cần hai bên quyết định** (mục 7) | — |

---

## 3. Cấu trúc mới của View 1

```
src/view1_account/
├── README.md               cách chạy, giao thức, đầu ra
├── spec.py                 danh sách 62 đặc trưng, cấu hình no_age_rec (55 cột)     (giữ nguyên)
├── v01_build_features.py   V01 = prepare.py + features.py + build_features.py (gộp, code từng hàm giữ nguyên)
├── v02_train.py            V02 = train XGB + MLP (PN-count / balanced / nnPU), gộp metrics.py + XGBModel
├── v04_rq_tables.py        V04 = bảng RQ1 / RQ2
└── encoder.py              Preprocessor (preprocess.py cũ) + View1Inputs + View1MLPEncoder + View1MLP
```

### Tệp cũ đi đâu

| Tệp cũ | Bây giờ |
|---|---|
| `prepare.py`, `features.py`, `build_features.py` | gộp vào `v01_build_features.py` (chép nguyên hàm, không đổi logic) |
| `preprocess.py`, `encoder.py`, `fusion_adapter.py` | gộp vào `encoder.py` |
| `metrics.py`, `models.py` (phần XGB), `mlp.py`, `nnpu.py`, `prior.py` (formula), `protocol.py`, `train_baselines.py`, `train_mlp.py`, `train_nnpu.py`, `shared_split.py`, `smoke_mlp.py` | gộp ý chính vào `v02_train.py` (`--quick` thay `smoke_mlp`) |
| `models.py` (phần LR `NumpyLogReg`) | **bỏ** (không còn chạy LR) |
| `run_store.py`, `exp_runner.py` (chạy có resume, manifest) | **bỏ** — V02 thay bằng gộp kết quả theo khóa, chạy lại phần nào thì thay đúng phần đó |
| `negative_control*.py`, `ps_circularity.py`, `shortcut_age.py`, `stats_bootstrap.py`, `eval_thresholds.py`, `criteria_view1.py`, `report_view1.py`, `summarize_view1.py`, `pn_reference_audit.py`, `export_h1.py` | **bỏ khỏi nhánh** — là phân tích kiểm định đã chạy xong; lấy lại được từ lịch sử git (mục 6) |

---

## 4. Vì sao chỉ chạy XGB (bỏ LR)

1. **Đã thống nhất ở H5:** "Baseline View đơn: cả XGB và MLP của View 1, cùng GRU của View 2." LR không nằm trong danh sách.
2. **XGB mạnh hơn LR ở mọi cấu hình đã chạy** (Set A, `no_age_rec`, Test, trung bình 3 seed, từ `reports/view1/baselines/summary.csv`):

   | Cấu hình | PR-AUC LR | PR-AUC XGB | Macro-F1 LR | Macro-F1 XGB |
   |---|---|---|---|---|
   | temporal, c = 1 | 0.899 | **0.953** | 0.856 | **0.908** |
   | temporal, c = 0.5 (PN-naive) | 0.873 | **0.922** | 0.845 | **0.883** |
   | temporal, c = 0.25 (PN-naive) | 0.868 | **0.884** | 0.836 | **0.861** |
   | random, c = 1 | 0.904 | **0.947** | 0.878 | **0.904** |

   Baseline nên là đối thủ mạnh nhất cùng loại dữ liệu bảng. Giữ LR chỉ thêm một dòng yếu hơn, không đổi kết luận.
3. **XGB hợp dữ liệu này:** tự xử lý NaN, không cần log/chuẩn hóa, bắt được tương tác phi tuyến giữa đặc trưng. LR cũ phải thêm cột `__missing` (69 cột), lệch với hợp đồng 55 cột.
4. **Vai trò rõ ràng:** XGB = baseline "cây" mạnh nhất cho dữ liệu bảng; MLP = mô hình View 1 dùng làm encoder cho Fusion. RQ1 so Fusion 123 với cả hai.

> Nếu thầy yêu cầu thêm LR: kết quả LR cũ vẫn còn trong `reports/view1/baselines/`, có thể trích dẫn mà không cần chạy lại.

---

## 5. Giao thức chung — đã khớp giữa View 1, Fusion (và việc còn lại của View 2)

| Điểm | View 1 (`v02_train.py`) | Fusion (`src/fusion`) | View 2 đơn (`v02_train_gru.py`) |
|---|---|---|---|
| Split | file chung `splits/set_X/*.csv` | file chung (`--split-file`) | temporal ✅ / random **tự chia** ⏳ |
| PU mask | `make_pu_masks` trên đúng split | `make_pu_masks` trên đúng split | `load_pu_view` (temporal) ✅ |
| PN mặc định | **count** | **count** | balanced ⏳ (H1: View 2 thêm `--pn-weight count`) |
| nnPU prior | `(1−c)π/(1−cπ)`, U = s=0 | như View 1 | π_U thật trong U (≈ cùng giá trị) ✅ |
| Batch nnPU | phân tầng L/U | phân tầng L/U (cùng batch) | xáo ngẫu nhiên |
| Dừng sớm | PR-AUC Val, 20 / 200 | PR-AUC Val, 20 / 200 | 5 / 30 ⏳ (View 2 đã hứa đổi) |
| Ngưỡng `t_val` | Macro-F1 Val, mọi xác suất, hòa → 0.5 | **như View 1** (đã sửa) | 99 phân vị |
| Đầu vào View 1 | 55 cột | 55 cột (`View1Inputs`) | — |
| Kết quả | gộp theo khóa, không ghi đè | **gộp theo khóa** (đã sửa, trước bị ghi đè) | — |

Các ô ⏳ thuộc `v02_train_gru.py`. File này chỉ ảnh hưởng **GRU chạy đơn** (baseline RQ1), không ảnh hưởng Fusion vì Fusion chỉ lấy encoder GRU.

---

## 6. Những sửa đổi cụ thể trong `src/fusion/`

| File | Sửa |
|---|---|
| `encoders.py` | Bỏ `View1MLPEncoder` riêng (có LayerNorm). Import `View1MLPEncoder` từ `src.view1_account.encoder` — **giống cách import `View2SequenceEncoder`** |
| `train_fusion.py` | Đầu vào View 1 = `View1Inputs` (55 cột). Thêm `--pn-weight count/balanced`, `--nnpu-batching stratified/shuffle`. Mặc định 200/20. Lưu `n_train`, `n_labeled`, `v1_in_dim`, `pn_weight`. **Gộp** kết quả vào CSV/parquet theo khóa `(view_combination, split_mode, cutoff, c, seed, loss, pn_weight, feature_setting)`; manifest thành `run_manifest.jsonl` (mỗi lần chạy thêm một dòng) |
| `trainer.py` | `pu_loss`: PN-count = `binary_cross_entropy_with_logits(z, s)`; công thức cũ = `pn_weight="balanced"`. `TrainConfig` 200/20, thêm `pn_weight`. Dừng sớm `> best + 1e-12` |
| `dataset.py` | Thêm `StratifiedPUBatchSampler` (giống batch nnPU của View 1) |
| `evaluator.py` | `best_threshold_macro_f1`: xét mọi giá trị xác suất, hòa → gần 0.5 (giống View 1) |

`model.py` (AttentionFusion, 7 cấu hình) **không đổi**.

> Kết quả Fusion cũ trong `reports/fusion/` (smoke 2 epoch, chạy trước đồng bộ) khi gộp sẽ được gắn `pn_weight = pre_sync`, để không lẫn với kết quả mới. Nên xóa hai file đó trước khi chạy chính thức.

---

## 7. Kiểm chứng

| Kiểm tra | Kết quả |
|---|---|
| Toàn bộ test | 94 qua, 6 bỏ qua; 1 lỗi có sẵn từ trước (`test_data_integrity`: thiếu file raw trong bản zip, không liên quan) |
| **Bản gọn ≡ bản cũ:** chạy cả hai trên cùng dữ liệu giả lập (XGB, MLP PN-count / balanced / nnPU, temporal + random) | 3 bảng kết quả + 16 file dự đoán **giống hệt từng giá trị** |
| Bản trung gian ≡ code gốc (`mlp.fit_mlp`, `nnpu.fit_nnpu` mode A, `train_baselines.run_one`) | dự đoán **trùng từng bit** (đã test trước khi bỏ code cũ) |
| Fusion: PN-count = BCE của View 1; nnPU giống View 1; batch phân tầng giống View 1; ngưỡng giống View 1 | `tests/test_fusion_sync.py` (7 test) |
| Fusion chạy thật Set A (tổ hợp 1, 2, 12; c = 1 / 0.5; PN + nnPU; temporal + random) | chạy hết, `v1_in_dim = 55`, `π_U = 0.2102` khớp `mask_summary.csv` |

Smoke chỉ chạy 2 epoch để kiểm tra luồng, **không phải kết quả thực nghiệm**.

---

## 8. Cách chạy

```powershell
# View 1 doc lap
python -m src.view1_account.v02_train --set A --models mlp --quick                     # thu nhanh
python -m src.view1_account.v02_train --set A --device cuda                            # XGB + MLP, c=1/0.5/0.25, seed 0-2
python -m src.view1_account.v02_train --set A --split random --label-rates 1.0 --losses pn
python -m src.view1_account.v04_rq_tables

# Fusion (View 1 + View 2)
python -m src.fusion.train_fusion --set A --combos 1,2,12 `
  --split-file data/processed/splits/set_A/temporal_default.csv --cutoff temporal_default
python -m src.fusion.train_fusion --set A --combos 12 --split-mode random `
  --split-file data/processed/splits/set_A/random_seed0.csv --cutoff random_seed0 --seeds 0 --label-rates 1.0 --losses pn
```

Fusion chế độ random/cutoff khác cần dữ liệu View 2 build riêng cho split đó
(`data/processed/view2/extended_dup1/<split>/set_X/`). Hiện mới có Set A cho `temporal_default`, `random_seed0`,
`cut_2023_10_2024_01`. Phần còn lại build bằng `v01_build_sequences --split-file ...` (việc của View 2).

---

## 9. Lấy lại code phân tích cũ (nếu cần)

Toàn bộ code cũ vẫn còn trên nhánh `origin/integration/view1-view2-fusion`:

```powershell
git show origin/integration/view1-view2-fusion:src/view1_account/negative_control_v2.py > negative_control_v2.py
git restore --source origin/integration/view1-view2-fusion -- src/view1_account/export_h1.py   # khoi phuc vao thu muc
```

Các lệnh trong `docs/VIEW1_*.md` (cũ) trỏ tới module đã bỏ. Coi đó là tài liệu lịch sử của các lần kiểm định đã chạy.

---

## 10. Việc còn lại / cần quyết định

1. **Thang h1 / h2:** h2 có LayerNorm, h1 không. Attention fusion cộng `α·h`, nên thang lệch có thể làm một View lấn át. Có 2 lựa chọn: (a) giữ nguyên, vì train end-to-end sẽ tự bù; (b) thêm LayerNorm cho từng View ở tầng fusion (sửa nhỏ trong `model.py`). Đề xuất: chạy smoke `12` cả (a) và (b) rồi xem `alpha_v1_mean` / `alpha_v2_mean` trước khi chốt.
2. **View 2 đơn (`v02_train_gru.py`):** thêm `--pn-weight count`, dùng split random chung, dừng sớm 20/200 (H1, H1c và mục "Thêm" của View 2).
3. **View 3:** xem `docs/DE_XUAT_VIEW3_BASELINE.md`.
4. **Seed random:** quy ước `random_seed{k}` đi với train seed k. Với Fusion phải chạy 3 lệnh (mỗi file một seed) để tránh thành 3 × 3.
5. **Khởi tạo encoder View 1 trong Fusion từ MLP đã train** (`View1MLP.load(...).to_encoder()`): có sẵn hàm, chưa nối vào CLI. Chỉ cần nếu muốn so "khởi tạo ngẫu nhiên vs khởi tạo từ View 1".
