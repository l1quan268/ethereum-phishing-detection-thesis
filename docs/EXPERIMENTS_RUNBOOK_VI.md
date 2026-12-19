# Runbook Thực Nghiệm Chính Thức (Local & Kaggle GPU)

> **Cập nhật:** 2026-12-10  
> **Giao thức thống nhất:** `max_epochs=200`, `patience=20` (chọn theo PR-AUC Val), `pn_weight="count"` (BCE không trọng số), `nnPU` với `StratifiedPUBatchSampler` và $\pi_U = \frac{(1-c)\pi_{\text{full}}}{1 - c\pi_{\text{full}}}$, ngưỡng `t_val` tối ưu Macro-F1 trên Val (kèm báo cáo tại `0.5`), `seed ∈ {0, 1, 2}`, View 1 dùng 55 cột `no_age_rec` (`View1Inputs`, không `__missing`).  
> **Tuyệt đối không dùng `--fixed-epochs 2`** cho số liệu báo cáo chính thức.

---

## 1. Tổng Kết Mốc 09/12 – 10/12

1. **Đồng bộ giao thức & chuẩn hóa Trainer (`src/fusion/`, `src/view1_account/`, `src/view2_sequence/`):**
   - Toàn bộ trainer dùng `max_epochs=200`, `patience=20`, `pn_weight="count"`, và lưu metadata đầy đủ (`prior_mode`, `prior_value`, `cutoff`, `c`, `seed`, `best_epoch`, `alpha_v1/v2/v3`).
   - File smoke test 2-epoch cũ đã được tách riêng vào `reports/fusion/smoke/`, không lẫn vào CSV chính thức.
2. **EDA bổ sung `2a–2f` & 4 split `fixed_eval_*`:**
   - Hoàn thành `src/eda/eda_followups.py` và `scripts/benchmark/build_fixed_eval_splits.py`, cố định tập đánh giá (`Val = 01–03/2024`, `Test = 04–07/2024`) với 4 cửa sổ Train (`fixed_eval_train_10m_full`, `fixed_eval_train_6m_recent`, `fixed_eval_train_4m_recent`, `fixed_eval_train_4m_early`) cho cả 3 bộ A, B, C (`drop` cho mẫu ngoài cửa sổ Train).
   - **Chuẩn hóa 12/12/2026:** khung Val/Test của `fixed_eval_*` trùng `temporal_default` (`T1 = 2024-01`, `T2 = 2024-04`) để RQ1, RQ2, RQ3 dùng chung một tập đánh giá; `fixed_eval_train_10m_full` (Train `2023-03..2023-12`) khớp 100% `temporal_default.csv` và thay cho `fixed_eval_train_12m_full`. Các cửa sổ còn lại: `6m_recent` = `2023-07..2023-12`, `4m_recent` = `2023-09..2023-12`, `4m_early` = `2023-03..2023-06`.
3. **Hoàn thiện View 3 (`src/view3_egograph/`) & nối End-to-End vào Fusion:**
   - Cài đặt đầy đủ ego-graph 1-hop mức B (3 kênh gửi / nhận / tất cả, `K=64` đối tác gần `t*` nhất, chuẩn hóa chỉ fit trên Train qua `View3GraphStore.fit_scaler(tr_ids)`): `common.py`, `neighbor_store.py`, `v00_list_neighbors.py`, `v00_collect_neighbors.py`, `v01_build_graphs.py`, `dataset.py`, `encoder.py`, `v02_train_gat.py` (`12/12` test trong `tests/test_view3_egograph.py` pass).
   - Nối `View3GraphEncoder` trực tiếp vào `src/fusion/` (`encoders.py`, `dataset.py`, `model.py`, `train_fusion.py`) hỗ trợ cả đồ thị end-to-end (`--v3-graphs` / `--v3-tag B_k64`) lẫn `--v3-npz` đóng băng; khóa `alpha_v3 = 0` khi `has_v3 = False`.
4. **Kết quả Task 4 hiện có trên CPU (A/B/C, chưa có XGBoost & View 3 graphs thật):**
   - Đã hoàn tất chạy chính thức View 1 MLP, View 2 GRU, và Fusion (`combos 1,2,12`) cho `temporal_default`, `random`, và 4 split `fixed_eval_*` trên A, B, C (lưu tại `reports/{view1,view2,fusion}/` và nén ở `reports/task4_results.zip`).
   - ⚠️ Kết quả `fixed_eval_*` trong mục này thuộc **khung cũ** (`Val = 03–04/2024`, `Test = 05–07/2024`) và phải chạy lại theo khung mới (12/12/2026); dữ liệu View 2 đã build cho `fixed_eval_*` cũng cần build lại vì vocab/quantile fit trên cửa sổ Train cũ.
5. **Sẵn sàng Kaggle GPU (T4/P100, Linux):**
   - Thống nhất `--device auto|cpu|cuda` (mặc định `auto`) và đường dẫn ghi `--report-dir` / `--out-dir` cho `train_fusion.py`, `v02_train_gru.py`, `v02_train_gat.py`, và `v02_train.py` (View 1 dùng `--data-dir`).
   - Bổ sung `scripts/kaggle_prepare_env.py` (`setup` + `pack`) và kiểm thử `52 passed` (`test_kaggle_and_device.py`, `test_fusion.py`, `test_fusion_sync.py`, `test_view2_v01.py`, `test_view2_v02.py`, `test_view3_egograph.py`).

---

## 2. Lệnh Chạy Thực Nghiệm Chuẩn (Local / Linux)

> Lưu ý: Bộ **A** là bộ chính; **B** (bỏ giao dịch PS) và **C** (cắt trước evidence) dùng để kiểm tra độ vững. Với các lệnh bên dưới, thay `SET=A` thành `B` hoặc `C` tương ứng.

### 2.1. Tiền xử lý dữ liệu (chạy 1 lần trước khi train)

```bash
# View 1 (tạo data/processed/view1/set_{A,B,C}/features.parquet)
python -m src.view1_account.v01_build_features --sets A B C

# View 2 (build cho temporal_default, 3 random_seed, và 4 fixed_eval_*, + 3 cutoff temporal nếu cần)
for SET in A B C; do
  python -m src.view2_sequence.v01_build_sequences --set $SET
  for SP in random_seed0 random_seed1 random_seed2 cut_2023_10_2024_01 cut_2023_11_2024_02 cut_2024_03_2024_05 fixed_eval_train_10m_full fixed_eval_train_6m_recent fixed_eval_train_4m_recent fixed_eval_train_4m_early; do
    python -m src.view2_sequence.v01_build_sequences --set $SET --split-file data/processed/splits/set_${SET}/${SP}.csv
  done
done

# View 3 (yêu cầu đã thu lịch sử đối tác qua v00_list_neighbors + v00_collect_neighbors)
python -m src.view3_egograph.v01_build_graphs --sets A B C --level B --k 64
```

### 2.2. RQ1 – Temporal Generalization (`c = 1.0`, `loss = pn`, `seeds = 0,1,2`)

Bao gồm **3 nhóm kịch bản**:
1. **4 mốc temporal chuẩn (RQ1 chính):** `cut_2023_10_2024_01`, `cut_2023_11_2024_02`, `temporal_default`, `cut_2024_03_2024_05`
2. **1 cột đối chiếu Random (3 phép chia theo `group_id`):** `random_seed0`, `random_seed1`, `random_seed2`
3. **4 split `fixed_eval_*` (cố định Val 01–03/2024 & Test 04–07/2024):** `fixed_eval_train_10m_full`, `fixed_eval_train_6m_recent`, `fixed_eval_train_4m_recent`, `fixed_eval_train_4m_early`

```bash
SET=A

# 1) View 1 baselines & MLP (LR cần v01/train_baselines nếu dùng, XGB + MLP trong v02_train.py)
for SP in temporal_default random cut_2023_10_2024_01 cut_2023_11_2024_02 cut_2024_03_2024_05 fixed_eval_train_10m_full fixed_eval_train_6m_recent fixed_eval_train_4m_recent fixed_eval_train_4m_early; do
  python -m src.view1_account.v02_train --set $SET --split $SP --models xgb,mlp --label-rates 1.0 --losses pn --device auto
done

# 2) View 2 GRU
python -m src.view2_sequence.v02_train_gru --set $SET --split temporal --label-rates 1.0 --losses pn --device auto
python -m src.view2_sequence.v02_train_gru --set $SET --split random   --label-rates 1.0 --losses pn --device auto
for SP in cut_2023_10_2024_01 cut_2023_11_2024_02 cut_2024_03_2024_05 fixed_eval_train_10m_full fixed_eval_train_6m_recent fixed_eval_train_4m_recent fixed_eval_train_4m_early; do
  python -m src.view2_sequence.v02_train_gru --set $SET --split temporal --split-file data/processed/splits/set_${SET}/${SP}.csv --label-rates 1.0 --losses pn --device auto
done

# 3) View 3 GAT (1-hop, mức B, K=64)
for SP in cut_2023_10_2024_01 cut_2023_11_2024_02 temporal_default cut_2024_03_2024_05 random_seed0 random_seed1 random_seed2 fixed_eval_train_10m_full fixed_eval_train_6m_recent fixed_eval_train_4m_recent fixed_eval_train_4m_early; do
  if [[ "$SP" == random_seed* ]]; then
    SD="${SP#random_seed}"
    python -m src.view3_egograph.v02_train_gat --set $SET --split-file data/processed/splits/set_${SET}/${SP}.csv --cutoff $SP --label-rates 1.0 --seeds $SD --losses pn --device auto
  else
    python -m src.view3_egograph.v02_train_gat --set $SET --split-file data/processed/splits/set_${SET}/${SP}.csv --cutoff $SP --label-rates 1.0 --seeds 0,1,2 --losses pn --device auto
  fi
done

# 4) Fusion 123 (thêm --combos 1,2,3,123 nếu muốn đối chiếu trực tiếp trong cùng trainer)
for SP in cut_2023_10_2024_01 cut_2023_11_2024_02 temporal_default cut_2024_03_2024_05 fixed_eval_train_10m_full fixed_eval_train_6m_recent fixed_eval_train_4m_recent fixed_eval_train_4m_early; do
  python -m src.fusion.train_fusion --set $SET --combos 123 --split-file data/processed/splits/set_${SET}/${SP}.csv --split-mode temporal --cutoff $SP --label-rates 1.0 --seeds 0,1,2 --losses pn --device auto
done
for SD in 0 1 2; do
  python -m src.fusion.train_fusion --set $SET --combos 123 --split-file data/processed/splits/set_${SET}/random_seed${SD}.csv --split-mode random --cutoff random_seed${SD} --label-rates 1.0 --seeds $SD --losses pn --device auto
done
```

### 2.3. RQ2 – Incomplete Labels (`temporal_default`, `c ∈ {1.0, 0.5, 0.25}`, `pn` vs `nnpu`)

```bash
SET=A
# View 1 MLP (c=1.0 chỉ chạy pn; c=0.5, 0.25 chạy cả pn và nnpu)
python -m src.view1_account.v02_train --set $SET --split temporal_default --models xgb,mlp --label-rates 1.0,0.5,0.25 --losses pn,nnpu --device auto

# View 2 GRU
python -m src.view2_sequence.v02_train_gru --set $SET --split temporal --label-rates 1.0,0.5,0.25 --losses pn,nnpu --device auto

# View 3 GAT
python -m src.view3_egograph.v02_train_gat --set $SET --split-file data/processed/splits/set_${SET}/temporal_default.csv --cutoff temporal_default --label-rates 1.0,0.5,0.25 --seeds 0,1,2 --losses pn,nnpu --device auto

# Fusion 123
python -m src.fusion.train_fusion --set $SET --combos 123 --split-file data/processed/splits/set_${SET}/temporal_default.csv --split-mode temporal --cutoff temporal_default --label-rates 1.0,0.5,0.25 --seeds 0,1,2 --losses pn,nnpu --device auto
```

### 2.4. RQ3 – Ablation Study (`1, 2, 3, 12, 13, 23, 123`)

```bash
SET=A
# Chạy đủ 7 tổ hợp trên cùng split/mask/seed (c=1.0 PN, và có thể thêm 0.5 nnpu nếu cần)
python -m src.fusion.train_fusion \
  --set $SET \
  --combos 1,2,3,12,13,23,123 \
  --split-file data/processed/splits/set_${SET}/temporal_default.csv \
  --split-mode temporal \
  --cutoff temporal_default \
  --label-rates 1.0 \
  --seeds 0,1,2 \
  --losses pn \
  --device auto
```

*(Tùy chọn Ablation View 3 mức A vs mức B):* dựng thêm đồ thị `--level A --k 64` và truyền `--v3-tag A_k64` vào `v02_train_gat.py` / `train_fusion.py`.

---

## 3. Chạy Trên Kaggle (GPU T4/P100, Linux) & Đồng Bộ Kết Quả Về Máy

### 3.1. Chuẩn bị Kaggle Dataset (upload 1 lần từ máy local)

Đóng gói thư mục dữ liệu đã tiền xử lý lên thành 1 Kaggle Dataset (ví dụ tên `eth-phishing-processed`), giữ nguyên cấu trúc:

```text
eth-phishing-processed/
├── interim/
│   └── benchmark_daas/
│       └── samples_{A,B,C}.csv      # bắt buộc cho load_months() / verify_manifest()
└── processed/
    ├── pu_masks/set_{A,B,C}/        # eval_labels.csv, pu_masks.csv
    ├── splits/set_{A,B,C}/          # temporal_default, 3 cutoffs, random_seed0..2, 4 fixed_eval_*
    ├── view1/set_{A,B,C}/           # features.parquet, meta.csv
    ├── view2/extended_dup1/...      # view2_sequences.npz, view2_index.csv cho các split
    └── view3/B_k64/set_{A,B,C}/     # view3_graphs.npz, view3_index.csv
```

> Lưu ý: `/kaggle/input/...` ở chế độ **read-only**. Không chạy trainer ghi trực tiếp vào `data/processed/...` hoặc `reports/` gốc nếu thư mục con đang symlink sang `/kaggle/input`; luôn truyền `--report-dir` và `--out-dir` (hoặc `--data-dir` với View 1) vào `/kaggle/working/outputs/...`.

### 3.2. Cell Setup trên Kaggle Notebook

```bash
%%bash
cd /kaggle/working
git clone https://github.com/<USER>/ethereum-phishing-detection-thesis.git repo
cd /kaggle/working/repo

python scripts/kaggle_prepare_env.py setup \
  --input-dir /kaggle/input/eth-phishing-processed \
  --repo-dir /kaggle/working/repo \
  --out-root /kaggle/working/outputs \
  --install-missing
```

Kiểm tra nhanh unit test phần GPU/Fusion trước khi chạy thật:

```bash
python -m pytest -q tests/test_kaggle_and_device.py tests/test_fusion.py tests/test_view3_egograph.py
```

### 3.3. Lệnh chạy trên Kaggle (trỏ output ra `/kaggle/working/outputs`)

Đặt biến môi trường chung trong shell Kaggle:

```bash
export REPO=/kaggle/working/repo
export OUT=/kaggle/working/outputs
cd "$REPO"
```

Ví dụ chạy **bộ A** (lặp tương tự cho `B`, `C`):

```bash
SET=A

# --- View 1 (XGB + MLP): dùng --report-dir và --data-dir ra /kaggle/working/outputs ---
for SP in temporal_default random cut_2023_10_2024_01 cut_2023_11_2024_02 cut_2024_03_2024_05 fixed_eval_train_10m_full fixed_eval_train_6m_recent fixed_eval_train_4m_recent fixed_eval_train_4m_early; do
  LRATES="1.0"; LOSSES="pn"
  if [ "$SP" = "temporal_default" ]; then LRATES="1.0,0.5,0.25"; LOSSES="pn,nnpu"; fi
  python -m src.view1_account.v02_train \
    --set $SET --split $SP --models xgb,mlp --label-rates $LRATES --losses $LOSSES \
    --device auto --report-dir "$OUT/reports/view1" --data-dir "$OUT/preds/view1"
done

# --- View 2 GRU ---
python -m src.view2_sequence.v02_train_gru --set $SET --split temporal --label-rates 1.0,0.5,0.25 --losses pn,nnpu --device auto --report-dir "$OUT/reports/view2" --out-dir "$OUT/preds/view2"
python -m src.view2_sequence.v02_train_gru --set $SET --split random   --label-rates 1.0 --losses pn --device auto --report-dir "$OUT/reports/view2" --out-dir "$OUT/preds/view2"
for SP in cut_2023_10_2024_01 cut_2023_11_2024_02 cut_2024_03_2024_05 fixed_eval_train_10m_full fixed_eval_train_6m_recent fixed_eval_train_4m_recent fixed_eval_train_4m_early; do
  python -m src.view2_sequence.v02_train_gru --set $SET --split temporal --split-file "data/processed/splits/set_${SET}/${SP}.csv" --label-rates 1.0 --losses pn --device auto --report-dir "$OUT/reports/view2" --out-dir "$OUT/preds/view2"
done

# --- View 3 GAT (standalone combo '3') ---
python -m src.view3_egograph.v02_train_gat --set $SET --split-file "data/processed/splits/set_${SET}/temporal_default.csv" --cutoff temporal_default --label-rates 1.0,0.5,0.25 --seeds 0,1,2 --losses pn,nnpu --device auto --report-dir "$OUT/reports/view3" --out-dir "$OUT/preds/view3"
for SP in cut_2023_10_2024_01 cut_2023_11_2024_02 cut_2024_03_2024_05 fixed_eval_train_10m_full fixed_eval_train_6m_recent fixed_eval_train_4m_recent fixed_eval_train_4m_early; do
  python -m src.view3_egograph.v02_train_gat --set $SET --split-file "data/processed/splits/set_${SET}/${SP}.csv" --cutoff "$SP" --label-rates 1.0 --seeds 0,1,2 --losses pn --device auto --report-dir "$OUT/reports/view3" --out-dir "$OUT/preds/view3"
done
for SD in 0 1 2; do
  python -m src.view3_egograph.v02_train_gat --set $SET --split-file "data/processed/splits/set_${SET}/random_seed${SD}.csv" --cutoff "random_seed${SD}" --label-rates 1.0 --seeds $SD --losses pn --device auto --report-dir "$OUT/reports/view3" --out-dir "$OUT/preds/view3"
done

# --- Fusion 123 (RQ1 + RQ2 + RQ3) ---
# RQ2 + RQ3 (7 combos tai temporal_default; c<1.0 voi combo 123)
python -m src.fusion.train_fusion --set $SET --combos 1,2,3,12,13,23,123 --split-file "data/processed/splits/set_${SET}/temporal_default.csv" --split-mode temporal --cutoff temporal_default --label-rates 1.0 --seeds 0,1,2 --losses pn --device auto --report-dir "$OUT/reports/fusion" --out-dir "$OUT/preds/fusion"
python -m src.fusion.train_fusion --set $SET --combos 123 --split-file "data/processed/splits/set_${SET}/temporal_default.csv" --split-mode temporal --cutoff temporal_default --label-rates 0.5,0.25 --seeds 0,1,2 --losses pn,nnpu --device auto --report-dir "$OUT/reports/fusion" --out-dir "$OUT/preds/fusion"

# RQ1: cac moc temporal con lai + random_seed0/1/2
for SP in cut_2023_10_2024_01 cut_2023_11_2024_02 cut_2024_03_2024_05 fixed_eval_train_10m_full fixed_eval_train_6m_recent fixed_eval_train_4m_recent fixed_eval_train_4m_early; do
  python -m src.fusion.train_fusion --set $SET --combos 123 --split-file "data/processed/splits/set_${SET}/${SP}.csv" --split-mode temporal --cutoff "$SP" --label-rates 1.0 --seeds 0,1,2 --losses pn --device auto --report-dir "$OUT/reports/fusion" --out-dir "$OUT/preds/fusion"
done
for SD in 0 1 2; do
  python -m src.fusion.train_fusion --set $SET --combos 123 --split-file "data/processed/splits/set_${SET}/random_seed${SD}.csv" --split-mode random --cutoff "random_seed${SD}" --label-rates 1.0 --seeds $SD --losses pn --device auto --report-dir "$OUT/reports/fusion" --out-dir "$OUT/preds/fusion"
done
```

### 3.4. Đóng gói kết quả trên Kaggle (`kaggle_results.zip`)

```bash
python scripts/kaggle_prepare_env.py pack \
  --repo-dir /kaggle/working/repo \
  --out-root /kaggle/working/outputs \
  --zip-path /kaggle/working/kaggle_results.zip
```

Lệnh `pack` tự động gom đúng cấu trúc đường dẫn tương đối để tải về máy local:
- `reports/{view1,view2,view3,fusion}/**/*.csv|md|json` (bỏ qua `smoke/`).
- Các file predictions bắt buộc phục vụ các hình & bảng chuyên sâu (`R1-2`, `R2-4`, `R3-3`, `R3-4`, `T8` trong `Claude outputs/TASK_results_tables_figures.md`):
  - **Fusion (`data/processed/fusion/set_<X>/<cutoff>/predictions.parquet`):** dùng cho **R1-2** (theo tháng test), **R2-4** (reliability diagram c=0.25 PN vs nnPU), **R3-3** (trọng số chú ý $\alpha_1, \alpha_2, \alpha_3$), **R3-4** (theo số đối tác View 3), **T8** (theo `age_bucket` & nhóm đối tác).
  - **View 1 (`data/processed/view1/v02/<split>/set_<X>/preds/*.csv`):** dùng cho **R1-2** / **R1-5** (đối chiếu XGB theo tháng và nhóm tuổi ví).
  - **View 2 (`data/processed/view2/extended_dup1/[<split>/]set_<X>/preds*/predictions.csv`) & View 3 (`data/processed/view3/B_k64/set_<X>/preds/<cutoff>/predictions.csv`):** dùng đối chiếu **T8** / **R3-4** khi cần.
  - Các file `.pt`, `.npz` trung gian được bỏ qua để file zip gọn nhẹ.

### 3.5. Đồng bộ về máy local & chạy pipeline `src/analysis/`

Tại thư mục gốc repo trên máy local (PowerShell):

```powershell
# 1. Giai nen dung cau truc reports/ va data/processed/ vao goc repo (khong dong toi samples_*.csv)
Expand-Archive -Path "$env:USERPROFILE\Downloads\kaggle_results.zip" -DestinationPath . -Force

# 2. Bang 0-6 va F1-F8 theo docs/KE_HOACH_BANG_KET_QUA_RQ1_RQ3.md (xem muc 4)
.\.venv\Scripts\python.exe -m src.analysis.collect_results --root reports
.\.venv\Scripts\python.exe -m src.analysis.make_tables --root reports
.\.venv\Scripts\python.exe -m src.analysis.make_figures --root reports
# Bang / hinh cu (T0-T8, E1-E6, R1-1..R3-5 tu master_runs.csv): them --legacy (--root = thu muc repo)
```

---

## 4. Ma trận 180 lần chạy theo kế hoạch bảng (`docs/KE_HOACH_BANG_KET_QUA_RQ1_RQ3.md`)

### 4.1. File chia theo cửa sổ

`python -m scripts.benchmark.build_fixed_eval_splits --sets A B C` sinh trong `data/processed/splits/set_{A,B,C}/`:

| File | Train (t*) | Ghi chú |
|---|---|---|
| `10m_full.csv` | 03–12/2023 | **Bản sao từng byte của `temporal_default.csv`** (chỉ để tên thống nhất). Kết quả cũ ghi `cutoff = temporal_default` và kết quả mới ghi `10m_full` đều được `collect_results` quy về cửa sổ `10m_full`. Chuỗi View 2 của `10m_full` dùng chung thư mục `view2/extended_dup1/temporal_default/` (alias trong `SPLIT_ALIASES`, có kiểm tra cột `split` trùng file chia). |
| `6m_recent.csv` | 07–12/2023 | Sinh từ `temporal_default.csv`: Val/Test giữ nguyên từng dòng, mẫu Train ngoài cửa sổ có `split = drop` (không huấn luyện, không đánh giá). |
| `4m_recent.csv` | 09–12/2023 | như trên |
| `4m_early.csv` | 03–06/2023 | như trên |

Script không ghi đè file đã có nếu nội dung khác, kiểm tra Val/Test trùng `temporal_default`, Train nằm trong cửa sổ và không tách `group_id`, rồi in và lưu Bảng 0 (`reports/results/tables/T0_data_sizes.csv`). Các file `fixed_eval_train_*.csv` cũ có cùng cách gán `split` với các file mới.

Chuỗi View 2 cần riêng cho từng file chia (vocab và ngưỡng chia giỏ chỉ fit trên Train):
```powershell
foreach ($w in "6m_recent","4m_recent","4m_early") { .\.venv\Scripts\python.exe -m src.view2_sequence.v01_build_sequences --set A --split-file data/processed/splits/set_A/$w.csv }
```
`train_fusion` báo lỗi nếu thiếu thư mục chuỗi của file chia, và nếu cột `split` trong `view2_index.csv` khác file chia.

### 4.2. Chạy ma trận

```powershell
python scripts/run_experiments.py --part all --dry-run          # danh sach 180 lan chay + kiem tra dau vao
python scripts/run_experiments.py --part rq1 --sets A --device cuda
# Kaggle: --data-root <repo da lien ket du lieu> --report-root /kaggle/working/reports --out-root /kaggle/working/out
```

- Mọi lần chạy đi qua `src/fusion/train_fusion.py` (`FusionRunner`). Tổ hợp `1`, `2`, `3` là các góc nhìn đơn lẻ trong cùng khung Fusion.
- Giao thức cố định: PN-count, prior `formula`, batch nnPU phân tầng, tối đa 200 epoch với patience 20, `no_age_rec`, View 3 `B_k64` (bỏ `truncated` và 6 đặc trưng độ phổ biến của đối tác; biến thể giữ lại dùng `--v3-keep-popularity`, hậu tố `_v3pop`).
- Chạy tiếp được khi bị ngắt: một khóa đã có trong `<report-root>/fusion/fusion_<X>_<cutoff>.csv` thì bỏ qua. Chỉ tính các dòng do pipeline mới ghi (có `preds_file`); dòng cũ sẽ được chạy lại và thay thế.
- Đầu ra:
  - mỗi lần chạy 1 dòng kết quả, gồm khóa, các chỉ số Test tại `t_val` và tại 0.5, ECE/Brier, các chỉ số Val, `n_*`, `train_seconds`, `device`;
  - 1 file dự đoán `<out-root>/fusion/set_<X>/<cutoff>/preds/*.parquet`;
  - `reports/results/run_log.csv` và `reports/results/sample_meta_<X>.csv`.
- `--fixed-epochs 2` chỉ dùng cho smoke test, và chỉ ghi vào `reports/_smoke`.

### 4.3. Bảng và hình

`collect_results` ghi `plan_runs.csv` và `coverage_missing.csv` (các ô còn thiếu so với ma trận). `make_tables` sinh `T0`–`T6` dưới dạng `.csv`, `.md` và `.tex`; ô thiếu ghi `—`. `make_figures` sinh `F1`–`F8` dưới dạng `.png` (200 dpi) và `.pdf`. Khoảng tin cậy bootstrap theo `group_id`: `src.analysis.make_tables.bootstrap_ci`.
