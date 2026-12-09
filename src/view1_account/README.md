# View 1 — đặc trưng cấp tài khoản (account-level)

Tổ chức giống `src/view2_sequence/`: mỗi bước là một file `vNN_*.py` chạy độc lập, kèm `encoder.py` dùng chung với Fusion.
Giao thức theo `De_xuat_thong_nhat_RQ1_RQ2_RQ3_Fusion123.md`.

## Cấu trúc (5 file Python)

| File | Vai trò | Giống View 2 |
|---|---|---|
| `spec.py` | Danh sách 62 đặc trưng, nhóm, cấu hình `no_age_rec` (55 cột) | — |
| `v01_build_features.py` | **V01** — chuẩn bị sự kiện → tính 62 đặc trưng → kiểm tra → ghi `data/processed/view1/set_X/` | `v01_build_sequences.py` |
| `v02_train.py` | **V02** — train XGB (PN) và MLP (PN / nnPU) theo split + PU mask chung | `v02_train_gru.py` |
| `v04_rq_tables.py` | **V04** — gom kết quả V02 thành bảng RQ1 / RQ2 | `v04_rq_tables.py` |
| `encoder.py` | `Preprocessor`, `View1Inputs` (55 cột), `View1MLPEncoder` (h1, 64 chiều), `View1MLP` — Fusion import file này | `encoder.py` |

## Chạy (PowerShell, tại thư mục gốc repo)

```powershell
# V01 - dac trung (can benchmark trong data/interim/benchmark_daas); da co san thi bo qua
python -m src.view1_account.v01_build_features --sets A B C

# Thu nhanh (1 to hop MLP, 40 epoch)
python -m src.view1_account.v02_train --set A --models mlp --quick

# RQ2 + moc chinh: temporal_default, c = 1 / 0.5 / 0.25, seed 0-2, XGB + MLP, PN-count + nnPU (MLP)
python -m src.view1_account.v02_train --set A --device cuda

# RQ1: random chung (random_seed<k> ghep voi seed k) va cac moc temporal khac
python -m src.view1_account.v02_train --set A --split random --label-rates 1.0 --losses pn
python -m src.view1_account.v02_train --set A --split cut_2023_10_2024_01 --label-rates 1.0 --losses pn

# Do nhay PN balanced (khoa pn_weight khac -> khong de len count)
python -m src.view1_account.v02_train --set A --pn-weight balanced --losses pn

# Bang RQ
python -m src.view1_account.v04_rq_tables
```

Lặp cho Set B, C bằng `--set B`, `--set C`. Chạy riêng từng model (`--models xgb` hoặc `--models mlp`) được:
V02 **gộp** vào file kết quả, chỉ thay dòng có cùng khóa `(model, split, cutoff, feature_setting, loss, pn_weight, c, seed)`.

## Giao thức (thống nhất với View 2 / Fusion)

- **Đặc trưng:** `no_age_rec` (55 cột). MLP: không cột `__missing`. XGB: giữ NaN, không chuẩn hóa.
- **Split:** file chung `data/processed/splits/set_X/*.csv`; View 1 không tự chia.
- **PU mask:** `src.benchmark.pu_masks.make_pu_masks` trên đúng split → cùng mask với View 2 / Fusion. Chỉ ẩn nhãn Train.
- **PN-count** (mặc định): BCE trung bình mọi mẫu, `pos_weight = 1`. **Balanced** = phân tích độ nhạy.
- **nnPU (MLP):** U = mẫu `s = 0`, `π_U = (1−c)π/(1−cπ)`; batch phân tầng L/U; c = 1 chỉ chạy PN.
- **Chọn mô hình:** lưới cố định, chọn theo PR-AUC Val. MLP dừng sớm patience 20, tối đa 200 epoch.
- **Ngưỡng:** `t_val` = tối đa Macro-F1 trên Val (hòa → gần 0.5); báo cáo thêm 0.5.

## Đầu ra

| File | Nội dung |
|---|---|
| `reports/view1/v02_<X>[_random / _cut_*].csv` | 1 dòng / (model, c, seed, loss); tên cột giống `reports/fusion/*.csv` |
| `..._summary.csv`, `..._months.csv` | trung bình ± SD qua seed; PR-AUC Test theo tháng t* |
| `data/processed/view1/v02/<split>/set_X/preds/<run>.csv` | xác suất Val/Test theo `sample_id` |
| `<run>.pt`, `<run>_h1.npz` | checkpoint MLP (`--save-ckpt`), h1 64 chiều (`--save-emb`) |
| `reports/view1/rq/` | bảng RQ1 / RQ2 (V04) |

## Dùng trong Fusion

`src/fusion/encoders.py` import thẳng `View1MLPEncoder` từ đây (giống cách import `View2SequenceEncoder`), và
`src/fusion/train_fusion.py` dùng `View1Inputs` → đầu vào View 1 trong Fusion **giống hệt** MLP View 1 (55 cột).

```python
from src.view1_account.encoder import View1Inputs, View1MLPEncoder, View1MLP
v1 = View1Inputs().fit(X1_raw.loc[train_ids])            # fit CHI tren Train cua split dang dung
x1 = v1.transform(X1_raw)                                # (n, 55) float32
enc1 = View1MLPEncoder(v1.in_dim, hidden_dim=64)         # hoac: View1MLP.load("<run>.pt")[0].to_encoder()
```
