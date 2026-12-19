# Hướng dẫn chạy thực nghiệm RQ1–RQ3 (local + Kaggle)

> Ma trận: **180 lần chạy** (xem `docs/KE_HOACH_BANG_KET_QUA_RQ1_RQ3.md`).
> **Local (CPU):** tổ hợp `1`, `2`, `3` — 108 lần.
> **Kaggle (GPU):** tổ hợp `12`, `13`, `23`, `123` — 72 lần.
> Mỗi lần chạy = huấn luyện 1 mô hình từ đầu cho 1 bộ × 1 cửa sổ × 1 tổ hợp × 1 loss × 1 mức c × 1 seed.
>
> **View 3 bản chính:** khi nạp dữ liệu, gán 0 cho `truncated` và 6 đặc trưng độ phổ biến của đối tác (`log_n_tx`, `log_deg_in`, `log_deg_out`, `log_val_in_eth`, `log_val_out_eth`, `log_active_days`). Đặc trưng nút còn dùng: `is_center`, `has_history`, `log_age_days`, `share_erc20`, `share_internal`, `err_rate`, `is_contract`. Đặc trưng cạnh giữ nguyên. Đồ thị `.npz` **không** dựng lại.
> Lý do: chỉ đếm xem đối tác "quen hay lạ" (không mô hình) đã đạt PR-AUC 0,91–0,92 ở cả 3 bộ, và Fusion 123 dồn α ≈ 0,99 vào View 3.

---

## 0. Trước khi chạy

### 0.1. Việc phải xong

- [ ] Claude Code đã làm task đóng gói: có `--combos` trong `scripts/run_experiments.py`, có `scripts/kaggle_pack.py`, có `dist/kaggle_code.zip` và `dist/kaggle_data.zip`.
- [x] Claude Code đã làm task **bỏ đặc trưng độ phổ biến của View 3**: mặc định bỏ, có cờ `--v3-keep-popularity` (không dùng trong ma trận), có cột `v3_drop_popularity` trong kết quả và trong khóa. Đã sửa thêm 2 lỗi: cờ bị ghi thành `1.0` gây trùng khóa, và `run_log.csv` lệch cột khi header cũ.
- [x] Smoke test sau khi bỏ độ phổ biến (2 epoch, seed 0, `10m_full`, c = 1, PN):

  | Bộ | GAT bản chính | GAT giữ độ phổ biến | Đếm đối tác chung |
  |---|---:|---:|---:|
  | A | 0,983 | 0,987 | 0,917 |
  | B | 0,947 | 0,966 | 0,912 |
  | C | 0,857 | 0,899 | 0,922 |

  Fusion 123 bộ A: PR-AUC 0,984; α trung bình trên Test ≈ (0,007; 0,003; 0,99) cho cả P và BE. **Đã chấp nhận:** chạy ma trận như thiết kế, ghi nhận việc View 3 áp đảo để đưa vào phần thảo luận; xem lại α khi có kết quả chạy đủ epoch (mục 5).
- [x] **`dist/kaggle_code.zip` đã đóng gói lại** (0,25 MB, 121 file, đã có `scripts/merge_run_reports.py`). `dist/kaggle_data.zip` **không đổi** (24,41 MB, 45 file, SHA-256 khớp `dist/manifest_kaggle.csv`).
- [x] Dry-run từ gói giải nén: 180 lần chạy, đủ đầu vào 9/9 nhóm.
- [x] Không còn kết quả chạy thử nào có View 3 nằm ngoài `reports/_smoke/`. Kết quả cũ thiếu cột `v3_drop_popularity` sẽ được tính là **chưa chạy**.
- [ ] `make_tables` / `make_figures` tìm file dự đoán theo đường dẫn **tương đối** so với `--root` (không phụ thuộc đường dẫn tuyệt đối `/kaggle/working/...`). Kiểm tra bằng một lần chạy thử gộp trước khi chạy toàn bộ (mục 4).
- [ ] `scripts/merge_run_reports.py` trong repo là **bản có `v3_drop_popularity` trong khóa**:
  ```powershell
  Select-String -Path scripts\merge_run_reports.py -Pattern "v3_drop_popularity"
  ```

### 0.2. Kiểm tra cuối ở local

```powershell
python scripts/run_experiments.py --part all --dry-run
python -m pytest tests -q
```

Cần thấy:

- **180 lần chạy**, đầu vào OK cho cả 9 nhóm (bộ, file chia);
- pytest chỉ còn 2 lỗi có từ trước (`test_migration_manifest` và `test_view1_v02` do thiếu `xgboost`). Hai lỗi này không ảnh hưởng ma trận.

### 0.3. Số lần chạy theo tổ hợp

| Tổ hợp | Nơi chạy | Số lần | Thành phần |
|---|---|---:|---|
| `1` | Local | 36 | RQ1 bộ A: 7 cách chia × 3 seed (21) · RQ2 bộ A: 2 loss × 2 mức c × 3 seed (12) · RQ3 bộ B: 3 seed (3) |
| `2` | Local | 36 | như `1` |
| `3` | Local | 36 | như `1` |
| `12` | Kaggle | 9 | RQ3: A c=1 PN · A c=0,25 nnPU · B c=1 PN, mỗi cấu hình × 3 seed |
| `13` | Kaggle | 9 | như `12` |
| `23` | Kaggle | 9 | như `12` |
| `123` | Kaggle | 45 | RQ1 A (21) · RQ1 B, C (6) · RQ2 A (12) · RQ2 B (6) |

---

## 1. Chạy ở local (tổ hợp `1`, `2`, `3`)

Mở PowerShell ở gốc repo, kích hoạt `.venv`:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

Đặt tham số chung. Kết quả local ghi vào `reports/runs_local`, **không** ghi vào `reports/fusion` mặc định:

```powershell
$A = "--part all --device cpu --report-root reports/runs_local --out-root data/processed/fusion_local".Split(" ")
```

Chạy từng tổ hợp (mỗi lệnh tự chạy hết 36 lần của tổ hợp đó):

```powershell
python scripts/run_experiments.py $A --combos 1
python scripts/run_experiments.py $A --combos 2
python scripts/run_experiments.py $A --combos 3
```

Kiểm tra đã đủ chưa:

```powershell
python scripts/run_experiments.py $A --combos 2 --dry-run
```

Phải thấy `36/36` đã có.

**Nếu bị ngắt** (tắt máy, lỗi): chạy lại đúng lệnh đó. Script bỏ qua các lần đã xong.

**Ước lượng thời gian** (CPU, khoảng 50 epoch mỗi lần): `1` khoảng 0,5 giờ, `2` khoảng 3,5 giờ, `3` khoảng 1,5 giờ. Thời gian thật xem trong `reports/runs_local/results/run_log.csv`, cột `train_seconds`.

**Lưu ý:** `reports/fusion/` có sẵn vài dòng cũ của combo `1`, `2`, `12` (chạy trước khi có ma trận). Không dùng thư mục đó; mọi kết quả local của ma trận nằm trong `reports/runs_local/`.

---

## 2. Chuẩn bị Kaggle

### 2.1. Tạo 2 dataset **Private**

DaaS và Real-CATS **không được phát tán**, nên cả hai dataset phải để **Private**.

| Dataset | Tải lên | Ghi chú |
|---|---|---|
| `kltn-code` | `dist/kaggle_code.zip` | Không chứa `.env`, `data/`, `.venv`, `claude_output/` |
| `kltn-data` | `dist/kaggle_data.zip` | Chỉ các file ma trận cần, giữ cấu trúc `data/...` |

Cách tạo: Kaggle → **Create → New Dataset** → kéo thả file zip → đặt tên → **Visibility: Private** → **Create**.

Khi sửa code sau này: mở dataset `kltn-code` → **New Version** → tải zip mới.

> **Nếu đã tạo `kltn-code` từ bản đóng gói cũ** (trước khi bỏ độ phổ biến): bắt buộc tạo **New Version** bằng `kaggle_code.zip` mới. Trong notebook, kiểm tra input đang gắn là version mới nhất (biểu tượng dataset ở thanh bên phải phải hiện version mới). Dataset `kltn-data` **giữ nguyên**, không phải tải lại.

### 2.2. Tạo notebook

- **Create → New Notebook**.
- Thanh bên phải:
  - **Accelerator:** GPU (ví dụ GPU T4 x2 hoặc P100);
  - **Internet:** On, nếu cần `pip install`;
  - **Add Input:** gắn `kltn-code` và `kltn-data`.
- Quota GPU của tài khoản: **30 giờ** (đã xác nhận trên trang Kaggle). Giới hạn thời gian mỗi phiên và lúc quota được làm mới: xem trên trang Kaggle trước khi chạy.

---

## 3. Các ô lệnh trong notebook Kaggle

### Ô 1 — Chép code và dữ liệu vào `/kaggle/working`

`/kaggle/input` chỉ đọc, nên phải chép sang `/kaggle/working`. Kaggle thường tự giải nén file zip khi tạo dataset; đoạn dưới xử lý được cả hai trường hợp.

```python
import os, shutil, zipfile, glob
W = "/kaggle/working"
os.chdir(W)

def bring(src_dir):
    zips = glob.glob(f"{src_dir}/**/*.zip", recursive=True)
    if zips:
        for z in zips:
            zipfile.ZipFile(z).extractall(W)
    else:
        shutil.copytree(src_dir, W, dirs_exist_ok=True)

bring("/kaggle/input/kltn-code")
bring("/kaggle/input/kltn-data")
print(sorted(os.listdir(W)))   # phai thay: src, scripts, data, requirements.txt ...
```

### Ô 2 — Kiểm tra GPU và thư viện

```bash
!nvidia-smi
!python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
!pip install -q pyarrow
```

**Không** cài lại `torch` từ `requirements.txt`: Kaggle đã có sẵn bản dùng được GPU. Nếu thiếu thư viện nào khác thì `pip install` riêng thư viện đó.

### Ô 3 — (Chỉ từ phiên thứ 2) Nạp kết quả của phiên trước để chạy tiếp

Gắn **output của phiên trước** làm input: **Add Input → Your Work → Notebooks**, chọn notebook này và version gần nhất.

```python
PREV = "/kaggle/input/<ten-notebook-cua-ban>"      # sua theo duong dan that
for d in ("reports", "out"):
    if os.path.exists(f"{PREV}/{d}"):
        shutil.copytree(f"{PREV}/{d}", f"{W}/{d}", dirs_exist_ok=True)
print("da nap ket qua cu")
```

### Ô 4 — Kiểm tra đầu vào

```bash
%env ARGS=--part all --device cuda --data-root /kaggle/working/data --report-root /kaggle/working/reports --out-root /kaggle/working/out
!python scripts/run_experiments.py $ARGS --combos 12,13,23,123 --dry-run
```

Phải thấy **72 lần chạy** và đầu vào OK.

Kiểm tra code trên Kaggle là bản đã bỏ độ phổ biến:

```bash
!grep -n "POPULARITY_FEATS" src/view3_egograph/dataset.py
!python scripts/run_experiments.py --help | grep -i popularity
```

Lệnh đầu phải in ra dòng định nghĩa `POPULARITY_FEATS`, lệnh sau phải thấy cờ `--v3-keep-popularity`. Nếu không thấy thì notebook đang gắn bản code cũ.

### Ô 5 — Đo thời gian (phiên đầu tiên)

```bash
!python scripts/run_experiments.py $ARGS --combos 123 --max-runs 1
```

Xem `train_seconds` trong `reports/results/run_log.csv`, nhân với số lần chạy để ước lượng mỗi tổ hợp. Kết quả lần đo này **được giữ lại** và tính vào ma trận, không phải chạy lại. Kiểm tra dòng kết quả có `v3_drop_popularity = True`.

**Không** thêm `--v3-keep-popularity` vào bất kỳ lệnh nào của ma trận. Cờ này chỉ dành cho thí nghiệm so sánh riêng, nếu sau này cần.

### Ô 6 — Chạy từng tổ hợp

```bash
!python scripts/run_experiments.py $ARGS --combos 12
!python scripts/run_experiments.py $ARGS --combos 13
!python scripts/run_experiments.py $ARGS --combos 23
!python scripts/run_experiments.py $ARGS --combos 123
```

Nếu ước lượng cho thấy một phiên không chạy hết `123`, chia nhỏ:

```bash
!python scripts/run_experiments.py $ARGS --combos 123 --max-runs 15
```

### Ô 7 — Kiểm tra và nén kết quả

```bash
!python scripts/run_experiments.py $ARGS --combos 12,13,23,123 --dry-run
!cd /kaggle/working && zip -qr results_kaggle.zip reports out && ls -lh results_kaggle.zip
```

### Lưu kết quả

- Để chạy dài mà không cần mở trình duyệt: **Save Version → Save & Run All (Commit)**. Toàn bộ notebook chạy ngầm, và `/kaggle/working` được lưu làm output của version đó.
- Phiên sau: gắn output của version này làm input (Ô 3), rồi chạy lại Ô 6. Script bỏ qua những lần đã xong.
- Tải về: mở version → tab **Output** → tải `results_kaggle.zip`.

---

## 4. Gộp kết quả và lập bảng (ở local)

### 4.0. Chạy thử gộp sớm (nên làm)

Sau khi local có vài lần chạy và Kaggle có lần đo thời gian (Ô 5), tải kết quả Kaggle về và chạy thử mục 4.1–4.3 trên số liệu chưa đủ. Mục đích: phát hiện sớm lỗi đường dẫn file dự đoán (`preds_file` ghi đường dẫn `/kaggle/working/...`). Nếu `make_tables` hoặc `make_figures` không tìm thấy file dự đoán, nhờ Claude Code sửa trước khi chạy hết ma trận.

### 4.1. Đặt kết quả Kaggle vào repo

Giải nén `results_kaggle.zip` sao cho có:

```
reports/runs_kaggle/            <- noi dung thu muc reports cua Kaggle
data/processed/fusion_kaggle/   <- noi dung thu muc out cua Kaggle (file du doan)
```

### 4.2. Gộp (không chép đè)

File kết quả ở hai nơi **trùng tên** (ví dụ `fusion/fusion_A_10m_full.csv`). Chép đè sẽ mất số liệu, nên luôn dùng script gộp:

```powershell
python scripts/merge_run_reports.py --inputs reports/runs_local reports/runs_kaggle --out reports/runs_all
```

- Kết quả trùng lần chạy: giữ bản của thư mục đứng **sau** trong `--inputs`.
- `--out` phải là thư mục mới hoặc rỗng.
- File dự đoán: chép sang; trùng tên mà khác nội dung thì báo lỗi.

### 4.3. Lập bảng và biểu đồ

```powershell
python -m src.analysis.collect_results --root reports/runs_all
python -m src.analysis.make_tables --root reports/runs_all
python -m src.analysis.make_figures --root reports/runs_all
```

Đầu ra:

- `reports/runs_all/tables/T0..T6` (`.csv`, `.md`, `.tex`);
- `reports/runs_all/figures/F1..F8` (`.png`, `.pdf`);
- `coverage_missing.csv`: **phải trống**. Nếu còn dòng thì chạy bổ sung đúng tổ hợp ở đúng nơi.

---

## 5. Kiểm tra sau khi chạy

| Kiểm tra | Cách xem | Mong đợi |
|---|---|---|
| Đủ lần chạy | `coverage_missing.csv` | Trống |
| Không lỗi | `run_log.csv`, cột trạng thái | Không có `error` |
| Dừng sớm hợp lý | Cột `best_epoch` | Không phải mọi lần đều chạm 200 epoch, cũng không dừng ngay ở epoch đầu |
| Thiết bị | Cột `device` | `cpu` cho `1, 2, 3`; `cuda` cho `12, 13, 23, 123` |
| Giao thức | Cột `pn_weight`, `prior_mode` | `count`; `formula` (với nnPU) |
| View 3 bản chính | Cột `v3_drop_truncated`, `v3_drop_popularity` | `True` với mọi tổ hợp có View 3 (`3`, `13`, `23`, `123`); để trống với `1`, `2`, `12` |
| Trọng số attention (để viết phần thảo luận) | Hình F8, hoặc trung bình `alpha_v1..3` trong file dự đoán của combo `123`, `10m_full`, c = 1 | Ghi lại α ở lần chạy đủ epoch. Nếu α_v3 vẫn ≈ 0,99 thì ghi nhận hiện tượng nhánh trội; Fusion 123 ≈ View 3 trong Bảng 5 là kết quả hợp lệ, không phải lỗi |
| Không trùng | Số dòng trong `plan_runs.csv` | 180 |

---

## 6. Xử lý sự cố

| Hiện tượng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| `No module named 'src'` | Chạy sai thư mục | `cd` về gốc repo (hoặc `/kaggle/working`), hoặc chạy dạng `python -m scripts.<ten>` |
| Thiếu chuỗi View 2 của file chia | File chia mới chưa dựng chuỗi | Chạy `v01_build_sequences.py --split-file ...` như thông báo lỗi gợi ý, rồi đóng gói lại |
| `torch.cuda.is_available()` = False | Notebook chưa bật GPU | Bật Accelerator: GPU, rồi khởi động lại phiên |
| Phiên bị cắt giữa chừng | Hết giới hạn thời gian phiên | Save Version; phiên sau nạp lại (Ô 3) và chạy tiếp |
| `merge_run_reports` báo "trùng tên khác nội dung" | Cùng một file dự đoán ở hai nơi nhưng khác nhau | Kiểm tra lần chạy đó có bị chạy ở cả hai nơi không; giữ bản đúng nơi theo phân công |
| Bảng thiếu ô | Thiếu lần chạy | Xem `coverage_missing.csv` để biết thiếu gì |
| Có dòng `v3_drop_popularity = False` trong kết quả | Notebook dùng code cũ, hoặc lỡ thêm `--v3-keep-popularity` | Gắn đúng version `kltn-code` mới, xóa các dòng đó, chạy lại; `_primary_mask` cũng sẽ loại chúng khỏi bảng |
| `make_tables` báo trùng khóa sau khi gộp | `merge_run_reports.py` bản cũ, chưa có `v3_drop_popularity` trong khóa | Chép đè bản mới vào `scripts/`, gộp lại vào một thư mục `--out` mới |
| Cột `v3_drop_*` có giá trị `1.0` / `0.0` | File kết quả do code cũ ghi | Code mới đã chuẩn hóa thành `True`/`False`; xóa file kết quả cũ đó và chạy lại các lần tương ứng |
| `run_log.csv` lệch cột | Log có header cũ | Code mới tự nâng header trước khi ghi thêm; nếu vẫn lệch thì xóa log, chạy lại `--dry-run` để kiểm tra (log không ảnh hưởng kết quả) |

---

## 7. Quy tắc giữ nguyên

- Không đưa `.env`, `data/raw/`, `data/cache/` lên Kaggle. Không commit `data/`, `reports/runs_*`, `dist/`, `claude_output/`.
- Dataset Kaggle luôn **Private**.
- Không sửa file chia tập, chuỗi View 2 hay đồ thị View 3 trong lúc đang chạy ma trận. Nếu buộc phải sửa thì chạy lại mọi lần chạy liên quan.
