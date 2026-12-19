# Chạy ma trận thực nghiệm RQ1–RQ3 trên Kaggle

Ma trận có 180 lần chạy (xem `docs/KE_HOACH_BANG_KET_QUA_RQ1_RQ3.md`). Mọi lần chạy đi qua `scripts/run_experiments.py`, script này gọi `src/fusion/train_fusion.py`.

**Phiên bản View 3 trong ma trận.** Cả 180 lần chạy dùng bản chính của View 3 (`B_k64`): khi nạp đồ thị, `View3GraphStore` đặt về 0 cột `truncated` và 6 cột độ phổ biến của đối tác (`log_n_tx`, `log_deg_in`, `log_deg_out`, `log_val_in_eth`, `log_val_out_eth`, `log_active_days`), còn 7 đặc trưng nút có giá trị; đặc trưng cạnh giữ nguyên. File `view3_graphs.npz` trong gói không đổi. Mọi dòng kết quả có cột `v3_drop_truncated` và `v3_drop_popularity` (đều `True` cho combo có View 3, để trống cho combo không có). Kết quả cũ thiếu cột `v3_drop_popularity` không được tính là đã chạy. Biến thể giữ độ phổ biến (`--v3-keep-popularity`, hậu tố `_v3pop`) không nằm trong 180 lần chạy; chỉ chạy khi cần ablation.

## 0. Chuẩn bị trên máy local

```powershell
.\.venv\Scripts\python.exe scripts/kaggle_pack.py
```

Lệnh tạo ba file trong `dist/` (thư mục này đã được bỏ qua khi commit):

- `kaggle_code.zip`: `src/`, `scripts/`, `requirements.txt` và file kế hoạch.
- `kaggle_data.zip`: đúng các file mà 180 lần chạy cần đọc, giữ nguyên cấu trúc `data/...`.
- `manifest_kaggle.csv`: SHA-256 của từng file.

Tải hai file zip lên **một** Kaggle Dataset, ví dụ đặt tên `eth-phishing-rq`. Kaggle có thể tự giải nén zip khi tải lên hoặc giữ nguyên; ô 1 xử lý được cả hai trường hợp. Bật **GPU** trong Notebook settings.

## 1. Chép code và dữ liệu vào `/kaggle/working`

```python
import os, shutil, zipfile, glob, subprocess, sys
from pathlib import Path

INP  = Path("/kaggle/input/eth-phishing-rq")     # đổi theo tên Dataset của bạn
REPO = Path("/kaggle/working/repo")
REPO.mkdir(parents=True, exist_ok=True)

for name in ("kaggle_code", "kaggle_data"):
    z = next(iter(INP.rglob(f"{name}.zip")), None)
    if z is not None:                              # Dataset giữ nguyên file zip
        zipfile.ZipFile(z).extractall(REPO)
    else:                                          # Kaggle đã tự giải nén thành thư mục
        src = next(p for p in INP.rglob("*") if p.is_dir() and p.name == name)
        shutil.copytree(src, REPO, dirs_exist_ok=True)

os.chdir(REPO)
print(sorted(os.listdir(REPO)))                    # cần có: data, docs, requirements.txt, scripts, src
```

## 2. Cài thư viện còn thiếu

Kaggle đã có sẵn `torch`, `numpy`, `pandas`, `pyarrow` và `matplotlib`. Ô dưới đây chỉ cài những gói còn thiếu.

```python
import importlib.util
need = [p for p in ("torch", "numpy", "pandas", "pyarrow", "matplotlib") if importlib.util.find_spec(p) is None]
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
import torch; print(torch.__version__, "cuda:", torch.cuda.is_available())
```

## 3. Đặt thư mục và chạy `--dry-run`

```python
DATA, REPORTS, OUT = "/kaggle/working/repo/data", "/kaggle/working/reports", "/kaggle/working/out"
COMMON = f"--data-root {DATA} --report-root {REPORTS} --out-root {OUT} --device cuda"
!python scripts/run_experiments.py --part all --dry-run {COMMON}
```

Kết quả cần thấy: `Tong so lan chay: 180` và `=> 9 / 9 nhom du dau vao`. Nếu có nhóm báo `[LOI]`, dừng lại và kiểm tra gói dữ liệu.

## 4. Chạy một lần để đo thời gian

Lần chạy này dùng đủ giao thức (200 epoch, patience 20), nên kết quả được giữ lại và tính vào ma trận.

```python
!python scripts/run_experiments.py --part rq1 --sets A --combos 123 --max-runs 1 {COMMON}
import pandas as pd
print(pd.read_csv(f"{REPORTS}/results/run_log.csv").tail(3)[["view_combination", "status", "seconds", "best_epoch", "pr_auc"]])
```

Trên CPU, mỗi epoch mất khoảng: 123 ≈ 11 s, 2 hoặc 12 ≈ 7 s, 3 hoặc 13 ≈ 3 s, 1 ≈ 1 s. Lấy số giây đo được nhân với số lần chạy của từng đợt để chia đợt cho vừa phiên Kaggle.

## 5. Chạy theo đợt

Mỗi kết quả được ghi ngay sau khi lần chạy đó xong. Nếu phiên bị ngắt, chạy lại đúng lệnh cũ: các khóa đã có sẽ được bỏ qua.

```python
# Đợt 1: RQ1 bộ A, các góc nhìn nhanh (1, 3)
!python scripts/run_experiments.py --part rq1 --sets A --combos 1,3 {COMMON}
# Đợt 2: RQ1 bộ A, combo 2 và 123
!python scripts/run_experiments.py --part rq1 --sets A --combos 2,123 {COMMON}
# Đợt 3: RQ1 bộ B và C
!python scripts/run_experiments.py --part rq1 --sets B C {COMMON}
# Đợt 4: RQ2 (bộ A và B)
!python scripts/run_experiments.py --part rq2 {COMMON}
# Đợt 5: RQ3 (bộ A và B)
!python scripts/run_experiments.py --part rq3 {COMMON}
```

Muốn giới hạn số lần chạy trong một ô, thêm `--max-runs N`. Không dùng `--fixed-epochs` cho số liệu chính thức.

## 6. Nạp lại kết quả của phiên trước để chạy tiếp

Ở cuối mỗi phiên, tải `kaggle_results.zip` (ô 7) về rồi đưa nó vào Notebook làm Dataset input, ví dụ `eth-phishing-rq-results`. Ở phiên mới, chạy ô 1–3, rồi chạy ô này **trước** các đợt còn lại:

```python
PREV = next(iter(Path("/kaggle/input").rglob("kaggle_results.zip")), None)
if PREV:
    zipfile.ZipFile(PREV).extractall("/kaggle/working")    # khôi phục /kaggle/working/reports và /kaggle/working/out
else:                                                    # Kaggle đã tự giải nén
    for d in ("reports", "out"):
        src = next((p for p in Path("/kaggle/input").rglob(d) if p.is_dir() and (p / "fusion").exists()), None)
        if src: shutil.copytree(src, f"/kaggle/working/{d}", dirs_exist_ok=True)
!python scripts/run_experiments.py --part all --dry-run {COMMON}    # dòng cuối: "Da co ket qua ... x / 180"
```

## 7. Nén kết quả để tải về

```python
with zipfile.ZipFile("/kaggle/working/kaggle_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for d in ("reports", "out"):
        for p in Path(f"/kaggle/working/{d}").rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to("/kaggle/working"))
print(os.path.getsize("/kaggle/working/kaggle_results.zip") / 2**20, "MB")
```

Trong file zip có:

- `reports/fusion/fusion_<X>_<cutoff>.csv`: mỗi lần chạy một dòng.
- `reports/results/run_log.csv` và `sample_meta_<X>.csv`.
- `out/fusion/set_<X>/<cutoff>/preds/*.parquet`: dự đoán của từng mẫu.

## 8. Dựng bảng và hình trên máy local

```powershell
Expand-Archive kaggle_results.zip -DestinationPath kaggle_results -Force
.\.venv\Scripts\python.exe -m src.analysis.collect_results --root kaggle_results/reports
.\.venv\Scripts\python.exe -m src.analysis.make_tables  --root kaggle_results/reports --preds-root kaggle_results/out/fusion
.\.venv\Scripts\python.exe -m src.analysis.make_figures --root kaggle_results/reports --preds-root kaggle_results/out/fusion
```

Kết quả nằm trong `kaggle_results/reports/results/`: `coverage_missing.csv`, `tables/T0–T6` và `figures/F1–F8`.
