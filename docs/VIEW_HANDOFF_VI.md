# Hướng dẫn dùng benchmark chung — View 1 / 2 / 3

**Branch:** `feat/view1-daas-account` · **Dataset:** `benchmark_daas_v1.zip` (đã gửi riêng).

## 1. Đã hoàn thành gì?

| Set | P | BE | Train | Val | Test | Tổng |
|---|---:|---:|---:|---:|---:|---:|
| A | 2290 | 4293 | 3299 | 1561 | 1723 | 6583 |
| B | 1731 | 3280 | 2561 | 1219 | 1231 | 5011 |
| C | 809 | 1557 | 1191 | 580 | 595 | 2366 |

17 test đạt; audit trên dữ liệu thật: FAIL=0, WARN=7; đã tạo manifest. Loader Set A trả 794919 dòng sự kiện, không có mẫu rỗng. Đây chưa phải kết quả train. BE là benign tham chiếu, không phải ground truth tuyệt đối. Xem `docs/BENCHMARK_DAAS.md` để biết nguồn và phương pháp; hướng dẫn này cập nhật trạng thái module dùng chung.

## 2. Partner lấy code và data

Nếu đang dùng repo Git của View 2, từ thư mục gốc (đã lưu/commit công việc riêng), kiểm tra `git status --short` và `git remote -v`, rồi:

```powershell
git fetch origin
git restore --source origin/feat/view1-daas-account -- src/benchmark scripts/benchmark/audit_benchmark.py tests/test_benchmark_loader.py tests/test_pu_masks.py reports/benchmark_daas/benchmark_manifest.json docs/VIEW_HANDOFF_VI.md
```

Lệnh chỉ lấy các đường dẫn chỉ định, không merge nhánh hoặc đổi branch. Nếu đã có thay đổi riêng tại các đường dẫn đó, sao lưu/đối chiếu trước khi restore.

Nếu đang dùng bản ZIP View 2 không có `.git`, tải ZIP code mới nhất của branch `feat/view1-daas-account` trên GitHub, giải nén ở thư mục riêng, rồi copy đúng các đường dẫn nêu trên vào project View 2. Không copy đè toàn bộ repo.

Đặt `benchmark_daas_v1.zip` ở root của project (nơi có `src/`, `scripts/`, `requirements.txt`). Nếu chưa giải nén và đã kiểm tra không ghi đè dữ liệu riêng:

```powershell
tar.exe -xf benchmark_daas_v1.zip
```

ZIP chứa `data/interim/benchmark_daas/samples_A.csv`, `samples_B.csv`, `samples_C.csv`, cùng `accounts.csv` và `events.parquet` trong `data/interim/daas_accounts/` và `data/interim/benign_pool/`. Không cần crawl API, không cần chạy lại các script ghép mẫu. ZIP cũ chứa README giai đoạn trước; dùng hướng dẫn này cho module mới.

## 3. Kiểm tra dữ liệu và tạo masks

PowerShell tại root repo. Nếu chưa có môi trường Python 3.11, chạy `py -3.11 -m venv .venv`. Cài dependencies nếu thiếu:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONIOENCODING = "utf-8"
```

Kiểm tra đủ 7 file được ghi trong manifest (3 samples, 2 accounts, 2 events):

```powershell
$m = Get-Content reports/benchmark_daas/benchmark_manifest.json -Raw | ConvertFrom-Json
foreach ($entry in $m.files.PSObject.Properties) {
    $f = $entry.Value
    $actual = (Get-FileHash -LiteralPath $f.path -Algorithm SHA256 -ErrorAction Stop).Hash
    if ($actual -ne $f.sha256) { throw "Hash mismatch: $($f.path)" }
    Write-Output "OK $($f.path)"
}
```

Nếu hash lệch, dừng và hỏi lại người bàn giao; không dùng `--refreeze` để bỏ qua. Loader mặc định chỉ tự kiểm hash samples, nên bước trên cần thiết.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_benchmark_loader.py tests/test_pu_masks.py
.\.venv\Scripts\python.exe -m src.benchmark.pu_masks
.\.venv\Scripts\python.exe -m src.benchmark.dataset_loader --set A
```

Kỳ vọng: 17 passed; `[OK] PU masks` (3 set × 3 mức × 3 seed); Set A = 6583 mẫu, 794919 sự kiện, train/val/test = 3299/1561/1723, `samples_without_events=0`. Có thể chạy loader với `--set B` và `--set C` để kiểm tra thêm.

Masks sinh tại `data/processed/pu_masks/set_A/`, `set_B/`, `set_C/`, gồm `pu_masks.csv` và `eval_labels.csv`. Không cần nhận masks qua Git nếu cùng snapshot, code và cấu hình mặc định. Audit đầy đủ đã chạy ở máy View 1; nếu chạy lại audit ở máy partner, lưu ý ZIP dữ liệu không chứa danh sách scam Fraud by Activity; code bỏ qua việc đọc danh sách nếu thiếu, do đó không coi kiểm tra loại scam là tái xác minh độc lập.

## 4. Dùng trong code View 2/3

```python
from src.benchmark.dataset_loader import load_benchmark
from src.benchmark.pu_masks import load_pu_view, load_eval_labels

bd = load_benchmark("A")
for split in ("train", "val", "test"):
    for row, ev in bd.iter_accounts(split):
        # View 2: biểu diễn các event theo thứ tự thời gian;
        # tối đa 256 giao dịch gần cutoff theo quy tắc sequence thống nhất.
        # View 3: dựng ego-graph 1-hop từ các event của ví này.
        # Giữ sample_id để đối chiếu output, không dùng nó làm feature.
        pass

mask = load_pu_view("A", label_rate=0.5, seed=0)
train_mask = mask.loc[mask["split"] == "train", ["sample_id", "s_observed"]]
# Ghép mask theo sample_id với features/sequence/graph của train.
# s_observed=1: P quan sát; 0: U (không có nghĩa là benign).
labels = load_eval_labels("A")  # dùng cho đánh giá/validation và PN-oracle riêng
```

Loader đã cắt `timestamp < t_star_ts`, bỏ PS trong B, loại dòng trùng y hệt. `source` trong events là loại giao dịch normal/internal/ERC20, khác nguồn dataset trong samples. Không đưa ID, địa chỉ, hash, split, group_id, t_star_ts/t_star_month hay nhãn vào feature trực tiếp. ID mẫu chứa hậu tố P/BE nên đặc biệt phải loại khỏi tensor. Dùng địa chỉ để tính chiều hoặc dựng cạnh, không học embedding theo định danh ví. Fit preprocessing trên train. Không tự bỏ mẫu hoặc chia lại temporal split. Giữ `(set, sample_id)` để fusion; so sánh giữa các set bằng `(group_id, address)`.

PU mặc định c=1/0.5/0.25, seed=0/1/2, chỉ ẩn P trong train. `pi_U` là tỷ lệ P ẩn trong U, không tự dùng nó thay class prior của nnPU trên toàn bộ train. Mask đồng nhất giữa các View trong cùng setting; không đảm bảo cùng trạng thái giữa A/B/C. Chốt cách dùng class prior với nhóm trước khi train.

## 5. Phân công tiếp theo

- View 1: thống kê tài khoản → LR/XGBoost baseline và MLP.
- View 2: sequence → GRU/temporal attention; cần sửa/xây pipeline account-level, không dùng nguyên pilot contract-level.
- View 3: ego-graph → GCN/GAT.
- Xuất predictions, metrics, embeddings theo cùng setting, split, rate, seed và sample_id. Thống nhất kích thước embedding trước Fusion.

Các module chung chưa phải code train View 2/3. Hai người triển khai song song, không cần đợi View 1 train xong.

**Cảnh báo nghiên cứu:** 6 WARN về chênh tuổi P/BE (nhóm >=30 ngày lệch khoảng 15 lần), 1 WARN về 2 BE đổi ID giữa A/C. Báo cáo theo nhóm tuổi và thử bỏ đặc trưng tuổi/recency; không tuyên bố đã loại hết leakage. Controlled PU và mốc temporal split mới khác README gốc; thống nhất với GVHD. Chỉ chia sẻ data riêng khi quyền sử dụng cho phép.
