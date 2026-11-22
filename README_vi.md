<!-- File: README.md -->
# Ethereum Phishing Detection under Incomplete Labels & Temporal Shifts

> **Đề tài Khóa Luận Tốt Nghiệp:** Learning Unified Graph Representations for Ethereum Phishing Detection under Incomplete Labels and Temporal Shifts  
> **Nhóm thực hiện:** Hai sinh viên cùng nghiên cứu & phát triển  
> **Repository:** [https://github.com/l1quan268/ethereum-phishing-detection-thesis.git](https://github.com/l1quan268/ethereum-phishing-detection-thesis.git)  
> **Nguồn nhãn:** DaaS dataset, ACM IMC 2025 ([DOI: 10.1145/3730567.3764476](https://doi.org/10.1145/3730567.3764476)), nhãn chính ở **cấp tài khoản**; SIGMETRICS 2025 ([DOI: 10.1145/3727138](https://doi.org/10.1145/3727138)), nhãn cấp hợp đồng, chỉ để kiểm chứng chéo  

> ℹ️ **Trạng thái (22/11/2026):** Đã xong **S00–S07** của pipeline dữ liệu DaaS: lọc 6.141 ví P, thu toàn bộ lịch sử giao dịch, tính `evidence_time`, và các bước kiểm tra dữ liệu. **Chưa có tập U, chưa dựng 3 View cấp tài khoản, chưa huấn luyện mô hình.** Việc tiếp theo nằm ở [mục 7](#7-việc-cần-làm-tiếp). Tiến độ chi tiết: [`PROGRESS.md`](PROGRESS.md).

---

## Mục lục

1. [Bài toán](#1-bài-toán)
2. [Thiết kế dữ liệu cấp tài khoản](#2-thiết-kế-dữ-liệu-cấp-tài-khoản)
3. [Cây thư mục](#3-cây-thư-mục)
4. [Cài đặt môi trường (Windows)](#4-cài-đặt-môi-trường-windows)
5. [Tải dataset DaaS và tái lập S00–S07](#5-tải-dataset-daas-và-tái-lập-s00s07)
6. [Kết quả hiện tại](#6-kết-quả-hiện-tại)
7. [Việc cần làm tiếp](#7-việc-cần-làm-tiếp)
8. [Kiểm thử](#8-kiểm-thử)
9. [Phụ lục: pilot cấp hợp đồng (lưu trữ)](#9-phụ-lục-pilot-cấp-hợp-đồng-lưu-trữ)
10. [Trích dẫn](#10-trích-dẫn)

---

## 1. Bài toán

Phân loại nhị phân **ở cấp tài khoản**: với một ví Ethereum tại thời điểm đánh giá **t\***, chỉ dùng các giao dịch đã xảy ra trước t\* để dự đoán ví có phải ví lừa đảo phishing hay không. Bài toán đặt trong hai điều kiện:

- **Nhãn không đầy đủ (PU learning):** chỉ có ví lừa đảo đã xác nhận (**P**) và ví chưa có nhãn (**U**). U có thể lẫn ví lừa đảo chưa bị phát hiện, nên không coi U là "lành tính". So sánh **nnPU** với cách học coi U là âm (**PN**).
- **Dịch chuyển theo thời gian:** học trên dữ liệu quá khứ, đánh giá trên dữ liệu tương lai (out-of-time).

Mô hình dùng ba góc nhìn dựng từ **cùng một tập giao dịch trước t\***, hợp nhất bằng cơ chế chú ý:

| View | Đầu vào | Bộ mã hóa |
|---|---|---|
| 1. Thống kê ví | Toàn bộ giao dịch trước t\*, tóm thành vector đặc trưng | MLP |
| 2. Chuỗi giao dịch | 256 giao dịch gần t\* nhất | GRU / chú ý theo thời gian |
| 3. Ego-graph | Đối tác giao dịch trực tiếp (1-hop), không mang nhãn | GCN / GAT |

Chỉ số đánh giá: Macro-F1, PR-AUC, Recall lớp phishing, ECE, Brier.

> Vì sao bỏ cấp hợp đồng: pilot 20 trên SIGMETRICS cho thấy hợp đồng phishing có trung vị **1 giao dịch**, kích hoạt tiêu chí dừng đặt trước (trung vị ≤ 3). Chi tiết ở [mục 9](#9-phụ-lục-pilot-cấp-hợp-đồng-lưu-trữ).

---

## 2. Thiết kế dữ liệu cấp tài khoản

### 2.1. Nguồn nhãn P: DaaS dataset

DaaS (*Drainer-as-a-Service*) là mô hình cho thuê công cụ rút cạn ví. Tiền nạn nhân bị chia tự động theo tỷ lệ cố định giữa **bên vận hành** (operator, phần nhỏ) và **bên thuê dịch vụ** (affiliate, phần lớn). Bộ dữ liệu xác định **giao dịch chia lợi nhuận** bằng ba tiêu chí: hai khoản chuyển, cùng một nguồn, tỷ lệ của operator thuộc {10; 12,5; 15; 17,5; 20; 25; 30; 33; 40}% (§4.3, §5 của bài báo). Tác giả kiểm tra thủ công 44,8% giao dịch và không thấy dương tính giả.

| Tệp | Số lượng |
|---|---|
| `operator_accounts.log` | 56 |
| `affiliate_accounts.log` | 6.087 |
| `profit_sharing_contracts.log` | 1.910 |
| `profit_sharing_transactions.log` | 87.077 |

Hệ quả cần nhớ: **mọi ví P đều có ít nhất một giao dịch chia lợi nhuận**, vì đó là căn cứ gán nhãn. Đây là nguồn gốc của rủi ro "vòng lặp nhãn" (mục 2.3).

### 2.2. Các mốc thời gian

| Trường | Định nghĩa | Dùng làm gì | Đưa vào mô hình? |
|---|---|---|---|
| `first_seen` | Giao dịch sớm nhất của ví (tìm từ block 0) | Tuổi ví, phân tích | Gián tiếp (tuổi ví tại t\*) |
| `evidence_time` | Giao dịch sớm nhất của ví có `tx_hash` trong `profit_sharing_transactions.log` | Điểm neo để tính t\* | **Không** (suy ra từ nhãn) |
| `gap_days` | `evidence_time − first_seen` (ngày) | Phân tích | Không |
| **t\*** | `evidence_time + Δ` cho P; U nhận t\* của ví P được ghép | Cắt dữ liệu cho cả 3 View; xếp ví vào tập | Không |
| T1, T2 | 01/04/2024, 01/10/2024 | Ranh giới train / val / test theo tháng của t\* | Không |

`evidence_time` là lần lừa đầu tiên **mà dữ liệu chứng minh được**, tức mốc muộn nhất có thể của thời điểm bắt đầu lừa, không phải thời điểm bị phát hiện.

### 2.3. Ba bộ dữ liệu (đã chốt)

| Bộ | Δ | Ví P | Vai trò |
|---|---|---|---|
| **A** | 1 ngày | 6.141 | Thiết lập chính, chạy đầy đủ thí nghiệm |
| **B** | 1 ngày, **xóa mọi giao dịch chia lợi nhuận trước t\*** ở cả P và U, trong cả 3 View | 4.642 (loại 1.499 ví trống sau khi xóa) | Kiểm tra mô hình có chỉ "học lại quy tắc gán nhãn" không |
| **C** | 0 | 2.916 (ví có ≥ 1 giao dịch trước `evidence_time`) | Phát hiện trước lần lừa đầu tiên |

Quy tắc chung: ví được giữ nếu có ≥ 1 giao dịch trước t\* (sau khi xóa, nếu là bộ B). 

Chia theo tháng của t\* (bộ A, chỉ tính ví P):

| Tập | Giai đoạn | Số ví P |
|---|---|---:|
| Train | đến hết 03/2024 | 3.169 |
| Validation | 04/2024 – 09/2024 | 1.784 |
| Test | 10/2024 – 04/2025 | 1.188 |
| **Tổng** | | **6.141** |

### 2.4. Tập U (chưa làm)

- U là ví người dùng ngẫu nhiên trên Ethereum, **không thuộc DaaS**, không lấy từ SIGMETRICS.
- U không có `evidence_time`, nên lấy **ngược từ t\* của từng ví P**: rút giao dịch ngẫu nhiên trong cửa sổ [t\*_P − 24 giờ, t\*_P), lấy địa chỉ tham gia, gán t\*_U = t\*_P và cùng tập.
- Số lượng: k ví U cho mỗi ví P. Chạy k = 2 trước; k_test phản ánh tỷ lệ thực tế, không tinh chỉnh; k_train chọn trên tập kiểm định.
- Trước mắt dùng một phương pháp thu thập: Etherscan API.

### 2.5. Quy tắc chống rò rỉ

- Không dùng dữ liệu sau t\*.
- Không dùng đặc trưng suy ra từ nhãn: `evidence_time`, `is_profit_sharing_tx`, `in_sigmetrics_tx_log`, vai trò operator/affiliate, nhãn ví lân cận, định danh địa chỉ đối tác.
- Không dùng thông tin trạng thái hiện tại từ API (mã hợp đồng, số dư hiện tại, loại đối tác) làm đặc trưng.
- Mọi bước xử lý áp dụng **giống hệt cho P và U**; tham số chuẩn hóa chỉ học trên tập train.

Chi tiết lập luận: [`docs/ACCOUNT_LEVEL_DAAS_VI.md`](docs/ACCOUNT_LEVEL_DAAS_VI.md).

---

## 3. Cây thư mục

Chỉ liệt kê phần liên quan tới hướng cấp tài khoản. Thư mục pilot cấp hợp đồng xem mục 9.

```text
ethereum-phishing-detection-thesis/
├── .env                      # ETHERSCAN_API_KEY (KHÔNG commit)
├── .env.example              # Mẫu biến môi trường
├── README.md / PROGRESS.md
├── requirements.txt
├── data/                     # Toàn bộ dữ liệu, KHÔNG commit phần raw / cache / interim
│   ├── raw/daas/             # git clone blocksecteam/DaaS_dataset (repo gốc không có LICENSE)
│   ├── cache/view2/          # Phản hồi Etherscan đã lưu đệm (khóa theo hash tham số)
│   └── interim/              # Kết quả trung gian lớn
│       ├── daas_contract_creation.csv        # S01
│       ├── daas_account_types.csv            # S02
│       └── daas_accounts/
│           ├── events.parquet                # S03: mọi giao dịch của 6.141 ví P
│           ├── accounts.csv                  # S03: first_seen, evidence_time, gap_days
│           └── accounts_enriched.csv         # S04: + n_tx_before, n_tx_first_day, ev_month
├── docs/
│   ├── ACCOUNT_LEVEL_DAAS_VI.md              # Lý do chuyển cấp tài khoản, thiết kế, rủi ro
│   ├── RESEARCH_DESIGN_VI.md                 # Câu hỏi nghiên cứu, hình thức hóa, thí nghiệm, kiến trúc
│   └── figures/system_architecture_rq_en.png # Sơ đồ kiến trúc
├── reports/
│   ├── README.md                             # Quy ước lưu code và bằng chứng chạy
│   ├── daas/                                 # Bảng tóm tắt s00_…csv đến s07_…csv (COMMIT)
│   └── runs/<thời_điểm>_<tên>/               # stdout.txt + meta.json của mỗi lần chạy (COMMIT)
├── scripts/
│   ├── run.py                                # Bộ chạy lưu bằng chứng
│   └── daas/
│       ├── s00_daas_source.py                # Ghi commit + SHA-256 của bộ DaaS đã tải
│       ├── s01_contract_creation.py          # Thời điểm tạo 1.910 hợp đồng chia lợi nhuận
│       ├── s02_account_types.py              # Lọc ví người dùng (EOA / EIP-7702 / hợp đồng)
│       ├── s04_enrich_accounts.py            # Giao dịch trước evidence_time, theo tháng
│       ├── s05_pre_evidence_profile.py       # Loại giao dịch trước evidence_time
│       ├── s06_ps_timing.py                  # Δ có đủ sớm không
│       └── s07_first_day_content.py          # 24 giờ đầu; số ví trống ở bộ B
├── src/
│   ├── daas/collect_account_events.py        # S03: thu lịch sử ví, tính evidence_time
│   └── view2/                                # Client Etherscan + pipeline chuỗi (dùng lại cho View 2)
│       ├── etherscan_client.py
│       ├── collect_events.py
│       └── build_sequences.py
└── tests/
    ├── test_evidence_scripts.py              # Bộ chạy, quy tắc cache, S02, S04
    └── test_view2_pipeline.py                # Pipeline chuỗi View 2
```

**Quy ước code và kết quả** ([`reports/README.md`](reports/README.md)):

| Loại | Vị trí | Commit? |
|---|---|---|
| Bước xử lý đánh số | `scripts/<khu_vực>/sNN_*.py` | Có |
| Bằng chứng chạy | `reports/runs/<thời_điểm>_<tên>/stdout.txt`, `meta.json` | Có |
| Bảng tóm tắt | `reports/<khu_vực>/sNN_*.csv` | Có |
| Dữ liệu lớn | `data/interim/`, `data/processed/` | Không |
| Dữ liệu gốc, cache, khóa | `data/raw/`, `data/cache/`, `.env` | **Không bao giờ** |

---

## 4. Cài đặt môi trường (Windows)

Mọi lệnh chạy trong **PowerShell, ở thư mục gốc repo**.

### 4.1. Clone repo

```powershell
git clone https://github.com/l1quan268/ethereum-phishing-detection-thesis.git
cd ethereum-phishing-detection-thesis
```

### 4.2. Python và môi trường ảo

Dùng **Python 3.11** (kiểm tra bằng `py -0p`).

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import sys, pandas, pyarrow, requests, dotenv; print(sys.executable)"
```

Lệnh cuối phải in ra đường dẫn nằm trong `.venv`. Luôn cài thư viện bằng `python -m pip`, không dùng `pip` trần, để tránh cài nhầm vào bản Python khác.

> ⚠️ **Lỗi `DLL load failed ... An Application Control policy has blocked this file`** khi `import pandas`: đây là Smart App Control của Windows 11 chặn tệp DLL không có chữ ký của thư viện mới cài trong `.venv`. Cách đã dùng được: cài thư viện vào **bản Python 3.11 gốc**, rồi tạo `.venv` dùng chung thư viện đó, **không cài lại vào `.venv`**:
> ```powershell
> & "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m pip install -r requirements.txt
> Remove-Item -Recurse -Force .venv
> py -3.11 -m venv .venv --system-site-packages
> .\.venv\Scripts\Activate.ps1
> ```
> Microsoft cho biết hiện không thể cho phép riêng một ứng dụng vượt qua Smart App Control; lựa chọn còn lại là tắt hẳn tính năng này, tùy quyết định của bạn.

### 4.3. API key Etherscan

Chỉ cần cho các bước có gọi API (S01, S02, S03 và lấy mẫu U sau này).

```powershell
Copy-Item .env.example .env
notepad .env      # điền ETHERSCAN_API_KEY=<key của bạn>
```

Lấy key miễn phí tại [etherscan.io/myapikey](https://etherscan.io/myapikey). **Không commit `.env`, không dán key vào chat hay log.**

---

## 5. Tải dataset DaaS và tái lập S00–S07

### 5.1. Tải dataset

```powershell
git clone https://github.com/blocksecteam/DaaS_dataset data/raw/daas
```

`data/raw/` đã nằm trong `.gitignore`. Repo DaaS không có LICENSE, nên **không commit hay phân phối lại** các tệp này.

> Git trên Windows có thể đổi ký tự xuống dòng sang CRLF, làm kích thước và SHA-256 của tệp khác bản gốc (số dòng vẫn đúng). Muốn giữ nguyên byte như repo gốc: `git -c core.autocrlf=false clone https://github.com/blocksecteam/DaaS_dataset data/raw/daas`.

### 5.2. Cách chạy mỗi bước

Mọi bước chạy qua bộ chạy `scripts.run`. Bộ chạy lưu `stdout.txt` và `meta.json` (commit git, phiên bản thư viện, SHA-256 tệp vào/ra, trạng thái) vào `reports/runs/`.

```text
python -m scripts.run --name <tên> --inputs <tệp...> --outputs <tệp...> -- <module> [tham số]
```

Dấu `--` trước tên module là **bắt buộc**. **Commit code trước** khi chạy lần chính thức để `meta.json` trỏ đúng commit.

### 5.3. Các bước

Mỗi lệnh là **một dòng**. Các bước gọi API đọc lại cache nếu đã chạy trước đó; bị ngắt giữa chừng thì chạy lại đúng lệnh.

| Bước | Việc làm | API | Thời gian (lần đầu) |
|---|---|---|---|
| S00 | Ghi nguồn DaaS | Không | Vài giây |
| S01 | Thời điểm tạo hợp đồng chia lợi nhuận | ~382 lượt | Vài phút |
| S02 | Phân loại EOA / hợp đồng | ~7.400 lượt | ~1 giờ |
| S03 | Lịch sử giao dịch, `evidence_time` | ~19.000 lượt | Vài giờ |
| S04–S07 | Thống kê và kiểm tra | Không | Vài giây |

**S00 – Ghi nguồn DaaS**
```powershell
python -m scripts.run --name daas_source --outputs reports/daas/s00_daas_source.csv -- scripts.daas.s00_daas_source
```
Mong đợi: 56 / 6.087 / 1.910 / 87.077 dòng và commit của repo DaaS (`fcbd9db2…`).

**S01 – Thời điểm tạo hợp đồng chia lợi nhuận**
```powershell
python -m scripts.run --name daas_contract_creation --inputs data/raw/daas/profit_sharing_contracts.log --outputs data/interim/daas_contract_creation.csv reports/daas/s01_contract_creation_by_month.csv -- scripts.daas.s01_contract_creation
```
Mong đợi: 1.910/1.910 hợp đồng, từ 02/2023 đến 04/2025.

**S02 – Lọc ví người dùng**
```powershell
python -m scripts.run --name daas_account_types --inputs data/raw/daas/operator_accounts.log data/raw/daas/affiliate_accounts.log --outputs data/interim/daas_account_types.csv reports/daas/s02_account_types_summary.csv reports/daas/s02_non_eoa.csv -- scripts.daas.s02_account_types
```
Mong đợi: hợp đồng 2 · EOA 5.931 · EOA có mã EIP-7702 210 → **6.141 ví P**.

**S03 – Lịch sử giao dịch và `evidence_time`**
```powershell
python -m scripts.run --name daas_collect_account_events --inputs data/interim/daas_account_types.csv data/raw/daas/profit_sharing_transactions.log --outputs data/interim/daas_accounts/accounts.csv data/interim/daas_accounts/events.parquet -- src.daas.collect_account_events --sample 0
```
Mong đợi: `thanh cong: 6141/6141 | co evidence_time: 6141/6141` (thành công 6141/6141, có evidence_time 6141/6141).

**S04 – Giao dịch trước `evidence_time` và phân bố theo tháng**
```powershell
python -m scripts.run --name daas_enrich_accounts --inputs data/interim/daas_accounts/accounts.csv data/interim/daas_accounts/events.parquet --outputs reports/daas/s04_tx_before_evidence.csv reports/daas/s04_evidence_by_month.csv -- scripts.daas.s04_enrich_accounts
```
Mong đợi: 3.225 ví có 0 giao dịch trước `evidence_time`.

**S05, S06, S07 – Kiểm tra dữ liệu**
```powershell
python -m scripts.run --name daas_pre_evidence_profile --inputs data/interim/daas_accounts/accounts.csv data/interim/daas_accounts/events.parquet --outputs reports/daas/s05_pre_category_by_role.csv reports/daas/s05_pre_wallet_pattern.csv reports/daas/s05_pre_top_functions.csv reports/daas/s05_pre_first_event.csv -- scripts.daas.s05_pre_evidence_profile
python -m scripts.run --name daas_ps_timing --inputs data/interim/daas_accounts/accounts.csv data/interim/daas_accounts/events.parquet --outputs reports/daas/s06_ps_span_by_role.csv reports/daas/s06_ps_share_by_delta.csv -- scripts.daas.s06_ps_timing
python -m scripts.run --name daas_first_day_content --inputs data/interim/daas_accounts/accounts.csv data/interim/daas_accounts/events.parquet --outputs reports/daas/s07_first_day_summary.csv reports/daas/s07_first_day_non_ps_dist.csv -- scripts.daas.s07_first_day_content
```

### 5.4. Sau khi chạy

```powershell
git status
git add reports/daas reports/runs
git commit -m "data(daas): ket qua S00-S07"
```

`git status` **không được** hiện `data/raw`, `data/cache`, `data/interim` hay `.env`. Đối chiếu số liệu trong `reports/daas/` với [mục 6](#6-kết-quả-hiện-tại).

---

## 6. Kết quả hiện tại

Nguồn: `reports/daas/` và `reports/runs/` (chạy ngày 28–29/10/2026).

### 6.1. Ví P và mốc thời gian (S02–S04)

| Chỉ số | Giá trị |
|---|---|
| Ví P (EOA) | 6.141 = 6.085 affiliate + 56 operator |
| Có `evidence_time` | 6.141 (100%) |
| Nguồn giao dịch bằng chứng | nội bộ (chia ETH) 3.146 · ERC-20 2.985 · thường 10 |
| Số sự kiện mỗi ví | trung vị 55 · P90 419 · tối đa 39.833 |
| `gap_days` | trung vị 0 · P75 3,5 · P90 41,9 · tối đa 1.745,5 ngày |
| `evidence_time` | 03/2023 – 04/2025; tích lũy 51,6% đến 03/2024 và 80,7% đến 09/2024 |

| Số giao dịch trước `evidence_time` | 0 | 1–2 | 3–9 | 10–99 | 100+ |
|---|---|---|---|---|---|
| Số ví | 3.225 | 1.006 | 838 | 901 | 171 |

**52,5% số ví là "ví dùng một lần":** giao dịch đầu tiên trong đời ví chính là lần nhận tiền chia.

### 6.2. Ví có lịch sử làm gì trước lần lừa đầu (S05, 2.916 ví)

- Giao dịch đầu tiên luôn là nhận tiền: nhận token 55,2%, nhận ETH 44,8%.
- 31,4% số ví có đủ mọi loại hoạt động (gọi hàm, gửi/nhận ETH và token); 27,6% chỉ nhận token.
- Hàm hay gọi nhất: `approve`, `transfer`, `execute`, `swap`, `setApprovalForAll`.

### 6.3. Δ = 1 ngày có đủ sớm không (S06)

| Δ | % giao dịch chia lợi nhuận còn lại sau t\* | Trung vị mỗi ví | % ví đã "xong việc" |
|---|---|---|---|
| 1 giờ | 95,1 | 75 | 26,2 |
| **1 ngày** | **89,8** | **60** | **33,2** |
| 7 ngày | 70,7 | 20 | 47,1 |
| 30 ngày | 38,8 | 0 | 67,7 |

Tại Δ = 1 ngày, gần 90% hoạt động chia lợi nhuận chưa xảy ra. Bên vận hành hoạt động lâu hơn hẳn: trung vị 33 ngày và 964 giao dịch chia lợi nhuận, so với 9 ngày và 4 giao dịch ở bên thuê dịch vụ.

### 6.4. 24 giờ đầu và bộ B (S07)

| Nhóm | Số ví | Trống sau khi xóa giao dịch chia lợi nhuận |
|---|---|---|
| Có lịch sử | 2.916 | 0 |
| Dùng một lần | 3.225 | 1.499 (46,5%) |
| Tổng | 6.141 | 1.499 (24,4%) → **bộ B có 4.642 ví P** |

Gần một nửa số ví dùng một lần không làm gì khác ngoài nhận tiền chia trong ngày đầu.

---

## 7. Việc cần làm tiếp

| # | Việc | Ghi chú |
|---|---|---|
| 1 | **S08**: đếm số ví mỗi tập train/val/test cho bộ A và C | Script đã viết, chưa đưa vào repo |
| 2 | **S09**: lấy mẫu U (chạy thử 20 ví P, rồi k = 2 toàn bộ) | Script và test đã viết, chưa đưa vào repo; kèm sửa `etherscan_client.py` |
| 3 | Sửa `scripts/run.py`: cờ `git_dirty` hiện luôn bằng `true` | Bản sửa đã có |
| 4 | **S10**: thu lịch sử U giống P; quy tắc loại ví hoạt động cực nhiều áp dụng cho cả P và U | |
| 5 | **S11**: gộp P + U, cắt giao dịch < t\*, tạo `samples.csv` cho bộ A, B, C | |
| 6 | **S12 / S13**: đặc trưng View 1; chuỗi View 2 (chế độ tài khoản của `build_sequences.py`) | |
| 7 | **Baseline**: LR / XGBoost trên View 1, GRU trên View 2; chia ngẫu nhiên vs theo thời gian | Kịch bản 1 của đề cương |
| 8 | View 3 (ego-graph 1-hop), hợp nhất 3 View, nnPU vs PN, hiệu chỉnh xác suất | |
| 9 | Bộ phát hiện giao dịch chia lợi nhuận theo mẫu, để quy tắc xóa ở bộ B không phụ thuộc danh sách nhãn | Bản đầu của bộ B dùng danh sách DaaS |

Câu hỏi nghiên cứu (thiết kế đầy đủ, hình thức hóa và kiến trúc: [`docs/RESEARCH_DESIGN_VI.md`](docs/RESEARCH_DESIGN_VI.md)):

- **RQ1 – Khái quát hóa theo thời gian:** chia ngẫu nhiên vs chia theo thời gian, cùng đặc trưng và mô hình.
- **RQ2 – Nhãn không đầy đủ:** PN vs nnPU, cùng bộ mã hóa và bộ dữ liệu, nhiều mức thiếu nhãn, đặc biệt khi đánh giá ngoài khoảng thời gian huấn luyện.
- **RQ3 – Biểu diễn đa góc nhìn hợp nhất:** View 1, View 2, View 3 vs hợp nhất, cùng giao thức đánh giá.

Rủi ro cần báo cáo trong luận văn: vòng lặp nhãn (bộ B); đường tắt "ví mới" (68% ví P có `gap_days` < 1 ngày); ví cùng nhóm lừa đảo ở cả train và test; chỉ một loại hình lừa đảo (DaaS, hơn 80% thuộc Angel và Inferno); nhãn DaaS lan từ tập hạt giống nên không thỏa giả định SCAR.

---

## 8. Kiểm thử

```powershell
python -m pytest -q tests/test_evidence_scripts.py tests/test_view2_pipeline.py
```

Hai bộ test này không cần dữ liệu hay API. Các test cũ của pilot cấp hợp đồng (`test_view1.py`, `test_data_integrity.py`, `test_cache_resume.py`) cần dữ liệu pilot và dữ liệu SIGMETRICS (mục 9). `test_data_integrity.py::test_migration_manifest` đã lỗi từ trước do lệch kích thước tệp (nhiều khả năng do CRLF/LF, chưa kiểm chứng).

---

## 9. Phụ lục: pilot cấp hợp đồng (lưu trữ)

Hướng ban đầu làm ở **cấp hợp đồng** với SIGMETRICS 2025 (37.654 hợp đồng phishing, 211.319 giao dịch). Phần này giữ lại để tái lập kết quả pilot và làm căn cứ cho quyết định chuyển hướng.

- **View 1 pilot 20** (10 P + 10 U, 32 đặc trưng, cửa sổ 7 ngày sau tạo lập): `python src/build_view1.py`, chạy offline. Tài liệu: [`docs/VIEW1_PIPELINE_VI.md`](docs/VIEW1_PIPELINE_VI.md), [`docs/view1_feature_spec.md`](docs/view1_feature_spec.md).
- **View 2 pilot 20**: chạy offline bằng `python -m src.view2.adapt_pilot`, rồi `python -m src.view2.build_sequences --in-dir data/interim/view2_pilot --labels data/pilot/combined/pilot_20_addresses.csv --out-dir data/processed/view2_pilot`.
- **Kết quả dẫn tới chuyển hướng:**

  | label_status | n | min | trung vị | max |
  |---|---|---|---|---|
  | positive | 10 | 1 | 1,0 | 2 |
  | unlabeled | 10 | 1 | 2,0 | 2.135 |

- **Tải dữ liệu SIGMETRICS** (không commit, repo gốc không có LICENSE):
  ```powershell
  New-Item -ItemType Directory -Path "data\raw" -Force
  Invoke-WebRequest -Uri "https://raw.githubusercontent.com/blocksecteam/phishing_contract_sigmetrics25/main/phishing_contracts.log" -OutFile "data\raw\phishing_contracts.log"
  Invoke-WebRequest -Uri "https://raw.githubusercontent.com/blocksecteam/phishing_contract_sigmetrics25/main/phishing_transactions.log" -OutFile "data\raw\phishing_transactions.log"
  Invoke-WebRequest -Uri "https://raw.githubusercontent.com/blocksecteam/phishing_contract_sigmetrics25/main/suspicious_keywords.log" -OutFile "data\raw\suspicious_keywords.log"
  ```

---

## 10. Trích dẫn

DaaS dataset (nguồn nhãn tài khoản):

```bibtex
@inproceedings{he2025unmasking,
  title={Unmasking the Shadow Economy: A Deep Dive into Drainer-as-a-Service Phishing on Ethereum},
  author={He, Bowen and Hu, Yufeng and Chen, Zhuo and Chen, Yuan and Yu, Ting and Chang, Rui and Wu, Lei and Zhou, Yajin},
  booktitle={Proceedings of the 2025 ACM Internet Measurement Conference},
  pages={430--444},
  year={2025}
}
```

SIGMETRICS 2025 (nguồn nhãn hợp đồng):

```bibtex
@article{phishing_contracts,
  title={Phishing Tactics Are Evolving: An Empirical Study of Phishing Contracts on Ethereum},
  author={He, Bowen and Hu, Xiaohui and Hu, Yufeng and Yu, Ting and Chang, Rui and Wu, Lei and Zhou, Yajin},
  journal={Proceedings of the ACM on Measurement and Analysis of Computing Systems},
  volume={9},
  number={2},
  pages={1--24},
  year={2025},
  publisher={ACM New York, NY, USA}
}
```
