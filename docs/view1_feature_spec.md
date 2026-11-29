# View 1 – Feature Specification (account-level, DaaS × Real-CATS)

> **Phiên bản:** view1-v1.0 (2026-11-29) · **Trạng thái:** đã duyệt và triển khai (`src/view1_account/`)
> **Cấu hình chính (chốt trước thực nghiệm):** `no_age_rec` (55 đặc trưng). `full`, `no_age`, `no_time` dùng để đối chứng và ablation.
> **Phạm vi:** đặc trưng thống kê của một tài khoản Ethereum, tính từ mọi sự kiện **trước t\***
> **Benchmark:** `benchmark_daas_v1` (đã freeze, `reports/benchmark_daas/benchmark_manifest.json`)
> **Không thuộc phạm vi:** huấn luyện mô hình, tiền xử lý fit trên train, View 2/3.

---

## 1. Bối cảnh

Theo README account-level, View 1 là *"All transactions before t\*, summarized into a feature vector"*, encoder MLP; baseline B01 (Logistic Regression) và B02 (XGBoost) cũng dùng View 1. Cả ba view dùng chung danh sách mẫu, t\*, split và quy tắc chống rò rỉ, đọc qua `src/benchmark/dataset_loader.py`.

| Set | t\* | Sự kiện dùng | Số mẫu (P + BE) |
|---|---|---|---|
| A | evidence + 1 ngày | mọi sự kiện trước t\* | 2.290 + 4.293 |
| B | evidence + 1 ngày | như A, **đã bỏ sự kiện profit-sharing** (loader tự bỏ) | 1.731 + 3.280 |
| C | evidence (Δ = 0) | mọi sự kiện trước t\* | 809 + 1.557 |

`evidence_time` là thời điểm sớm nhất dữ liệu **chứng minh được** tài khoản tham gia một giao dịch chia lợi nhuận, không nhất thiết là giao dịch phishing đầu tiên.

---

## 2. Đầu vào thực tế

```python
from src.benchmark.dataset_loader import load_benchmark
bd = load_benchmark("A")      # bd.samples (8 cột), bd.events (18 cột), đã cắt timestamp < t*
```

**`bd.samples`**: `sample_id, group_id, set, split, address, t_star_ts, t_star_month, age_bucket`

| Cột | Dùng trong View 1 | Ghi chú |
|---|---|---|
| `sample_id` | khoá ghép | không phải đặc trưng |
| `address` | chỉ để xác định chiều in/out | **cấm** làm đặc trưng (1,5% P có dạng `0x0000…`, gần như không có ở BE) |
| `t_star_ts` | mốc tính thời gian tương đối | **cấm** dùng giá trị tuyệt đối |
| `group_id`, `split`, `age_bucket`, `t_star_month`, `set` | metadata, phân tầng khi báo cáo | **cấm** làm đặc trưng |

**`bd.events`** (1 dòng = 1 *sự kiện*):

| Cột | Kiểu | Có ở nguồn | Dùng | Ghi chú |
|---|---|---|---|---|
| `sample_id` | str | tất cả | khoá | |
| `source` | str | tất cả | **có** | loại sự kiện: `normal` / `internal` / `erc20` (khác cột `source` = daas/real_cats của samples, cột đó đã bị loader chặn) |
| `tx_hash` | str | tất cả | đếm giao dịch phân biệt | định danh, không làm đặc trưng |
| `block_number` | int | tất cả | sắp xếp | không làm đặc trưng |
| `timestamp` | int (giây) | tất cả | **có**, luôn quy về thời gian tương đối so với t\* | |
| `tx_index` | Int64 | normal (internal/erc20 có thể thiếu) | sắp xếp | |
| `trace_id` | str | internal | không | |
| `from_address`, `to_address` | str | tất cả | chiều in/out, đếm đối tác phân biệt | **cấm** dùng danh tính |
| `value_raw` | str (số nguyên lớn) | tất cả | **có** | wei với normal/internal; đơn vị nhỏ nhất của token với erc20 |
| `token_address` | str | erc20 | đếm số token phân biệt; nhận diện stablecoin (§4.4) | không dùng danh tính khác |
| `token_decimal` | Int64 | erc20 | quy đổi lượng token | |
| `method_id` | str | normal | **có** | 4 byte selector; rỗng = chuyển ETH thuần |
| `function_name` | str | normal | không | trùng thông tin với `method_id`, chuỗi tự do |
| `call_type` | str | internal | không (v1) | |
| `is_error` | int | normal, internal | **có** | erc20 luôn 0 |
| `contract_created` | str | normal, internal | **có** (chỉ kiểm tra rỗng/không) | |
| `gas_used` | Int64 | normal | **có** | **không có `gas_price`** → không tính được phí ETH và số dư thật |

Các cột bị loader chặn: `is_profit_sharing_tx`, `in_sigmetrics_tx_log`, `y_true`, `label_ref`, `source` (daas/real_cats), `events_dir`.

---

## 3. Định nghĩa dùng chung

Ký hiệu: `a` = địa chỉ mẫu, `E` = sự kiện của `a` với `timestamp < t*` (đã qua loader).

| Khái niệm | Định nghĩa |
|---|---|
| **Sự kiện (event)** | một dòng trong `E`. Một giao dịch có thể sinh nhiều sự kiện (1 normal + nhiều internal + nhiều erc20) |
| **Giao dịch (tx)** | một giá trị `tx_hash` phân biệt trong `E`. Mọi đặc trưng "số giao dịch" đếm `nunique(tx_hash)`, **không** đếm dòng |
| **Giao dịch tự khởi tạo** | sự kiện `normal` có `from_address == a` (EOA ký giao dịch). Đếm theo `tx_hash` |
| **Chiều** | `in`: `to == a` và `from != a`; `out`: `from == a` và `to != a`; `self`: `from == to == a` |
| **Giá trị ETH** | chỉ `normal` và `internal`, `is_error == 0`: `eth = int(value_raw) / 1e18` |
| **Giá trị token** | chỉ `erc20`, **không cộng giữa các token khác nhau**. Ngoại lệ: stablecoin USD (§4.4) |
| **Đối tác (counterparty)** | địa chỉ ở đầu kia của sự kiện (với `in` là `from`, với `out` là `to`). Chỉ dùng **số lượng**, không dùng danh tính |
| **Mốc thời gian tương đối** | `Δt = t* − timestamp` (giây). Không dùng timestamp tuyệt đối, tháng hay năm |
| **Ngày hoạt động** | ngày UTC phân biệt của các sự kiện |

Quy ước giá trị thiếu: đặc trưng đếm thiếu dữ liệu là **0**. Trung bình, tỉ lệ hay khoảng cách thời gian không xác định (ví dụ không có giao dịch đi) là **NaN**. Bước tiền xử lý sau này mới điền NaN, và chỉ fit trên train.

---

## 4. Danh sách đặc trưng (62)

Cột **Rủi ro** dùng các mã sau:

- `AGE`: phụ thuộc tuổi ví. Audit cho thấy trong nhóm ≥30d, tuổi BE gấp khoảng 15 lần P.
- `PS`: ở set A, P có giao dịch chia lợi nhuận trước t\*, nên đặc trưng này dễ "học lại quy tắc gán nhãn". Set B là phép kiểm tra.
- `REC`: phụ thuộc độ gần t\*.
- `N`: không ổn định khi tài khoản có rất ít sự kiện.
- `—`: không thấy rủi ro đặc biệt.

**Căn cứ** trỏ tới mục §13.

### 4.1. ACT – Mức độ hoạt động (12)

| # | Tên | Công thức | Ý nghĩa | Cột | Rủi ro | Căn cứ |
|---|---|---|---|---|---|---|
| 1 | `act_n_events` | `len(E)` | tổng sự kiện | — | — | [1][3] |
| 2 | `act_n_tx` | `nunique(tx_hash)` | tổng giao dịch phân biệt | tx_hash | — | [1][3] |
| 3 | `act_n_normal_events` | số dòng `source=normal` | | source | — | [1] |
| 4 | `act_n_internal_events` | số dòng `source=internal` | nhận/gửi ETH qua hợp đồng | source | PS | |
| 5 | `act_n_erc20_events` | số dòng `source=erc20` | | source | PS | [1] |
| 6 | `act_n_tx_initiated` | `nunique(tx_hash)` với normal, `from==a` | số giao dịch tài khoản tự ký | source, from, tx_hash | — | [1] "Sent tnx" |
| 7 | `act_n_tx_in` | `nunique(tx_hash)` có ít nhất 1 sự kiện chiều in | số giao dịch nhận | from, to, tx_hash | PS | [1] "Received tnx" |
| 8 | `act_log_out_in_ratio` | `log((n_tx_initiated+1)/(n_tx_in+1))` | tài khoản chủ yếu gửi hay nhận | | — | [5] |
| 9 | `act_share_internal` | `act_n_internal_events / act_n_events` | | | PS | |
| 10 | `act_share_erc20` | `act_n_erc20_events / act_n_events` | | | PS | |
| 11 | `act_events_per_tx` | `act_n_events / act_n_tx` | độ phức tạp giao dịch (nhiều sự kiện trong 1 tx) | | — | |
| 12 | `act_first_event_in` | 1 nếu sự kiện sớm nhất có chiều in | ví bắt đầu bằng việc nhận tiền (S05: 100% P có lịch sử bắt đầu bằng nhận) | from, to | PS (A) | README §6.2 |

### 4.2. ETH – Dòng tiền ETH (12, chỉ normal + internal, `is_error = 0`)

| # | Tên | Công thức | Ý nghĩa | Rủi ro | Căn cứ |
|---|---|---|---|---|---|
| 13 | `eth_in_total` | Σ eth chiều in | tổng ETH nhận | PS | [1] "total ether received" |
| 14 | `eth_out_total` | Σ eth chiều out | tổng ETH gửi | — | [1] |
| 15 | `eth_net_flow` | `eth_in_total − eth_out_total` | xấp xỉ số dư, **chưa trừ phí gas** | PS | [1] "Total Ether balance" (top-3) |
| 16 | `eth_in_mean` | trung bình eth in (> 0) | | PS, N | [1] |
| 17 | `eth_in_max` | max eth in | | PS | [1] |
| 18 | `eth_in_min_nonzero` | min eth in (> 0) | | PS, N | [1] "Min value received" (top-3) |
| 19 | `eth_out_mean` | trung bình eth out (> 0) | | N | [1] |
| 20 | `eth_out_max` | max eth out | | — | [1] |
| 21 | `eth_n_in` | số sự kiện in có eth > 0 | | PS | |
| 22 | `eth_n_out` | số sự kiện out có eth > 0 | | — | |
| 23 | `eth_out_in_ratio` | `eth_out_total / eth_in_total` (NaN nếu in = 0) | mức "chuyển tiếp" tiền nhận được | PS | [5] |
| 24 | `eth_share_internal_in` | ETH in qua internal / `eth_in_total` | ETH đến từ hợp đồng (ở DaaS, phần chia ETH đi qua internal) | **PS mạnh** | README §2.1 |

Mọi đặc trưng ETH tính bằng ETH (float64) từ `int(value_raw)`. Không bao giờ ép `value_raw` sang int64, vì giá trị có thể vượt 2^63.

### 4.3. TOK – Token ERC-20 (9, **không cộng lượng giữa các token**)

| # | Tên | Công thức | Ý nghĩa | Rủi ro | Căn cứ |
|---|---|---|---|---|---|
| 25 | `tok_n_in` | số sự kiện erc20 chiều in | | PS | [1] "ERC20 total tnx" |
| 26 | `tok_n_out` | số sự kiện erc20 chiều out | | — | [1] |
| 27 | `tok_n_distinct_in` | `nunique(token_address)` chiều in | đa dạng token nhận | PS | [1] "ERC20 uniq rec token" |
| 28 | `tok_n_distinct_out` | `nunique(token_address)` chiều out | | — | [1] |
| 29 | `tok_n_zero_value_in` | sự kiện erc20 in có `value_raw = 0` | bị nhắm bởi address poisoning hoặc token giả | — | [6] |
| 30 | `tok_share_tx_with_token` | tx có ≥ 1 sự kiện erc20 / `act_n_tx` | | PS | |
| 31 | `tok_stable_usd_in` | Σ lượng USDT, USDC, DAI nhận (quy về USD) | dòng tiền token **cùng đơn vị** | PS | §4.4 |
| 32 | `tok_stable_usd_out` | Σ lượng USDT, USDC, DAI gửi | | — | §4.4 |
| 33 | `tok_share_stable_events` | sự kiện stablecoin / `act_n_erc20_events` | | — | |

### 4.4. Ngoại lệ đơn vị: stablecoin

Chỉ 3 token sau được quy về USD (giả định neo 1:1, ghi rõ là xấp xỉ):

| Token | Địa chỉ hợp đồng | Decimals |
|---|---|---|
| USDT | `0xdac17f958d2ee523a2206206994597c13d831ec7` | 6 |
| USDC | `0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48` | 6 |
| DAI | `0x6b175474e89094c44da98b954eedeac495271d0f` | 18 |

**Giá trị USD chỉ là xấp xỉ** (giả định neo 1:1, bỏ qua các đợt mất neo; không bao gồm stablecoin khác như USDe, FDUSD, PYUSD). Đây là danh sách cố định để **quy đổi đơn vị**, không phải danh tính đối tác. Danh sách này không lấy từ nhãn và giống nhau cho P và BE. Mọi token khác chỉ được **đếm**, không cộng lượng. Không dùng giá thị trường, vì đó là dữ liệu ngoài và dễ lẫn thông tin sau t\*.

### 4.5. CP – Cấu trúc đối tác (6, chỉ số lượng)

| # | Tên | Công thức | Ý nghĩa | Rủi ro | Căn cứ |
|---|---|---|---|---|---|
| 34 | `cp_n_in` | số đối tác phân biệt chiều in (mọi nguồn) | in-degree | PS | [1][3][5] |
| 35 | `cp_n_out` | số đối tác phân biệt chiều out | out-degree | — | [1][3][5] |
| 36 | `cp_n_total` | số đối tác phân biệt (in ∪ out) | | — | [3] |
| 37 | `cp_tx_per_cp` | `act_n_tx / cp_n_total` | mức lặp lại tương tác | N | |
| 38 | `cp_top_share` | max số sự kiện với một đối tác / `act_n_events` | độ tập trung vào một đối tác | N | [4] |
| 39 | `cp_n_self` | số sự kiện `self` | | — | |

Không dùng loại đối tác (EOA hay contract), vì loại này lấy từ trạng thái API hiện tại. README cấm điều này.

### 4.6. EXE – Tương tác hợp đồng và thực thi (10, chỉ normal)

| # | Tên | Công thức | Ý nghĩa | Rủi ro | Căn cứ |
|---|---|---|---|---|---|
| 40 | `exe_n_contract_calls` | tx tự khởi tạo có `method_id` khác rỗng | số lần gọi hợp đồng | — | [2] |
| 41 | `exe_share_contract_calls` | `exe_n_contract_calls / act_n_tx_initiated` | | N | |
| 42 | `exe_n_distinct_methods` | `nunique(method_id)` của tx tự khởi tạo | đa dạng hành vi | — | README §6.2 |
| 43 | `exe_n_approve` | tx tự khởi tạo có selector `0x095ea7b3` | approve token | — | README §6.2, [7] |
| 44 | `exe_n_set_approval_for_all` | selector `0xa22cb465` | cấp quyền NFT | — | [7] |
| 45 | `exe_n_transfer_call` | selector `0xa9059cbb` | chuyển token trực tiếp | — | README §6.2 |
| 46 | `exe_n_zero_value_calls` | tx tự khởi tạo có `value_raw = 0` | gọi hàm, không kèm ETH | — | [6][7] |
| 47 | `exe_n_failed` | tx tự khởi tạo có `is_error = 1` | | — | [2] |
| 48 | `exe_failed_ratio` | `exe_n_failed / act_n_tx_initiated` | | N | |
| 49 | `exe_gas_used_mean` | trung bình `gas_used` của tx tự khởi tạo | độ phức tạp thực thi (không phải phí) | N | [2] "average gas" |

`exe_n_contracts_created` (tài khoản tự tạo hợp đồng) để dành cho v1.1, chỉ thêm nếu tỉ lệ khác 0 đủ lớn.

### 4.7. RHY – Nhịp thời gian (6, dùng khoảng cách tương đối)

Tính trên **dấu thời gian phân biệt của các giao dịch** (`tx_hash` phân biệt, lấy timestamp sớm nhất của mỗi tx). Cần ít nhất 2 tx, nếu không thì NaN.

| # | Tên | Công thức | Ý nghĩa | Rủi ro | Căn cứ |
|---|---|---|---|---|---|
| 50 | `rhy_gap_median_h` | trung vị khoảng cách giữa các tx (giờ) | | AGE yếu, N | [1] "avg min between tnx" |
| 51 | `rhy_gap_min_s` | khoảng cách nhỏ nhất (giây) | giao dịch dồn dập | N | |
| 52 | `rhy_gap_cv` | độ lệch chuẩn / trung bình khoảng cách | tính bùng phát | N | [8] |
| 53 | `rhy_gap_in_mean_h` | trung bình khoảng cách giữa các tx nhận | | AGE yếu, PS, N | [1][9] |
| 54 | `rhy_gap_out_mean_h` | trung bình khoảng cách giữa các tx tự khởi tạo | | AGE yếu, N | [1] |
| 55 | `rhy_max_tx_1h` | số tx lớn nhất trong một cửa sổ trượt 1 giờ | đỉnh hoạt động | — | [8] |

### 4.8. AGE – Tuổi ví (4, **nhóm ablation chính**)

| # | Tên | Công thức | Ý nghĩa | Rủi ro |
|---|---|---|---|---|
| 56 | `age_days` | `(t* − min timestamp) / 86400` | tuổi ví tại t\* | **AGE mạnh** |
| 57 | `age_active_span_days` | `(max − min timestamp) / 86400` | thời gian hoạt động ("time diff first–last", đặc trưng quan trọng nhất trong [1]) | **AGE mạnh** |
| 58 | `age_n_active_days` | số ngày UTC có hoạt động | | AGE |
| 59 | `age_tx_per_day` | `act_n_tx / max(age_days, 1/24)` | cường độ theo tuổi | AGE |

### 4.9. REC – Độ gần t\* (3, nhóm ablation)

| # | Tên | Công thức | Ý nghĩa | Rủi ro |
|---|---|---|---|---|
| 60 | `rec_hours_since_last` | `(t* − max timestamp) / 3600` | | REC, PS (A) |
| 61 | `rec_n_events_24h` | số sự kiện trong `[t* − 24h, t*)` | | REC, PS (A) |
| 62 | `rec_share_events_24h` | `rec_n_events_24h / act_n_events` | | REC, PS (A) |

Ở set A, t\* = evidence + 1 ngày. Vì vậy với P, cửa sổ 24 giờ cuối gần như luôn chứa giao dịch chia lợi nhuận. Đây là shortcut mạnh nhất dự kiến; set B và ablation sẽ đo được nó.

---

## 5. Danh sách cấm (không bao giờ làm đặc trưng)

| Loại | Ví dụ | Lý do |
|---|---|---|
| Định danh | `address`, `from_address`, `to_address`, `tx_hash`, `token_address` (ngoài 3 stablecoin để quy đổi), `sample_id`, `group_id` | README §2.5; 1,5% P có địa chỉ dạng `0x0000…` |
| Nhãn và nguồn nhãn | `y_true`, `label_ref`, `source` (daas/real_cats), `events_dir`, `role`, `evidence_time`, `gap_days` | rò rỉ nhãn |
| Cờ PS | `is_profit_sharing_tx` | sinh từ danh sách nhãn |
| Thời gian tuyệt đối | `t_star_ts`, `t_star_month`, timestamp hay block tuyệt đối | P và BE cùng nhóm có cùng t\*, nhưng giá trị tuyệt đối mã hoá giai đoạn và split |
| Trạng thái hiện tại từ API | `kind` (eoa/eoa_7702), loại đối tác, số dư hiện tại | README §2.5; thông tin sau t\* |
| Metadata benchmark | `age_bucket`, `n_be_in_group`, `first_activity_ts` | dùng để phân tầng báo cáo, không làm đầu vào |
| Thông tin sau t\* | mọi sự kiện có `timestamp ≥ t*` | loader đã cắt; `build_features` kiểm tra lại |

---

## 6. Ablation (cố định **trước** khi xem kết quả test)

| Cấu hình | Nhóm dùng | Số đặc trưng | Vai trò |
|---|---|---|---|
| **`no_age_rec`** | bỏ AGE, REC | **55** | **kết quả chính** (chốt ngày 2026-11-29, trước khi có bất kỳ kết quả nào) |
| `full` | ACT, ETH, TOK, CP, EXE, RHY, AGE, REC | 62 | đối chứng: mức tăng nhờ tuổi ví và độ gần t\* |
| `no_age` | bỏ AGE | 58 | ablation: tách riêng đóng góp của REC |
| `no_time` | bỏ AGE, REC, RHY | 49 | ablation: chỉ đếm, giá trị, cấu trúc |

**Cam kết:** không đổi cấu hình chính, không bỏ đặc trưng hay mẫu dựa trên kết quả val hoặc test. Mọi cấu hình đều được báo cáo, kể cả khi hiệu năng thấp.

Kết hợp với set B (bỏ PS) để tách hai nguồn shortcut. Bảng kết quả chuẩn là: {A, B, C} × {full, no_age, no_age_rec, no_time}, báo cáo cho toàn bộ tập và **riêng nhóm < 30 ngày** (khoảng 78% P, tuổi khá cân bằng: ×0,8 / ×2,6 / ×1,8).

Chẩn đoán đi kèm, chỉ chạy trên **train**: AUC đơn biến của từng đặc trưng (P so với BE). Đặc trưng nào có AUC > 0,95 hoặc < 0,05 thì đưa vào báo cáo để xem xét như một shortcut.

---

## 7. Tiền xử lý (để ở bước mô hình, không làm trong `build_features`)

- `features.parquet` lưu giá trị thô: đếm là 0, đặc trưng không xác định là NaN.
- Ở bước mô hình, fit **chỉ trên train**:
  - `log1p` cho đặc trưng đếm và đặc trưng lượng (ETH, USD) không âm;
  - điền NaN bằng trung vị train và thêm cờ thiếu cho đặc trưng có tỉ lệ NaN > 5%;
  - chuẩn hoá z-score.
- XGBoost có thể nhận NaN trực tiếp. Logistic Regression và MLP thì cần điền.

---

## 8. Ghi chú theo set

- **A:** đặc trưng gắn `PS` của P chứa giao dịch chia lợi nhuận (ETH qua internal, token qua erc20). Kết quả A cao **chưa** chứng minh mô hình học hành vi phishing.
- **B:** loader đã bỏ sự kiện PS, nên cùng một hàm tính đặc trưng tự động cho ra phiên bản "sạch PS". Không cần code riêng.
- **C:** chỉ còn lịch sử trước bằng chứng đầu tiên. Khoảng 62% P (499/809) thuộc nhóm ≥ 30 ngày, nơi tuổi BE lệch khoảng 15 lần, nên ablation `no_age` là bắt buộc khi diễn giải.

---

## 9. Kiến trúc code (đã triển khai)

```text
src/view1_account/
├── __init__.py
├── spec.py            # FEATURES: tên, nhóm, kiểu, cờ rủi ro (PS/AGE/REC/N); ABLATIONS; VERSION
├── prepare.py         # chiều in/out/self, ETH (int -> float), lượng stablecoin, bảng mức giao dịch
├── features.py        # hàm thuần theo nhóm: act_, eth_, tok_, cp_, exe_, rhy_, age_, rec_
└── build_features.py  # CLI: đọc qua dataset_loader, tính, kiểm tra, ghi output
tests/
└── test_view1_features.py   # dữ liệu giả lập: chiều, đếm tx vs event, đơn vị, cắt t*, NaN, ablation
```

**Đầu vào:** `load_benchmark(set)`, không đọc thẳng parquet.

**Đầu ra** cho mỗi set X:

| File | Nội dung | Commit |
|---|---|---|
| `data/processed/view1/set_X/features.parquet` | `sample_id` + 62 cột float64, **không nhãn** | Không |
| `data/processed/view1/set_X/meta.csv` | `sample_id, group_id, split, age_bucket` (từ loader) | Không |
| `data/processed/view1/set_X/feature_spec.json` | phiên bản spec, danh sách đặc trưng và nhóm, ablation, SHA-256 manifest benchmark | Không |
| `reports/view1/feature_report_set_X.csv` | tỉ lệ NaN và tỉ lệ 0 theo split, trung vị P/BE trên train, AUC đơn biến trên train (toàn bộ và nhóm < 30 ngày), Spearman với tuổi ví, `shortcut_flag` | Có |
| `reports/view1/build_summary.csv` | số mẫu, số đặc trưng, thống kê xử lý dữ liệu (§11), số cờ shortcut, lỗi kiểm tra | Có |

Mô hình chỉ đọc qua `load_features(set, config, split)`. Hàm này trả về đúng các cột của cấu hình (55 cột với `no_age_rec`) và từ chối mọi cột cấm.

**Kiểm tra bắt buộc trong `build_features`:**
- số dòng bằng số mẫu, `sample_id` duy nhất;
- không có cột ngoài spec, không có cột cấm;
- không có sự kiện `≥ t*`;
- đặc trưng đếm không âm;
- `act_n_tx ≤ act_n_events`;
- set B không còn thay đổi so với lần chạy trước khi build lại (tất định).

---

## 10. Quyết định đã chốt (2026-11-29)

1. Giữ 3 đặc trưng stablecoin (#31–33). Giá trị USD ghi rõ là xấp xỉ.
2. Giữ 3 đặc trưng theo selector (#43–45).
3. Cấu hình chính: `no_age_rec` (55). `full`, `no_age`, `no_time` dùng để đối chứng.
4. Nhóm REC chỉ dùng cửa sổ 24 giờ.

## 11. Xử lý dữ liệu và kiểm tra rủi ro

| Vấn đề | Cách xử lý | Bằng chứng / kiểm tra |
|---|---|---|
| Đếm trùng dòng tiền normal/internal | Etherscan `txlistinternal` chỉ trả lệnh gọi con (độ sâu > 0), không trả lời gọi gốc. Vì vậy một chuyển ETH xuất hiện ở normal **hoặc** internal, không ở cả hai, và cộng cả hai không đếm trùng | `prepare_events` đếm số cặp normal/internal trùng (cùng tx, from, to, value > 0) → `normal_internal_identical_pairs` trong `build_summary.csv`. Trên events P thật: **0** |
| Một giao dịch nhiều sự kiện | đặc trưng "tx" dùng `nunique(tx_hash)`; `act_events_per_tx` đo độ phức tạp | test `test_tx_vs_event_and_no_double_count_eth` |
| Self-transfer (`from == to == account`) | không tính vào ETH/token in/out và số đối tác; đếm riêng `cp_n_self`; vẫn là tx tự ký và vẫn tính vào số sự kiện | test `test_self_transfer_…`; số lượng trong `build_summary.csv` (`direction_self`) |
| Giao dịch thất bại | `is_error = 1`: không tính giá trị ETH; vẫn tính là hoạt động; đếm ở `exe_n_failed` | `eth_failed_excluded` |
| `value_raw` rỗng hoặc không phải số | NaN, không cộng; sự kiện vẫn được đếm | `value_unparsed` |
| Thiếu `from`/`to` | chiều = `other`: chỉ tính vào số sự kiện, không vào dòng tiền hay đối tác | `direction_other` |
| Giá trị > 2^63 | đọc chuỗi → float64 (không ép int64) | test `test_big_and_missing_values` |
| Sai decimals stablecoin | dùng decimals cố định trong spec, đối chiếu `token_decimal` | `stable_decimal_mismatch` |
| Dòng trùng y hệt | loader bỏ, như nhau cho P và BE | `loader_exact_duplicates_dropped` |

**Đặc trưng có thể gián tiếp lộ nhãn.** Các cơ chế dưới đây được đo bằng `reports/view1/feature_report_set_X.csv`, chỉ dùng **train**: AUC đơn biến, AUC trong nhóm < 30 ngày, và tương quan Spearman với tuổi ví. Đặc trưng có |AUC − 0,5| ≥ 0,45 bị gắn cờ `shortcut_flag`.

1. **Quy tắc gán nhãn (PS).** Ở set A, giao dịch chia lợi nhuận của P xuất hiện dưới dạng internal (ETH) hoặc erc20 nhận vào trước t\*. Các đặc trưng gắn cờ `PS` (ví dụ `eth_share_internal_in`, `act_n_internal_events`, `act_first_event_in`) có thể chỉ đang học lại quy tắc gán nhãn. Set B là phép kiểm tra.
2. **Tuổi ví.** Không chỉ AGE mà cả RHY (khoảng cách thời gian bị chặn trên bởi tuổi ví), `act_n_tx` và `cp_n_*` đều tương quan với tuổi. Cột `train_spearman_with_age` cho biết đặc trưng nào là "proxy tuổi" còn sót trong `no_age_rec`.
3. **Cách chọn BE.** BE của Real-CATS là ví nhận tiền rút từ hot wallet sàn. Đặc trưng như `act_first_event_in`, `eth_in_max`, `cp_top_share` có thể mã hoá "được sàn cấp tiền", không phải "lành tính". Đây là thiên lệch chọn mẫu, không sửa được bằng đặc trưng.
4. **Gần t\*.** Ở set A, P gần như luôn có hoạt động chia lợi nhuận trong 24 giờ trước t\* (REC). Đã loại khỏi cấu hình chính.

## 12. Hạn chế (ghi vào khoá luận)

- **BE không phải "lành tính đã xác minh".** Real-CATS chọn BE là người nhận tiền rút từ sàn, nên BE chỉ là negative tham chiếu và có thể lẫn tài khoản xấu chưa phát hiện.
- **Lệch tuổi trong cùng nhóm tuổi.** Trong nhóm ≥ 30 ngày, tuổi BE gấp khoảng 15 lần P. Ở nhóm 1–7 ngày, khoảng 2,6 lần. Chia nhỏ nhóm tuổi thì mất phần lớn mẫu (A từ 2.290 xuống 1.902 P, C từ 809 xuống 421), nên không chia.
- **Set C** nhỏ (809 P) và khoảng 62% là ví ≥ 30 ngày tuổi. Kết quả C chủ yếu phản ánh ví lớn tuổi.
- **Một họ phishing.** Toàn bộ P là DaaS (hơn 80% từ Angel và Inferno), nên không khái quát được cho phishing nói chung. Nhãn DaaS lan từ tập hạt giống nên không thoả SCAR, nhưng PU mask thì tạo SCAR theo cấu trúc. Vì vậy thí nghiệm PU có kiểm soát lạc quan hơn thực tế.
- **Cửa sổ thời gian.** Test là 04–07/2024, khác thiết kế gốc của partner (10/2024–04/2025), vì Real-CATS không có BE trẻ sau 08/2024.
- **Thiếu dữ liệu.** Không có `gas_price` nên không tính được phí và số dư thật (`eth_net_flow` là xấp xỉ). Không có ERC-721/1155. USD chỉ tính cho 3 stablecoin và chỉ xấp xỉ.
- **Nhóm (operator/affiliate)** có thể trải qua nhiều split. Chia theo thời gian không chặn được rò rỉ theo nhóm tội phạm.
- **AUC đơn biến** chỉ chẩn đoán từng đặc trưng một, không phát hiện được shortcut do tổ hợp đặc trưng.

---

## 13. Căn cứ

1. Farrugia, Ellul, Azzopardi (2020). *Detection of illicit accounts over the Ethereum blockchain.* Expert Systems with Applications 150. doi:10.1016/j.eswa.2020.113318. Đặc trưng mức tài khoản (số giao dịch gửi/nhận, giá trị min/max/avg, khoảng cách thời gian, ERC20); quan trọng nhất là *time diff first–last*, *total Ether balance*, *min value received*.
2. *Detecting Fraudulent Accounts on Blockchain: A Supervised Approach* (2019), [arXiv:1908.07886](https://arxiv.org/abs/1908.07886). Đặc trưng tổng hợp theo khối lượng và thời gian, có *active duration* và gas.
3. Tổng quan trong nghiên cứu multiscale feature fusion cho phishing Ethereum ([ProQuest 2998920482](https://www.proquest.com/docview/2998920482)): các phương pháp đặc trưng thủ công dùng out-degree, in-degree, tổng giá trị giao dịch, thời điểm giao dịch cuối.
4. *Identifying Likely-Reputable Blockchain Projects on Ethereum*, [arXiv:2503.15542](https://arxiv.org/abs/2503.15542). Khoảng cách thời gian giữa các giao dịch nhận là đặc trưng quan trọng nhất.
5. *ScamSweeper*, [arXiv:2512.15030](https://arxiv.org/abs/2512.15030). Phân bố in/out-degree khác nhau giữa tài khoản thường, phishing và scam web3.
6. Guan, Li (2024). *Characterizing Ethereum Address Poisoning Attack.* ACM CCS ([PDF](https://par.nsf.gov/servlets/purl/10580433)). Chuyển dust-value, zero-value và token giả.
7. *Dissecting Payload-based Transaction Phishing on Ethereum*, [arXiv:2409.02386](https://arxiv.org/abs/2409.02386). `setApprovalForAll`, zero-value transfer.
8. Applied Network Science (2021), doi:10.1007/s41109-020-00338-3. Đặc trưng theo thời gian và hiện tượng bùng phát (burst) bậc của tài khoản độc hại.
9. *KGBERT4Eth*, [arXiv:2509.03860](https://arxiv.org/abs/2509.03860). Đặc trưng chuyên gia thường dùng: in/out degree, tần suất, vòng đời, số ngày hoạt động.
10. README account-level của dự án (§2.5 quy tắc rò rỉ, §6.2 hành vi trước evidence).
