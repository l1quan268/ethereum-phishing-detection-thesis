<!-- File: docs/VIEW3_BASELINE_VI.md -->
# View 3: lựa chọn baseline và hướng triển khai (ego-graph 1-hop)

> **Phạm vi:** View 3 chỉ dùng đồ thị **1-hop** quanh từng ví (không thu 2-hop).
> **Vai trò:** cung cấp biểu diễn cấu trúc h₃ ∈ ℝ⁶⁴ cho hệ thống fusion (`src/fusion/`), theo cùng giao kèo `[B, 64]` với View 1 và View 2.
> **Lựa chọn đã chốt:** **mức B**, tức đồ thị 1-hop đầy đủ, trong đó mỗi đối tác có đặc trưng lấy từ **lịch sử riêng của nó trước t\***, và có cạnh giữa các đối tác nếu chúng giao dịch với nhau trước t\*.
> **Trạng thái:** đề xuất, chưa triển khai.

---

## 1. Mục tiêu

View 1 mô tả ví bằng con số thống kê; View 2 mô tả ví bằng **chuỗi** giao dịch theo thời gian. View 3 mô tả ví bằng **cấu trúc quan hệ**: ví giao dịch với những ai, theo chiều nào, với khối lượng ra sao. Đây là thông tin mà hai View còn lại không biểu diễn trực tiếp, ví dụ mẫu "nhận từ nhiều ví, chuyển về một ví".

## 2. "1-hop" là gì

Lấy ví cần phân loại làm **tâm**. Đồ thị 1-hop gồm tâm và mọi ví **giao dịch trực tiếp** với tâm (đối tác). Ví cách tâm hai bước (đối tác của đối tác) không được đưa vào.

```text
        B ──► [A] ──► C          Đồ thị 1-hop của A: {A, B, C, D}
        D ──► [A]                Không gồm đối tác của B, C, D
```

Lý do chỉ dùng 1-hop: số nút tăng rất nhanh theo số bước (2-hop có thể tới hàng chục nghìn nút cho một ví), chi phí thu thập lớn, và khó đảm bảo cắt dữ liệu đúng theo t\*.

## 3. Tiêu chí chọn baseline

1. Đã được công bố cho đúng bài toán phát hiện phishing Ethereum.
2. Phù hợp với benchmark point-in-time: mỗi ví một đồ thị riêng, cắt được cạnh theo t\*, không cần đồ thị toàn cục.
3. Dùng được với 1-hop.
4. Không dùng địa chỉ hay nhãn của ví làm đặc trưng.
5. Chạy được trên CPU với quy mô 2.366–6.583 ví mỗi bộ.

## 4. So sánh các hướng

| Hướng | Đại diện | Đánh giá theo tiêu chí | Quyết định |
|---|---|---|---|
| Embedding nút trên toàn đồ thị (random walk) | Trans2Vec [2], DeepWalk | Cần đồ thị toàn cục và học đồng thời mọi nút (transductive); dễ dùng cạnh sau t\*. Bài tổng quan [3] chỉ ra lấy mẫu đồ thị ngẫu nhiên gây rò rỉ | Không chọn |
| Đồ thị dị thể toàn cục | PDHG [4] | Loại nút lấy từ nhãn hiện tại (OKLink), có nguy cơ rò rỉ; cần đồ thị lớn | Không chọn |
| Chuỗi đồ thị con theo thời gian | GraphSeqGuard [5], CATALOG [6] | Trùng vai trò với View 2 (chuỗi); CATALOG dùng hoạt động sau thời điểm quyết định | Không chọn cho View 3 |
| Siêu đồ thị 2-hop | MVHGF [7] | Cần 2-hop; không công bố mã | Không chọn |
| **Đồ thị 1-hop quanh từng ví, tách gửi/nhận** | **TGAT-MPGCN [1]** | Thỏa cả 5 tiêu chí: phân loại theo từng đồ thị, 1-hop, có hướng | **Chọn làm baseline** |

## 5. Baseline TGAT-MPGCN

### 5.1. Ý tưởng

Hướng của dòng tiền mang tín hiệu: ví phishing thường nhận nhiều khoản (nhiều vào một) rồi chuyển đi (một ra nhiều, hoặc rút một khoản lớn). Gộp mọi giao dịch vào một đồ thị vô hướng làm mờ tín hiệu này, nên mô hình tách riêng chiều gửi và chiều nhận.

### 5.2. Cách xử lý mỗi ví (theo bài gốc)

1. **Dựng 3 đồ thị con 1-hop:** đồ thị gửi (tâm → đối tác), đồ thị nhận (đối tác → tâm), đồ thị hai chiều.
2. **Đặc trưng:** mỗi nút có 13 đặc trưng thống kê (số giao dịch, các loại số tiền, số tiền gửi/nhận gần nhất và lớn nhất); mỗi cạnh có log(1 + số tiền) và thời điểm.
3. **Message passing có attention** (kiểu GAT [8]) trên từng đồ thị con: thông điệp được nhân với số tiền, gộp bằng max, có kết nối tắt.
4. **Max pooling** mỗi đồ thị con, nối 3 vector lại.
5. **MLP** phân loại, loss cross-entropy.

### 5.3. Lưu ý khi trích dẫn

Bài chia dữ liệu không theo thời gian, test cân bằng 1:1, lọc bỏ ví có 2–3 giao dịch, không công bố mã; AUC báo cáo trùng khít Accuracy (0,9721), nhiều khả năng tính từ nhãn cứng. Vì vậy khóa luận **chỉ mượn kiến trúc**, cài lại và chạy trên benchmark của mình; không so sánh với số liệu trong bài.

## 6. Điều chỉnh cho khóa luận

| Thành phần | TGAT-MPGCN | View 3 của khóa luận | Lý do |
|---|---|---|---|
| Phạm vi | 1-hop, 3 đồ thị con | Giữ nguyên | Khớp đề cương |
| Thời gian | Mọi giao dịch | Chỉ giao dịch có timestamp < t\*; bộ B bỏ giao dịch PS | Point-in-time; nhất quán với View 2 |
| Lọc ví | Bỏ ví ít giao dịch | Không lọc | Benchmark cấm tự bỏ mẫu |
| Nguồn giao dịch | ETH | normal + internal + ERC-20 | Giống View 2; tiền lừa đảo đi qua hợp đồng và token |
| Đặc trưng nút đối tác | 13 thống kê của chính đối tác | Thống kê từ **lịch sử riêng của đối tác trước t\*** (mức B), cộng thống kê quan hệ với ví tâm | Giữ đúng tinh thần của bài gốc; mang thông tin cấu trúc mà View 1, View 2 không có |
| Cạnh giữa các đối tác | Không nêu rõ | Có, nếu hai đối tác giao dịch với nhau trước t\* | Đúng nghĩa ego-graph 1-hop |
| Địa chỉ, nhãn đối tác | Không dùng | Không dùng | Quy tắc benchmark |
| Đầu ra | MLP → nhãn | `LayerNorm(64)` → h₃ | Giao kèo fusion |

## 7. Hướng triển khai

### 7.1. Lựa chọn mức B và lý do

Trong phạm vi 1-hop có hai mức đặc trưng:

| Mức | Đặc trưng nút đối tác | Cạnh giữa các đối tác | Thu thêm dữ liệu |
|---|---|---|---|
| A | Chỉ tính từ giao dịch giữa tâm và đối tác (đồ thị hình sao) | Không | Không |
| **B (chọn)** | Lịch sử riêng của đối tác **trước t\*** + quan hệ với tâm | Có | Có (Etherscan) |

**Lý do chọn mức B:**
1. Mức A dùng đúng các giao dịch mà View 2 đã dùng, chỉ đổi từ chuỗi sang tập hợp, nên View 3 dễ trở thành bản sao của View 2. Kết quả ablation RQ3 (`23` so với `2`, `123` so với `12`) khi đó không nói lên được giá trị của góc nhìn cấu trúc.
2. Mức B đưa vào thông tin mà chỉ đồ thị mới có: đối tác là ví mới hay lâu năm, là hub hay ví cá nhân, có giao dịch với các đối tác khác của tâm hay không.
3. Giữ đúng tinh thần của TGAT-MPGCN, nơi mỗi nút có đặc trưng thống kê của chính nó.

**Mức A vẫn được giữ** làm **ablation phụ** (chỉ bỏ đặc trưng lịch sử của đối tác và cạnh giữa các đối tác), để đo phần đóng góp riêng của dữ liệu thu thêm.

### 7.2. Thu thập lịch sử đối tác (mới)

1. **Danh sách đối tác (áp K trước khi gom):** với từng ví tâm, lấy giao dịch có timestamp < t\* (bộ B bỏ giao dịch PS), chọn **tối đa K = 64 đối tác** theo đúng quy tắc của mục 7.3, **rồi mới** gom thành tập đối tác duy nhất để thu thập. Quy tắc chọn K đặt trong một hàm dùng chung cho cả `v00_list_neighbors.py` và `v01_build_graphs.py`, để danh sách thu thập và đồ thị dựng sau này khớp nhau tuyệt đối. Với mỗi đối tác, ghi lại danh sách t\* của các ví tâm có liên quan.
2. **Mốc cắt khi gọi API:** quy đổi t\* lớn nhất sang số block, gọi Etherscan với `endblock` bằng block đó. Như vậy một lần gọi phục vụ được mọi ví tâm dùng chung đối tác này; khi tính đặc trưng cho từng ví tâm sẽ lọc lại theo đúng t\* của ví tâm đó.
3. **Loại giao dịch:** normal, internal, ERC-20, giống View 2.
4. **Giới hạn và hub: lấy giảm dần từ `endblock`** (`sort=desc`), tối đa 10.000 bản ghi mỗi loại, tức giữ các giao dịch **gần t\* nhất**. Nếu lấy tăng dần, với sàn hoặc router có hàng triệu giao dịch từ 2017, 10.000 bản ghi đầu sẽ nằm ở 2017–2018 và mất toàn bộ giai đoạn quanh t\* (kéo theo mất cả cạnh giữa các đối tác ở giai đoạn đó).
   - Nếu chạm giới hạn: gắn cờ `is_hub = 1`, `truncated = 1`. Các đặc trưng đếm (số giao dịch, bậc, tổng giá trị) chỉ tính trên phần đã lấy và được hiểu là cận dưới.
   - `age` của đối tác bị cắt sẽ sai nếu lấy từ bản ghi cũ nhất đã thu. Cách khắc phục rẻ: thêm **một lần gọi** `sort=asc`, chỉ lấy 1 bản ghi, để biết thời điểm giao dịch đầu tiên thật (chỉ cần làm cho đối tác có `truncated = 1`).
   - **Đối tác dùng chung cho các ví tâm có t\* cách xa nhau:** với hub, 10.000 bản ghi gần t\* lớn nhất có thể chỉ phủ vài ngày, không phủ tới t\* của các ví tâm sớm hơn. Khi đó chia các t\* của đối tác thành nhóm (ví dụ theo tháng) và gọi riêng cho mỗi nhóm với `endblock` của t\* lớn nhất trong nhóm. Chỉ hub mới tốn thêm lần gọi.
   - Tham số `sort`, `page`, `offset`, `endblock` và giới hạn 10.000 bản ghi cần kiểm tra lại trong tài liệu API Etherscan trước khi cài.
5. **Là hợp đồng hay ví thường:** xác định qua thời điểm tạo hợp đồng; chỉ tính là hợp đồng nếu được tạo trước t\*. Cần kiểm tra lại API Etherscan tương ứng (ví dụ nhóm `contract` / `getcontractcreation`) trước khi cài.
6. **Lưu đệm:** `data/raw/view3_neighbors/<address>.parquet` và một manifest (địa chỉ, `endblock`, số bản ghi, cờ `truncated`, thời điểm thu). Không commit; khóa API đọc từ `.env`.
7. **Ước lượng chi phí trước khi chạy:** (số đối tác duy nhất sau khi áp K × 3 loại giao dịch + số lần gọi bổ sung cho hub) ÷ giới hạn tốc độ của gói API. Nếu vẫn quá lớn, ưu tiên thu đối tác của bộ B và kịch bản `temporal_default` trước.

### 7.3. Dựng đồ thị cho mỗi ví tâm

1. Lấy giao dịch của ví tâm (timestamp < t\*).
2. Gộp giao dịch theo **(đối tác, chiều, nguồn)** thành cạnh tâm–đối tác.
3. Giữ tối đa **K = 64 đối tác** (ưu tiên giao dịch gần t\* nhất, hòa thì xét số giao dịch rồi đến thứ tự xuất hiện; chỉ dùng dữ liệu trước t\*). Dùng **cùng hàm chọn** với `v00_list_neighbors.py`. Ưu tiên theo số giao dịch chỉ làm phân tích độ nhạy nếu còn ngân sách API, vì đổi quy tắc chọn có thể cần thu thêm đối tác.
4. **Cạnh giữa các đối tác:** từ lịch sử đã thu, giữ giao dịch giữa hai đối tác trong cùng đồ thị có timestamp < t\* của ví tâm.
5. Tạo 3 đồ thị con: gửi, nhận, hai chiều (cạnh giữa các đối tác giữ chiều thật của chúng).
6. Ví không có đối tác: `has_v3 = False`; fusion che View 3 bằng `view_mask`.

### 7.4. Đặc trưng

**Cạnh tâm–đối tác:**

| Đặc trưng | Mô tả |
|---|---|
| `log_amt` | log(1 + tổng giá trị), tách ETH / token |
| `cnt` | Số giao dịch gộp vào cạnh |
| `dt_last`, `dt_first` | Khoảng cách từ giao dịch cuối / đầu tới t\*, chia khoảng log |
| `dir`, `src` | Gửi / nhận; normal / internal / ERC-20 |
| `err_rate` | Tỷ lệ giao dịch lỗi |

**Cạnh giữa các đối tác:** `log_amt`, `cnt`, `dt_last`, `dir`, `src`.

**Nút đối tác (tính trên lịch sử của đối tác, chỉ phần trước t\* của ví tâm):**

| Đặc trưng | Mô tả |
|---|---|
| `age` | Từ giao dịch đầu tiên của đối tác tới t\* (log) |
| `n_tx` | Số giao dịch trước t\* (log) |
| `deg_in`, `deg_out` | Số đối tác vào / ra khác nhau (log) |
| `val_in`, `val_out` | Tổng giá trị vào / ra (log) |
| `share_erc20`, `share_internal` | Tỷ trọng theo loại giao dịch |
| `active_days` | Số ngày có giao dịch (log) |
| `is_contract` | Là hợp đồng được tạo trước t\* |
| `is_hub`, `truncated` | Chạm giới hạn thu thập |
| Quan hệ với tâm | Tổng vào, tổng ra, số lần giao dịch với tâm |

**Nút tâm:** vector học được cố định (không dùng đặc trưng View 1, để tránh trùng thông tin giữa các View).

#### Đặc trưng `truncated` bị bỏ khi nạp dữ liệu

`View3GraphStore` (mặc định `drop_truncated=True`) đặt cột `truncated` (chỉ số `TRUNCATED_COL = NODE_FEATS.index("truncated")`, tức 13) về 0 ngay khi nạp, trên bản sao trong bộ nhớ. File `view3_graphs.npz` không bị sửa, không cần dựng lại đồ thị hay thu lại dữ liệu. Có hai lý do:

1. **Rò rỉ tương lai.** Cờ được gán một lần cho mỗi đối tác, theo lịch sử tính đến t\* **lớn nhất** trong các ví tâm có chung đối tác đó (`v00_collect_neighbors.collect_one`, `neighbor_store.meta`). Sau đó cờ được dùng cho mọi ví tâm, kể cả ví có t\* sớm hơn, nên vi phạm nguyên tắc point-in-time.
2. **Đường tắt phụ thuộc cách thu dữ liệu.** Cờ = 1 nghĩa là "có hơn `--max-records` bản ghi", một ngưỡng tự đặt lúc thu. Tỷ lệ đối tác bị cắt trung bình của BE khoảng 0,76–0,80, của P khoảng 0,33–0,45, nên mô hình có thể học ngưỡng thu thập thay vì hành vi.

Nếu chỉ bỏ `truncated` (biến thể `--keep-popularity`), đặc trưng nút gồm 13 cột có giá trị và 1 cột hằng 0. Kích thước `x` vẫn là 14 (`NODE_DIM`). Cột `truncated` là nhị phân nên không bị chuẩn hóa; cột toàn 0 vẫn là 0.

Chạy ablation giữ `truncated`:
- View 3 riêng: `python -m src.view3_egograph.v02_train_gat ... --keep-truncated`. `feature_config` thành `B_k64_trunc`, file kết quả `reports/view3/v02_B_k64_trunc_<X>_<cutoff>.csv`, dự đoán ở `preds/<cutoff>_trunc/`.
- Fusion: `python -m src.fusion.train_fusion ... --v3-keep-truncated`. Kết quả ghi vào `fusion_<X>_<cutoff>_v3trunc.csv` và `<out-dir>/set_<X>/<cutoff>_v3trunc/`. Cờ chỉ có tác dụng với đường `--v3-graphs` / `--v3-tag`, không ảnh hưởng `--v3-npz`.
- Mỗi dòng kết quả có cột `v3_drop_truncated` (True/False; để trống khi combo không có View 3). `src.analysis` đưa cột này vào khóa và `_primary_mask` loại các lần chạy `v3_drop_truncated = False`.

#### Nhóm "độ phổ biến của đối tác" bị bỏ khi nạp dữ liệu (bản chính)

`View3GraphStore` (mặc định `drop_popularity=True`) đặt 6 cột `POPULARITY_FEATS` = `log_n_tx`, `log_deg_in`, `log_deg_out`, `log_val_in_eth`, `log_val_out_eth`, `log_active_days` (chỉ số `POPULARITY_COLS` = 3, 4, 5, 6, 7, 10, lấy theo tên từ `NODE_FEATS`) về 0 ngay khi nạp, trên bản sao trong bộ nhớ. File `view3_graphs.npz` không bị sửa.

Lý do: các cột này đo mức "nổi tiếng" của đối tác (sàn, router, hợp đồng phổ biến). Chỉ riêng việc đếm số đối tác dùng chung giữa các ví đã đạt PR-AUC khoảng 0,91–0,92 trên Test (A 0,917; B 0,912; C 0,922), và trong Fusion 123 trọng số attention dồn gần hết cho View 3 (α_v3 ≈ 0,99). Nghĩa là View 3 có thể đang nhận dạng "ví này chạm vào những đối tác nào" thay vì hành vi giao dịch. Bỏ nhóm này buộc mô hình dựa vào cấu trúc cạnh và hành vi.

Sau khi bỏ cả `truncated` lẫn nhóm độ phổ biến, đặc trưng nút đưa vào mô hình gồm **7 cột có giá trị** (`is_center`, `has_history`, `log_age_days`, `share_erc20`, `share_internal`, `err_rate`, `is_contract`) **và 7 cột hằng 0**. Kích thước `x` vẫn là 14. Các cột liên tục bị đặt về 0 có độ lệch chuẩn trên Train < 1e-6 nên `fit_scaler` đặt sd = 1, giá trị sau chuẩn hóa vẫn là 0 (không NaN). Đặc trưng cạnh (12 cột) giữ nguyên.

Chạy biến thể giữ nhóm độ phổ biến (ablation):
- View 3 riêng: `python -m src.view3_egograph.v02_train_gat ... --keep-popularity`. `feature_config` thành `B_k64_v3pop` (kết hợp với `--keep-truncated` thành `B_k64_trunc_v3pop`), dự đoán ở `preds/<cutoff>_v3pop/`.
- Fusion: `python -m src.fusion.train_fusion ... --v3-keep-popularity`. Kết quả ghi vào `fusion_<X>_<cutoff>_v3pop.csv` và `<out-dir>/set_<X>/<cutoff>_v3pop/`. Dùng với `--v3-npz` thì cờ bị bỏ qua và có cảnh báo.
- Ma trận: `python scripts/run_experiments.py ... --v3-keep-popularity` chỉ chạy các combo có View 3, file kết quả có hậu tố `_v3pop`.
- Mỗi dòng kết quả, dự đoán và `run_log` có cột `v3_drop_popularity` (True/False; để trống khi combo không có View 3). Cột này nằm trong khóa (`RUN_KEY`, `KEY_COLUMNS`, `merge_run_reports.KEY`), nên hai lần chạy chỉ khác cờ này là hai lần chạy khác nhau. `_primary_mask` loại các dòng `v3_drop_popularity = False`. Kết quả cũ chưa có cột này không khớp khóa bản chính và sẽ được chạy lại.

### 7.5. Encoder

```text
3 đồ thị con ─► 2 lớp GAT có đặc trưng cạnh [8] (hoặc GINE [9]) cho mỗi đồ thị con
            ─► vector nút tâm + max pooling các nút ─► nối 3 kênh
            ─► Linear ─► LayerNorm(64) ─► h₃
```

- Kích thước ẩn 64, dropout 0,2, gộp max theo TGAT-MPGCN.
- Có cạnh giữa các đối tác nên dùng **PyTorch Geometric** (batch nhiều đồ thị nhỏ). Ablation mức A dùng cùng encoder, chỉ bỏ cạnh giữa đối tác và các cột lịch sử.

### 7.6. Huấn luyện và đánh giá

Theo đúng giao thức chung của `src/fusion/`:
- Cùng `sample_id`, file chia (`data/processed/splits/set_<X>/`), PU mask, seed.
- PN-count và nnPU với π_U = (1 − c)π / (1 − cπ).
- Dừng sớm theo PR-AUC trên val; ngưỡng tối đa Macro-F1 trên val; báo cáo thêm ngưỡng 0,5.
- Chỉ số: PR-AUC (chính), ROC-AUC, Macro-F1, recall lớp P, ECE (10 bin, xác suất thô), Brier.
- View 3 riêng tương ứng tổ hợp `3`; các tổ hợp `13`, `23`, `123` dùng chung encoder.

## 8. Quy tắc chống rò rỉ

1. Chỉ dùng giao dịch có timestamp < t\* **của ví tâm**, kể cả khi tính đặc trưng đối tác và cạnh giữa các đối tác. Một đối tác dùng chung cho nhiều ví tâm phải được tính lại đặc trưng theo từng t\*.
2. Không dùng địa chỉ, nhãn, hay danh sách đen của đối tác.
3. Bộ B: bỏ giao dịch PS khỏi đồ thị, giống View 2.
4. Các đại lượng chuẩn hóa (ngưỡng chia khoảng, scaler) chỉ fit trên train của từng file chia.
5. Không dùng thông tin đếm trên toàn bộ benchmark (ví dụ "đối tác này xuất hiện ở bao nhiêu ví P" hay "ở bao nhiêu ví tâm").
6. Không dùng dữ liệu trạng thái hiện tại (số dư, nhãn Etherscan hiện tại, mã hợp đồng hiện tại) cho đối tác.

## 9. Rủi ro và cách kiểm tra

| Rủi ro | Mô tả | Kiểm tra |
|---|---|---|
| Ví operator là đường tắt | Ở bộ A, affiliate nối với operator qua giao dịch PS; đặc trưng của nút operator có thể để lộ nhãn dù không dùng địa chỉ | Báo cáo trên bộ B; thử bỏ các đối tác có bậc lớn nhất |
| Đối tác dùng chung giữa train và test | Ví P cùng operator có chung đối tác | Ghi là hạn chế; nếu kịp, chạy thêm chế độ chia theo nhóm |
| Đồ thị quá nhỏ | Trung vị chuỗi View 2 chỉ 4–5 phần tử; nhiều ví có 1–3 đối tác | Báo cáo theo nhóm số đối tác (1, 2–5, > 5) |
| Trùng thông tin với View 2 | Phần cạnh tâm–đối tác vẫn dùng chung giao dịch với View 2 | Ablation mức A (bỏ lịch sử đối tác và cạnh giữa đối tác) để tách phần đóng góp riêng |
| Hub chi phối | Sàn, router có rất nhiều giao dịch | Giới hạn số bản ghi, cờ `is_hub` / `truncated` |
| Chi phí thu thập | Số đối tác duy nhất có thể lớn | Ước lượng trước (mục 7.2); ưu tiên kịch bản chính; giới hạn K |
| Thiếu lịch sử đối tác | Lỗi API hoặc dừng giữa chừng | Manifest ghi trạng thái; đối tác thiếu dữ liệu được đánh dấu, không bị bỏ âm thầm |

## 10. Cấu trúc mã đề xuất

```text
src/view3_graph/
  v00_list_neighbors.py   # tập đối tác duy nhất + t* lớn nhất cho mỗi đối tác; ước lượng số lần gọi API
  v00_collect_neighbors.py# thu lịch sử đối tác đến endblock (normal / internal / ERC-20), lưu đệm + manifest
  v01_build_graphs.py     # dựng đồ thị 1-hop cho mỗi ví tâm (cắt theo t* của ví tâm), nhận --split-file
  dataset.py              # View3Dataset, collate_fn (PyG Batch, trả has_v3)
  encoder.py              # View3GraphEncoder: 3 kênh GAT có đặc trưng cạnh, trả [B, 64] qua LayerNorm(64)
  v02_train_gat.py        # chạy View 3 riêng (tổ hợp 3), cùng giao thức v02 của View 2
tests/
  test_view3_graph.py     # cắt theo t* của ví tâm, bỏ PS ở bộ B, K đối tác, cạnh giữa đối tác, has_v3, đầu ra [B, 64]
```

**Đầu ra của `v01_build_graphs.py`:** `data/processed/view3/<split>/set_<X>/`
- `view3_graphs.pt` (hoặc `.npz`): danh sách đồ thị (đặc trưng nút, chỉ số cạnh, đặc trưng cạnh, kênh gửi/nhận).
- `view3_index.csv`: dòng i ↔ `sample_id`, `split`, `n_neighbors`, `n_neighbor_edges`, `n_hub`.
- `view3_spec.json`: ngưỡng chia khoảng, thống kê chuẩn hóa (fit trên train).

**Ghép vào fusion (thực hiện sau Task 4):** hiện `src/fusion/dataset.py` và `model.py` nhận View 3 dạng vector phẳng `x3` (`--v3-npz`), chưa hỗ trợ đối tượng `Batch` của PyTorch Geometric. Thứ tự làm:
1. Chạy xong Task 4 (View 1 + View 2 + Fusion 12) để có mốc chuẩn.
2. Sau đó mới sửa `dataset.py` (collate thêm `Batch` đồ thị, cờ `has_v3`) và `encoders.py` (thay slot `View3GraphEncoder`), giữ nguyên giao kèo đầu ra `[B, 64]`.
3. Chạy lại Fusion 12 sau khi sửa để xác nhận kết quả không đổi (kiểm tra hồi quy), rồi mới chạy các tổ hợp có View 3.

Trong lúc chờ, View 3 vẫn có thể được phát triển và kiểm thử độc lập qua `v02_train_gat.py`.

## 11. Kế hoạch

| # | Việc | Đầu ra |
|---|---|---|
| 1 | Liệt kê đối tác (đã áp K = 64 mỗi ví tâm), ước lượng số lần gọi API và thời gian | `reports/view3/v00_neighbors_estimate.csv` |
| 2 | Thu lịch sử đối tác (ưu tiên bộ B, kịch bản `temporal_default`) | `data/raw/view3_neighbors/`, manifest |
| 3 | Dựng đồ thị mức B, thống kê số đối tác, số cạnh giữa đối tác, tỷ lệ hub theo bộ và nhãn | `v01_build_graphs.py`, `reports/view3/v01_*.csv` |
| 4 | Encoder 3 kênh + test | `encoder.py`, `test_view3_graph.py` |
| 5 | Chạy View 3 riêng (so với baseline chỉ đếm số đối tác) | `reports/view3/v02_*.csv` |
| 6 | **Sau khi Task 4 xong:** nâng `src/fusion/` hỗ trợ PyG Batch, kiểm tra hồi quy Fusion 12, rồi chạy đủ 7 tổ hợp RQ3 và ablation mức A | `reports/fusion/` |

---

## Tài liệu tham khảo

[1] J. Xu, C. Xu, R. Zhang, F. Diao, and Z. Xiong, "TGAT-MPGCN: Multi-graph attention message passing for direction-aware phishing detection in Ethereum," *Blockchain: Research and Applications*, art. 100419, 2025, doi: 10.1016/j.bcra.2025.100419.  
[2] J. Wu *et al.*, "Who are the phishers? Phishing scam detection on Ethereum via network embedding," *IEEE Trans. Systems, Man, and Cybernetics: Systems*, 2020.  
[3] M. Ghosh, R. Halder, and J. Chandra, systematic review on Ethereum phishing detection, *Blockchain: Research and Applications*, art. 100424, 2025, doi: 10.1016/j.bcra.2025.100424.  
[4] L. Wang *et al.*, "PDHG," *Expert Systems with Applications*, vol. 298, art. 129919, 2026, doi: 10.1016/j.eswa.2025.129919.  
[5] M. Ye *et al.*, "GraphSeqGuard: Detecting Ethereum phishing scams via temporally evolving graph sequences," *Knowledge-Based Systems*, vol. 332, art. 114895, 2025, doi: 10.1016/j.knosys.2025.114895.  
[6] M. Ghosh, S. Srivastava, A. Upadhyaya, R. Halder, and J. Chandra, "CATALOG: Exploiting joint temporal dependencies for enhanced phishing detection on Ethereum," in *Proc. ACM Web Conf. (WWW)*, 2025, doi: 10.1145/3696410.3714903.  
[7] M. Ye *et al.*, "MVHGF," *Applied Soft Computing*, vol. 196, art. 115071, 2026, doi: 10.1016/j.asoc.2026.115071.  
[8] P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, and Y. Bengio, "Graph attention networks," in *Proc. ICLR*, 2018.  
[9] W. Hu *et al.*, "Strategies for pre-training graph neural networks," in *Proc. ICLR*, 2020.

*Ghi chú:* tiêu đề đầy đủ của [3], [4], [7] cần lấy theo danh mục tài liệu tham khảo của đề cương; mô tả TGAT-MPGCN dựa trên ghi chú đọc bài, nên đối chiếu lại với bản PDF trước khi đưa vào khóa luận.

## Thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| Ego-graph 1-hop | Đồ thị gồm ví tâm và các ví giao dịch trực tiếp với nó |
| Đồ thị hình sao | Ego-graph chỉ có cạnh tâm–đối tác, không có cạnh giữa các đối tác (mức A) |
| Mức B | Ego-graph 1-hop có đặc trưng lịch sử riêng của đối tác trước t\* và cạnh giữa các đối tác |
| `endblock` | Tham số Etherscan giới hạn chỉ lấy giao dịch đến một block |
| `truncated` | Cờ cho biết lịch sử đối tác bị cắt do chạm giới hạn thu thập |
| Phân loại cả đồ thị | Mỗi ví có một đồ thị riêng; mô hình gán nhãn cho cả đồ thị |
| Transductive | Học đồng thời mọi nút của một đồ thị cố định; khó áp cho nút mới |
| GAT / GINE | GNN dùng attention giữa các nút / GNN dạng GIN có đặc trưng cạnh |
| Max pooling | Lấy giá trị lớn nhất trên các nút để ra vector cho cả đồ thị |
| Hub | Ví có số giao dịch cực lớn (sàn, router) |
| `has_v3` | Cờ cho biết ví có đồ thị hợp lệ |
| h₃ | Biểu diễn 64 chiều của View 3 |
