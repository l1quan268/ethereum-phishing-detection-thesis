<!-- File: src/view3_egograph/README.md -->
# View 3: ego-graph 1-hop (mức B)

> **Thiết kế:** `docs/VIEW3_BASELINE_VI.md` (baseline TGAT-MPGCN, 1-hop, mức B).
> **Đầu ra cho fusion:** h₃ ∈ ℝ⁶⁴ qua `LayerNorm(64)`, cùng giao kèo `[B, 64]` với View 1 và View 2.
> **Tên thư mục:** `src/view3_egograph` (gạch dưới). Tên có dấu gạch ngang (`view3-egograph`) không import được bằng `python -m src.view3-egograph...`.

---

## 1. Pipeline

```text
load_benchmark(A,B,C) ─► v00_list_neighbors ─► v00_collect_neighbors ─► v01_build_graphs ─► v02_train_gat
 (events < t*,            tập đối tác (K/ví)    lịch sử đối tác             đồ thị 1-hop        View 3 riêng (tổ hợp 3)
  bộ B đã bỏ PS)          + ước lượng API        (chạy 1 lần, tiếp tục được)  (1 lần / bộ)        + embedding (tùy chọn)
```

| Bước | File | Chạy bao nhiêu lần |
|---|---|---|
| Liệt kê đối tác | `v00_list_neighbors.py` | 1 lần cho cả 3 bộ |
| Thu lịch sử đối tác | `v00_collect_neighbors.py` | 1 lần cho cả benchmark; chạy lại sẽ bỏ qua địa chỉ đã thu |
| Dựng đồ thị | `v01_build_graphs.py` | 1 lần mỗi bộ (không phụ thuộc cách chia) |
| Huấn luyện View 3 riêng | `v02_train_gat.py` | Mỗi kịch bản / mức c / seed |

## 2. Các thành phần

| File | Nội dung |
|---|---|
| `common.py` | Định nghĩa đối tác, `select_top_k` (dùng chung cho bước liệt kê và bước dựng đồ thị), đặc trưng cạnh và nút, `build_graph`, `pack_graphs`. Không phụ thuộc API hay file của repo |
| `neighbor_store.py` | Đọc/ghi lịch sử đối tác (`data/raw/view3_neighbors/`), chọn chunk phù hợp với t\* |
| `v00_list_neighbors.py` | Tập đối tác duy nhất sau khi áp K, danh sách t\* của từng đối tác, ước lượng số lần gọi API |
| `v00_collect_neighbors.py` | Thu lịch sử đối tác qua Etherscan (dùng lại `src/view2/etherscan_client.py`) |
| `v01_build_graphs.py` | Dựng đồ thị cho mọi ví tâm, lưu `view3_graphs.npz` + `view3_index.csv`, báo cáo thống kê |
| `dataset.py` | `View3GraphStore` (nạp, chuẩn hóa fit trên Train), `View3Dataset`, `view3_collate_fn` |
| `encoder.py` | `View3GraphEncoder` (3 kênh, attention có đặc trưng cạnh, gộp max), `View3Classifier` |
| `v02_train_gat.py` | Chạy View 3 riêng theo giao thức chung với `src/fusion/` |

## 3. Định nghĩa

- **Ví tâm:** ví cần phân loại (một `sample_id`).
- **Đối tác:** địa chỉ ở đầu bên kia của giao dịch có ví tâm tham gia, trước t\*. Bỏ: tự gửi cho chính mình, địa chỉ `0x000…000`, loại giao dịch khác normal / internal / ERC-20. Hợp đồng token không tính là đối tác.
- **Chọn K đối tác** (mặc định K = 64): giao dịch gần t\* nhất trước; hòa thì nhiều giao dịch hơn; hòa nữa thì theo địa chỉ (chỉ để kết quả ổn định).
- **Đồ thị:** nút 0 là ví tâm, nút 1..n là đối tác.

| Kênh | Cạnh |
|---|---|
| 0 (gửi) | Ví tâm → đối tác |
| 1 (nhận) | Đối tác → ví tâm |
| 2 (tất cả) | Mọi cạnh tâm–đối tác + cạnh giữa các đối tác (chỉ mức B) |

## 4. Đặc trưng

**Cạnh (12):** `log_eth`, `log_tok`, `log_cnt`, `log_h_last`, `log_h_first` (giờ tới t\*, log), `dir_out`, `dir_in`, `src_normal`, `src_internal`, `src_erc20`, `err_rate`, `is_nn` (cạnh giữa hai đối tác). Encoder thêm cột `rev` khi dựng cạnh hai chiều.

**Nút (14):** `is_center`, `has_history`, `log_age_days`, `log_n_tx`, `log_deg_in`, `log_deg_out`, `log_val_in_eth`, `log_val_out_eth`, `share_erc20`, `share_internal`, `log_active_days`, `err_rate`, `is_contract`, `truncated`. Bản chính đặt `truncated` và 6 cột độ phổ biến về 0 khi nạp, còn 7 cột có giá trị (xem mục dưới). Nút tâm chỉ có `is_center = 1` (không dùng đặc trưng View 1).

**Chuẩn hóa:** các cột liên tục được chuẩn hóa bằng trung bình / độ lệch chuẩn **chỉ trên Train của từng file chia** (`View3GraphStore.fit_scaler`); cột nhị phân và tỷ lệ giữ nguyên.

### Đặc trưng `truncated` bị bỏ khi nạp dữ liệu

`View3GraphStore` (mặc định `drop_truncated=True`) đặt cột `truncated` (chỉ số `TRUNCATED_COL = NODE_FEATS.index("truncated")`, tức 13) về 0 ngay khi nạp, trên bản sao trong bộ nhớ. File `view3_graphs.npz` không bị sửa, không cần dựng lại đồ thị hay thu lại dữ liệu. Có hai lý do:

1. **Rò rỉ tương lai.** Cờ được gán một lần cho mỗi đối tác, theo lịch sử tính đến t\* **lớn nhất** trong các ví tâm có chung đối tác đó (`v00_collect_neighbors.collect_one`, `neighbor_store.meta`). Sau đó cờ được dùng cho mọi ví tâm, kể cả ví có t\* sớm hơn, nên vi phạm nguyên tắc point-in-time.
2. **Đường tắt phụ thuộc cách thu dữ liệu.** Cờ = 1 nghĩa là "có hơn `--max-records` bản ghi", một ngưỡng tự đặt lúc thu. Tỷ lệ đối tác bị cắt trung bình của BE khoảng 0,76–0,80, của P khoảng 0,33–0,45, nên mô hình có thể học ngưỡng thu thập thay vì hành vi.

Nếu chỉ bỏ `truncated` (biến thể `--keep-popularity`), đặc trưng nút gồm 13 cột có giá trị và 1 cột hằng 0. Kích thước `x` vẫn là 14 (`NODE_DIM`). Cột `truncated` là nhị phân nên không bị chuẩn hóa; cột toàn 0 vẫn là 0.

Chạy ablation giữ `truncated`:
- View 3 riêng: `python -m src.view3_egograph.v02_train_gat ... --keep-truncated`. `feature_config` thành `B_k64_trunc`, file kết quả `reports/view3/v02_B_k64_trunc_<X>_<cutoff>.csv`, dự đoán ở `preds/<cutoff>_trunc/`.
- Fusion: `python -m src.fusion.train_fusion ... --v3-keep-truncated`. Kết quả ghi vào `fusion_<X>_<cutoff>_v3trunc.csv` và `<out-dir>/set_<X>/<cutoff>_v3trunc/`. Cờ chỉ có tác dụng với đường `--v3-graphs` / `--v3-tag`, không ảnh hưởng `--v3-npz`.
- Mỗi dòng kết quả có cột `v3_drop_truncated` (True/False; để trống khi combo không có View 3). `src.analysis` đưa cột này vào khóa và `_primary_mask` loại các lần chạy `v3_drop_truncated = False`.

### Nhóm "độ phổ biến của đối tác" bị bỏ khi nạp dữ liệu (bản chính)

`View3GraphStore` (mặc định `drop_popularity=True`) đặt 6 cột `POPULARITY_FEATS` = `log_n_tx`, `log_deg_in`, `log_deg_out`, `log_val_in_eth`, `log_val_out_eth`, `log_active_days` (chỉ số `POPULARITY_COLS` = 3, 4, 5, 6, 7, 10, lấy theo tên từ `NODE_FEATS`) về 0 ngay khi nạp, trên bản sao trong bộ nhớ. File `view3_graphs.npz` không bị sửa.

Lý do: các cột này đo mức "nổi tiếng" của đối tác (sàn, router, hợp đồng phổ biến). Chỉ riêng việc đếm số đối tác dùng chung giữa các ví đã đạt PR-AUC khoảng 0,91–0,92 trên Test (A 0,917; B 0,912; C 0,922), và trong Fusion 123 trọng số attention dồn gần hết cho View 3 (α_v3 ≈ 0,99). Nghĩa là View 3 có thể đang nhận dạng "ví này chạm vào những đối tác nào" thay vì hành vi giao dịch. Bỏ nhóm này buộc mô hình dựa vào cấu trúc cạnh và hành vi.

Sau khi bỏ cả `truncated` lẫn nhóm độ phổ biến, đặc trưng nút đưa vào mô hình gồm **7 cột có giá trị** (`is_center`, `has_history`, `log_age_days`, `share_erc20`, `share_internal`, `err_rate`, `is_contract`) **và 7 cột hằng 0**. Kích thước `x` vẫn là 14. Các cột liên tục bị đặt về 0 có độ lệch chuẩn trên Train < 1e-6 nên `fit_scaler` đặt sd = 1, giá trị sau chuẩn hóa vẫn là 0 (không NaN). Đặc trưng cạnh (12 cột) giữ nguyên.

Chạy biến thể giữ nhóm độ phổ biến (ablation):
- View 3 riêng: `python -m src.view3_egograph.v02_train_gat ... --keep-popularity`. `feature_config` thành `B_k64_v3pop` (kết hợp với `--keep-truncated` thành `B_k64_trunc_v3pop`), dự đoán ở `preds/<cutoff>_v3pop/`.
- Fusion: `python -m src.fusion.train_fusion ... --v3-keep-popularity`. Kết quả ghi vào `fusion_<X>_<cutoff>_v3pop.csv` và `<out-dir>/set_<X>/<cutoff>_v3pop/`. Dùng với `--v3-npz` thì cờ bị bỏ qua và có cảnh báo.
- Ma trận: `python scripts/run_experiments.py ... --v3-keep-popularity` chỉ chạy các combo có View 3, file kết quả có hậu tố `_v3pop`.
- Mỗi dòng kết quả, dự đoán và `run_log` có cột `v3_drop_popularity` (True/False; để trống khi combo không có View 3). Cột này nằm trong khóa (`RUN_KEY`, `KEY_COLUMNS`, `merge_run_reports.KEY`), nên hai lần chạy chỉ khác cờ này là hai lần chạy khác nhau. `_primary_mask` loại các dòng `v3_drop_popularity = False`. Kết quả cũ chưa có cột này không khớp khóa bản chính và sẽ được chạy lại.

## 5. Quy tắc chống rò rỉ (đã cài trong code)

1. Giao dịch của ví tâm đến từ `load_benchmark` (đã cắt t\*, bộ B đã bỏ PS).
2. Lịch sử đối tác chỉ lấy phần **ts < t\* của ví tâm**, và **bỏ mọi giao dịch có ví tâm tham gia**. Nhờ vậy giao dịch PS của ví tâm (nằm trong lịch sử của đối tác nhận PS) không lọt vào bộ B qua đường đối tác.
3. Cạnh giữa các đối tác: hai đầu đều thuộc tập đối tác, ts < t\*, không có ví tâm; khử trùng giao dịch xuất hiện trong lịch sử của cả hai đầu.
4. `is_contract` chỉ bằng 1 nếu hợp đồng được tạo trước t\* (khi API trả thời điểm tạo).
5. Không dùng địa chỉ, nhãn, hay số lần đối tác xuất hiện trong benchmark làm đặc trưng.

## 6. Thu lịch sử đối tác (`v00_collect_neighbors.py`)

- Chunk đầu: `sort=desc`, `endblock` = block ngay trước t\* lớn nhất, tối đa `--max-records` (10.000) bản ghi mỗi loại (txlist, txlistinternal, tokentx). Như vậy giữ được giao dịch gần t\* nhất.
- Chạm giới hạn → `truncated = 1`; gọi thêm `sort=asc, offset=1` để lấy thời điểm giao dịch đầu tiên thật; các t\* sớm hơn vùng đã phủ được nhóm theo tháng và gọi thêm chunk (tối đa `--max-chunks`).
- `getcontractcreation` (5 địa chỉ/lần) để đánh dấu hợp đồng.
- Lưu `data/raw/view3_neighbors/<aa>/<addr>.parquet` + `manifest.csv`. Chạy lại sẽ bỏ qua địa chỉ có `status = ok`.
- Không giữ cache JSON của lịch sử (tránh hàng trăm nghìn file lớn); thêm `--keep-json-cache` nếu muốn giữ.
- **Chưa kiểm chứng trong phiên viết code:** giới hạn 10.000 bản ghi mỗi lần và trường `timestamp` trong kết quả `getcontractcreation`. Kiểm tra tài liệu Etherscan trước khi chạy thật.

## 7. Lệnh chạy

```powershell
# 0) Kiem thu (khong goi API)
python -m pytest -q tests/test_view3_egograph.py                                   # 12 passed

# 1) Liet ke doi tac + uoc luong (dat --rate theo goi API cua ban)
python -m scripts.run --name view3_list_neighbors --outputs reports/view3/v00_neighbors_estimate_k64.csv -- src.view3_egograph.v00_list_neighbors --sets A,B,C --k 64 --rate 4

# 2) Thu lich su doi tac: chay thu 50 dia chi truoc, kiem tra manifest, roi chay toan bo
python -m src.view3_egograph.v00_collect_neighbors --neighbors data/interim/view3/neighbors_k64.csv --rate 4 --limit 50
python -m src.view3_egograph.v00_collect_neighbors --neighbors data/interim/view3/neighbors_k64.csv --rate 4

# 3) Dung do thi (muc B chinh; muc A de ablation)
foreach ($s in "A","B","C") { python -m scripts.run --name "view3_graphs_$s" --outputs "reports/view3/v01_B_k64_$s.csv" -- src.view3_egograph.v01_build_graphs --set $s --level B --k 64 }
python -m src.view3_egograph.v01_build_graphs --set B --level A --k 64

# 4) Do toc do (3 epoch) roi chay View 3 rieng
python -m src.view3_egograph.v02_train_gat --set A --split-file data/processed/splits/set_A/temporal_default.csv --label-rates 1.0 --seeds 0 --losses pn --fixed-epochs 3
python -m scripts.run --name view3_gat_A --outputs reports/view3/v02_B_k64_A_temporal_default.csv -- src.view3_egograph.v02_train_gat --set A --split-file data/processed/splits/set_A/temporal_default.csv
```

## 8. Đầu ra

| Đường dẫn | Nội dung | Commit? |
|---|---|---|
| `data/interim/view3/neighbors_k64.csv` | Đối tác cần thu, số ví tâm, danh sách t\* | Không |
| `data/raw/view3_neighbors/` | Lịch sử đối tác + `manifest.csv` | Không |
| `data/processed/view3/<level>_k<K>/set_<X>/view3_graphs.npz` | Đồ thị đã đóng gói (mảng phẳng + con trỏ) | Không |
| `.../view3_index.csv` | `sample_id`, split gốc, số đối tác, số cạnh giữa đối tác, số đối tác bị cắt / thiếu lịch sử | Không |
| `.../preds/<cutoff>/predictions.csv` | Điểm của mọi ví, mọi lần chạy | Không |
| `.../preds/<cutoff>/emb_c*_s*_*.npz` | `sample_id`, `x3`, `has_v3` (tùy chọn `--save-emb`) | Không |
| `reports/view3/v00_neighbors_estimate_k64.csv` | Ước lượng số đối tác và số lần gọi API | Có |
| `reports/view3/v01_<level>_k<K>_<X>.csv` | Thống kê đồ thị theo split và nhãn | Có |
| `reports/view3/v02_<level>_k<K>_<X>_<cutoff>.csv` | Mỗi dòng một lần chạy (gộp theo khóa, chạy lại không đè) | Có |

## 9. Ghép vào fusion (sau Task 4)

Hiện `src/fusion/` nhận View 3 dạng vector phẳng (`--v3-npz`). Thứ tự:
1. Xong Task 4 (Fusion 12) để có mốc chuẩn.
2. `src/fusion/dataset.py`: thêm `View3GraphStore` vào `MultiViewDataset`, gọi `collate_graphs` trong `fusion_collate_fn` (các khóa `v3_*`, `has_v3`).
3. `src/fusion/encoders.py`: thay slot `View3GraphEncoder` bằng `src.view3_egograph.encoder.View3GraphEncoder` (nhận `batch`, trả `[B, 64]`).
4. Chạy lại Fusion 12 để kiểm tra kết quả không đổi, rồi mới chạy các tổ hợp có View 3.

**Dùng tạm trước khi ghép:** `v02_train_gat.py --save-emb` xuất `emb_*.npz` khớp với `--v3-npz` của `train_fusion.py`. Đây là embedding **đóng băng và in-sample ở Train**, chỉ dùng để thử đường ống, không dùng cho kết quả chính.

## 10. Thời gian

- Đo trên dữ liệu giả lập (3.300 đồ thị, phân phối số đối tác giống bộ A, CPU 8 luồng của môi trường viết code): khoảng **7 giây/epoch** huấn luyện cho View 3 riêng. Máy của bạn có thể khác; đo lại bằng lệnh `--fixed-epochs 3` ở mục 7.
- Thu lịch sử đối tác chiếm thời gian lớn nhất và chỉ làm một lần (xem ước lượng của bước 1).

## 11. Kiểm thử (`tests/test_view3_egograph.py`)

| Test | Kiểm tra |
|---|---|
| `test_center_rows_and_topk` | Bỏ tự gửi, địa chỉ 0x0, loại khác; chiều; giá trị token; K ổn định |
| `test_neighbor_features_cut_and_exclude_center` | Cắt theo t\*, bỏ giao dịch có ví tâm, `first_ts` thật, cờ `truncated` |
| `test_neighbor_edges_dedup_and_rules` | Khử trùng, bỏ sau t\* và có ví tâm |
| `test_build_graph_levels_and_channels` | Số cạnh mỗi kênh, mức A không có lịch sử / cạnh giữa đối tác, ví không có đối tác, K |
| `test_store_dataset_encoder` | Chuẩn hóa, collate, `has_v3`, đầu ra `[B, 64]`, gradient |
| `test_encoder_invariant_to_neighbor_order` | Đổi thứ tự đối tác không đổi h₃ |
| `test_collect_not_truncated` / `..._truncated_...` | `sort=desc`, `endblock`, chunk bổ sung, `first_ts` |
| `test_neighbor_store_chunk_selection` | Chọn chunk đúng theo t\* |
| `test_list_neighbors_and_build_set` | Liệt kê đối tác và dựng đồ thị từ benchmark giả lập |
| `test_run_one_smoke` | Huấn luyện PN và nnPU chạy hết vòng |

## 12. Hạn chế đã biết

- Đối tác bị cắt (`truncated`) chỉ có đặc trưng đếm là cận dưới.
- Phần lớn ví có rất ít đối tác (trung vị 4 ở bộ A), nên View 3 ít thông tin với nhóm này; báo cáo theo nhóm số đối tác.
- Cạnh tâm–đối tác dùng chung giao dịch với View 2; phần đóng góp riêng của View 3 được tách bằng ablation mức A.
