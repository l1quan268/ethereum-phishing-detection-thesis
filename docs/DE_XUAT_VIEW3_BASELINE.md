# Đề xuất View 3 — baseline đồ thị để chạy

**Mục tiêu:** chọn một baseline View 3 chạy được ngay trên benchmark hiện có. Baseline phải cho ra `h3 ∈ R^64` cắm vào
ô `View3GraphEncoder` của Fusion, theo cùng giao thức với View 1 và View 2.

---

## 1. Chọn gì

### ✅ Baseline chính: **GAT 1-hop có thuộc tính cạnh trên ego-graph** (gọi tắt `View3-GAT`)

- Mỗi tài khoản → một **ego-graph 1-hop**: nút trung tâm (tài khoản) + các đối tác trực tiếp trước `t*`.
  Mỗi cặp (tài khoản, đối tác) gộp thành **một cạnh** có thuộc tính.
- 2 lớp attention: đối tác → trung tâm (chọn đối tác quan trọng), rồi gom thành `h3` (64 chiều, có LayerNorm giống h2).

### Đối chứng phụ (nếu còn thời gian): **GCN** (cùng đồ thị, cùng đặc trưng, trọng số láng giềng bằng nhau)

### Vì sao chọn GAT

1. **Đúng thiết kế đã đăng ký:** `RESEARCH_DESIGN_VI.md` mục 2.6 ghi "ego-graph 1-hop, nút đối tác không mang nhãn hay
   định danh" và encoder là "MLP, GRU, **GAT**". `docs/three_views_spec.md` cũng định nghĩa View 3 là ego-graph 1-hop.
2. **Hợp bài toán phishing:** GCN cho mọi láng giềng trọng số như nhau. Trong khi đó chỉ vài đối tác của một tài khoản
   liên quan tới giao dịch lừa đảo. GAT học trọng số riêng cho từng láng giềng [Kanezashi et al., 2022].
3. **Thuộc tính cạnh là thông tin chính:** họ mô hình phổ biến cho tài khoản Ethereum (Ethident / HGATE) ghép đặc trưng
   láng giềng với đặc trưng tương tác `[x_j ‖ e_ij]` rồi dùng attention cấp nút [Zhou et al., 2022]. Ở đây đối tác không có
   đặc trưng riêng, nên thông tin nằm gần hết ở cạnh → GAT có cạnh là lựa chọn tự nhiên.
4. **Không rò rỉ thời gian, không transductive:** mỗi mẫu là một đồ thị riêng (bài toán phân loại đồ thị, như PDGNN
   [Li et al., 2022]). Không dựng đồ thị toàn cục nối train với test → giữ đúng temporal split và PU mask.
   Các cách kiểu Trans2Vec / GCN trên đồ thị toàn mạng [Wu et al., 2020; Chen et al., 2020] cần đồ thị toàn cục
   nên không hợp giao thức này.
5. **Chạy được bằng PyTorch thuần:** ego-graph 1-hop là hình sao, nên chỉ cần tensor đệm `[B, K, F]` + mask.
   Không cần cài `torch_geometric`. Cách tổ chức giống View 2 (chuỗi đệm + mask).

### Giới hạn cần nói thẳng (để viết vào luận văn)

- **Dữ liệu chỉ có sự kiện của chính tài khoản**, không có giao dịch giữa các đối tác với nhau. Vì vậy ego-graph là
  **hình sao**: không có cạnh đối tác–đối tác, không có 2-hop. GNN trên hình sao thực chất là "attention có cấu trúc
  trên tập đối tác". Nó khác View 2 ở chỗ **gộp theo đối tác thay vì theo thứ tự thời gian**.
- **Đồ thị rất nhỏ** (Set A, từ `cp_n_total` của View 1): trung vị **4 đối tác**/tài khoản, 35,8% có ≤ 2
  đối tác, chỉ 6,1% có > 100. Đóng góp của View 3 trong RQ3 có thể nhỏ. Đó là kết quả hợp lệ, không phải lỗi.
- Muốn có 2-hop thật thì phải thu thêm giao dịch của đối tác (tốn API, và phải cắt theo `t*` của từng mẫu). Không
  đề xuất cho giai đoạn này.

---

## 2. Dựng ego-graph (`v01_build_graphs.py`)

**Nguồn:** `src.benchmark.dataset_loader.load_benchmark(set)`. Loader đã cắt sự kiện `< t*` của từng mẫu, bỏ giao dịch
profit-sharing ở Set B, và không trả cột nhãn. Dùng **cùng loader** với View 1 / View 2.

**Đối tác:** với mỗi sự kiện của tài khoản `a`, đối tác = đầu kia (`to_address` nếu `a` gửi, `from_address` nếu `a` nhận).
Bỏ tự gửi cho mình (`a → a`). Token transfer: đối tác là ví đầu kia; giữ cờ "có token".
**Không dùng địa chỉ đối tác làm đặc trưng** (chỉ dùng để gộp), đúng quy tắc của loader.

**Thuộc tính mỗi cạnh (đối tác j của tài khoản a), tính chỉ từ sự kiện của a trước t*:**

| Nhóm | Đặc trưng |
|---|---|
| Số lượng | `log1p(n_in)`, `log1p(n_out)`, `log1p(n_total)` |
| Giá trị | `log1p(eth_in)`, `log1p(eth_out)`, `log1p(mean_eth)` (normal + internal, `is_error = 0`) |
| Loại | tỷ lệ normal / internal / token; `has_token`; tỷ lệ có `method_id` (gọi hợp đồng); tỷ lệ lỗi |
| Thời gian | `log1p(giờ từ lần đầu đến t*)`, `log1p(giờ từ lần cuối đến t*)`, `log1p(khoảng thời gian hoạt động)` |
| Vai trò | `is_first_cp` (đối tác của sự kiện đầu tiên), thứ hạng theo `n_total` (chuẩn hóa về [0, 1]) |

**Nút trung tâm:** **không** dùng 55 đặc trưng View 1. Nếu dùng, View 3 đơn sẽ chứa luôn thông tin View 1, và RQ3
(`1` vs `13`, `3` vs `13`) không còn tách được đóng góp. Trung tâm = vector học được + `log1p(số đối tác)`.
Việc dùng đặc trưng View 1 làm nút trung tâm (như `three_views_spec.md` gợi ý) để làm **phân tích độ nhạy**.

**Giới hạn K = 100 đối tác/tài khoản** (đúng `three_views_spec.md`; phủ ~94% tài khoản Set A nguyên vẹn).
Quá 100 thì giữ 100 đối tác có `n_total` lớn nhất (hòa → gần `t*` hơn). Lưu `n_cp_raw` để báo cáo.

**Chuẩn hóa:** z-score từng cột, **fit chỉ trên Train của split đang dùng** (giống View 1 / View 2). Vì vậy giống
View 2, mỗi file split cần build riêng: `data/processed/view3/<split>/set_X/`.

**Đầu ra:**
```
data/processed/view3/<split>/set_X/view3_graphs.npz
    nbr_x    float32 [N, K, F]    thuoc tinh canh (da chuan hoa)
    nbr_mask uint8   [N, K]       1 = doi tac that
    center   float32 [N, 1]       log1p(so doi tac)
    sample_id str    [N]
data/processed/view3/<split>/set_X/view3_index.csv   sample_id, split, n_cp_raw, n_cp_kept
data/processed/view3/<split>/set_X/view3_spec.json   ten cot, K, tham so chuan hoa (fit tren Train)
```

---

## 3. Encoder (`encoder.py`) — cắm thẳng vào Fusion

```python
class View3GraphEncoder(nn.Module):
    """Ego-graph hinh sao: GAT co thuoc tinh canh, 2 lop, -> h3 (B, 64) co LayerNorm (cung thang voi h2)."""

    def __init__(self, edge_dim: int, hidden_dim: int = 64, heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.nbr = nn.Sequential(nn.Linear(edge_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.center = nn.Linear(1, hidden_dim)                 # log1p(so doi tac) -> vector trung tam
        self.att = nn.ModuleList([nn.Linear(2 * hidden_dim, heads) for _ in range(2)])
        self.upd = nn.ModuleList([nn.Linear(2 * hidden_dim, hidden_dim) for _ in range(2)])
        self.heads = heads
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, nbr_x, nbr_mask, center):               # [B,K,F], [B,K], [B,1]
        h_n = self.nbr(nbr_x)                                  # [B,K,H]
        h_c = self.center(center)                              # [B,H]
        empty = nbr_mask.sum(1) == 0
        for att, upd in zip(self.att, self.upd):
            pair = torch.cat([h_c.unsqueeze(1).expand_as(h_n), h_n], -1)
            e = F.leaky_relu(att(pair), 0.2).masked_fill(nbr_mask.unsqueeze(-1) == 0, -1e9)
            a = torch.softmax(e, dim=1).masked_fill(empty.view(-1, 1, 1), 0.0)          # [B,K,heads]
            msg = (a.mean(-1, keepdim=True) * h_n).sum(1)                               # [B,H]
            h_c = F.relu(upd(torch.cat([h_c, msg], -1)))
        return self.norm(h_c)
```

Tài khoản không có đối tác (`empty`): `h3` chỉ lấy từ nút trung tâm. Trong Fusion đặt `has_v3 = n_cp_kept > 0`, để
attention fusion bỏ View 3 cho mẫu đó, **giống cơ chế `has_v2`** đang có.

---

## 4. Chạy View 3 đơn (`v02_train_gat.py`) — cùng giao thức

Giống View 1 `v02_train.py` / View 2 `v02_train_gru.py`. Có thể chép khung `v02_train.py` của View 1, thay phần model.

| Mục | Giá trị |
|---|---|
| Split / mask | file `splits/set_X/*.csv`; `make_pu_masks` trên đúng split |
| Loss | PN-count (mặc định), balanced (độ nhạy), nnPU `π_U = (1−c)π/(1−cπ)` + batch phân tầng L/U |
| Dừng sớm | PR-AUC Val, patience 20, tối đa 200 |
| Ngưỡng | `t_val` = Macro-F1 Val (hòa → 0.5) + ngưỡng 0.5 |
| Siêu tham số | cố định (hidden 64, heads 4, dropout 0.2, AdamW lr 1e-3, wd 1e-4, batch 256); chọn trên Val nếu chạy lưới nhỏ |
| Đầu ra | `reports/view3/v02_<X>[_random].csv`, cột giống `reports/view1` / `reports/fusion` (`view_combination = "3"`) |

---

## 5. Nối vào Fusion (sửa nhỏ, khi View 3 xong)

Hiện `src/fusion` coi View 3 là vector `x3` tính sẵn (`--v3-npz`, khóa `x3`, `sample_id`) và đi qua một MLP giữ chỗ.
Để train end-to-end:

1. `dataset.py`: `MultiViewDataset` nhận `v3_data = {nbr_x, nbr_mask, center}` + `v3_index`, căn theo `sample_id`
   giống `v2_data`; collate cắt `K` theo đối tác dài nhất trong batch (giống cắt `L` ở View 2); `has_v3 = nbr_mask.sum > 0`.
2. `encoders.py`: `from src.view3_graph.encoder import View3GraphEncoder` (giống View 1 / View 2).
3. `model.py`: `h3 = self.v3_encoder(batch["v3_nbr_x"], batch["v3_nbr_mask"], batch["v3_center"])`.
4. `train_fusion.py`: `--v3-dir data/processed/view3/<split>/set_X` thay `--v3-npz`.

Muốn chạy RQ3 trước khi end-to-end xong: dùng tạm `h3` **in-sample** từ View 3 đơn (lưu `--save-emb`) qua `--v3-npz`,
và ghi rõ hạn chế (giống phương án phụ H3-b).

---

## 6. Thứ tự làm đề xuất

1. `v01_build_graphs.py` cho Set A, `temporal_default` → kiểm tra phân bố `n_cp_kept`, không có `sample_id` thiếu.
2. `v02_train_gat.py --quick` trên Set A → so PR-AUC với XGB / MLP View 1 và GRU View 2 (c = 1).
3. Build cho các split còn lại (random_seed0/1/2, các cut) và Set B, C.
4. Nối vào Fusion (mục 5) → chạy đủ 7 tổ hợp RQ3.
5. (Tùy chọn) GCN cùng đồ thị; nút trung tâm dùng đặc trưng View 1 làm độ nhạy.

---

## Tài liệu tham khảo

- H. Kanezashi, T. Suzumura, X. Liu, T. Hirofuchi, *Ethereum Fraud Detection with Heterogeneous Graph Neural Networks*, 2022. https://arxiv.org/abs/2203.12363
- J. Zhou, C. Hu, J. Chi, J. Wu, M. Shen, Q. Xuan, *Behavior-aware Account De-anonymization on Ethereum Interaction Graph* (Ethident / HGATE), IEEE TIFS 17, 2022. https://arxiv.org/abs/2203.09360
- P. Li, Y. Xie, X. Xu, J. Zhou, Q. Xuan, *Phishing Fraud Detection on Ethereum using Graph Neural Network* (PDGNN), 2022. https://arxiv.org/abs/2204.08194
- L. Chen et al., *Phishing Scams Detection in Ethereum Transaction Network*, ACM TOIT 21(1), 2020 (GCN + autoencoder).
- J. Wu et al., *Who are the phishers? Phishing scam detection on Ethereum via network embedding* (Trans2Vec), IEEE TSMC, 2020.
- P. Veličković et al., *Graph Attention Networks*, ICLR 2018.
