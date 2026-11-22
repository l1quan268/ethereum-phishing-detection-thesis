<!-- File: docs/RESEARCH_DESIGN_VI.md -->
# Thiết Kế Nghiên Cứu: Câu Hỏi, Hình Thức Hóa, Thí Nghiệm, Kiến Trúc

> **Cập nhật:** 22/11/2026. **Trạng thái:** thiết kế đã chốt (mục 1). Pipeline trong repo mới tới S07; các bước S08–S13 và baseline là **kế hoạch**, chưa có kết quả.

---

## 1. Các quyết định đã chốt

| Hạng mục | Quyết định |
|---|---|
| Bộ dữ liệu | Làm cả 3 bộ **A** (Δ = 1 ngày), **B** (A, xóa giao dịch chia lợi nhuận), **C** (Δ = 0, ví có lịch sử) |
| Chia thời gian | Theo tháng của t\*: train < T1 = 01/04/2024 ≤ val < T2 = 01/10/2024 ≤ test; dùng chung cho A, B, C |
| Lấy mẫu U | Trước mắt dùng **một phương pháp**: rút giao dịch ngẫu nhiên qua Etherscan trong cửa sổ [t\*_P − 24 giờ, t\*_P) (S09). k = 2 cho lần chạy đầu |
| Ví hoạt động cực nhiều | Loại ví có ≥ 9.000 giao dịch thường trước t\*, áp dụng như nhau cho P và U (S10, S11) |

### 1.1. Temporal split (Setting A, positives only)

| Split | Period (by month of t\*) | # Phishing accounts (P) |
|---|---|---:|
| Train | up to end of Mar 2024 | 3,169 |
| Validation | Apr 2024 – Sep 2024 | 1,784 |
| Test | Oct 2024 – Apr 2025 | 1,188 |
| **Total** | | **6,141** |

*Unlabeled accounts (U) inherit t\* from their matched P and are assigned to the same split.*

---

## 2. Hình thức hóa bài toán

### 2.1. Dữ liệu giao dịch

- $\mathcal{A}$: tập địa chỉ ví người dùng (EOA) trên Ethereum.
- Mỗi **sự kiện** là bộ $e = (h, \tau, a_{\text{from}}, a_{\text{to}}, v, \kappa, m)$ gồm: mã giao dịch $h$, thời điểm $\tau$, địa chỉ gửi/nhận, giá trị $v$, loại $\kappa \in \{\text{normal}, \text{internal}, \text{erc20}\}$, mã hàm $m$.
- **Lịch sử của ví $a$ trước thời điểm $t$:**
$$\mathcal{H}_a(t) = \{\, e : a \in \{a_{\text{from}}, a_{\text{to}}\},\ \tau(e) < t \,\}.$$
- $\text{first\_seen}(a) = \min_{e \in \mathcal{H}_a(\infty)} \tau(e)$.

### 2.2. Nhãn

- $y_a \in \{0, 1\}$: nhãn thật (1 = ví lừa đảo), **không quan sát được**.
- $s_a \in \{0, 1\}$: nhãn quan sát; $s_a = 1$ khi $a \in \mathcal{P}$ (6.141 ví DaaS). Giả định $s_a = 1 \Rightarrow y_a = 1$ (DaaS không có dương tính giả theo kiểm tra thủ công [1]).
- $\mathcal{T}_{\text{PS}}$: tập 87.077 giao dịch chia lợi nhuận.
- **Thời điểm có bằng chứng** của ví $a \in \mathcal{P}$:
$$\text{ev}(a) = \min\{\, \tau(e) : e \in \mathcal{H}_a(\infty),\ h(e) \in \mathcal{T}_{\text{PS}} \,\}.$$

### 2.3. Thời điểm đánh giá và ghép U

- **Ví P:** $t^*_a = \text{ev}(a) + \Delta$, với $\Delta = 1$ ngày (bộ A, B) hoặc $\Delta = 0$ (bộ C).
- **Ví U:** với mỗi $a \in \mathcal{P}$ và $j = 1..k$, rút $u_{a,j}$ từ phân phối $\mathcal{D}(t^*_a)$ = địa chỉ tham gia một giao dịch ngẫu nhiên trong $[t^*_a - 24\text{h},\ t^*_a)$, với điều kiện $u \notin \mathcal{P}$, là EOA, chưa được chọn. Gán $t^*_{u_{a,j}} = t^*_a$.
- **Mô hình nhãn (case-control):** $\mathcal{U}$ là mẫu từ phân phối biên
$$p_{\mathcal{U}}(x) = \pi\, p_+(x) + (1 - \pi)\, p_-(x),$$
với $\pi$ là tỷ lệ ví lừa đảo ẩn trong tổng thể ví được rút, **chưa biết**. Lưu ý: giả định SCAR (P có nhãn là mẫu ngẫu nhiên của mọi ví lừa đảo [2]) **không thỏa hoàn toàn**, vì nhãn DaaS lan từ tập hạt giống.

### 2.4. Bộ dữ liệu

Với phép biến đổi lịch sử $\rho$:
- bộ A, C: $\rho(\mathcal{H}) = \mathcal{H}$;
- bộ B: $\rho(\mathcal{H}) = \{e \in \mathcal{H} : h(e) \notin \mathcal{T}_{\text{PS}}\}$.

$$\mathcal{S} = \{\, (a,\ s_a,\ t^*_a,\ \rho(\mathcal{H}_a(t^*_a))) \,:\, a \in \mathcal{P} \cup \mathcal{U},\ |\rho(\mathcal{H}_a(t^*_a))| \ge 1,\ n_{\text{normal}}(a) < 9000 \,\}.$$

Mọi điều kiện áp dụng **giống nhau** cho P và U.

### 2.5. Chia theo thời gian

$$\text{split}(a) = \begin{cases} \text{train} & t^*_a < T_1 \\ \text{val} & T_1 \le t^*_a < T_2 \\ \text{test} & t^*_a \ge T_2 \end{cases}$$

Đối chứng (RQ1): $\text{split}_{\text{rand}}$ gán ngẫu nhiên, giữ nguyên kích thước ba tập và tỷ lệ nhãn.

### 2.6. Ba góc nhìn và mô hình

Từ cùng một $\mathcal{H}^\rho_a = \rho(\mathcal{H}_a(t^*_a))$:
- $x^{(1)}_a = \phi_1(\mathcal{H}^\rho_a, t^*_a) \in \mathbb{R}^{F_1}$: vector thống kê (S12);
- $x^{(2)}_a = \phi_2(\mathcal{H}^\rho_a) \in \mathbb{R}^{L \times F_2}$: $L = 256$ giao dịch gần $t^*_a$ nhất (S13);
- $x^{(3)}_a = \phi_3(\mathcal{H}^\rho_a) = (V_a, E_a)$: ego-graph 1-hop, nút đối tác không mang nhãn hay định danh.

Bộ mã hóa $h_i = f_i(x^{(i)}_a; \theta_i) \in \mathbb{R}^d$ (MLP, GRU, GAT). Hợp nhất bằng chú ý:
$$\alpha_i = \frac{\exp(q^\top \tanh(W h_i))}{\sum_{j} \exp(q^\top \tanh(W h_j))},\quad h = \sum_i \alpha_i h_i,\quad g(a) = w^\top h + b,\quad \hat p_a = \sigma(g(a)).$$

### 2.7. Hàm mục tiêu

Với hàm mất mát $\ell(z, y)$ (logistic: $\ell(z,y) = \log(1 + e^{-yz})$), $n_P$ mẫu P và $n_U$ mẫu U trong tập train:

- **PN** (coi U là âm):
$$\hat R_{\text{PN}}(g) = \frac{1}{n_P}\sum_{a \in \mathcal{P}} \ell(g(a), +1) + \frac{1}{n_U}\sum_{u \in \mathcal{U}} \ell(g(u), -1).$$
- **nnPU** [3]:
$$\hat R_{\text{nnPU}}(g) = \pi \hat R^+_P(g) + \max\{0,\ \hat R^-_U(g) - \pi \hat R^-_P(g)\},$$
với $\hat R^+_P = \frac{1}{n_P}\sum_P \ell(g, +1)$, $\hat R^-_P = \frac{1}{n_P}\sum_P \ell(g, -1)$, $\hat R^-_U = \frac{1}{n_U}\sum_U \ell(g, -1)$. Khi phần âm $< 0$, bước cập nhật đi theo $-\nabla(\hat R^-_U - \pi \hat R^-_P)$ (theo [3], với $\beta = 0$, $\gamma = 1$).

### 2.8. Mô phỏng thiếu nhãn (RQ2)

Với tỷ lệ giữ nhãn $c \in \{1; 0{,}5; 0{,}25\}$: chọn ngẫu nhiên $(1-c)$ số P của tập train, đặt $s_a = 0$ (chuyển vào U) **chỉ khi huấn luyện**. Tỷ lệ dương ẩn trong U train trở thành
$$\pi_c = \pi_0 + \frac{(1-c)\, n_P}{n_U + (1-c)\, n_P},$$
với $\pi_0$ là ước lượng cho phần lừa đảo ẩn sẵn có. Tập val và test giữ nguyên nhãn.

### 2.9. Thuật toán dựng dữ liệu

```text
Thuật toán 1 – Tập P và mốc thời gian (S02–S04)
  Vào: danh sách ví DaaS, T_PS
  1. P ← {a : a là EOA}                                   (loại hợp đồng)
  2. với mỗi a ∈ P: H_a ← lịch sử từ block 0 đến 08/04/2025
                    ev(a) ← min{τ(e) : e ∈ H_a, h(e) ∈ T_PS}
  Ra: P, H_a, ev(a)

Thuật toán 2 – Lấy mẫu U (S09, S10)
  Vào: P, ev, Δ, k
  1. với mỗi a ∈ P:  t*_a ← ev(a) + Δ
       b_hi ← block cuối trước t*_a; khoảng ← [b_hi − 7.200, b_hi]
       với j = 1..k (bộ sinh ngẫu nhiên riêng theo (seed, a, j)):
         lặp: chọn block ngẫu nhiên trong khoảng; kiểm tra timestamp ∈ [t*_a − 24h, t*_a)
              chọn ngẫu nhiên địa chỉ from/to; nhận nếu ∉ P, là EOA, chưa chọn
         t*_u ← t*_a
  2. với mỗi u: nếu ≥ 9.000 giao dịch thường trước t*_u → đánh dấu heavy
               ngược lại H_u ← lịch sử từ block 0 đến trước t*_u
  Ra: U, H_u, t*_u

Thuật toán 3 – Bộ dữ liệu và 3 View (S11–S13)
  Vào: P ∪ U, H, t*, bộ ∈ {A, B, C}
  1. H_a ← {e ∈ H_a : τ(e) < t*_a};  nếu bộ B: H_a ← H_a \ T_PS
  2. loại a nếu |H_a| = 0 hoặc heavy (cùng quy tắc cho P và U)
  3. split(a) theo T1, T2
  4. x¹ ← φ1(H_a, t*_a);  x² ← φ2(H_a);  x³ ← φ3(H_a)
  5. tham số chuẩn hóa / từ vựng học trên tập train
  Ra: samples.csv, view1.parquet, view2.npz, view3/

Thuật toán 4 – Giao thức thí nghiệm
  với mỗi bộ ∈ {A, B, C}, chế độ chia ∈ {thời gian, ngẫu nhiên}, View ∈ {1, 2, 3, fusion},
         loss ∈ {PN, nnPU}, c ∈ {1; 0,5; 0,25}, seed ∈ {0, 1, 2}:
    huấn luyện trên train; chọn siêu tham số và ngưỡng trên val; hiệu chỉnh xác suất trên val
    đo chỉ số trên test
  báo cáo trung bình ± độ lệch chuẩn qua seed
```

---

## 3. Câu hỏi nghiên cứu, thí nghiệm và chỉ số

### 3.1. Chỉ số dùng chung

| Chỉ số | Định nghĩa | Vì sao dùng |
|---|---|---|
| **PR-AUC** (average precision) | Diện tích dưới đường Precision–Recall | Phù hợp khi P ít; mức nền bằng tỷ lệ P nên **chỉ so ở cùng k** |
| **Macro-F1** | Trung bình F1 hai lớp, ngưỡng chọn trên val | Yêu cầu của đề cương |
| **Recall lớp phishing** | Tỷ lệ P bị phát hiện ở ngưỡng đã chọn | Chi phí bỏ sót kẻ lừa đảo |
| **ECE** | $\sum_b \frac{|B_b|}{n}\,|\overline{y}_{B_b} - \overline{\hat p}_{B_b}|$, 10 khoảng đều [4] | Độ tin cậy xác suất |
| **Brier** | $\frac{1}{n}\sum_a (\hat p_a - y_a)^2$ [5] | Độ tin cậy xác suất |
| ROC-AUC (phụ) | Diện tích dưới đường ROC | Tham chiếu với tài liệu |

**Lưu ý đánh giá:** test U có thể lẫn ví lừa đảo ẩn. Các chỉ số tính với "U = âm" là **ước lượng PU**: precision bị đánh giá thấp. Điều này áp dụng như nhau cho mọi mô hình, nên **so sánh tương đối vẫn hợp lệ**, nhưng con số tuyệt đối phải được diễn giải thận trọng.

### 3.2. RQ1 – Khái quát hóa theo thời gian

**Câu hỏi:** Mô hình phát hiện phishing Ethereum suy giảm hiệu năng như thế nào khi đánh giá theo nguyên tắc point-in-time trên giai đoạn tương lai, so với đánh giá bằng chia ngẫu nhiên?

| Thành phần | Nội dung |
|---|---|
| Biến thay đổi | Chế độ chia: ngẫu nhiên vs thời gian |
| Giữ cố định | Mẫu, đặc trưng, mô hình, siêu tham số, loss |
| Thí nghiệm chính | Mỗi View và fusion, trên bộ A; loss PN và nnPU |
| Thí nghiệm phụ | (a) Hiệu năng theo **từng tháng** của tập test (đường suy giảm). (b) Lặp lại trên bộ B và C |
| Chỉ số | PR-AUC, Macro-F1, Recall, ECE, Brier; **mức suy giảm** $\Delta_M = M_{\text{rand}} - M_{\text{temp}}$ |
| Kỳ vọng | $\Delta_M > 0$: chia ngẫu nhiên đánh giá quá cao; ECE tăng trên tương lai |

### 3.3. RQ2 – Nhãn không đầy đủ

**Câu hỏi:** PU learning có cải thiện khả năng nhận diện phishing so với coi U là âm không, đặc biệt khi đánh giá ngoài khoảng thời gian huấn luyện?

| Thành phần | Nội dung |
|---|---|
| Biến thay đổi | Loss: PN vs nnPU; mức giữ nhãn $c \in \{1; 0{,}5; 0{,}25\}$ |
| Giữ cố định | Encoder, bộ dữ liệu, chế độ chia thời gian |
| Thí nghiệm chính | Bộ A, chia thời gian, từng View và fusion |
| Thí nghiệm phụ | (a) Độ nhạy theo $\pi_0 \in \{0{,}001; 0{,}01; 0{,}05\}$. (b) Lặp trên bộ B |
| Chỉ số | PR-AUC, Recall, Macro-F1, ECE, Brier; **độ lợi** $M_{\text{nnPU}} - M_{\text{PN}}$ theo $c$ |
| Kỳ vọng | Độ lợi tăng khi $c$ giảm (càng thiếu nhãn, PN càng bị U "đầu độc") |

Lưu ý: $\pi$ thật chưa biết. Kết quả nnPU phụ thuộc $\pi_0$, nên phải báo cáo phân tích độ nhạy.

### 3.4. RQ3 – Biểu diễn đa góc nhìn hợp nhất

**Câu hỏi:** Kết hợp đặc trưng tài khoản, chuỗi giao dịch và ego-graph có cải thiện hiệu năng so với từng View riêng lẻ, đặc biệt khi hành vi phishing biến đổi theo thời gian không?

| Thành phần | Nội dung |
|---|---|
| Biến thay đổi | Đầu vào: View 1, View 2, View 3, fusion (và fusion bỏ từng View) |
| Giữ cố định | Loss (lấy loss tốt nhất ở RQ2), bộ dữ liệu, chia thời gian |
| Thí nghiệm chính | Bộ A |
| Thí nghiệm phụ | (a) **Bộ B**: View nào còn tín hiệu khi bỏ giao dịch chia lợi nhuận. (b) **Bộ C**: phát hiện trước lần lừa đầu. (c) Trọng số chú ý $\alpha$ theo nhóm ví (dùng một lần / có lịch sử) |
| Chỉ số | PR-AUC, Macro-F1, Recall, ECE, Brier; độ lợi so với View đơn tốt nhất; mức suy giảm theo tháng test |

### 3.5. Kiểm tra độ vững (áp dụng cho cả 3 RQ)

| Kiểm tra | Bộ / cách làm | Trả lời |
|---|---|---|
| Vòng lặp nhãn | Bộ B so với A | Kết quả có chỉ do giao dịch dùng để gán nhãn không |
| Đường tắt "ví mới" | U khớp tuổi ví với P | Mô hình có chỉ học "ví mới = lừa đảo" không |
| Rò rỉ theo nhóm | Chia theo nhóm operator | Kết quả có do ví cùng nhóm ở train và test không |
| Tỷ lệ U:P | k_test ∈ {2, …} khi có thêm U | Kết luận có đổi theo tỷ lệ không |
| Phân nhóm | Kết quả theo vai trò, theo nhóm độ dài lịch sử | Mô hình yếu ở nhóm nào |

### 3.6. Ma trận thí nghiệm

| | Bộ | Chia | View | Loss | c |
|---|---|---|---|---|---|
| RQ1 | A (+B, C) | **rand / temp** | 1, 2, 3, fusion | PN, nnPU | 1 |
| RQ2 | A (+B) | temp | 1, 2, 3, fusion | **PN / nnPU** | **1; 0,5; 0,25** |
| RQ3 | **A, B, C** | temp | **1 / 2 / 3 / fusion** | tốt nhất từ RQ2 | 1 |

---

## 4. Kiến trúc hệ thống

Sơ đồ: [`docs/figures/system_architecture_rq_en.png`](figures/system_architecture_rq_en.png).

| Tầng | Thành phần | Script | RQ thay đổi ở tầng này |
|---|---|---|---|
| 1. Nguồn dữ liệu | DaaS, Etherscan API | S00 | |
| 2. Thu thập & gán nhãn | Lọc EOA, lịch sử P, `evidence_time` | S01–S04 | |
| 3. Benchmark point-in-time | t\*, lấy U, cắt dữ liệu, bộ A/B/C, chia tập | S08–S11 | **RQ1** (chế độ chia); bộ B, C |
| 4. Biểu diễn | View 1, View 2, View 3 | S12, S13, (View 3) | **RQ3** (chọn View) |
| 5. Học | Encoder, fusion, loss | B01 (baseline), mô hình chính | **RQ2** (loss, c) |
| 6. Đánh giá | Hiệu chỉnh trên val, chỉ số trên test | B01 | Mọi RQ |

---

## 5. Baseline

| Mã | Nội dung | Trạng thái |
|---|---|---|
| **B01** | Hồi quy logistic trên View 1 (chỉ dùng numpy), PN vs nnPU, chia ngẫu nhiên vs thời gian, c ∈ {1; 0,5; 0,25}, 3 seed | Dự kiến (bản nháp đã viết, chưa đưa vào repo); cần tập U |
| B02 | XGBoost trên View 1 | Chưa làm; cần cài `xgboost` (lưu ý Smart App Control) |
| B03 | GRU trên View 2 | Chưa làm; cần PyTorch và S13 |

B01 trả lời được một phần RQ1 và RQ2 trên View 1. Thứ tự chạy: S09 → S10 → S11 → S12 → B01.

---

## Tài liệu tham khảo

[1] B. He *et al.*, "Unmasking the Shadow Economy: A Deep Dive into Drainer-as-a-Service Phishing on Ethereum," in *Proc. ACM IMC*, 2025, doi: 10.1145/3730567.3764476.  
[2] J. Bekker, J. Davis, "Learning from positive and unlabeled data: a survey," *Machine Learning*, vol. 109, pp. 719–760, 2020.  
[3] R. Kiryo, G. Niu, M. C. du Plessis, M. Sugiyama, "Positive-Unlabeled Learning with Non-Negative Risk Estimator," in *Proc. NeurIPS*, 2017.  
[4] C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, "On Calibration of Modern Neural Networks," in *Proc. ICML*, 2017.  
[5] G. W. Brier, "Verification of forecasts expressed in terms of probability," *Monthly Weather Review*, vol. 78, no. 1, pp. 1–3, 1950.  
[6] F. Pendlebury *et al.*, "TESSERACT: Eliminating Experimental Bias in Malware Classification across Space and Time," in *Proc. USENIX Security*, 2019.
