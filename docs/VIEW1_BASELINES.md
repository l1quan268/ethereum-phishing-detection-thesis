# View 1 – Tiền xử lý và baseline B01/B02

> **Phiên bản:** view1-baselines-v1.0 (2026-11-29) · **Code:** `src/view1_account/{preprocess,metrics,models,train_baselines}.py`
> **Đầu vào:** `features.parquet` (view1-v1.0) và PU mask dùng chung (`benchmark_daas_v1`, đã freeze)
> **Không thuộc phạm vi:** MLP, nnPU, fusion, hiệu chỉnh xác suất (calibration)

## 1. Đối chiếu README / đề cương

| README | Triển khai |
|---|---|
| Baselines: LR / XGBoost trên View 1 | B01 = Logistic Regression (numpy, L2); B02 = XGBoost (`xgboost`, `tree_method=hist`) |
| Random vs temporal split (RQ1, kịch bản 1) | giao thức `temporal` (chính) và `random` (chia ngẫu nhiên theo nhóm, giữ số nhóm mỗi split; chỉ PN-oracle, cấu hình chính) |
| PN vs nnPU, nhiều mức thiếu nhãn (RQ2) | bước này chỉ làm phía **PN**: PN-oracle (c = 1) và PN-naive (c = 0,5 và 0,25). nnPU để giai đoạn sau |
| Metric: Macro-F1, PR-AUC, Recall, ECE, Brier | cộng thêm ROC-AUC và Precision |
| Chuẩn hoá chỉ fit trên train; chọn k/ngưỡng trên val | đúng như vậy |

## 2. Chế độ nhãn (cả hai đều là **PN**, không phải PU)

| Chế độ | Nhãn huấn luyện (Train) | Ý nghĩa |
|---|---|---|
| `pn_oracle` | PU mask c = 1,0: mọi P = 1, BE = 0 | mốc đối chứng khi biết hết nhãn |
| `pn_naive` | `s_observed` của PU mask c ∈ {0,5; 0,25}, seed ∈ {0, 1, 2}: P giữ nhãn = 1; **P bị ẩn và BE = 0** | bỏ qua vấn đề thiếu nhãn; là mốc để so với nnPU sau này |

Nhãn thật của Train **không bao giờ** được đọc ở giao thức temporal. Nhãn huấn luyện lấy từ `pu_masks.csv`. `eval_labels.csv` chỉ được dùng cho Val và Test. Test `test_train_reference_labels_and_test_labels_never_used_for_fitting` kiểm chứng điều này: đảo nhãn thật của Train và đảo nhãn Test thì siêu tham số, ngưỡng và metric Val không đổi.

## 3. Quy trình mỗi lần chạy

1. Fit tiền xử lý **trên Train**.
   - **LR:** đổi ±inf thành NaN; `log1p` cho đặc trưng không âm và không bị chặn, `sign·log1p(|x|)` cho `eth_net_flow`, giữ nguyên tỉ lệ trong [0, 1]; thêm cột chỉ báo thiếu nếu NaN > 5% trên Train; điền trung vị Train; z-score; cắt về [−10, 10].
   - **XGBoost:** chỉ đổi ±inf thành NaN, giữ NaN.
2. Thử lưới siêu tham số cố định, chọn theo **PR-AUC trên Val**. Nếu bằng nhau, lấy cấu hình xuất hiện trước trong lưới, tức cấu hình đơn giản hơn.
   - **LR:** C ∈ {0,001; 0,01; 0,1; 1; 10; 100} × class_weight ∈ {none, balanced}.
   - **XGBoost:** max_depth ∈ {3, 6} × learning_rate ∈ {0,05; 0,1} × scale_pos_weight ∈ {1, balanced}; 300 cây, subsample = colsample = 1 (tất định).
3. Chọn ngưỡng tối đa **Macro-F1 trên Val**.
4. Đánh giá Val và Test **một lần**, trên ba tập con: toàn bộ, ví < 30 ngày, ví ≥ 30 ngày.

**Cam kết đã chốt trước khi có kết quả:**
- cấu hình chính là `no_age_rec`;
- metric chính là **Macro-F1 trên Test** tại ngưỡng chọn trên Val, kèm PR-AUC;
- Test không được dùng cho bất kỳ lựa chọn nào;
- mọi cấu hình, chế độ và seed đều được báo cáo, kể cả khi kết quả thấp.

## 4. Định nghĩa metric (lớp dương = P)

| Metric | Định nghĩa |
|---|---|
| ROC-AUC | Mann–Whitney, điểm bằng nhau tính hạng trung bình |
| PR-AUC | average precision (tổng theo bước, như `sklearn.average_precision_score`) |
| Precision, Recall, F1 | cho lớp P, tại ngưỡng chọn trên Val |
| Macro-F1 | trung bình F1 của lớp P và lớp BE |
| ECE | 10 bin đều trên [0, 1]: Σ (n_b / N)·\|tỉ lệ P thực − xác suất trung bình\| |
| Brier | trung bình (p − y)² |

Metric viết bằng numpy và khớp scikit-learn đến sai số 1e-12 trên dữ liệu thử. Logistic Regression khớp scikit-learn đến sai số dưới 1e-7.

## 5. Đầu ra

| File | Nội dung | Commit |
|---|---|---|
| `reports/view1/baselines/results.csv` | 1 dòng = 1 lần chạy × {val, test} × {all, age_lt30d, age_ge30d}; tham số đã chọn, ngưỡng, mọi metric, ma trận nhầm lẫn | Có |
| `reports/view1/baselines/summary.csv` | trung bình ± độ lệch chuẩn qua seed | Có |
| `reports/view1/baselines/hparam_search.csv` | PR-AUC và ROC-AUC Val của **mọi** cấu hình thử (minh bạch) | Có |
| `reports/view1/baselines/feature_importance.csv` | hệ số LR (sau chuẩn hoá) và feature_importances_ của XGBoost | Có |
| `reports/view1/baselines/run_manifest.json` | tham số, lưới, quy tắc chọn, phiên bản thư viện, SHA-256 đầu vào, git commit | Có |
| `data/processed/view1/baselines/predictions_set_X.parquet` | xác suất và dự đoán Val/Test của từng lần chạy | Không |
| `data/processed/view1/baselines/preprocessors.jsonl` | tham số tiền xử lý đã fit của từng lần chạy | Không |

## 6. Cách đọc kết quả (shortcut)

| So sánh | Đo cái gì |
|---|---|
| Set A với set B (cùng cấu hình, cùng mô hình) | phụ thuộc vào giao dịch chia lợi nhuận (PS). A cao hơn B nhiều → mô hình dựa vào dấu vết của quy tắc gán nhãn |
| `full` với `no_age_rec` với `no_time` | phụ thuộc vào tuổi ví và độ gần t\* |
| `age_lt30d` với `age_ge30d` | trong nhóm ≥ 30 ngày, tuổi BE gấp khoảng 15 lần P; kết quả ở nhóm này dễ bị thổi phồng |
| `pn_oracle` với `pn_naive` (c = 0,5; 0,25) | mức suy giảm khi thiếu nhãn (RQ2). ECE và Brier của PN-naive được dự đoán sẽ xấu đi vì P bị ẩn mang nhãn 0 |
| `temporal` với `random` | ảnh hưởng của dịch chuyển thời gian (RQ1) |
| `feature_importance.csv` | đặc trưng gắn cờ `PS` hoặc `AGE` có chiếm ưu thế không |

## 7. Hạn chế

- **Val dùng nhãn tham chiếu đầy đủ** để chọn siêu tham số và ngưỡng, kể cả với PN-naive. Trong bài toán PU thật, Val cũng thiếu nhãn. Vì vậy kết quả PN-naive ở đây lạc quan hơn thực tế. Có thể làm thêm biến thể dùng PU mask với `--mask-val`.
- **PN-naive không phải phương pháp PU**, nên xác suất bị lệch có hệ thống. Bước này chưa hiệu chỉnh xác suất.
- **BE chỉ là negative tham chiếu (Real-CATS)**, không phải ví lành tính đã xác minh. Precision và ECE đều dựa trên giả định BE sạch.
- **Thiên lệch tuổi ví và PS** đã nêu trong `docs/VIEW1_FEATURE_SPEC.md` §11–12. Kết quả ở set A hoặc cấu hình `full` không chứng minh mô hình học được hành vi phishing.
- **Giao thức random** chỉ chạy PN-oracle với cấu hình chính. Đây là phép so sánh có kiểm soát cho RQ1, không thay thế benchmark.
- **Tính tất định:** cùng phiên bản thư viện và cùng máy thì kết quả giống hệt nhau. XGBoost có thể sai khác rất nhỏ giữa các phiên bản. `run_manifest.json` ghi lại phiên bản đã dùng.
- **Cỡ mẫu nhỏ:** set C và nhóm 7–30 ngày có rất ít mẫu, nên khoảng dao động giữa các seed lớn. Cần báo cáo kèm độ lệch chuẩn.
