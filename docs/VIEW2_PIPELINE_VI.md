<!-- File: docs/VIEW2_PIPELINE_VI.md -->
# View 2: chuỗi giao dịch cấp tài khoản (GRU + PU)

> **Nhánh:** `feat/view2-pipeline` · **Cập nhật:** 03/12/2026
> **Trạng thái:** đã xong v01 (dựng chuỗi) và v02 (huấn luyện PN/nnPU, 3 bộ × 3 mức c × 3 seed). Chưa làm v03 (hình cho bài báo), thí nghiệm bỏ đặc trưng và bước hợp nhất (fusion).
> **Dữ liệu dùng chung:** benchmark DaaS v1 (`docs/BENCHMARK_DAAS.md`, `docs/VIEW_HANDOFF_VI.md`).

---

## 1. Pipeline

```text
load_benchmark(set) ──► v01 dựng chuỗi ──► v02 huấn luyện GRU ──► (v03 vẽ hình, fusion)
 (đã cắt < t*, bỏ PS ở B)   view2_sequences.npz   predictions, embedding, báo cáo
```

| Bước | Script | Việc làm |
|---|---|---|
| v01 | `scripts/view2/v01_build_sequences.py` | Mỗi ví → chuỗi tối đa 256 phần tử gần t\* nhất |
| v02 | `scripts/view2/v02_train_gru.py` | GRU + attention pooling, loss PN và nnPU theo PU mask chung |
| v03 | `scripts/view2/v03_make_figures.py` | Hình và bảng cho bài báo (chưa chạy) |

### 1.1. Cách dựng chuỗi (v01), dựa trên BERT4ETH [1]

| Thành phần | Theo BERT4ETH (`gen_seq.py`) | Điều chỉnh cho KLTN | Lý do |
|---|---|---|---|
| Phần tử | 1 lần chuyển có đối tác: chiều, giá trị, `cnt` | Thêm loại nguồn (normal / internal / erc20) | Tiền lừa của P chủ yếu qua internal/ERC-20 |
| Dữ liệu | Chỉ external | `extended`: normal + internal + erc20 (chính); `strict`: chỉ normal (đối chiếu) | Xem mục 3.1 |
| Gộp lặp | Liền kề, cùng đối tác, cùng chiều, ≤ 3 ngày | Giữ nguyên, tách thêm theo nguồn và token | — |
| Giá trị ETH | 12 khoảng (ngưỡng micro-ETH của BERT4ETH) | Giữ nguyên; token ERC-20 dùng 12 khoảng phân vị học trên train | Token khác đơn vị |
| `cnt` | 11 khoảng | Giữ nguyên, sửa lỗi gốc (`cnt == 8` rơi vào khoảng 10) | — |
| Thời gian | Timestamp gốc | Khoảng cách tới phần tử trước, chia khoảng log | Tránh học "thời kỳ" |
| Địa chỉ đối tác | Embedding địa chỉ | **Bỏ**; chỉ giữ cờ đối tác mới/cũ | Quy tắc benchmark, tránh nhớ danh tính |
| Lọc ví | Bỏ ví < 3 giao dịch hoặc không có OUT | **Không lọc** | Benchmark cấm tự bỏ mẫu |
| Độ dài, thứ tự | 100, giảm dần | 256, tăng dần theo thời gian | Đề cương |

### 1.2. Mô hình và huấn luyện (v02)

- 8 token (`dir, src, amt, cnt, dt, newcp, err, method`) → embedding riêng, **cộng lại** kèm embedding vị trí → GRU (64) → attention pooling có mask → MLP → 1 logit.
- **PN:** coi U là âm. **nnPU** [2]: π = tỷ lệ P bị giấu trong U của train; c = 1 chỉ chạy PN vì π = 0.
- **17 epoch cố định** cho mọi bộ, mọi c, mọi loss. Số 17 là trung vị `best_epoch` của lần dò trên bộ A (seed 0, dừng sớm theo PR-AUC val).
- Ngưỡng: tối đa F1 trên val. Hiệu chỉnh xác suất: Platt trên val. Báo cáo trên test.

---

## 2. Đầu vào và đầu ra

| Loại | Đường dẫn | Ý nghĩa | Commit? |
|---|---|---|---|
| Vào v01 | `load_benchmark(set)` (`data/interim/...`) | Mẫu, giao dịch đã cắt < t\* | Không |
| Ra v01 | `data/processed/view2/<mode>_dup1/set_X/view2_sequences.npz` | 8 mảng token `[N, 256]` + `mask`; không nhãn, không địa chỉ | Không |
| | `.../view2_index.csv` | Dòng i ↔ `sample_id`, `split`, `seq_len` | Không |
| | `.../view2_spec.json` | Từ vựng, ngưỡng chia khoảng (học trên train) | Không |
| | `reports/view2/v01_<mode>_dup1_X.csv` | Thống kê độ dài chuỗi theo tập | Có |
| Vào v02 | `pu_masks.csv` (`load_pu_view`), `eval_labels.csv` (`load_eval_labels`) | Nhãn train (`s_observed`) / nhãn đánh giá (`y_true`) | Không |
| Ra v02 | `.../set_X/preds/predictions.csv` | Điểm (logit) của mọi ví, mọi lần chạy | Không |
| | `.../set_X/preds/emb_c{c}_s{seed}_{loss}.npz` | Embedding 64 chiều theo `sample_id`, dùng cho fusion | Không |
| | `.../set_X/preds/run_config.json` | Cấu hình đã chạy | Không |
| | `reports/view2/v02_extended_dup1_X.csv` | Mỗi dòng 1 lần chạy | Có |
| | `reports/view2/v02_extended_dup1_X_summary.csv` | Trung bình ± độ lệch chuẩn qua seed | Có |
| | `reports/view2/v02_extended_dup1_X_groups.csv` | Theo nhóm tuổi và nhóm độ dài chuỗi | Có |
| Bằng chứng | `reports/runs/<thời_điểm>_view2_*/` | `stdout.txt`, `meta.json` | Có |

---

## 3. Kết quả

### 3.1. Dựng chuỗi

| Bộ A | Chuỗi rỗng | Chuỗi ≤ 2 phần tử | Trung vị độ dài |
|---|---:|---:|---:|
| `strict` (chỉ normal, như BERT4ETH) | 17–23% | ~50% | 2–3 |
| `extended` (chính) | 0% | 27–36% | 4–5 |

Chỉ dùng giao dịch normal thì khoảng 1/5 số ví không có chuỗi, nên chọn `extended`.

### 3.2. Hiệu năng trên test (PR-AUC, trung bình 3 seed; tỷ lệ nền ≈ 0,34)

| Bộ | c = 1 (PN) | c = 0,5 PN / nnPU | c = 0,25 PN / nnPU |
|---|---:|---|---|
| A | 0,956 | 0,927 / 0,916 | 0,899 / 0,914 |
| B (bỏ PS) | 0,919 | 0,885 / 0,879 | 0,867 / 0,864 |
| C (trước evidence) | 0,860 | 0,833 / 0,808 | 0,811 / 0,764 |

ROC-AUC ở c = 1: A 0,973 · B 0,943 · C 0,918. Số liệu đầy đủ trong `reports/view2/*_summary.csv`.

### 3.3. Nhận xét (chỉ 3 seed, chưa kiểm định thống kê: viết là xu hướng)

1. **Thiếu nhãn làm giảm hiệu năng đều đặn ở cả ba bộ** (RQ2).
2. **nnPU không hơn PN một cách nhất quán.** Hơn ở A, c = 0,25 (+0,015, đúng ở cả 3 seed); hòa ở B; kém ở C (−0,046 ở c = 0,25), dao động lớn hơn và ECE cao hơn.
3. **A → B giảm 0,037:** bỏ giao dịch PS làm giảm nhưng không mất tín hiệu. Ở bộ A, nhóm chuỗi ≤ 2 phần tử vẫn đạt ROC-AUC 0,958, sang B còn 0,887. Phần lớn điểm của A ở ví ngắn đến từ chính giao dịch PS (vòng lặp nhãn), nên **B phản ánh năng lực thật trung thực hơn**.
4. **Bộ C: kết quả tốt chủ yếu từ nhóm ≥ 30 ngày** (ROC-AUC 0,94, chiếm 76% test). Các nhóm trẻ chỉ đạt 0,70–0,85 với 28–79 mẫu.

### 3.4. Rủi ro đường tắt đã phát hiện

| Kiểm tra | Kết quả |
|---|---|
| AUC chỉ dùng độ dài chuỗi (test) | A 0,50 · B 0,52 · C 0,34 (đảo chiều, tức 0,66 theo chiều ngược) |
| Trung vị độ dài P / BE, nhóm ≥ 30 ngày, test | A 28 / 123 · C 23 / 142; các nhóm tuổi khác gần nhau (2–10) |
| Diễn giải | Nhóm tuổi ≥ 30 ngày quá rộng (khớp cảnh báo audit "lệch tuổi ~15 lần"). Ở A, hai nhóm lệch ngược chiều nên tính gộp ra 0,50 nhưng vẫn là đường tắt khi kết hợp với tuổi ví |
| Đề xuất | Benchmark v2 chia nhỏ nhóm ≥ 30 ngày hoặc ghép thêm theo số giao dịch (chờ thống nhất với View 1 / GVHD) |

---

## 4. Tái lập

```powershell
python -m pip install torch          # ban CPU tu PyPI la du
python -m pytest -q tests/test_view2_v01.py tests/test_view2_v02.py      # 7 passed

# v01: dung chuoi (~1 phut / bo)
foreach ($s in "A","B","C") { python -m scripts.run --name "view2_seq_$s" --outputs "reports/view2/v01_extended_dup1_$s.csv" -- scripts.view2.v01_build_sequences --set $s }

# v02: huan luyen (~5-13 phut / bo tren CPU 8 luong)
foreach ($s in "A","B","C") { python -m scripts.run --name "view2_gru_$s" --outputs "reports/view2/v02_extended_dup1_${s}_summary.csv" -- scripts.view2.v02_train_gru --set $s --fixed-epochs 17 --save-emb }
```

---

## 5. Việc tiếp theo

| # | Việc | Ghi chú |
|---|---|---|
| 1 | v03: hình và bảng cho bài báo | Script đã có, chưa đưa vào repo |
| 2 | Thí nghiệm bỏ token `dt`, `method`; đánh trọng số theo độ dài trong nhóm tuổi | Kiểm tra đường tắt |
| 3 | Mức nền "chỉ dùng độ dài" theo nhóm tuổi | So với kết quả mô hình |
| 4 | Thêm seed (5) và kiểm định ghép cặp PN vs nnPU | Củng cố kết luận RQ2 |
| 5 | Gửi embedding / predictions cho fusion | Khóa `(set, sample_id, c, seed, loss)` |
| 6 | Chạy lại khi có benchmark v2 | v01 + v02 khoảng 30 phút |

---

## Tài liệu tham khảo

[1] S. Hu *et al.*, "BERT4ETH: A Pre-trained Transformer for Ethereum Fraud Detection," in *Proc. ACM Web Conference (WWW)*, 2023. Mã nguồn: https://github.com/git-disl/BERT4ETH  
[2] R. Kiryo, G. Niu, M. C. du Plessis, M. Sugiyama, "Positive-Unlabeled Learning with Non-Negative Risk Estimator," in *Proc. NeurIPS*, 2017.
