# View 1 – Kiểm chứng bổ sung: ngưỡng 0.5, Age Shortcut, PS Circularity, Generalization, Negative Control

> **Phiên bản:** view1-validation-v1.0 (2026-12-05)
> **Code:** `src/view1_account/{eval_thresholds,shortcut_age,ps_circularity,negative_control,stats_bootstrap,summarize_view1}.py`
> **Test:** `tests/test_view1_validation.py` (10 test, không cần PyTorch), `tests/test_view1_nnpu_pipeline.py` (phần probe, ghép chéo checkpoint, ablation MLP, negative control MLP; cần PyTorch)
> **Nguyên tắc:**
> - Đọc kết quả cũ, không ghi đè. Mọi đầu ra nằm ở thư mục mới.
> - Chỉ đọc nhãn Val/Test khi đánh giá; nhãn Test không tham gia bất kỳ lựa chọn nào.
> - Mọi `Preprocessor` chỉ fit trên Train.

## 1. Ngưỡng cố định 0.5 và nhóm tuổi (`eval_thresholds`)

Mọi số liệu được tính lại từ **predictions đã lưu**, không huấn luyện lại. Đầu ra nằm ở `reports/view1/eval_thresholds/<source>/`:

| File | Nội dung |
|---|---|
| `tval_recheck.csv` | Tính lại metric tại t_val của từng run rồi so với `results.csv`. Sai lệch > 1e-9 thì FAIL (để phát hiện ghép sai `sample_id`) |
| `results_fixed05.csv`, `summary_fixed05.csv` | PR-AUC, ROC-AUC, Macro-F1, ECE, Brier, precision, recall tại ngưỡng 0.5; tính cho toàn bộ, nhóm < 30 ngày và nhóm ≥ 30 ngày |
| `age_bucket_metrics.csv` | Metric theo 4 nhóm tuổi (<1d, 1–7d, 7–30d, ≥30d), tại cả t_val và 0.5 |

Các nguồn (`--sources`): `baselines`, `mlp`, `mlp_nnpu_B`, `mlp_nnpu_B_p0`, `age_only`, `ps_ablation_lr_xgb`, `ps_ablation_mlp`, `negative_control_lr_xgb`, `negative_control_mlp`.

## 2. Age Shortcut (`shortcut_age`)

| Lệnh con | Làm gì | Đầu ra |
|---|---|---|
| `age-only` | LR/XGB chỉ dùng đặc trưng tuổi: `age4` (4 đặc trưng nhóm age) và `age_days`. PN-oracle temporal, 3 set, tổng 12 run. Gọi nguyên `train_baselines.run_one` | `reports/view1/shortcut_age/age_only/`, `data/processed/view1/shortcut_age/age_only/` |
| `tables` | Tổng hợp 117 run MLP và baseline: bảng cấu hình (full / no_age / no_age_rec / no_time) × nhóm tuổi, mức giảm qua từng bước bỏ đặc trưng, khoảng cách (≥30d) − (<30d) | `config_by_age.csv`, `age_gap.csv`, `tables_recheck.csv` |
| `probe` | Linear probe từ h1 sang log(1 + age_days). Ridge closed-form; chọn alpha trong {0.01 … 100} bằng CV 5 fold theo `group_id` **trên h1 Val**; R² đo trên Test (toàn bộ, riêng P, riêng BE). Thêm probe logistic cho ≥30d. Tham chiếu: (1) 55 đặc trưng đầu vào đã tiền xử lý, (2) encoder khởi tạo ngẫu nhiên | `h1_age_probe.csv` |

Cách đọc: nếu R² của h1 cao hơn rõ so với encoder ngẫu nhiên và gần với đặc trưng đầu vào, thì h1 vẫn mang thông tin tuổi gián tiếp, dù `no_age_rec` đã bỏ các đặc trưng tuổi trực tiếp. Probe là phép đo, không phải tiêu chí loại bỏ.

## 3. PS Circularity (`ps_circularity`)

| Lệnh con | Làm gì |
|---|---|
| `matched` | Ghép A và B một-một theo (`group_id`, address), cùng split. So mô hình A (đặc trưng A) với mô hình B (đặc trưng B) trên **cùng mẫu Test**, dùng predictions đã lưu (MLP, LR, XGB; `no_age_rec` và `full`), kèm bootstrap có cặp theo `group_id`. Address chỉ dùng để ghép, không được ghi ra file |
| `feature-delta` | Chênh lệch đặc trưng A − B trên mẫu khớp. AUC đơn biến trên Val/Test của A và B; `sep = |AUC − 0.5| + 0.5`. Đặc trưng thuộc nhóm rủi ro PS mà vẫn có `sep_B ≥ 0.6` được đánh dấu `indirect_ps_candidate` |
| `cross-set` | Áp checkpoint MLP PN-oracle của A lên đặc trưng B của mẫu Test khớp, và ngược lại. Có kiểm tra tái tạo predictions đã lưu khi áp trên chính set của nó (≤ 1e-5) |
| `ablation` | Bỏ 20 đặc trưng gắn rủi ro PS khỏi `no_age_rec`, còn 35 cột; PN-oracle temporal. `--models lr xgb` ghi vào `ps/ablation_lr_xgb`; `--models mlp` ghi vào `ps/ablation_mlp`. Hai nhóm này phải chạy bằng hai lệnh riêng |

Đầu ra ở `reports/view1/ps/`: `ps_matched_AB.csv`, `matched_pairs_counts.csv`, `matched_pairs.csv` (chỉ có `sample_id`), `ps_feature_delta.csv`, `ps_cross_set.csv`.

**Cách diễn đạt kết luận:** chỉ được viết "Set B **giảm** PS circularity", không bao giờ viết "loại bỏ hoàn toàn".

## 4. Generalization

- Random so với temporal (RQ1), lấy từ các run đã có: `reports/view1/final/rq1_random_vs_temporal.csv`.
- Mean ± std theo seed, set và nhóm tuổi: `generalization_summary.csv`.
- Khoảng tin cậy bằng bootstrap theo nhóm: lấy mẫu lại `group_id` có hoàn lại, 1000 lần, α = 0.05. P và các BE ghép cặp luôn đi cùng nhau. So PN-naive với nnPU dùng bootstrap **có cặp** trên cùng mẫu Test: `bootstrap_pn_vs_nnpu.csv`.

## 5. Negative Control (`negative_control`)

**Thiết kế.**

- Nhãn Train là mask c = 1.0 (mask seed 0), hoán vị giữa các mẫu Train bằng `numpy.random.default_rng(perm_seed)`, nên số P giữ nguyên.
- Nhãn Val/Test giữ nguyên; toàn bộ pipeline giữ nguyên (chọn tổ hợp và ngưỡng trên Val).
- Cấu hình `no_age_rec`, temporal; mô hình LR, XGB, MLP; 3 set.
- **Mặc định 10 seed hoán vị** (0–9).

**Quy tắc** cho mỗi cặp (mô hình, set), với K seed:

| Trạng thái | Điều kiện |
|---|---|
| PASS | \|mean − 0.5\| ≤ 0.05 **và** không run nào > 0.60 **và** K ≥ 5. Đây đúng là quy tắc đã thống nhất |
| FAIL | mean > 0.5 + max(0.05, 3·sd_null/√K) (tín hiệu trên mức ngẫu nhiên có hệ thống), **hoặc** một run > max(0.60, q99.5_null) (vượt phạm vi null) → **dừng, điều tra leakage** |
| WARN | Các trường hợp còn lại, có ghi lý do ở cột `reason`. Ví dụ: một run nằm trong (0.60, q99.5_null]; mean < 0.45 (dưới ngẫu nhiên, không phải dấu hiệu leakage); K < 5 |

**Null tham chiếu** (`reports/view1/negative_control/null_reference.csv`). Đây là AUC trên Test của 2 × 5000 hướng tuyến tính ngẫu nhiên trong không gian đặc trưng đã chuẩn hoá: `Preprocessor` fit chỉ trên Train, dùng cả bản chuẩn hoá z-score lẫn bản làm trắng theo hiệp phương sai Train. Bước này không dùng nhãn Train, không huấn luyện, không chọn gì.

**Vì sao cần null tham chiếu.** Khi đặc trưng phân biệt tốt hai lớp, mô hình học trên nhãn xáo trộn thực chất chọn ra một *hướng ngẫu nhiên* trong không gian đặc trưng. AUC trên Test của một hướng ngẫu nhiên dao động quanh 0.5, với độ rộng do mức phân biệt của đặc trưng và số chiều quyết định, **không giảm khi tăng cỡ mẫu** (AUC không phụ thuộc độ lớn của trọng số, chỉ phụ thuộc hướng). Vì vậy quy tắc cũ "không run nào > 0.60" có thể báo FAIL dù không có leakage.

Kiểm chứng trong sandbox, trên dữ liệu giả lập có 75 mẫu Train và AUC thật khoảng 0.92, với LR và 40 seed hoán vị:

| Set | Mean AUC 40 seed | SD | Max | SD của null tham chiếu |
|---|---:|---:|---:|---:|
| A | 0.509 | 0.115 | 0.775 | 0.100–0.105 |
| C | 0.479 | 0.091 | 0.673 | 0.089–0.097 |

Null tham chiếu tái hiện đúng độ rộng này, còn quy tắc cũ (3 seed) báo FAIL ở cả LR và MLP.

Leakage thật (ví dụ một cột mã hoá nhãn hay thời gian) cho AUC cao một cách nhất quán qua các seed, nên vẫn bị FAIL ở tiêu chí trung bình.

**Lệnh:**

```powershell
python -m src.view1_account.negative_control --models lr xgb
python -m src.view1_account.negative_control --models mlp --device cuda
python -m src.view1_account.negative_control --check
```

## 6. Tổng hợp và đối chiếu tiêu chí (`summarize_view1`)

- `--snapshot-protected`: tính sha256 của mọi file trong các thư mục được bảo vệ, ghi vào `reports/view1/final/protected_hash_before.csv`. Lệnh này không ghi đè ảnh chụp cũ.
- `--final` ghi ra các file sau trong `reports/view1/final/`:
  - `rq1_random_vs_temporal.csv`;
  - `rq2_pn_vs_nnpu.csv` (có cột tại ngưỡng 0.5);
  - `rq2_prior_sensitivity.csv`;
  - `generalization_summary.csv`;
  - `protected_hash_check.csv`;
  - `success_criteria.csv` (21 tiêu chí: PASS / WARN / FAIL / NOT_RUN);
  - `VIEW1_RESULTS.md`.
- Tiêu chí 21, "Hợp đồng h1 với partner", **luôn là WARN** cho tới khi partner xác nhận hợp đồng. Code không bao giờ tự tuyên bố h1 sẵn sàng cho Fusion.
