# View 1 – MLP-nnPU (giai đoạn G2)

> **Phiên bản:** view1-nnpu-v1.0 (2026-12-05) · **Code:** `src/view1_account/{nnpu,prior,train_nnpu,exp_runner}.py` · **Test:** `tests/test_view1_nnpu.py` (8 test, cần PyTorch), `tests/test_view1_prior.py` (5), `tests/test_view1_nnpu_pipeline.py` (6, cần PyTorch)
> **Đầu vào:** `features.parquet` (view1-v1.0), PU mask dùng chung (`benchmark_daas_v1`, đã freeze), 117 run MLP-PN (`reports/view1/mlp`, chỉ đọc).
> **Không thay đổi:** 62 đặc trưng, benchmark, split, PU mask, baseline LR/XGB, 117 run MLP-PN. Kết quả nnPU ghi vào thư mục riêng.

## 1. Phương pháp

Kiến trúc giữ nguyên MLP-PN: `x (55) → Linear(55,128) → ReLU → Dropout → Linear(128,64) = h1 → ReLU → Linear(64,1)`. Chỉ thay hàm rủi ro.

**Phương án prior B (chính).** U = **toàn bộ Train** (gồm cả L), prior = π = n_P / n của Train.

```
r⁺ = π · mean_L softplus(−z)
r⁻ = mean_Train softplus(z) − π · mean_L softplus(z)
```

**Phương án A (chỉ để đối chiếu, không trộn với B).** U = phần Train không nhãn, prior = π_U = (n_P − n_L)/(n − n_L); `r⁻ = mean_U softplus(z) − π_U · mean_L softplus(z)`. Khi c = 1 thì U không còn P, π_U = 0 nên A suy biến; vì vậy P0 chỉ kiểm được trên B.

Về lý thuyết, nghiệm tối ưu Bayes của A và B chỉ lệch nhau một hằng số trên thang logit, bằng logit(π) − logit(π_U). Hằng số này không làm đổi ROC-AUC hay PR-AUC, nhưng làm đổi xác suất, ECE và Brier. B ước lượng P(y=1|x) trên phân phối Train nên đồng nhất với PN-oracle.

**Thuật toán 1 của Kiryo et al. (2017)**, dùng β = 0 và γ = 1:

- nếu r⁻ ≥ −β trên minibatch: bước gradient trên r⁺ + r⁻;
- nếu r⁻ < −β: bước gradient trên −γ·r⁻ (đi ngược để kéo rủi ro âm về 0).

Loss logistic (`softplus`) là cùng surrogate với BCE của MLP-PN, và không dùng `pos_weight`.

**Minibatch phân tầng.** Mỗi epoch hoán vị riêng L và phần không nhãn, rồi chia thành k = max(1, min(⌈n/256⌉, n_L)) đoạn. Batch thứ i gồm đoạn i của cả hai phần, nên batch nào cũng có ít nhất một mẫu L. Rủi ro tính bằng trọng số (`s / s.sum()`) thay cho chỉ mục boolean, để kết quả tất định trên GPU.

**P0 (kiểm tra đại số).** Với B và c = 1 (mọi P đều có nhãn, n_L = n_P):

r⁺ + r⁻ = (1/n)[Σ_L softplus(−z) + Σ_U softplus(z)] = BCE với `pos_weight = 1` trên toàn Train, và r⁻ = (1/n)Σ_U softplus(z) ≥ 0.

Vì vậy ở mức toàn Train, nnPU-B (c = 1) phải trùng PN-oracle. Ở mức minibatch, tỉ lệ L trong batch chỉ xấp xỉ π, nên có thể có vài bước đi ngược khi r⁻ của batch gần 0.

## 2. Prior

| Nguồn | Cách tính | Dùng nhãn nào |
|---|---|---|
| `oracle` | π = n_P / n từ `data/processed/pu_masks/set_X/mask_summary.csv` (dòng `split=train`, đúng c và seed). Nếu thiếu file này: n_P = số `s=1` của mask c = 1.0 seed 0 | Số đếm tổng hợp của Train (giả định "biết prior" chuẩn của nnPU) |
| `est` | Elkan–Noto e1: cross-fit 5 fold theo `group_id` **chỉ trên Train**; mỗi fold fit `Preprocessor` + `NumpyLogReg(C=1)` cho s = 1 so với s = 0; ĉ = trung bình g(x) trên mẫu L giữ ra; n̂_P = n_L / ĉ; cắt π ≤ 0.99, π_U ≥ 0.01 | Chỉ nhãn quan sát s |
| `sens` | π_oracle × {0.5, 0.75, 1.25, 1.5} | Như `oracle` |

Prior `est` được lưu đệm tại `data/processed/view1/mlp_nnpu_B/priors/set_X/<config>_c<rate>_s<seed>.json`. Giá trị tham chiếu tính từ số đếm Train:

- π = 0.347 (A), 0.345 (B), 0.344 (C);
- π_U khi c = 0.5: 0.210 / 0.208 / 0.208;
- π_U khi c = 0.25: 0.285 / 0.283 / 0.282.

## 3. Huấn luyện và ma trận run

| Thành phần | Giá trị |
|---|---|
| Lưới (8 tổ hợp) | dropout {0.1, 0.3} × lr {1e-3, 3e-4} × weight_decay {1e-4, 1e-3}; không có `pos_weight` |
| Tối ưu | AdamW, batch 256 (phân tầng L/U), tối đa 200 epoch, dừng sớm theo PR-AUC Val (patience 20) |
| Chọn | tổ hợp có PR-AUC Val cao nhất; ngưỡng t_val tối đa Macro-F1 trên Val; Test đánh giá **một lần** |
| Nhãn | Train: nhãn quan sát s từ PU mask (`train_mlp.resolve_run_labels`, temporal). Val/Test: `y_eval` đầy đủ (không dùng `mask_val`) |
| Tiền xử lý | giống MLP-PN, **fit chỉ trên Train** |
| Tất định | `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True)`, seed cố định |

| Nhóm | Phạm vi | Số run | Thư mục |
|---|---|---:|---|
| smoke | Set B, c 0.5, seed 0, oracle, 2 tổ hợp, 40 epoch | 1 | `*_smoke` |
| pilot | Set B, c 0.5, seed 0, prior {oracle, est} | 2 | thư mục chính (resume bỏ qua khi chạy ma trận) |
| P0 | Set B, c 1, seed 0: `nnpu`, `upu`, `bce` trên cùng vòng huấn luyện | 3 | `*_p0` |
| chính | 3 set × c {0.5, 0.25} × seed {0, 1, 2} × prior {oracle, est} | 36 | thư mục chính |
| độ nhạy | 3 set × c {0.5, 0.25} × seed 0 × 4 hệ số × oracle | 24 | thư mục chính |

`run_id` có dạng `temporal|B|no_age_rec|mlp_nnpu|nnpu_B_oracle|c0.5|s0`. Các regime gồm `nnpu_B_oracle`, `nnpu_B_est` và `nnpu_B_sens0.5` … `nnpu_B_sens1.5`. So sánh với PN-oracle và PN-naive lấy từ 117 run MLP-PN có sẵn, cùng set, c, seed và cấu hình `no_age_rec`; các run đó **không** được huấn luyện lại.

## 4. Đầu ra

Thư mục `reports/view1/mlp_nnpu_B/` gồm:

- `results.csv`, `summary.csv`, `hparam_search.csv`;
- `training_history.csv`, có các cột r⁺/r⁻ theo batch, `n_ascent`, rủi ro toàn Train, và loss/PR-AUC/ROC-AUC trên Val;
- `run_manifest.json`, `experiment.json`.

Thư mục `data/processed/view1/mlp_nnpu_B/` gồm:

- `predictions_set_X.parquet`;
- `checkpoints/set_X/<slug>.pt`;
- `priors/`;
- `runs/` (mỗi run có `done.json` kèm sha256).

Ngoài ra còn hai bảng kiểm tra:

- `reports/view1/mlp_nnpu_B_p0/p0_check.csv`;
- `reports/view1/mlp_nnpu_B_smoke/smoke_checks.csv`.

Metric tại ngưỡng cố định 0.5, metric theo nhóm tuổi và bootstrap được tính sau, từ predictions đã lưu (xem `VIEW1_VALIDATION.md`).

## 5. Bảng kiểm tra tự động

| Bảng | Kiểm tra | Điều kiện |
|---|---|---|
| `smoke_checks.csv` | nhãn Train lấy từ mask (n_L khớp) | PASS/FAIL |
|  | prior oracle nằm trong (0, 1); rủi ro hữu hạn; rủi ro nnPU ≥ 0 | PASS/FAIL |
|  | xác suất trong [0, 1]; nạp lại checkpoint cho đúng predictions đã lưu (≤ 1e-6) | PASS/FAIL |
|  | tái lập cùng seed (Δ = 0); h1 có kích thước (n, 64) và hữu hạn; số mẫu Val khớp | PASS/FAIL |
| `p0_check.csv` | đại số: R_B(c=1) trên toàn Train = BCE với `pos_weight` = 1 | ≤ 1e-10, nếu không thì FAIL |
|  | so P0 với `upu`: max \|Δprob\| | = 0 khi không có bước đi ngược (nếu không thì FAIL); có đi ngược thì WARN |
|  | so P0 với `bce`: \|ΔPR-AUC Val\| | ≤ 0.01, nếu không thì WARN |

## 6. Lệnh chạy

```powershell
python -m src.view1_account.train_nnpu --prior-mode B --device cuda --plan-only
python -m src.view1_account.train_nnpu --prior-mode B --device cuda --smoke
python -m src.view1_account.train_nnpu --prior-mode B --device cuda --pilot
python -m src.view1_account.train_nnpu --prior-mode B --device cuda --p0-check
python -m src.view1_account.train_nnpu --prior-mode B --device cuda --prior-source oracle est
python -m src.view1_account.train_nnpu --prior-mode B --device cuda --prior-source sens --seeds 0
```

Bị ngắt giữa chừng thì chạy lại đúng lệnh đó: run đã xong (có `done.json` hợp lệ) sẽ được bỏ qua. Thêm `--aggregate-only` để chỉ tổng hợp lại. Nếu đổi lưới hay cấu hình huấn luyện thì dấu vân tay không khớp, và chương trình từ chối ghi vào thư mục cũ.

## 7. Kiểm soát leakage

- Nhãn Train chỉ lấy từ PU mask. Test cài sẵn trong `test_smoke_pilot_resume_and_label_lock` chặn việc đọc nhãn tham chiếu của Train.
- Prior `est` chỉ dùng s và đặc trưng Train.
- Nhãn Test không tham gia chọn tổ hợp, ngưỡng hay prior.
- `exp_runner.PROTECTED_BASE` chặn ghi vào `baselines`, `mlp`, `mlp_quick*`, `set_A/B/C`, `pu_masks`, `data/interim` và `data/raw`.
- `experiment.json` lưu hash của đầu vào (đặc trưng, mask, nhãn đánh giá); đầu vào đổi thì chương trình dừng.
- `experiment.lock` ngăn hai tiến trình cùng ghi một thư mục.
