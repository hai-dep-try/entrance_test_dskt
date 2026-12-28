# `src/` — Mã nguồn lõi (theo kiến trúc `LeoGrin/tabular-benchmark`)

Mã nguồn Python được tách module rõ ràng để chạy lặp lại hoàn toàn trên CPU:

- `configs/`: Cấu hình đường dẫn, bộ đặc trưng (`dataset_configs.py`) và tham số từng họ mô hình (`model_configs/baseline_config.py`, `tree_config.py`, `gbdt_config.py`, `gpu_models_config.py`).
- `data/`: Nạp dữ liệu, chia tập `dev`/`test` theo `SYNTH_ID` (`loader.py`) và tạo ma trận đặc trưng `C1..C5`, `C2b`, `All27` (`features.py`).
- `models/`: Wrapper chuẩn `fit`/`predict_proba` cho CPU (`wrappers.py`), nhánh GPU tùy chọn (`gpu_wrappers.py`), tối ưu ngưỡng `OOF-Tuned` và stacking (`calibration.py`).
- `evaluation/`: Tính `Macro-F1`, `MAUC`, `BCA`, recall từng lớp và lỗi nhảy cóc `AD ↔ CN` (`metrics.py`).
- `launch_benchmarks/`: Gồm 9 script chạy benchmark và pipeline mở rộng:
  - `launch_benchmarks.py`: Đọc bảng cấu hình CSV trong `sweeps/` để chạy hàng loạt.
  - `run_part3_classic_prob.py`: Xác suất cổ điển phi tuyến Phần 3 (`GaussianNB`, `LDA`, `QDA_Reg03`, `Spline_LogReg`, `Poly2_LogReg`).
  - `run_part3_glm_boosting.py`: `GLM + Residual Boosting` Phần 3 (`GLM+XGB`, `GLM+CB`, `GLM+LGB`).
  - `run_part4_ablation_all6.py`: Tổng hợp và chạy ablation `C1–C5` + `C2b` cho 6 họ mô hình đối chứng với `Baseline LR` (Mục 4.1).
  - `run_ext06_baselines.py`: `Baseline_LR_All27`, `Spline_LogReg_All27` trên `05 → 06`.
  - `run_ext06_lr_c5.py`: `Baseline_LR_C5` đối chứng trên `06` (20 biến `C5`).
  - `run_ext06_glm_boosting.py`: Optuna 2 giai đoạn `GLM + Residual Boosting` trên `05 → 06`.
  - `run_ext06_part3_families.py`: Đối chứng các họ mô hình Phần 3 trên `All27` (`05 → 06`).
  - `run_ext06_boosted.py`: Pipeline `All27` + CatBoost 3-seed + Stacking trên `05 → 06`.
- `run_experiment.py`: Entrypoint CLI để chạy nhanh 1 mô hình bất kỳ.

### Lệnh chạy nhanh (từ thư mục gốc repo)
```bash
# Chạy 1 thí nghiệm đơn lẻ
python -m src.run_experiment --dataset 01 --features C1 --model catboost_tuned --folds 5

# Chạy toàn bộ ma trận benchmark Phần 3 (CPU)
python -m src.launch_benchmarks.launch_benchmarks --sweep src/launch_benchmarks/sweeps/part3_benchmark_matrix.csv --out results/benchmarks/part3_cpu_summary.csv

# Chạy các họ mô hình bổ sung Phần 3, ablation 6 họ Mục 4.1 & ngoại viện 05 -> 06
python -m src.launch_benchmarks.run_part3_classic_prob
python -m src.launch_benchmarks.run_part3_glm_boosting
python -m src.launch_benchmarks.run_part4_ablation_all6
python -m src.launch_benchmarks.run_ext06_baselines
python -m src.launch_benchmarks.run_ext06_lr_c5
python -m src.launch_benchmarks.run_ext06_glm_boosting
python -m src.launch_benchmarks.run_ext06_part3_families
python -m src.launch_benchmarks.run_ext06_boosted
```
