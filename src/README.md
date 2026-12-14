# `src/` — Mã nguồn lõi (theo kiến trúc `LeoGrin/tabular-benchmark`)

Mã nguồn Python được tách module rõ ràng để chạy lặp lại hoàn toàn trên CPU:

- `configs/`: Cấu hình đường dẫn, bộ đặc trưng (`dataset_configs.py`) và tham số từng họ mô hình (`model_configs/baseline_config.py`, `tree_config.py`, `gbdt_config.py`, `gpu_models_config.py`).
- `data/`: Nạp dữ liệu, chia tập `dev`/`test` theo `SYNTH_ID` (`loader.py`) và tạo ma trận đặc trưng `C1..C5`, `C2b`, `All27` (`features.py`).
- `models/`: Wrapper chuẩn `fit`/`predict_proba` cho CPU (`wrappers.py`), nhánh GPU tùy chọn (`gpu_wrappers.py`), tối ưu ngưỡng `OOF-Tuned` và stacking (`calibration.py`).
- `evaluation/`: Tính `Macro-F1`, `MAUC`, `BCA`, `Accuracy`, `LogLoss`, recall từng lớp và lỗi `AD ↔ CN` (`metrics.py`).
- `launch_benchmarks/`: Đọc bảng cấu hình CSV trong `sweeps/` để chạy hàng loạt (`launch_benchmarks.py`) và chạy pipeline mở rộng `05 → 06` (`run_ext06_boosted.py`).
- `run_experiment.py`: Entrypoint CLI để chạy nhanh 1 mô hình bất kỳ.

### Lệnh chạy nhanh (từ thư mục gốc repo)
```bash
# Chạy 1 thí nghiệm đơn lẻ
python -m src.run_experiment --dataset 01 --features C1 --model catboost_tuned --folds 5

# Chạy toàn bộ ma trận benchmark Phần 3 (CPU)
python -m src.launch_benchmarks.launch_benchmarks --sweep src/launch_benchmarks/sweeps/part3_benchmark_matrix.csv --out results/benchmarks/part3_cpu_summary.csv
```
