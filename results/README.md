# `results/` — Kết quả thí nghiệm, cache Kaggle GPU & biểu đồ

Thư mục gom toàn bộ tệp CSV dự đoán, bảng tổng hợp và hình vẽ sinh ra từ mã nguồn & notebook:

- `splits/synth_id_splits.csv`: Danh sách `SYNTH_ID` theo phần chia `dev_01` (1.740), `test_01` (435) và fold CV (`SEED = 42`).
- `benchmarks/`: Bảng tổng hợp từ `src/launch_benchmarks/` và `analyses/generate_summary_tables.py` (`part3_cpu_summary.csv`, `part3_classic_prob_summary.csv`, `part3_glm_boosting_summary.csv`, `combined_summary_report.csv`, `runs/`).
- `part1_eda_charts/`, `part2_missing_charts/`, `part3_charts/`: Biểu đồ EDA trên `dev_01`, tỷ lệ thiếu `05` vs `06`, đối chiếu 6 họ mô hình (`02_part3_error_comparison_6families.png`) và biểu đồ hộp `MCI` (`04_tabpfn_mci_error_boxplot.png`).
- `tabpfn_test_preds.csv`: Dự đoán test Phần 3 của `TabPFN v3.5 (OOF-Tuned)` trên `test_01`.
- `part4_catboost_outputs/` & `part4_et_outputs/`: Kết quả ablation `C1–C5 + C2b` cho `CatBoost_tuned` và `ET_tuned`.
- `part4_tabpfn_outputs/`, `part4_tabpfn_ext06_outputs/` & `part4_tabpfn_thinking_outputs/`: Cache dự đoán OOF/Test từ Kaggle GPU T4x2 và `TabPFN v3.5 Thinking Mode` API (`All27`, `effort="max"`) để máy CPU tái tạo đầy đủ bảng so sánh.
- `part4_ext06_outputs/`: Kết quả kiểm chứng ngoại viện `05 → 06` (`part4_ext06_summary.csv`, `part4_ext06_baselines_summary.csv`, `part4_ext06_glm_boosting_summary.csv`, `part4_ext06_part3_families_summary.csv`, `part4_ext06_optuna_summary.csv`), bảng lỗi `E1–E5`, mô hình `All27 + Stacking` và biểu đồ.
- `part4_charts/`: Các biểu đồ đối chiếu và `summary_benchmark_overview.png`.
