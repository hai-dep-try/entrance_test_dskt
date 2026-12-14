# `results/` — Kết quả thí nghiệm, cache Kaggle GPU & biểu đồ

Thư mục gom toàn bộ tệp CSV dự đoán, bảng tổng hợp và hình vẽ sinh ra từ mã nguồn & notebook:

- `splits/synth_id_splits.csv`: Danh sách `SYNTH_ID` theo phần chia `dev_01` (1.740), `test_01` (435) và fold CV (`SEED = 42`).
- `benchmarks/`: Bảng tổng hợp từ `src/launch_benchmarks/` và `analyses/generate_summary_tables.py` (`part3_cpu_summary.csv`, `combined_summary_report.csv`).
- `tabpfn_test_preds.csv`: Dự đoán test Phần 3 của `TabPFN v3.5 (OOF-Tuned)` trên `test_01`.
- `part4_catboost_outputs/` & `part4_et_outputs/`: Kết quả ablation `C1–C5 + C2b` cho `CatBoost_tuned` và `ET_tuned`.
- `part4_tabpfn_outputs/` & `part4_tabpfn_ext06_outputs/`: Cache dự đoán OOF/Test từ Kaggle GPU T4x2 để máy CPU tái tạo được toàn bộ bảng so sánh.
- `part4_ext06_outputs/`: Kết quả kiểm chứng ngoại viện `05 → 06`, bảng lỗi `E1–E5`, và mô hình `All27 + Stacking`.
- `part4_charts/`: Các biểu đồ đối chiếu và `summary_benchmark_overview.png`.
