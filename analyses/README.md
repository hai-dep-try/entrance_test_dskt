# `analyses/` — Script phân tích & tổng hợp báo cáo

Chứa các script Python giúp tái tạo nhanh các tệp chia tập, bảng tổng hợp, kiểm định lỗi và biểu đồ từ thư mục `results/`:

| Tệp script | Chức năng chính | Đầu ra |
|---|---|---|
| `generate_splits.py` | Xuất danh sách `SYNTH_ID` theo `dev`/`test` và các fold CV (`SEED=42`). | `results/splits/synth_id_splits.csv` |
| `generate_summary_tables.py` | Gộp các bảng kết quả Phần 3, Phần 4 và ngoại viện `06`. | `results/benchmarks/combined_summary_report.csv` |
| `error_analysis_report.py` | Chạy kiểm định lỗi `TabPFN` (Mục 3.4) & in bảng lỗi `E1–E5` (Mục 4.3). | In ra màn hình |
| `generate_figures.py` | Vẽ biểu đồ tổng hợp so sánh Macro-F1 Phần 3 & Phần 4. | `results/part4_charts/summary_benchmark_overview.png` |
| `generate_report_story_charts.py` | Vẽ biểu đồ EDA trên `dev_01` và tỷ lệ thiếu dữ liệu `05` vs `06`. | `results/part1_eda_charts/01_eda_dev01_story.png`, `results/part2_missing_charts/01_missingness_05_vs_06.png` |
| `generate_part3_charts.py` | Vẽ biểu đồ đối chiếu 6 họ mô hình, lỗi 3 mô hình top đầu và tầm quan trọng biến `TabPFN`. | `results/part3_charts/01_part3_family_vs_baseline_lr.png`, `02_part3_error_comparison_3models.png`, `03_tabpfn_feature_importance_and_errors.png` |
| `generate_part3_6family_error_chart.py` | Đối chứng cấu trúc lỗi trên `test_01` giữa 6 đại diện họ mô hình (Mục 3.4 Tầng 2). | `results/part3_charts/02_part3_error_comparison_6families.png` |
| `generate_part3_mci_boxplot.py` | Vẽ biểu đồ hộp kiểm tra giả thuyết lỗi lớp `MCI` của `TabPFN v3.5`. | `results/part3_charts/04_tabpfn_mci_error_boxplot.png` |
| `regenerate_ext06_fig1.py` | Tái tạo biểu đồ tổng quan `OOF` nội bộ vs ngoại viện `06` (`Ext06`). | `results/part4_tabpfn_ext06_outputs/fig1_oof_vs_ext06_overview.png` |

### Cách chạy (từ thư mục gốc repo)
```bash
python analyses/generate_splits.py
python analyses/generate_summary_tables.py
python analyses/error_analysis_report.py
python analyses/generate_figures.py
```
