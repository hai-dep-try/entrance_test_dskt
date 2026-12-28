# `analyses/` — Script phân tích & tổng hợp báo cáo

Chứa các script Python giúp tái tạo nhanh các tệp chia tập, bảng tổng hợp, kiểm định lỗi và biểu đồ từ thư mục `results/`:

| Tệp script | Chức năng chính | Đầu ra |
|---|---|---|
| `generate_splits.py` | Xuất danh sách `SYNTH_ID` theo `dev`/`test` và các fold CV (`SEED=42`). | `results/splits/synth_id_splits.csv` |
| `generate_summary_tables.py` | Gộp các bảng kết quả Phần 3, Phần 4 và ngoại viện `06`. | `results/benchmarks/combined_summary_report.csv` |
| `error_analysis_report.py` | Chạy kiểm định lỗi `TabPFN` (Mục 3.4) & in bảng lỗi `E1–E5` (Mục 4.3). | In ra màn hình |
| `generate_figures.py` | Vẽ biểu đồ tổng hợp so sánh Macro-F1 Phần 3 & Phần 4. | `results/part4_charts/summary_benchmark_overview.png` |
| `generate_report_story_charts.py` | Vẽ biểu đồ EDA trên `dev_01` và tỷ lệ thiếu dữ liệu `05` vs `06`. | `results/part1_eda_charts/01_eda_dev01_story.png`, `results/part2_missing_charts/01_missingness_05_vs_06.png` |
| `generate_part1_all_features_eda.py` | Vẽ lưới biểu đồ violin toàn bộ 9 biến bảng `01` (`dev_01`) và 8 biến mới bảng `04` (`dev_04`). | `results/part1_eda_charts/02_eda_dev01_all_features.png`, `03_eda_dev04_multimodal_features.png` |
| `generate_part3_charts.py` | Vẽ biểu đồ đối chiếu 6 họ mô hình, lỗi 3 mô hình top đầu và tầm quan trọng biến `TabPFN`. | `results/part3_charts/01_part3_family_vs_baseline_lr.png`, `02_part3_error_comparison_3models.png`, `03_tabpfn_feature_importance_and_errors.png` |
| `generate_part3_6family_error_chart.py` | Đối chứng cấu trúc lỗi trên `test_01` giữa 6 đại diện họ mô hình (Mục 3.4 Tầng 2). | `results/part3_charts/02_part3_error_comparison_6families.png` |
| `generate_part3_mci_boxplot.py` | Vẽ biểu đồ hộp kiểm tra giả thuyết lỗi lớp `MCI` của `TabPFN v3.5`. | `results/part3_charts/04_tabpfn_mci_error_boxplot.png` |
| `generate_part4_6family_chart.py` | Vẽ biểu đồ ablation đa phương thức `C1 → C5` giữa 6 họ mô hình và `Baseline LR` (Mục 4.1). | `results/part4_charts/01_part4_6families_ablation_vs_lr.png` |
| `generate_part4_ext06_all27_chart.py` | Vẽ biểu đồ đối chứng 6 họ mô hình trên ngoại viện `06` (`All27`) so với `Baseline_LR_All27`. | `results/part4_charts/02_part4_ext06_all27_vs_lr.png` |
| `generate_part4_ext06_6family_error_chart.py` | Đối chứng tổng lỗi, lỗi `AD ↔ CN` và độ nhạy thiếu biomarker giữa 6 họ trên `06`. | `results/part4_charts/03_part4_ext06_6family_error_comparison.png`, `part4_ext06_6families_error_summary.csv` |
| `generate_part4_ext06_cm_and_5cases.py` | Vẽ lưới ma trận nhầm lẫn 2×3 của 6 họ mô hình và trích 5 ca sai đồng thuận 6/6 kèm trung vị chuẩn 3 lớp. | `results/part4_charts/04_part4_ext06_6family_confusion_matrices.png`, `part4_ext06_5_shared_error_cases.csv` |
| `regenerate_ext06_fig1.py` | Tái tạo biểu đồ tổng quan `OOF` nội bộ vs ngoại viện `06` (`Ext06`). | `results/part4_tabpfn_ext06_outputs/fig1_oof_vs_ext06_overview.png` |
| `regenerate_tabpfn_thinking_fig.py` | Tái tạo biểu đồ kết quả `TabPFN v3.5 Thinking Mode` (`All27`, `effort="max"`). | `results/part4_tabpfn_thinking_outputs/` |

### Cách chạy (từ thư mục gốc repo)
```bash
python analyses/generate_splits.py
python analyses/generate_summary_tables.py
python analyses/generate_part1_all_features_eda.py
python analyses/generate_part3_6family_error_chart.py
python analyses/generate_part4_6family_chart.py
python analyses/generate_part4_ext06_all27_chart.py
python analyses/generate_part4_ext06_6family_error_chart.py
python analyses/generate_part4_ext06_cm_and_5cases.py
```
