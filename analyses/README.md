# `analyses/` — Script phân tích & tổng hợp báo cáo

Chứa các script Python giúp tái tạo nhanh các tệp chia tập, bảng tổng hợp, kiểm định lỗi và biểu đồ từ thư mục `results/`:

| Tệp script | Chức năng chính | Đầu ra |
|---|---|---|
| `generate_splits.py` | Xuất danh sách `SYNTH_ID` theo `dev`/`test` và các fold CV (`SEED=42`). | `results/splits/synth_id_splits.csv` |
| `generate_summary_tables.py` | Gộp các bảng kết quả Phần 3, Phần 4 và ngoại viện `06`. | `results/benchmarks/combined_summary_report.csv` |
| `error_analysis_report.py` | Chạy kiểm định Mann-Whitney U trên lỗi `TabPFN` (Mục 3.4) & in bảng lỗi `E1–E5` (Mục 4.3). | In ra màn hình |
| `generate_figures.py` | Vẽ biểu đồ tổng hợp so sánh Macro-F1 Phần 3 & Phần 4. | `results/part4_charts/summary_benchmark_overview.png` |

### Cách chạy (từ thư mục gốc repo)
```bash
python analyses/generate_splits.py
python analyses/generate_summary_tables.py
python analyses/error_analysis_report.py
python analyses/generate_figures.py
```
