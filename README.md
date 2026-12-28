# ADNI Synthetic Tabular Benchmark (`entrance_test_dskt`)

Dự án phân tích dữ liệu MRI mô phỏng và dự đoán nhãn chẩn đoán bệnh Alzheimer (`CN`, `MCI`, `AD`) trên 6 họ mô hình (`Baseline LR`, `Cây & GBDT`, `Xác suất cổ điển phi tuyến`, `GLM + Residual Boosting`, `Tabular Neural Networks` và `Tabular Foundation Models`).
- **Repository:** `https://github.com/hai-dep-try/entrance_test_dskt.git`
- **Báo cáo chính:** [report.md](report.md) *(bản PDF biên dịch từ LaTeX cục bộ không đẩy lên GitHub)*
- **Đề bài & tiêu chí chấm:** [guide.md](guide.md)
- **Seed cố định toàn dự án:** `SEED = 42`
- **Chỉ số thống nhất trong báo cáo:** `Macro-F1` (chủ đạo), `MAUC`, `BCA` và số lỗi nhảy cóc `AD ↔ CN` (kèm `CV / OOF Macro-F1` để kiểm tra không rò rỉ dữ liệu).
- **Danh sách phân chia ID chuẩn:** [results/splits/synth_id_splits.csv](results/splits/synth_id_splits.csv) (`dev_01 = 1.740`, `test_01 = 435`, 0 trùng ID; `06_external_hospital.csv = 2.175` ngoại viện độc lập).

---

## 1. Cấu trúc thư mục & Điều hướng nhanh

| Thư mục | Hướng dẫn chi tiết | Mô tả ngắn |
|---|---|---|
| [`data/`](data/README.md) | [data/README.md](data/README.md) | 7 tệp CSV gốc (`01`–`06`), 2.175 dòng mỗi bảng |
| [`docs/`](docs/README.md) | [docs/README.md](docs/README.md) | Tài liệu tham khảo PDF (ADNI, Schaefer 2018, TADPOLE) |
| [`src/`](src/README.md) | [src/README.md](src/README.md) | Mã nguồn modular (`configs`, `data`, `models`, `evaluation`, `launch_benchmarks`) |
| [`analyses/`](analyses/README.md) | [analyses/README.md](analyses/README.md) | Script tạo split `SYNTH_ID`, gộp bảng, kiểm định lỗi & vẽ biểu đồ |
| [`notebooks/`](notebooks/README.md) | [notebooks/README.md](notebooks/README.md) | Notebook đánh số thứ tự (`01`–`04`), nhánh `kaggle/` (`03a`–`03f`) & `legacy_archive/` |
| [`results/`](results/README.md) | [results/README.md](results/README.md) | Toàn bộ output CSV, cache GPU (Kaggle/Colab) & biểu đồ |

```text
entrance_test_dskt/
├── README.md
├── requirements.txt                   # Phiên bản thư viện CPU đã kiểm chứng
├── requirements-gpu.txt               # Thư viện bổ sung cho nhánh GPU (Kaggle/Colab)
├── guide.md / report.md / qa_notes.md
├── data/                              # 7 tệp CSV gốc (tự hỗ trợ cả data/ và data/entrance_test/)
├── docs/                              # Tài liệu tham khảo (ADNI, Schaefer 2018, TADPOLE, TabPFN, ModernNCA)
├── src/                               # Kiến trúc lõi kiểu LeoGrin/tabular-benchmark
│   ├── configs/
│   │   ├── dataset_configs.py         # Đường dẫn, bộ đặc trưng (C1..C5, All27), SEED=42
│   │   └── model_configs/             # baseline_config, tree_config, gbdt_config, gpu_models_config
│   ├── data/                          # loader.py (split theo SYNTH_ID), features.py
│   ├── models/                        # wrappers.py (CPU), gpu_wrappers.py (GPU), calibration.py
│   ├── evaluation/                    # metrics.py (Macro-F1, MAUC, BCA, Recall, AD <-> CN)
│   ├── launch_benchmarks/
│   │   ├── sweeps/                    # part3_benchmark_matrix.csv, part4_ablation_matrix.csv
│   │   ├── launch_benchmarks.py       # Chạy sweep từ CSV
│   │   ├── run_part3_classic_prob.py  # Xác suất cổ điển phi tuyến Phần 3 (Spline, Poly2, QDA)
│   │   ├── run_part3_glm_boosting.py  # GLM + Residual Boosting Phần 3 (XGB/CB/LGB)
│   │   ├── run_part4_ablation_all6.py # Tổng hợp ablation C1..C5 & C2b cho 6 họ (Mục 4.1)
│   │   ├── run_ext06_baselines.py     # Baseline_LR_All27 & Spline_LogReg_All27 (05 -> 06)
│   │   ├── run_ext06_lr_c5.py         # Baseline_LR_C5 đối chứng trên 06 (20 biến C5)
│   │   ├── run_ext06_glm_boosting.py  # Optuna 2 giai đoạn GLM + Residual Boosting (05 -> 06)
│   │   ├── run_ext06_part3_families.py # Đối chứng các họ Phần 3 trên All27 (05 -> 06)
│   │   └── run_ext06_boosted.py       # Pipeline mở rộng 05 -> 06 (All27 + CatBoost 3-seed + Stacking)
│   └── run_experiment.py              # CLI chạy 1 thí nghiệm đơn lẻ
├── analyses/                          # Script sinh split, tổng hợp bảng, phân tích lỗi & vẽ biểu đồ
│   ├── generate_splits.py
│   ├── generate_summary_tables.py
│   ├── error_analysis_report.py
│   ├── generate_figures.py
│   ├── generate_report_story_charts.py
│   ├── generate_part1_all_features_eda.py
│   ├── generate_part3_charts.py
│   ├── generate_part3_6family_error_chart.py
│   ├── generate_part3_mci_boxplot.py
│   ├── generate_part4_6family_chart.py
│   ├── generate_part4_ext06_all27_chart.py
│   ├── generate_part4_ext06_6family_error_chart.py
│   ├── generate_part4_ext06_cm_and_5cases.py
│   ├── regenerate_ext06_fig1.py
│   └── regenerate_tabpfn_thinking_fig.py
├── notebooks/                         # Notebook đánh số thứ tự rõ ràng
│   ├── 01_eda_and_missingness.ipynb
│   ├── 02_part3_local_models.ipynb
│   ├── 04_part4_ext06_error_and_charts.ipynb
│   ├── kaggle/                        # 03a..03f chạy trên Kaggle/Colab GPU T4 / TabPFN API
│   └── legacy_archive/                # Lưu trữ các notebook gốc ban đầu
└── results/                           # Toàn bộ output CSV, cache GPU & biểu đồ
```

---

## 2. Cài đặt môi trường

Yêu cầu **Python 3.14.4** (hoặc Python 3.10+ tương thích):

```bash
git clone https://github.com/hai-dep-try/entrance_test_dskt.git
cd entrance_test_dskt
pip install -r requirements.txt
```

Nếu muốn chạy lại nhánh mô hình nền tảng bảng & mạng nơ-ron trên **Kaggle GPU T4x2**, cài thêm:

```bash
pip install -r requirements-gpu.txt
```

*(Đường dẫn dữ liệu mặc định là `data/`. Hệ thống cũng tự nhận diện `data/entrance_test/` hoặc biến môi trường `ENTRANCE_TEST_DATA_DIR`.)*

---

## 3. Hướng dẫn chạy & tái tạo kết quả

### Luồng 1: Chạy 100% trên CPU Local (Khuyên dùng để chấm bài)

1. **Tạo và kiểm tra tập chia `SYNTH_ID` (`SEED = 42`):**
   ```bash
   python analyses/generate_splits.py
   ```
   Xuất ra `results/splits/synth_id_splits.csv` (`dev_01 = 1.740`, `test_01 = 435`).

2. **Chạy benchmark Phần 3 (`01_mri_summary_dx.csv`, 9 đặc trưng `C1`) gồm `DummyClassifier`, `LR`, `RF`, `ET`, `HGB`, `LightGBM`, `CatBoost`, cùng các họ xác suất phi tuyến & `GLM + Residual Boosting`:**
   ```bash
   python -m src.launch_benchmarks.launch_benchmarks --sweep src/launch_benchmarks/sweeps/part3_benchmark_matrix.csv --out results/benchmarks/part3_cpu_summary.csv
   python -m src.launch_benchmarks.run_part3_classic_prob
   python -m src.launch_benchmarks.run_part3_glm_boosting
   ```

3. **Chạy ablation Phần 4 trên CPU (`C1` → `C5` + `C2b` cho 6 họ mô hình, đối chứng `Baseline LR`):**
   ```bash
   python -m src.launch_benchmarks.launch_benchmarks --sweep src/launch_benchmarks/sweeps/part4_ablation_matrix.csv --out results/benchmarks/part4_ablation_cpu_summary.csv
   python -m src.launch_benchmarks.run_part4_ablation_all6
   ```

4. **Chạy pipeline mở rộng `05 → 06` (`Baseline_LR_All27`, `Baseline_LR_C5`, `Spline_LogReg_All27`, `GLM + Residual Boosting`, các họ Phần 3 trên `All27`, `CatBoost 3-seed + Stacking`):**
   ```bash
   python -m src.launch_benchmarks.run_ext06_baselines
   python -m src.launch_benchmarks.run_ext06_lr_c5
   python -m src.launch_benchmarks.run_ext06_glm_boosting
   python -m src.launch_benchmarks.run_ext06_part3_families
   python -m src.launch_benchmarks.run_ext06_boosted
   ```

5. **Tái tạo bảng tổng hợp, kiểm định phân tích lỗi & biểu đồ báo cáo:**
   ```bash
   python analyses/generate_summary_tables.py
   python analyses/error_analysis_report.py
   python analyses/generate_figures.py
   python analyses/generate_report_story_charts.py
   python analyses/generate_part1_all_features_eda.py
   python analyses/generate_part3_charts.py
   python analyses/generate_part3_6family_error_chart.py
   python analyses/generate_part3_mci_boxplot.py
   python analyses/generate_part4_6family_chart.py
   python analyses/generate_part4_ext06_all27_chart.py
   python analyses/generate_part4_ext06_6family_error_chart.py
   python analyses/generate_part4_ext06_cm_and_5cases.py
   ```

6. **Hoặc chạy 1 cấu hình đơn lẻ bất kỳ qua CLI:**
   ```bash
   python -m src.run_experiment --dataset 05 --features C5 --model catboost_tuned --folds 5
   ```

---

### Luồng 2: Thứ tự chạy Notebook (CPU + Kaggle GPU T4x2)

| Thứ tự | Notebook | Môi trường | Nội dung chính | Cache / Output liên kết |
|---:|---|---|---|---|
| **01** | [01_eda_and_missingness.ipynb](notebooks/01_eda_and_missingness.ipynb) | CPU | EDA 7 bảng, đối chiếu `04` vs `05`, kiểm tra nhiễu & `SYNTH_ID` | Khớp Mục 1 & 2 trong `report.md` |
| **02** | [02_part3_local_models.ipynb](notebooks/02_part3_local_models.ipynb) | CPU | Chạy toàn bộ nhánh CPU Phần 3 trên `01_mri_summary_dx.csv` | `results/benchmarks/part3_cpu_summary.csv` |
| **03a** | [03a_part3_nn_realmlp_modernnca_gpu.ipynb](notebooks/kaggle/03a_part3_nn_realmlp_modernnca_gpu.ipynb) | Kaggle GPU T4 | `RealMLP_TD`, `ModernNCA_Ens`, `NN_Blend` (Phần 3) | Mục 3.3 trong `report.md` |
| **03b** | [03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb) | Kaggle GPU T4 | `TabPFN v3.5`, `TabICL v2`, `Causilo 1.5` (Phần 3) | `results/tabpfn_test_preds.csv` |
| **03c** | [03c_part4_ablation_tabpfn_gpu.ipynb](notebooks/kaggle/03c_part4_ablation_tabpfn_gpu.ipynb) | Kaggle GPU T4 | `TabPFN v3.5` Ablation `C2a`, `C3`, `C4`, `C5` | `results/part4_tabpfn_outputs/` |
| **03d** | [03d_part4_ext06_tabpfn_gpu.ipynb](notebooks/kaggle/03d_part4_ext06_tabpfn_gpu.ipynb) | Kaggle GPU T4 | `TabPFN v3.5` ngoại viện `05 → 06` | `results/part4_tabpfn_ext06_outputs/` |
| **03e** | [03e_part4_ext06_tabpfn_thinking_api.ipynb](notebooks/kaggle/03e_part4_ext06_tabpfn_thinking_api.ipynb) | Prior Labs API (`tabpfn-client`) | `TabPFN Thinking` (`effort="max"`, `All27`, 5-fold OOF) `05 → 06` | `results/part4_tabpfn_thinking_outputs/` |
| **03f** | [03f_part4_gpu_modernnca_and_tabpfn_c2b.ipynb](notebooks/kaggle/03f_part4_gpu_modernnca_and_tabpfn_c2b.ipynb) | Colab / Kaggle GPU T4 | `ModernNCA_Ens` & `RealMLP_TD` (Phần 4.1 `C1–C5`/`C2b` & Phần 4.3 `All27`), kèm `TabPFN C2b` tùy chọn | `results/part4_gpu_outputs/` |
| **04** | [04_part4_ext06_error_and_charts.ipynb](notebooks/04_part4_ext06_error_and_charts.ipynb) | CPU | Notebook phân tích lỗi ngoại viện ban đầu trên bảng `06` | `results/part4_ext06_outputs/` |

> **Lưu ý:** Toàn bộ kết quả CSV xuất ra từ Kaggle/Colab GPU và API ở bước `03a–03f` đã được lưu sẵn trong `results/`, nên người chấm dùng máy CPU vẫn tái tạo đầy đủ bảng tổng hợp, ma trận nhầm lẫn và phân tích lỗi mà không cần bật GPU hay nhập `TABPFN_TOKEN` / `HF_TOKEN`.

---

## 4. Ánh xạ yêu cầu `guide.md` & `report.md`

| Phần trong `guide.md` / `report.md` | Mã nguồn / Notebook tái lập | Tệp kết quả đầu ra |
|---|---|---|
| Mục 1 & 2 (EDA 7 bảng, violin plot `dev_01`/`dev_04`, thiếu `04` vs `05`, nhiễu) | `notebooks/01_eda_and_missingness.ipynb`, `analyses/generate_part1_all_features_eda.py` | `results/part1_eda_charts/`, `results/part2_missing_charts/` |
| Mục 3.2 (Chia tập `dev_01`/`test_01` theo `SYNTH_ID`) | `analyses/generate_splits.py` | `results/splits/synth_id_splits.csv` |
| Mục 3.3 (6 họ mô hình / 37 cấu hình, 21 đại diện trên `01`) | `src/launch_benchmarks/sweeps/part3_benchmark_matrix.csv`, `run_part3_classic_prob.py`, `run_part3_glm_boosting.py`, `notebooks/kaggle/03a..03b` | `results/benchmarks/`, `results/tabpfn_test_preds.csv` |
| Mục 3.4 (Phân tích lỗi 3 tầng trực quan & 4 cặp bệnh nhân) | `analyses/generate_part3_charts.py`, `analyses/generate_part3_6family_error_chart.py`, `analyses/generate_part3_mci_boxplot.py`, `analyses/error_analysis_report.py` | `results/part3_charts/`, `results/tabpfn_test_preds.csv` |
| Mục 4.1 (Ablation `C1–C5` + `C2b` đối chứng 6 họ với `Baseline LR`) | `src/launch_benchmarks/run_part4_ablation_all6.py`, `notebooks/kaggle/03c`, `notebooks/kaggle/03f`, `analyses/generate_part4_6family_chart.py` | `results/part4_charts/01_part4_6families_ablation_vs_lr.png`, `results/part4_gpu_outputs/`, `results/part4_tabpfn_outputs/` |
| Mục 4.3 (Ngoại viện `05 → 06` `All27`, 6 họ mô hình, ma trận nhầm lẫn 2×3 & 5 ca sai đồng thuận 6/6) | `notebooks/kaggle/03e`, `notebooks/kaggle/03f`, `run_ext06_baselines.py`, `run_ext06_lr_c5.py`, `run_ext06_glm_boosting.py`, `run_ext06_part3_families.py`, `run_ext06_boosted.py`, `analyses/generate_part4_ext06_*.py` | `results/part4_tabpfn_thinking_outputs/`, `results/part4_gpu_outputs/`, `results/part4_ext06_outputs/`, `results/part4_charts/` |
