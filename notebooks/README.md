# `notebooks/` — Sổ tay thực nghiệm theo thứ tự

Các notebook chính được đánh số thứ tự để dễ theo dõi và tái lập:

- **Chạy trên CPU local:**
  - `01_eda_and_missingness.ipynb`: Khám phá 7 bảng dữ liệu, đối chiếu thiếu `04` vs `05` và kiểm tra nhiễu (Mục 1 & 2 trong `report.md`).
  - `02_part3_local_models.ipynb`: Chạy toàn bộ nhánh CPU Phần 3 trên bảng `01` thông qua `src/`.
  - `04_part4_ext06_error_and_charts.ipynb`: Notebook phân tích lỗi ngoại viện ban đầu trên bảng `06` (bản đối chứng cuối cùng của cả 6 họ mô hình trong `report.md` Mục 4.3 được tái tạo bởi `analyses/generate_part4_ext06_*.py`).
- **`kaggle/` (Chạy trên Kaggle/Colab GPU T4, kết quả CSV đã lưu sẵn trong `results/`):**
  - `03a_part3_nn_realmlp_modernnca_gpu.ipynb`: `RealMLP_TD`, `ModernNCA_Ens`, `NN_Blend`.
  - `03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb`: `TabPFN v3.5`, `TabICL v2`, `Causilo 1.5`.
  - `03c_part4_ablation_tabpfn_gpu.ipynb`: `TabPFN v3.5` ablation `C2a`, `C3`, `C4`, `C5`.
  - `03d_part4_ext06_tabpfn_gpu.ipynb`: `TabPFN v3.5` ngoại viện `05 → 06`.
  - `03e_part4_ext06_tabpfn_thinking_api.ipynb`: `TabPFN Thinking Mode` (`tabpfn-client`, `effort="max"`, `All27`, 5-fold OOF) ngoại viện `05 → 06`.
  - `03f_part4_gpu_modernnca_and_tabpfn_c2b.ipynb`: `ModernNCA_Ens` & `RealMLP_TD` (Phần 4.1 `C1–C5` + `C2b` và Phần 4.3 ngoại viện `05 → 06` `All27`), kèm `TabPFN v3.5 C2b` tùy chọn (cần `TABPFN_TOKEN`).
- **`legacy_archive/`:** Lưu trữ nguyên vẹn 19 notebook gốc ban đầu để đối chiếu khi cần.
