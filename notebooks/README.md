# `notebooks/` — Sổ tay thực nghiệm theo thứ tự

Các notebook chính được đánh số thứ tự để dễ theo dõi và tái lập:

- **Chạy trên CPU local:**
  - `01_eda_and_missingness.ipynb`: Khám phá 7 bảng dữ liệu, đối chiếu thiếu `04` vs `05` và kiểm tra nhiễu (Mục 1 & 2 trong `report.md`).
  - `02_part3_local_models.ipynb`: Chạy toàn bộ nhánh CPU Phần 3 trên bảng `01` thông qua `src/`.
  - `04_part4_ext06_error_and_charts.ipynb`: Giải phẫu 929 lỗi (`E1–E5`) và đối chiếu 3 họ mô hình trên bảng `06`.
- **`kaggle/` (Chạy trên Kaggle GPU T4x2 — kết quả CSV đã được lưu sẵn trong `results/`):**
  - `03a_part3_nn_realmlp_modernnca_gpu.ipynb`: `RealMLP_TD`, `ModernNCA_Ens`, `NN_Blend`.
  - `03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb`: `TabPFN v3.5`, `TabICL v2`, `Causilo 1.5`.
  - `03c_part4_ablation_tabpfn_gpu.ipynb`: `TabPFN v3.5` ablation `C2a`, `C3`, `C4`, `C5`.
  - `03d_part4_ext06_tabpfn_gpu.ipynb`: `TabPFN v3.5` ngoại viện `05 → 06`.
  - `03e_part4_ext06_tabpfn_thinking_api.ipynb`: `TabPFN Thinking Mode` (`tabpfn-client`, `effort="max"`, `All27`, 5-fold OOF) ngoại viện `05 → 06`.
  - `03f_part4_gpu_modernnca_and_tabpfn_c2b.ipynb`: `TabPFN v3.5` (`C2b`, 243 biến), `ModernNCA_Ens` (Phần 4.1 `C1–C5` + `C2b` và Phần 4.4 ngoại viện `05 → 06` `All27`), cùng `RealMLP_TD` tùy chọn.
- **`legacy_archive/`:** Lưu trữ nguyên vẹn 19 notebook gốc ban đầu để đối chiếu khi cần.
