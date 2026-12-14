# `data/` — Dữ liệu gốc

Thư mục chứa **7 bảng dữ liệu mô phỏng** (2.175 dòng mỗi bảng) dùng cho toàn bộ bài đánh giá:

| Tệp CSV | Số cột | Vai trò chính |
|---|---:|---|
| `01_mri_summary_dx.csv` | 19 | Bảng chính (bắt buộc) dự đoán 3 lớp `CN`, `MCI`, `AD` (`DX`). |
| `02_mri_summary_mmse.csv` | 18 | Đặc trưng MRI tổng hợp và điểm nhận thức `MMSE` (mở rộng hồi quy). |
| `03_cortical_thickness_reduced.csv` | 37 | Độ dày vỏ não rút gọn (30 vùng `Limbic` / `Cont`). |
| `03b_cortical_thickness_full.csv` | 254 | Độ dày vỏ não đầy đủ (200 vùng Schaefer + tổng hợp mạng lưới). |
| `04_multimodal_complete.csv` | 32 | Đa phương thức đầy đủ (MRI + `APOE4` + mạng `Default` + 5 biomarker CSF/PET). |
| `05_multimodal_missing.csv` | 32 | Đa phương thức có thiếu dữ liệu tự nhiên (~14%–16% ở 5 biến CSF/PET). |
| `06_external_hospital.csv` | 32 | Dữ liệu bệnh viện ngoài (tuổi cao hơn, thiếu ~23%–25% biomarker) để kiểm chứng *domain shift*. |

- **Lưu ý chia tập:** `01`–`05` dùng chung **100% tập `SYNTH_ID`**, còn `06` có **0 `SYNTH_ID` trùng** với `01`–`05`.
- Không chỉnh sửa trực tiếp các file trong thư mục này.
