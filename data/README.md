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
- Thư mục cũng lưu kèm **6 tệp ảnh minh họa `.png`**: 2 sơ đồ infographic giải phẫu MRI Alzheimer (`diagram.png` — lát cắt Coronal T1; `diagram 2.png` — 3 mặt cắt Coronal/Axial/Sagittal) và 4 phim chụp MRI gốc (`alzheimer-disease-1.png`, `alzheimer-disease-axial flair.png`, `alzheimer-disease-axial t2.png`, `alzheimer-disease-sagittal sag.png`).

---

## 1. Từ điển chi tiết theo từng nhóm cột

### 1.1 Nhóm Định danh & Đoàn hệ (ID / Cohort)

> [!WARNING]
> **Bắt buộc loại khỏi đầu vào mô hình** (`FORBIDDEN_COLS` trong `src/data/features.py`) để tránh học vẹt theo mã bệnh nhân hoặc nguồn bệnh viện.

| Cột | Có ở tệp | Ý nghĩa & Vai trò |
|---|---|---|
| `SYNTH_ID` | `01`–`06` (tất cả) | Mã định danh bệnh nhân mô phỏng duy nhất (2.175 ID chung cho `01`–`05`; 2.175 ID độc lập hoàn toàn cho `06`). Dùng để ghép bảng 1-1 và chia tập train/val/test nhất quán chống rò rỉ dữ liệu (*data leakage*). |
| `SYNTH_COHORT` | `04`, `05`, `06` | Tên đoàn hệ nguồn: `ADNI_based_synthetic` ở `04`–`05` và `ExternalHospital` ở `06`. |

---

### 1.2 Nhóm Nhân khẩu học & Di truyền

| Cột | Có ở tệp | Đơn vị / Giá trị | Ý nghĩa lâm sàng & Vai trò |
|---|---|---|---|
| `AGE` | `01`–`06` (tất cả) | Năm (`61,26–84,00` ở `04`) | Tuổi của đối tượng. Yếu tố nguy cơ hàng đầu của thoái hóa thần kinh; lưu ý tập ngoại viện `06` có phân bố tuổi cao hơn. |
| `PTGENDER` | `01`–`06` (tất cả) | `Male` / `Female` | Giới tính sinh học (được mã hóa `Male = 1.0`, `Female = 0.0` trong `src/data/features.py`). Có liên hệ với kích thước hộp sọ (`ICV` ở nam lớn hơn nữ). |
| `PTEDUCAT` | `01`–`06` (tất cả) | Năm (`11–19`) | Số năm học vấn chính quy. Thường đại diện cho *cognitive reserve* (dự trữ nhận thức). |
| `APOE4` | `04`, `05`, `06` | Số nguyên (`0`, `1`, `2`) | Số lượng alen **APOE $\varepsilon 4$** mang theo (`0`: không mang; `1`: dị hợp tử; `2`: đồng hợp tử). Đây là yếu tố nguy cơ di truyền mạnh nhất của bệnh Alzheimer khởi phát muộn. |

---

### 1.3 Nhóm Thể tích MRI tổng hợp (FreeSurfer) & Tỉ lệ chuẩn hóa `*_ICV_ratio`

Các biến thể tích MRI đo bằng phân đoạn ảnh T1-weighted (theo quy ước **ADNIMERGE / FreeSurfer**, đơn vị tham chiếu $\text{mm}^3$):

| Cột gốc | Miền giá trị (`04`) | Ý nghĩa giải phẫu & Xu hướng trong bệnh Alzheimer (`CN → MCI → AD`) |
|---|---|---|
| `Ventricles` | `15.366 – 82.498` | Thể tích hệ thống não thất (chứa dịch não tủy). Khi nhu mô não bị teo, não thất giãn rộng ra (**tăng** dần theo mức độ bệnh). |
| `Hippocampus` | `5.058 – 8.457` | Thể tích hồi hải mã — vùng cốt lõi cho trí nhớ, thường bị teo sớm và rõ rệt nhất trong Alzheimer (**giảm** dần). |
| `WholeBrain` | `856.290 – 1.196.551` | Tổng thể tích nhu mô não (**giảm** dần khi thoái hóa lan rộng). |
| `Entorhinal` | `2.330 – 4.505` | Thể tích vỏ não khứu trong (*entorhinal cortex*) — cửa ngõ kết nối hồi hải mã, tổn thương rất sớm trong Alzheimer (**giảm** dần). |
| `Fusiform` | `13.646 – 21.212` | Thể tích hồi thoi (*fusiform gyrus*) ở thùy thái dương–chẩm (**giảm** dần). |
| `MidTemp` | `14.118 – 24.165` | Thể tích hồi thái dương giữa (*middle temporal gyrus*) (**giảm** dần). |
| `ICV` | `1.322.537 – 1.768.560` | **Intracranial Volume (Tổng thể tích nội sọ):** Thể tích **khoang bên trong hộp sọ** (không bao gồm xương hộp sọ), tức là tổng thể tích chứa toàn bộ nhu mô não, dịch não tủy và màng não bên trong sọ. Vì khoang sọ người trưởng thành cố định theo kích thước đầu bẩm sinh và không co lại khi não teo, `ICV` được dùng làm **mẫu số chuẩn hóa kích thước đầu**. |

**Nhóm 6 cột tỉ lệ chuẩn hóa (`*_ICV_ratio`):**
- Gồm: `Ventricles_ICV_ratio`, `Hippocampus_ICV_ratio`, `WholeBrain_ICV_ratio`, `Entorhinal_ICV_ratio`, `Fusiform_ICV_ratio`, `MidTemp_ICV_ratio`.
- **Ý nghĩa:** Là **tỷ lệ thể tích của vùng não tương ứng chia cho tổng thể tích nội sọ `ICV`** ($\text{Volume} / \text{ICV}$, không thứ nguyên, sai lệch kiểm chứng trong dữ liệu $\le 5{,}35 \times 10^{-8}$). Phép chia này loại bỏ nhiễu do khác biệt kích thước đầu tự nhiên giữa các cá nhân (ví dụ giữa nam và nữ), giúp phản ánh mức độ teo não thực sự tương đối so với cỡ hộp sọ.
- **Lưu ý mô hình hóa:** Thể tích gốc và `*_ICV_ratio` có tương quan tuyến tính rất cao (ví dụ `corr(Ventricles, Ventricles_ICV_ratio) ≈ 0,983`), dễ gây đa cộng tuyến nếu đưa cả hai vào mô hình tuyến tính cùng lúc.

---

### 1.4 Nhóm Độ dày vỏ não (Schaefer 2018 — 200 vùng / 7 mạng lưới Yeo)

Đo độ dày chất xám vỏ não (đơn vị **mm**, ví dụ `Global_cortical_mean` $\approx 2{,}07\text{–}2{,}44\text{ mm}$) theo bản đồ phân vùng chức năng **Schaefer 2018** (200 vùng, 7 mạng lưới Yeo):

- **Quy ước đặt tên vùng đơn lẻ:** `<LH|RH>_<Network>_<Subregion>_<Index>`
  - `LH_` / `RH_`: Bán cầu trái (*Left Hemisphere*) / Bán cầu phải (*Right Hemisphere*).
  - **7 mạng lưới Yeo (`<Network>`):**
    - `Vis`: Mạng lưới thị giác (*Visual*).
    - `SomMot`: Mạng lưới cảm giác – vận động (*Somatomotor*).
    - `DorsAttn`: Mạng lưới chú ý lưng (*Dorsal Attention*).
    - `SalVentAttn`: Mạng lưới nổi bật / chú ý bụng (*Salience / Ventral Attention*).
    - `Limbic`: Hệ viền (*Limbic* — vùng thái dương cực, vỏ não trán ổ mắt, nhạy với thoái hóa sớm).
    - `Cont`: Mạng lưới kiểm soát điều hành (*Frontoparietal Control*).
    - `Default`: Mạng lưới chế độ mặc định (*Default Mode Network — DMN*, gồm `Temp`, `Par`, `PFC`, `pCunPCC`, `PHC`; đây là mạng lưới bị ảnh hưởng nặng nề trong Alzheimer).
- **Khác biệt giữa bảng `03`, `03b` và `04`–`06`:**
  - `03_cortical_thickness_reduced.csv`: Chỉ giữ **30 vùng** trọng tâm thuộc 2 mạng `Limbic` và `Cont`.
  - `03b_cortical_thickness_full.csv`: Có đầy đủ **200 vùng** (`100 LH_` + `100 RH_`) cùng **34 cột tổng hợp**:
    - 7 cột `LH_<Network>_mean` và 7 cột `RH_<Network>_mean`: Trung bình độ dày vỏ não theo từng mạng ở mỗi bán cầu.
    - 7 cột `Bilateral_<Network>_mean`: Trung bình hai bán cầu của từng mạng.
    - 7 cột `<Network>_asymmetry`: Chỉ số bất đối xứng trái–phải theo công thức $\frac{\text{LH\_mean} - \text{RH\_mean}}{(\text{LH\_mean} + \text{RH\_mean}) / 2}$ (sai lệch kiểm chứng $\le 4{,}22 \times 10^{-8}$).
    - 4 cột tiểu vùng DMN: `Default_Temporal_mean`, `Default_Parietal_mean`, `Default_pCunPCC_mean`, `Default_PHC_mean`.
    - `Default_combined_mean` và `Global_cortical_mean` (trung bình toàn vỏ não).
  - `04`, `05`, `06`: Chỉ giữ **5 cột tổng hợp của mạng `Default`** (`LH_Default_mean`, `RH_Default_mean`, `Bilateral_Default_mean`, `Default_asymmetry`, `Default_combined_mean`).

---

### 1.5 Nhóm Chỉ dấu sinh học đa phương thức (CSF & PET)

Chỉ xuất hiện ở các bảng **`04`**, **`05`** và **`06`**. Đây là nhóm biến đắt/xâm lấn nên bị thiếu tự nhiên ở `05` (~13,8%–15,7% mỗi cột) và thiếu nhiều hơn ở `06` (~22,9%–24,6% mỗi cột):

| Cột | Phương thức & Đơn vị | Miền giá trị (`04`) | Ý nghĩa sinh học & Xu hướng trong bệnh Alzheimer |
|---|---|---|---|
| `ABETA` | Dịch não tủy (CSF), $\text{pg/mL}$ (thang Elecsys) | `267,4 – 1.440,9` | **Amyloid-beta 42 ($\text{A}\beta_{42}$):** Đo nồng độ mảnh peptide $\text{A}\beta_{42}$ tự do trong dịch não tủy. Ở bệnh nhân Alzheimer, $\text{A}\beta_{42}$ kết tụ tạo mảng bám amyloid ngay trong nhu mô não nên lượng hòa tan thoát ra dịch não tủy **giảm** mạnh (**càng thấp càng nguy cơ cao**). |
| `TAU` | Dịch não tủy (CSF), $\text{pg/mL}$ | `118,7 – 498,1` | **Total Tau (t-Tau):** Đo tổng nồng độ protein Tau giải phóng vào dịch não tủy khi tế bào thần kinh bị tổn thương hoặc phá hủy. Phản ánh mức độ thoái hóa thần kinh nói chung (**tăng** ở AD). |
| `PTAU` | Dịch não tủy (CSF), $\text{pg/mL}$ | `9,0 – 55,0` | **Phosphorylated Tau (p-Tau181):** Đo dạng protein Tau bị phosphoryl hóa bất thường — thành phần chính tạo nên đám rối sợi thần kinh (*neurofibrillary tangles*) bên trong neuron. Đặc hiệu cho bệnh lý Alzheimer hơn so với `TAU` toàn phần (**tăng** ở AD). |
| `AMYLOID_PET` | Chụp PET, **SUVR** | `1,225 – 1,835` | **Amyloid PET:** Chụp cắt lớp phát xạ positron sử dụng chất đánh dấu gắn vào mảng bám amyloid (ví dụ Florbetapir/AV45), đo bằng tỉ lệ hấp thu chuẩn hóa (**SUVR** — *Standardized Uptake Value Ratio*). Phản ánh trực tiếp gánh nặng mảng bám amyloid tích tụ trong não (**tăng** ở AD). |
| `FDG` | Chụp PET, **SUVR** | `0,942 – 1,485` | **FDG-PET (Fluorodeoxyglucose PET):** Dùng đồng vị phóng xạ gắn phân tử tương tự glucose để đo tốc độ chuyển hóa năng lượng (glucose) của tế bào thần kinh. Khi tế bào thần kinh suy yếu hoặc chết ở bệnh nhân Alzheimer, mức tiêu thụ glucose giảm (**giảm** ở AD). |

---

### 1.6 Nhóm Biến đích (Targets) & Lưu ý chống rò rỉ dữ liệu

| Cột | Có ở tệp | Giá trị / Miền | Ý nghĩa & Quy tắc sử dụng |
|---|---|---|---|
| `DX` | `01`, `03`, `03b`, `04`, `05`, `06` | `CN`, `MCI`, `AD` | **Biến đích phân loại 3 lớp chính:** `CN` (*Cognitively Normal* — bình thường), `MCI` (*Mild Cognitive Impairment* — suy giảm nhận thức nhẹ), `AD` (*Alzheimer's Disease* — sa sút trí tuệ Alzheimer). Phân bố trên `01`–`05`: `MCI = 969`, `CN = 858`, `AD = 348`; trên `06`: `MCI = 974`, `CN = 824`, `AD = 377`. |
| `DX_AD_CN` | `01`, `03`, `03b`, `04`, `05`, `06` | `AD`, `CN`, `NaN` | **Nhãn nhị phân phụ:** Chỉ gán nhãn cho `AD` và `CN`; **100% các dòng `MCI` đều mang giá trị trống `NaN`** (969 dòng ở `01`–`05`, 974 dòng ở `06`). **Phải loại khỏi đầu vào** khi dự đoán `DX` vì chứa trực tiếp đáp án (`NaN` $\Leftrightarrow$ `MCI`). |
| `MMSE` | `02`, `03`, `03b`, `04`, `05`, `06` | `14,66 – 30,00` | **Mini-Mental State Examination:** Điểm sàng lọc nhận thức (thang chuẩn `0–30`, điểm càng thấp suy giảm nhận thức càng nặng). Dùng làm biến đích hồi quy ở bảng `02`; **phải loại khỏi đầu vào** khi dự đoán `DX` để giữ thiết lập so sánh công bằng dựa trên dấu ấn sinh học/hình ảnh học. |

---

## 2. Ma trận hiện diện nhóm cột theo tệp & Ánh xạ bộ đặc trưng

### 2.1 Nhóm cột có mặt trong từng tệp CSV

| Nhóm cột | `01` | `02` | `03` | `03b` | `04` | `05` | `06` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `SYNTH_ID` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SYNTH_COHORT` | — | — | — | — | ✓ | ✓ | ✓ |
| Nhân khẩu học (`AGE`, `PTGENDER`, `PTEDUCAT`) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Di truyền (`APOE4`) | — | — | — | — | ✓ | ✓ | ✓ |
| Thể tích MRI gốc (7) + `*_ICV_ratio` (6) | ✓ | ✓ | — | ✓ | ✓ | ✓ | ✓ |
| Độ dày vỏ não rút gọn (30 vùng `Limbic`/`Cont`) | — | — | ✓ | ✓ | — | — | — |
| Độ dày vỏ não đầy đủ (200 vùng + 34 tổng hợp) | — | — | — | ✓ | — | — | — |
| Tóm tắt mạng `Default` (5 cột) | — | — | — | ✓ | ✓ | ✓ | ✓ |
| Chỉ dấu sinh học CSF & PET (5 cột) | — | — | — | — | ✓ | ✓ *(thiếu)* | ✓ *(thiếu)* |
| Đích phân loại (`DX`, `DX_AD_CN`) | ✓ | — | ✓ | ✓ | ✓ | ✓ | ✓ |
| Đích nhận thức (`MMSE`) | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

### 2.2 Ánh xạ bộ đặc trưng trong mã nguồn (`src/configs/dataset_configs.py`)

- `C1` (`C1_FEATURES`, **9 cột**): `AGE`, `PTGENDER`, `PTEDUCAT` + 6 cột `*_ICV_ratio`.
- `C2a` / `C2b` trong ablation Mục 4.1 (`report.md`): `C2a_Cortical_30` (**33 cột** trên bảng `03`, không có 6 tỉ lệ `*_ICV_ratio`) và `C2b_Cortical_Full` (**243 cột** trên bảng `03b`, gồm `C1` + 200 vùng Schaefer + 34 đặc trưng tổng hợp). *(Riêng trong `src/data/features.py` khi chạy bảng `01`, `C2a` = 16 cột gồm cả `RAW_VOL_FEATURES`, còn `C2b` = 9 cột `*_ICV_ratio`.)*
- `C3` (`C3_FEATURES`, **15 cột**): `C1` + `APOE4` + 5 cột mạng `Default` (`DEFAULT_NET_FEATURES`).
- `C4` / `C5` (`BASE_FEATURES`, **20 cột**): `C3` + 5 chỉ dấu sinh học (`ABETA`, `TAU`, `PTAU`, `AMYLOID_PET`, `FDG`).
- `All27` (`ALL27_FEATURES`, **27 cột**): `BASE_FEATURES` (20) + 7 cột thể tích MRI gốc (`RAW_VOL_FEATURES`).
