# Báo cáo Phân tích Dữ liệu MRI Mô phỏng và Dự đoán Nhãn Chẩn đoán (DX)

**Mã nguồn / Notebook tái lập:** [01_eda_and_missingness.ipynb](notebooks/01_eda_and_missingness.ipynb) (SEED = 42, Python 3.14.4, pandas 3.0.5, scikit-learn 1.9.0, scipy 1.17.1)

---

## 1. Hiểu dữ liệu và phân tích khám phá (EDA)

### 1.1 Tổng quan 7 bảng dữ liệu và kiểm tra trùng SYNTH_ID

| Tệp                               | Số dòng | Số cột | SYNTH_ID duy nhất | Cột đích tiềm năng | Số ô thiếu | Tỷ lệ thiếu (%) | Vai trò chính                                |
| :-------------------------------- | ------: | -----: | ----------------: | :----------------- | ---------: | --------------: | :------------------------------------------- |
| 01_mri_summary_dx.csv             |   2.175 |     19 |             2.175 | DX, DX_AD_CN       |        969 |           2,34% | Bảng bắt buộc dự đoán 3 lớp DX               |
| 02_mri_summary_mmse.csv           |   2.175 |     18 |             2.175 | MMSE               |          0 |           0,00% | Bài toán hồi quy mở rộng (MMSE)              |
| 03_cortical_thickness_reduced.csv |   2.175 |     37 |             2.175 | DX, DX_AD_CN, MMSE |        969 |           1,20% | Độ dày vỏ não rút gọn (30 vùng)              |
| 03b_cortical_thickness_full.csv   |   2.175 |    254 |             2.175 | DX, DX_AD_CN, MMSE |        969 |           0,18% | Độ dày vỏ não mở rộng (200 vùng + tổng hợp)  |
| 04_multimodal_complete.csv        |   2.175 |     32 |             2.175 | DX, DX_AD_CN, MMSE |        969 |           1,39% | Bản đa phương thức đầy đủ (đối chứng cho 05) |
| 05_multimodal_missing.csv         |   2.175 |     32 |             2.175 | DX, DX_AD_CN, MMSE |      2.575 |           3,70% | Bản đa phương thức có thiếu dữ liệu CSF/PET  |
| 06_external_hospital.csv          |   2.175 |     32 |             2.175 | DX, DX_AD_CN, MMSE |      3.535 |           5,08% | Bệnh viện ngoài (khảo sát *domain shift*)    |

**Mức độ trùng SYNTH_ID và tác động tới ghép/chia dữ liệu:**
* Khi kiểm tra SYNTH_ID, em thấy các tệp 01 đến 05 (gồm 01, 02, 03, 03b, 04, 05) có **tập SYNTH_ID trùng khớp 100%** (2.175 / 2.175 ID). Nhờ vậy em có thể ghép bảng (merge) 1-1 theo SYNTH_ID để kết hợp nhiều phương thức, nhưng đồng thời em cũng **bắt buộc phải chia train/validation/test nhất quán theo SYNTH_ID** nếu mở rộng sang nhiều tệp để tránh rò rỉ dữ liệu (*data leakage*).
* Riêng 06_external_hospital.csv có **0 SYNTH_ID trùng** với nhóm 01–05, nên em dùng tệp này làm tập kiểm tra ngoại viện độc lập.

---

### 1.2 Từ điển dữ liệu (tóm tắt theo nhóm cột)

| Nhóm cột                          | Cột đại diện                                                                                            | Ý nghĩa giả định & Vai trò                                                                                                       | Đơn vị tham chiếu                                      | Cách kiểm chứng & Độ chắc chắn                                                                                                                |
| :-------------------------------- | :------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------- |
| **Định danh / Cohort**            | SYNTH_ID, SYNTH_COHORT                                                                                  | Mã đối tượng duy nhất & tên đoàn hệ (ADNI_based_synthetic). Loại khỏi đầu vào mô hình.                                           | Không đơn vị                                           | nunique() = 2.175 trên cả 7 bảng. **Chắc chắn**.                                                                                              |
| **Nhân khẩu học & Di truyền**     | AGE, PTGENDER, PTEDUCAT, APOE4                                                                          | Tuổi, giới tính (Female/Male), năm học vấn, số alen $\text{APOE }\varepsilon4$ (0/1/2).                                          | Năm / số alen                                          | Đối chiếu ADNIMERGE (docs/petersen2010.pdf). **Chắc chắn**.                                                                                   |
| **MRI tổng hợp (FreeSurfer)**     | Ventricles, Hippocampus, WholeBrain, Entorhinal, Fusiform, MidTemp, ICV                                 | Thể tích các vùng não liên quan thoái hóa thần kinh và thể tích nội sọ (ICV).                                                    | $\text{mm}^3$ (suy luận theo ADNIMERGE)                | Kiểm tra xu hướng teo não theo DX. *Chưa chắc chắn 100% đơn vị gốc do CSV không kèm metadata.*                                                |
| **Tỉ lệ MRI / ICV**               | Hippocampus_ICV_ratio, Ventricles_ICV_ratio, ...                                                        | Thể tích chuẩn hóa theo ICV để giảm nhiễu kích thước đầu.                                                                        | Không thứ nguyên                                       | Kiểm chứng bằng code: Volume / ICV khớp \*_ICV_ratio (sai lệch $\le 5,35\times 10^{-8}$). **Chắc chắn**.                                      |
| **Độ dày vỏ não (Schaefer 2018)** | LH_Limbic_OFC_1, RH_Cont_PFCl_1, LH_Default_pCunPCC_1, \*_mean, Global_cortical_mean, Default_asymmetry | Độ dày vỏ não theo **200 vùng (100 LH_, 100 RH_), 7 mạng lưới Yeo** (Vis, SomMot, DorsAttn, SalVentAttn, Limbic, Cont, Default). | $\text{mm}$ (Global_cortical_mean $\approx 2,07–2,44$) | Đối chiếu docs/bhx179.pdf. Kiểm chứng: 03b có đúng 200 vùng; Default_asymmetry = (LH - RH)/((LH + RH)/2) (sai lệch $\le 4,22\times 10^{-8}$). |
| **Sinh học đa phương thức**       | ABETA, TAU, PTAU, AMYLOID_PET, FDG                                                                      | Chỉ dấu dịch não tủy (CSF) và chụp PET (chỉ có ở 04, 05, 06).                                                                    | CSF: $\text{pg/mL}$; PET: SUVR                         | Khoảng giá trị khớp thang Elecsys CSF & PET SUVR trong ADNI. *Giả định cùng đơn vị ADNI.*                                                     |
| **Biến đích (Targets)**           | DX, DX_AD_CN, MMSE                                                                                      | DX (CN/MCI/AD), DX_AD_CN (AD/CN), MMSE (điểm nhận thức).                                                                         | MMSE: 0–30                                             | Kiểm tra bảng chéo DX vs DX_AD_CN và miền MMSE (14,66–30,00). **Chắc chắn**.                                                                  |

---

### 1.3 Phân tích sâu bảng 01_mri_summary_dx.csv (trên tập phát triển dev_01)

Để tránh rò rỉ dữ liệu khi dùng nhãn DX để khảo sát đặc trưng, em chia phân tầng bảng 01 (2.175 mẫu) theo DX (SEED = 42) thành **tập phát triển dev_01 (80% = 1.740 mẫu)** và **tập kiểm tra nội bộ test_01 (20% = 435 mẫu)**:
* Phân bố dev_01: CN = 686 (39,43%), MCI = 775 (44,54%), AD = 279 (16,03%).
* Phân bố test_01: CN = 172, MCI = 194, AD = 69 (0 ID trùng giữa dev và test).

**3 phát hiện chính em quan sát được trên `dev_01` (đối chiếu thêm `dev_04`):**

![EDA trên dev_01: mất cân bằng lớp, chồng lấn MCI và đa cộng tuyến ICV](results/part1_eda_charts/01_eda_dev01_story.png)

![Phân bố toàn bộ 9 đặc trưng Bảng 01 theo nhãn DX (dev_01, n=1.740)](results/part1_eda_charts/02_eda_dev01_all_features.png)

![Phân bố 8 đặc trưng đa phương thức mới trên Bảng 04 theo nhãn DX (dev_04, n=1.740)](results/part1_eda_charts/03_eda_dev04_multimodal_features.png)

1. **Mất cân bằng lớp `DX`:** Em thấy `AD` chỉ chiếm `16,03%` (`n=279`), thấp hơn khá nhiều so với `MCI` (`44,54%`) và `CN` (`39,43%`).  
   **Quyết định của em:** Em chia `stratify=DX`, đánh giá bằng `Macro-F1`/`BCA`/Recall từng lớp và cân nhắc `class_weight="balanced"`.
2. **Teo não đơn điệu nhưng `MCI` chồng lấn mạnh:** Trên `dev_01`, em quan sát được `Hippocampus/ICV` (`1,18`), `Entorhinal/ICV` (`1,14`), `MidTemp/ICV` (`0,93`) và `Ventricles/ICV` (`0,92`) tách lớp tốt hơn rõ so với `AGE` (`0,46`) hay `PTEDUCAT` (`0,02`), trong khi thang đo giữa các biến chênh tới $10^9$ lần. Khi mở rộng sang `dev_04`, em thấy **`AMYLOID_PET` (`1,62`) và `ABETA` (`1,21`)** cùng gen `APOE4` (tỷ lệ mang `≥ 1` alen tăng từ `26,1%` ở `CN` lên `68,8%` ở `AD`) tách lớp mạnh hơn hẳn, còn `Default_asymmetry` (`0,17`) rất yếu.  
   **Quyết định của em:** Em giữ bộ biến teo não cốt lõi, chuẩn hóa bằng `StandardScaler`, kiểm tra lại giả thuyết chồng lấn `MCI` ở Phần 3.4 và mở rộng sang dữ liệu đa phương thức ở Phần 4.
3. **Đa cộng tuyến gốc vs `*_ICV_ratio` & nhiễu cỡ hộp sọ:** Em kiểm tra thấy tương quan giữa hai nhóm biến rất cao (`r = 0,84–0,98`) và `ICV` Nam (`1,546M`) > Nữ (`1,513M`).  
   **Quyết định của em:** Em ưu tiên dùng `*_ICV_ratio` trong mô hình tuyến tính và tránh đưa đồng thời cả 2 nhóm biến.

---

## 2. Đánh giá dữ liệu thiếu và nhiễu

### 2.1 Đối chiếu `04_multimodal_complete.csv` và `05_multimodal_missing.csv`

![Tỷ lệ thiếu 5 biến CSF/PET trên 05 vs 06 và theo nhóm DX](results/part2_missing_charts/01_missingness_05_vs_06.png)

* **Tỷ lệ thiếu tăng mạnh từ nội bộ sang ngoại viện:** Khi kiểm tra bảng `05`, em thấy chỉ có 5 biến CSF/PET bị thiếu (`13,75%–15,68%`, `1.174/2.175 = 53,98%` mẫu thiếu ≥1 biến; nhân khẩu học & MRI đủ 100%). Sang bảng `06`, em nhận thấy tỷ lệ này vọt lên `22,90%–24,60%` (`74,39%` mẫu thiếu ≥1 biến).
* **Giải thích `DX_AD_CN` trống:** Em kiểm tra chéo thì thấy toàn bộ `969` ô thiếu ở `DX_AD_CN` đều ứng **1-1 với `DX == MCI`** (vì nhãn nhị phân này chỉ gán cho `AD` và `CN`).
* **Giả thuyết & giới hạn:** Theo em, dữ liệu thiếu khá giống ngẫu nhiên độc lập theo từng xét nghiệm đắt hoặc xâm lấn; em cũng để ý nhóm `AD` thiếu nhỉnh hơn nhẹ ở `PTAU` (`19,35%`) và `FDG` (`17,56%`), nên sẽ cần kiểm tra thêm nếu muốn khẳng định giả định `MAR`.

### 2.2 Kiểm tra nhiễu và tính nhất quán
1. **Dòng/ID trùng lặp:** Em kiểm tra cả 7 bảng thì thấy 0 dòng trùng và 0 SYNTH_ID trùng.
2. **Nhất quán giữa cột gốc và cột dẫn xuất (Volume / ICV vs \*_ICV_ratio):** Em tính lại công thức trên bảng 01 và thấy sai lệch tuyệt đối tối đa chỉ là 5,35e-08 (0 dòng lệch > 1e-6).
3. **Miền giá trị & ngoại lệ (1.5 × IQR):** AGE (61,26–84,00), PTEDUCAT (11–19), MMSE (14,66–30,00, 0 giá trị ngoài [0, 30]), 0 thể tích $\le 0$. Em thấy tỷ lệ điểm ngoại lệ 1.5 × IQR ở các biến MRI chỉ dao động 0,92%–1,70%, có vẻ là phân bố tự nhiên nên em giữ nguyên.

### 2.3 Chiến lược xử lý dữ liệu thiếu cho 05
* **Lựa chọn của em:** Với mô hình tuyến tính hoặc khoảng cách, em dùng SimpleImputer(strategy="median", add_indicator=True) (học median trên train rồi mới áp dụng lên val/test/dữ liệu mới); còn với mô hình cây thì em tận dụng những mô hình xử lý NaN tự nhiên (HistGradientBoostingClassifier, CatBoost).
* **Rủi ro em lưu ý:** Việc điền median sẽ làm giảm phương sai của biến CSF/PET và có thể làm mờ ranh giới nếu tỷ lệ thiếu thay đổi mạnh ở dữ liệu mới (giống như ở 06_external_hospital.csv, tỷ lệ thiếu CSF/PET tăng lên 22,90%–24,60%).

---

## 3. Dự đoán nhãn DX và đánh giá

### 3.1 Thiết lập bài toán
* Em dùng bảng 01_mri_summary_dx.csv để dự đoán 3 lớp CN, MCI, AD. Em loại bỏ SYNTH_ID, DX_AD_CN (và không dùng MMSE).
* Nhóm đặc trưng em sử dụng gồm 9 đặc trưng.
### 3.2 Chia dữ liệu
Em chia phân tầng theo DX và giữ nguyên SYNTH_ID (SEED = 42):

| Tập dữ liệu | Tổng số mẫu | CN | MCI | AD |
| :--- | :---: | :---: | :---: | :---: |
| dev_01 (5-fold Stratified CV) | 1.740 | 686 | 775 | 279 |
| test_01 (Kiểm tra độc lập) | 435 | 172 | 194 | 69 |

### 3.3 Chỉ số đánh giá, 6 họ mô hình & Bảng so sánh kết quả trên Bảng 1 (`01_mri_summary_dx.csv`)

#### Bộ 3 chỉ số đánh giá thống nhất (em tham khảo từ TADPOLE Challenge, `docs/2002.03419v2.pdf`)
Vì lớp `AD` chỉ chiếm `16,03%`, em thấy `Accuracy` rất dễ bị đánh lừa bởi hai lớp đa số (`MCI`, `CN`). Nên ở toàn bộ các bảng `3.3`, `4.1` và `4.3`, em thống nhất dùng **3 chỉ số** (kèm **`CV / OOF Macro-F1`** ở `3.3` và `4.3` để đảm bảo chọn mô hình không rò rỉ dữ liệu):
* **Macro-F1 (chủ đạo):** Là trung bình không trọng số của F1 trên 3 lớp `CN`, `MCI`, `AD`, giúp em cân bằng cả Precision lẫn Recall và phạt nặng nếu mô hình bỏ sót lớp hiếm `AD`.
* **MAUC (Macro One-vs-Rest ROC-AUC):** Dùng để đo chất lượng **xếp hạng xác suất trước khi cắt ngưỡng** (không phụ thuộc vào `OOF-Tuned`), giúp em nhìn ra nội lực tách lớp thật sự của từng mô hình.
* **BCA (Balanced Accuracy):** Là trung bình Recall của 3 lớp **sau khi cắt ngưỡng**, chỉ số này em thấy khá dễ giải thích về mặt lâm sàng (*"trung bình mỗi nhóm bệnh bắt đúng bao nhiêu %"*).

#### Động lực lựa chọn mô hình (hành trình khám phá của em)
Ban đầu em xuất phát từ mốc tuyến tính `Baseline LR`, các mô hình xác suất cổ điển (`Spline_LogReg`, `Poly2_LogReg`, `QDA_Reg03`) và nhóm cây/GBDT quen thuộc (`RF`, `ET`, `HGB`, `LightGBM`, `CatBoost`). Vì muốn đa dạng hóa các họ mô hình để đối chứng toàn diện hơn trên dữ liệu bảng y sinh, em tìm hiểu thêm từ các nguồn bên ngoài:
* **Từ bảng benchmark TALENT:** Em biết đến hai nhánh hiện đại cho dữ liệu bảng cỡ nhỏ (`n ≈ 2.000`), gồm nhóm **Tabular Foundation Models** (`TabPFN v3.5`, `TabICL v2`, `Causilo 1.5`) và nhóm **mạng nơ-ron chuyên xử lý dữ liệu bảng** (`ModernNCA_Ens`, `RealMLP_TD`). Kết hợp với bài báo của Ye và cộng sự (2026) trên dữ liệu ADNI/TADPOLE, em thấy `TabPFN` rất phù hợp cho bài toán thiếu dữ liệu và cần tối ưu ngưỡng xác suất (`OOF-Tuned`) để cải thiện các lớp thiểu số.
* **Từ giải pháp hạng 2 trên Kaggle (Playground S6E11):** Em học được ý tưởng **`GLM + Residual Boosting`**: dùng hồi quy Logistic làm nền xác suất tuyến tính ổn định, sau đó để các cây boosting nông (độ sâu 2 đến 3) chỉ sửa phần sai lệch phi tuyến còn sót lại. Từ gợi ý này, em triển khai `GLM+XGB`, `GLM+CB` và `GLM+LGB` ở cả Phần 3 lẫn kiểm chứng ngoại viện `06` ở Phần 4.

#### Giới thiệu 6 họ mô hình em đưa vào đối chứng
1. **Tuyến tính (`Baseline LR`, `LR Tuned`):** Em dùng Logistic Regression trên dữ liệu đã chuẩn hóa `StandardScaler` với `class_weight="balanced"` làm mốc chuẩn (*baseline*) cho dễ diễn giải và kiểm tra ranh giới tuyến tính.
2. **Cây & GBDT (`RF`, `ET`, `HGB`, `LightGBM`, `CatBoost`):** Nhóm mô hình cây và boosting khá quen thuộc trên dữ liệu bảng; riêng `CatBoost` và `HGB` em chọn thêm vì xử lý `NaN` tự nhiên khi chuyển sang bảng `05`/`06`.
3. **Xác suất cổ điển phi tuyến (`Spline_LogReg`, `Poly2_LogReg`, `QDA_Reg03`):** Em thử mở rộng mô hình xác suất bằng spline mượt, tương tác bậc 2 và biên quyết định bậc 2 để nắm bắt phi tuyến nhẹ trên tập nhỏ mà không cần dùng cây hay GPU.
4. **`GLM + Residual Boosting` (`GLM+XGB`, `GLM+CB`, `GLM+LGB`):** Em ghép cây phần dư nông lên nền xác suất Logistic Regression để tận dụng độ ổn định của mô hình tuyến tính cùng khả năng bắt phi tuyến cục bộ của GBDT.
5. **Tabular Neural Networks (`RealMLP_TD`, `ModernNCA_Ens`):** Em thử thêm các mạng nơ-ron chuyên biệt cho dữ liệu bảng (nhúng số học PLR, chuẩn hóa và neighborhood metric learning) để so sánh với nhóm cây và mô hình nền tảng.
6. **Tabular Foundation Models (`TabPFN v3.5`, `TabICL v2`, `Causilo 1.5`):** Là các Transformer **học theo ngữ cảnh (*in-context learning*)** được huấn luyện trước (*pretrain*) trên hàng triệu bảng dữ liệu tổng hợp. Riêng **`TabPFN v3.5`** em thấy rất hợp với bài toán y sinh cỡ nhỏ (`n ≈ 2.000`, `9–27` biến, nhiều nhiễu và chồng lấn) vì cho xác suất tốt, ít cần tinh chỉnh siêu tham số và xử lý được `NaN` tự nhiên.

Em cho tất cả mô hình chạy trên cùng **9 đặc trưng** (`AGE`, `PTGENDER`, `PTEDUCAT` + 6 `*_ICV_ratio`), đánh giá bằng 5-fold Stratified CV trên `dev_01` ($n = 1{,}740$) rồi kiểm tra độc lập trên `test_01` ($n = 435$), sắp xếp giảm dần theo **Test Macro-F1**:

|  Rank  | Mô hình                                                                                         | Cấu hình chính                                                              | 5-fold CV Macro-F1 | Test Macro-F1 | Test MAUC  |  Test BCA  |
| :----: | :---------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------- | :----------------: | :-----------: | :--------: | :--------: |
| **1** | **TabPFN v3.5 (OOF-Tuned)** ([tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb))       | tabpfn 10.3.0, GPU T4, OOF weights (AD: 1.380, CN: 0.827, MCI: 0.793)       |       0.4995       |  **0.5743**   |   0.7350   | **0.5689** |
| **2** | **GLM+XGB (OOF-Tuned)** ([run_part3_glm_boosting.py](src/launch_benchmarks/run_part3_glm_boosting.py)) | LogReg(C=1.0) + XGB residual (depth=3, eta=0.02, λ=15), OOF-Tuned           |       0.4873       |    0.5544     |   0.7231   |   0.5581   |
| **3** | **TFM_Blend (OOF-Tuned)** ([tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb))         | Soft-voting (TabPFN_32est + TabICL_v2 + Causilo_1.5), OOF-Tuned             |       0.5004       |    0.5540     |   0.7358   |   0.5482   |
| **4** | **Causilo 1.5 (OOF-Tuned)** ([tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb))       | causilo 1.5.1, GPU T4, OOF weights (1.328/0.876/0.796)                      |       0.4985       |    0.5536     |   0.7352   |   0.5469   |
| **5** | **Spline_LogReg (OOF-Tuned)** ([run_part3_classic_prob.py](src/launch_benchmarks/run_part3_classic_prob.py)) | Spline(n_knots=3, degree=3) + LogReg(C=0.5), OOF-Tuned                      |       0.4958       |    0.5518     |   0.7275   |   0.5518   |
| **6** | **ModernNCA_Ens (OOF-Tuned)** ([nn_kaggle.ipynb](notebooks/kaggle/03a_part3_nn_realmlp_modernnca_gpu.ipynb))     | 5-seed PLR+ResMLP+SNS (sr=0.5, do=0.15, dh=128), OOF (1.465/0.756/0.779)    |     **0.5023**     |    0.5513     |   0.7138   |   0.5426   |
| **7** | **NN_Blend (OOF-Tuned)** ([nn_kaggle.ipynb](notebooks/kaggle/03a_part3_nn_realmlp_modernnca_gpu.ipynb))          | Soft-voting (RealMLP_TD + ModernNCA_Ens), OOF-Tuned                         |       0.4883       |    0.5513     |   0.7263   |   0.5491   |
| **8** | **GLM+CB (OOF-Tuned)** ([run_part3_glm_boosting.py](src/launch_benchmarks/run_part3_glm_boosting.py)) | LogReg(C=1.0) + CatBoost residual (depth=3, lr=0.02, l2=15), OOF-Tuned      |       0.4911       |    0.5505     |   0.7221   |   0.5416   |
| **9** | **GLM+LGB (OOF-Tuned)** ([run_part3_glm_boosting.py](src/launch_benchmarks/run_part3_glm_boosting.py)) | LogReg(C=1.0) + LightGBM residual (depth=3, lr=0.02, λ=15), OOF-Tuned       |       0.4914       |    0.5501     |   0.7236   |   0.5508   |
| **10** | **TabICL v2 (OOF-Tuned)** ([tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb))         | tabicl 2.2.1 (v2-20260212), n_estimators=8, OOF weights (1.407/0.832/0.761) |       0.5005       |    0.5494     | **0.7363** |   0.5447   |
| **11** | **Poly2_LogReg (OOF-Tuned)** ([run_part3_classic_prob.py](src/launch_benchmarks/run_part3_classic_prob.py)) | PolynomialFeatures(degree=2) + LogReg(C=0.01), OOF-Tuned                    |       0.4935       |    0.5451     |   0.7283   |   0.5450   |
| **12** | **QDA_Reg03 (OOF-Tuned)** ([run_part3_classic_prob.py](src/launch_benchmarks/run_part3_classic_prob.py)) | QuadraticDiscriminantAnalysis(reg_param=0.3), OOF-Tuned                     |       0.4979       |    0.5366     |   0.7245   |   0.5413   |
| **13** | **RealMLP_TD (OOF-Tuned)** ([nn_kaggle.ipynb](notebooks/kaggle/03a_part3_nn_realmlp_modernnca_gpu.ipynb))        | pytabkit RealMLP_TD_Classifier, OOF weights (1.254/0.931/0.814)             |       0.4781       |    0.5259     |   0.7242   |   0.5256   |
| **14** | **TabPFN v3.5 (Default)** ([tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb)) | tabpfn 10.3.0, GPU T4, default argmax *(đối chứng OOF-Tuned)*               |  0.4559 ± 0.0370   |    0.5229     |   0.7350   |   0.5077   |
| **15** | **ET_tuned** ([et_model.ipynb](notebooks/legacy_archive/et_model.ipynb))                        | class_weight="balanced", max_depth=12, min_samples_leaf=1                   |  0.4789 ± 0.0220   |    0.5169     |   0.7137   |   0.5272   |
| **16** | **CatBoost_tuned (OOF-Tuned)** (Local)                                                          | depth=4, l2_leaf_reg=7, Balanced, OOF (0.662/1.084/1.254)                   |       0.4792       |    0.5106     |   0.7163   |   0.4978   |
| **17** | **LGBM_tuned (OOF-Tuned)** (Local)                                                              | max_depth=3, num_leaves=15, reg_lambda=1.0, OOF (0.860/1.078/1.062)         |       0.4730       |    0.5098     |   0.7104   |   0.5294   |
| **18** | **HGB (Tuned)** ([hgb_model.ipynb](notebooks/legacy_archive/hgb_model.ipynb))                   | lr=0.05, max_depth=3, max_iter=200, min_samples_leaf=20, balanced           |  0.4662 ± 0.0209   |    0.4990     |   0.7017   |   0.5388   |
| **19** | **RF_tuned** ([rf_model.ipynb](notebooks/legacy_archive/rf_model.ipynb))                        | class_weight="balanced_subsample", max_depth=12, min_samples_leaf=5         |  0.4695 ± 0.0333   |    0.4976     |   0.7077   |   0.5006   |
| **20** | **Baseline LR** ([baseline_lr.ipynb](notebooks/legacy_archive/baseline_lr.ipynb))               | StandardScaler, class_weight="balanced", max_iter=1000                      |  0.4620 ± 0.0231   |    0.4875     |   0.7225   |   0.5424   |
| **21** | **DummyClassifier (Majority Baseline)** ([part3_benchmark_matrix.csv](src/launch_benchmarks/sweeps/part3_benchmark_matrix.csv)) | strategy="most_frequent" (lớp phổ biến nhất MCI)                            |       0.2054       |    0.2056     |   0.5000   |   0.3333   |

*(Ghi chú: Trong bảng trên em chọn 21 cấu hình đại diện tốt nhất cho từng mô hình cùng các mốc đối chứng `TabPFN v3.5 (Default)`, `Baseline LR` và `DummyClassifier`; toàn bộ 37 cấu hình chi tiết em lưu đầy đủ tại `results/benchmarks/`.)*

### 3.4 Phân tích kết quả và phân tích lỗi (quy trình 3 tầng)

Để phần phân tích nhất quán và bám sát `guide.md`, em đánh giá kết quả và lỗi trên `test_01` ($n = 435$) từ tổng quan đến chi tiết theo **3 tầng** (so sánh bằng `Macro-F1`/`MAUC`/`BCA`, số mẫu `n` và trung vị trực quan, không phụ thuộc kiểm định thống kê phức tạp):

#### Tầng 1: Đối chiếu 6 họ mô hình với `Baseline LR`

![Đối chiếu đại diện tốt nhất của 6 họ mô hình với Baseline LR trên test_01](results/part3_charts/01_part3_family_vs_baseline_lr.png)

* **Tuyến tính (`Baseline LR`):** Đạt `5-fold CV = 0.4620`, `Test Macro-F1 = 0.4875`, `MAUC = 0.7225`, `BCA = 0.5424`. Em thấy đây là mốc chuẩn dễ hiểu nhưng biên quyết định thẳng bị hạn chế khi dữ liệu chồng lấn.
* **Cây & GBDT (`ET_tuned`, `CatBoost`, `LGBM`, `RF_tuned`):** Cao nhất ở nhóm này là `ET_tuned` (`0.5169`, `+0.0294`), theo sau là `CatBoost_tuned` (`0.5106`), `LGBM_tuned` (`0.5098`), `HGB` (`0.4990`) và `RF_tuned` (`0.4976`). Em nhận thấy nhóm cây khó vượt ngưỡng `~0.51`, có thể vì cách cắt vuông góc theo từng trục chưa hợp lắm khi chỉ có 9 biến MRI liên tục chồng lấn mượt (ngoài ra `RF_default` bị overfit nặng và `CatBoost`/`LGBM` cho dự đoán khá giống nhau).
* **Xác suất cổ điển phi tuyến (`Spline_LogReg`, `Poly2_LogReg`, `QDA_Reg03`):** Em thấy `Spline_LogReg` đạt `0.5518` (`+0.0643`, `MAUC = 0.7275`, `BCA = 0.5518`), tốt hơn rõ so với mốc tuyến tính nhờ bẻ cong mượt biên quyết định mà vẫn ít bị overfit trên tập nhỏ.
* **`GLM + Residual Boosting` (`GLM+XGB/CB/LGB`):** `GLM+XGB` đạt `0.5544` (`+0.0669`, `MAUC = 0.7231`, `BCA = 0.5581`). Theo em, kết quả tốt là nhờ nền xác suất tuyến tính khá ổn định kết hợp với cây phần dư nông sửa phần phi tuyến còn sót.
* **Tabular Neural Networks (`ModernNCA_Ens`, `RealMLP_TD`):** `ModernNCA_Ens` đạt **`5-fold CV = 0.5023` (cao nhất toàn bảng trên CV)** và `Test Macro-F1 = 0.5513` (`+0.0638`), bắt đúng `117/194` ca `MCI`.
* **Tabular Foundation Models (`TabPFN v3.5`, `TabICL v2`, `Causilo 1.5`):** Nhóm này dẫn đầu toàn bảng với **`TabPFN v3.5 (OOF-Tuned)`** đạt **`Test Macro-F1 = 0.5743`** (`+0.0868`, `MAUC = 0.7350`, `BCA = 0.5689`). Em để ý riêng bước tối ưu ngưỡng `OOF-Tuned` giúp điểm tăng từ `0.5229` lên `0.5743`.

#### Tầng 2: Đối chứng cấu trúc lỗi giữa 6 đại diện mô hình

![So sánh phân bố lỗi trên test_01 giữa 6 đại diện mô hình](results/part3_charts/02_part3_error_comparison_6families.png)

* **So sánh tổng lỗi & lỗi nhảy cóc `AD ↔ CN`:** Em quan sát được `TabPFN v3.5` sai ít nhất (`181/435 = 41,6%`, `12` ca `AD ↔ CN`), tiếp theo là **`ModernNCA_Ens` (`188` lỗi, `11` ca `AD ↔ CN`, thấp nhất trong 6 họ)**, `Spline_LogReg` (`191` lỗi, `17` ca), `GLM+XGB` (`194` lỗi, `14` ca), `ET_tuned` (`201` lỗi, `17` ca), còn `Baseline LR` sai nhiều nhất (`217` lỗi, **`36` ca `AD ↔ CN`**, gấp `3×` `TabPFN v3.5` và `3,3×` `ModernNCA_Ens`).
* **Chồng lấn lỗi:** Khi đối chiếu danh sách ca sai, em thấy cả 6 họ mô hình khác nhau này vẫn **sai giống nhau trên `130` ca**. Điều này khiến em nghĩ phần lỗi cốt lõi đến từ sự chồng lấn thông tin của dữ liệu MRI đơn thuần hơn là do thuật toán.

#### Tầng 3: Giải phẫu trực quan nguyên nhân lỗi trên mô hình dẫn đầu (`TabPFN v3.5`)

![Permutation Feature Importance và phân bố 181 ca sai của TabPFN v3.5](results/part3_charts/03_tabpfn_feature_importance_and_errors.png)

* **Dạng lỗi nổi bật (lượng hóa kèm số mẫu `n`):** Trong `181/435` ca sai của `TabPFN v3.5` ([tabpfn_test_preds.csv](results/tabpfn_test_preds.csv)), em đếm được có tới **`93,4%` (`169/181`)** là nhầm giữa hai giai đoạn liền kề (`MCI → CN: 62`, `CN → MCI: 58`, `AD → MCI: 29`, `MCI → AD: 20`), chỉ **`12` ca (`6,6%`)** nhảy cóc `AD ↔ CN`. Đặc biệt lớp trung gian `MCI` (`n=194`) chiếm `82/181` ca sai (`45,3%`).
* **Kiểm tra giả thuyết bằng trung vị và biểu đồ hộp (lớp `MCI`, `n = 194`):** Em vẽ biểu đồ hộp để xem giả thuyết *"mô hình xếp nhầm `MCI` do chỉ số teo não nằm lệch về phía `CN` hoặc `AD`"* có khớp dữ liệu không:

![Kiểm tra trực quan lỗi lớp MCI trên test_01 của TabPFN v3.5](results/part3_charts/04_tabpfn_mci_error_boxplot.png)

  * Ở nhóm đoán nhầm nhẹ hơn **`MCI → CN` (`n=62`):** em thấy trung vị `Hippocampus` **cao hơn** (`0.0047` vs `0.0043`) và `Ventricles` **nhỏ hơn** (`0.0212` vs `0.0256`) so với nhóm đoán đúng `MCI → MCI` (`n=112`).
  * Ở nhóm đoán nhầm nặng hơn **`MCI → AD` (`n=20`):** ngược lại em thấy `Hippocampus` **thấp hơn hẳn** (`0.0039` vs `0.0043`) và `Ventricles` **giãn rộng hơn** (`0.0314` vs `0.0256`).
* **Phân biệt rõ điều quan sát được và giả thuyết giải thích:**
  * *Điều em quan sát được:* Top 3 biến teo não chiếm **`71,4%`** tầm quan trọng của mô hình; trên `test_01`, các ca `MCI` đoán sai đều có thể tích não/não thất lệch rõ về phía `CN` hoặc `AD`.
  * *Giả thuyết của em:* Giai đoạn trung gian `MCI` có sự chồng lấn tự nhiên trên MRI cấu trúc; em nghĩ mô hình đã học đúng xu hướng sinh học nhưng vẫn sai vì thiếu dấu ấn bệnh lý đặc hiệu hơn.
* **Bằng chứng mức từng bệnh nhân (em đối chiếu 4 cặp Sai vs. Đúng gần giống nhất trên MRI, ghép `MMSE` từ bảng `02` và CSF/PET từ bảng `04`):**

| Cặp đối chiếu (Z-dist) | Ca SAI (SYNTH_ID, nhãn thật → đoán) | Ca ĐÚNG gần nhất (SYNTH_ID, nhãn) | Bằng chứng trên MRI vs. Biến ẩn ngoài Bảng 1 |
| :--- | :--- | :--- | :--- |
| AD->MCI vs MCI->MCI (0.494) | SYN_INT_001663 (AD -> MCI) | SYN_INT_001710 (MCI -> MCI) | Hippocampus gần trùng khớp (0.004331 vs 0.004330), xác suất đoán gần hệt (0.527 vs 0.528); chỉ khác ở biến ẩn MMSE (18.83 vs 25.03) và TAU (334.2 vs 223.8). |
| MCI->CN vs CN->CN (0.670) | SYN_INT_001572 (MCI -> CN) | SYN_INT_000289 (CN -> CN) | MRI rất gần (prob_CN 0.633 vs 0.637); ca sai có TAU (276.9 vs 199.5) và PTAU (25.3 vs 20.9) cao hơn, ABETA thấp hơn (749.9 vs 809.6). |
| AD->CN vs CN->CN (1.219) | SYN_INT_000214 (AD -> CN) | SYN_INT_001888 (CN -> CN) | Ca AD thậm chí có Hippocampus lớn hơn (0.00467 vs 0.00436); chỉ phân biệt được nhờ MMSE (19.39 vs 29.32), ABETA (659.4 vs 779.7) và PTAU (29.95 vs 20.83). |
| MCI->CN vs MCI->MCI (1.080) | SYN_INT_001922 (MCI -> CN) | SYN_INT_000784 (MCI -> MCI) | Giống nhau trên 8/9 biến (Hippocampus 0.004371 vs 0.004378), chỉ lệch ở biến số #1 Ventricles_ICV_ratio (0.0198 vs 0.0253) làm nhãn lật sang CN. |

* **Kết luận chuyển sang Phần 4:** Dù các họ mô hình mới cải thiện rất rõ so với `Baseline LR` (`+0.03` đến `+0.09` Test Macro-F1), em thấy điểm **5-fold CV** đều hội tụ quanh **`~0.49–0.50`** và **cả 6 họ mô hình đều sai giống nhau trên `130` ca** ở 9 biến MRI. Từ đó em rút ra là cần bổ sung dữ liệu đa phương thức (`APOE4`, vỏ não, CSF/PET) ở Phần 4.

---

## 4. Thí nghiệm do em đề xuất và hướng nghiên cứu

### 4.1 Thí nghiệm có đối chứng: Ablation đa phương thức & Đối chứng 6 họ mô hình với `Baseline LR`

* **Câu hỏi nghiên cứu & Giả thuyết của em:**
  1. Nếu em mở rộng từ MRI cấu trúc (`01`) sang độ dày vỏ não rút gọn/đầy đủ (`03`/`03b`), di truyền + mạng lưới mặc định (`APOE4` + `Default`), và dấu ấn sinh học CSF/PET (`04`) thì có vượt được ngưỡng hội tụ `Macro-F1 ~ 0.50–0.57` ở Phần 3 không?
  2. **So với mốc đối chứng duy nhất `Baseline LR`, đại diện mạnh nhất của 5 họ mô hình còn lại cải thiện được bao nhiêu** qua từng bộ đặc trưng (`C1` → `C5`), kể cả khi dữ liệu sinh học bị thiếu tự nhiên `13,75%–15,68%` (`05`)?
* **Thiết kế kiểm soát:**
  * **Yếu tố em giữ cố định:** Cùng tập chia phân tầng theo `SYNTH_ID` (`SEED = 42`, `dev = 1.740`, `test = 435`), cùng quy trình 5-fold Stratified CV, cùng bộ tối ưu ngưỡng xác suất `OOF-Tuned` (Nelder-Mead tối đa hóa Macro-F1 trên OOF), và đánh giá thống nhất trên **3 chỉ số (`Macro-F1`, `MAUC`, `BCA`)**.
  * **Yếu tố em thay đổi:** 6 cấu hình đặc trưng đầu vào và **6 họ mô hình** (**`Baseline LR`** làm mốc chuẩn, **`TabPFN v3.5`**, **`GLM+XGB`**, **`Spline_LogReg`**, **`ET_tuned`**, và **`ModernNCA_Ens`** chạy trên Colab GPU T4; riêng `CatBoost_tuned` em giữ bổ sung ở Mục 4.3 để xem thêm khả năng xử lý `NaN` tự nhiên trên ngoại viện `06`):
    * **`C1_MRI_Baseline` (9 biến, bảng `01`):** Nhân khẩu học (`AGE`, `PTGENDER`, `PTEDUCAT`) + 6 tỉ lệ `*_ICV_ratio`, đóng vai trò mốc đối chứng từ Phần 3.
    * **`C2a_Cortical_30` (33 biến, bảng `03`):** Nhân khẩu học + 30 vùng độ dày vỏ não rút gọn (`Limbic`/`Cont`, **bị mất** 6 tỉ lệ `*_ICV_ratio`).
    * **`C2b_Cortical_Full` (243 biến, bảng `03b`):** Giữ toàn bộ `C1` + 200 vùng độ dày vỏ não Schaefer + 34 đặc trưng tổng hợp/mạng lưới Yeo.
    * **`C3_MRI_APOE_Default` (15 biến, bảng `04` rút gọn):** `C1` + gen `APOE4` + 5 đặc trưng mạng lưới `Default` (chưa có CSF/PET).
    * **`C4_Multimodal_Complete` (20 biến, bảng `04`):** `C3` + 5 dấu ấn sinh học CSF/PET **đầy đủ 100%** (`ABETA`, `TAU`, `PTAU`, `AMYLOID_PET`, `FDG`).
    * **`C5_Multimodal_Missing` (20 biến, bảng `05`):** Đúng 20 biến như `C4` nhưng ở phiên bản **có dữ liệu thiếu tự nhiên** (`13,75%–15,68%` ở 5 biomarker CSF/PET).

#### Bảng so sánh 6 họ mô hình qua `C1 → C5` trên `test_01` ($n = 435$, `OOF-Tuned`, đối chứng `Baseline LR`)

| Cấu hình (số biến) | `Baseline LR` *(Mốc)* | `TabPFN v3.5` | `GLM+XGB` | `Spline_LogReg` | `ET_tuned` | `ModernNCA_Ens` *(GPU)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C1`: MRI (`9`)** *F1* | 0.5495 *(Def: 0.4875)* | **0.5743** | 0.5457 | 0.5525 | 0.5136 | 0.5514 |
| **`C2a`: Vỏ não (`33`)** *F1* | 0.4509 | **0.4545** | 0.4330 | 0.4484 | 0.4248 | 0.4234 |
| **`C2b`: Vỏ não đầy đủ (`243`)** *F1* | 0.6444 *(Def: 0.6489)* | N/A | **0.6513** | 0.5584 | 0.5471 | 0.5341 |
| **`C3`: +`APOE4`/`Default` (`15`)** *F1* | **0.5577** | 0.5436 | 0.5414 | 0.5275 | 0.5260 | 0.4996 |
| **`C4`: Đủ CSF/PET (`20`)** *F1* | 0.6110 | **0.6187** | 0.6151 | 0.6118 | 0.6030 | 0.5406 |
| **`C5`: Thiếu CSF/PET (`20`)** *F1* | **0.6200** | 0.6088 | 0.6113 | 0.5978 | 0.6046 | 0.5654 |
| **`C1`: MRI (`9`)** *MAUC / BCA* | 0.7224 / 0.5494 | **0.7351 / 0.5689** | 0.7229 / 0.5481 | 0.7275 / 0.5608 | 0.7137 / 0.5192 | 0.7138 / 0.5429 |
| **`C2b`: Vỏ não (`243`)** *MAUC / BCA* | **0.8266** / 0.6281 | N/A | 0.8259 / **0.6477** | 0.7808 / 0.5607 | 0.7521 / 0.5649 | 0.7431 / 0.5363 |
| **`C4`: Đủ CSF/PET (`20`)** *MAUC / BCA* | 0.8090 / 0.6071 | **0.8185** / 0.6208 | 0.8108 / **0.6264** | 0.8022 / 0.6150 | 0.7942 / 0.6047 | 0.7701 / 0.5349 |
| **`C5`: Thiếu CSF/PET (`20`)** *MAUC / BCA* | 0.7993 / 0.6119 | **0.8110** / 0.6141 | 0.8027 / 0.6025 | 0.7974 / 0.5880 | 0.7860 / **0.6160** | 0.7707 / 0.5602 |

#### 4 phát hiện chính em rút ra khi đối chứng 6 họ mô hình với `Baseline LR`

![Ablation đa phương thức C1 → C5 giữa 6 họ mô hình và Baseline LR](results/part4_charts/01_part4_6families_ablation_vs_lr.png)

![Ma trận nhầm lẫn của TabPFN v3.5 trên C1, C4 và C5](results/part4_charts/03_tabpfn_confusion_c1_c4_c5.png)

1. **`C2b_Cortical_Full` (243 biến) tăng mạnh nhờ đặc trưng vỏ não đầy đủ:** Khi em giữ lại `C1` + 200 vùng Schaefer, em thấy `GLM+XGB` (**`0.6513`**, `+0.0069` vs LR) và `Baseline LR` (`0.6444`, Default `0.6489`, **`MAUC = 0.8266`**) vượt xa `ET_tuned` (`0.5471`) và `ModernNCA_Ens` (`0.5341`) tới hơn `+0.10` Macro-F1. Ngược lại ở `C2a_Cortical_30`, em quan sát cả 6 họ đều sụt mạnh (`0.42–0.45`) vì mất 6 tỉ lệ `*_ICV_ratio`.
2. **Trên MRI ít biến (`C1`), `TabPFN v3.5` dẫn đầu rõ** (`0.5743`, `+0.0248` vs `Baseline LR` `0.5495`), theo sau là `Spline_LogReg` (`0.5525`, `+0.0030`) và **`ModernNCA_Ens` (`0.5514`, `+0.0019`)**; riêng `ET_tuned` (`0.5136`) thấp hơn mốc tuyến tính.
3. **Trên đa phương thức 20 biến (`C4`/`C5`), em khá bất ngờ khi thấy `Baseline LR` cạnh tranh rất tốt:** Ở `C4`, `TabPFN v3.5` (`0.6187`, `+0.0077` vs LR, `MAUC = 0.8185`, `1` ca `AD ↔ CN`) và `GLM+XGB` (`0.6151`, `+0.0041`) chỉ nhỉnh nhẹ hơn `Baseline LR` (`0.6110`). Sang `C5`, **`Baseline LR` (`0.6200`) đứng đầu Macro-F1**, còn `TabPFN v3.5` dẫn đầu **`MAUC` (`0.8110`)**; riêng `ModernNCA_Ens` (`0.5406` ở `C4`, `0.5654` ở `C5`) em thấy kém ổn định hơn khi tập đặc trưng bị lệch hoặc thiếu nhiều chiều.
4. **Bài học em rút ra:** Khi ít biến (`C1`) em ưu tiên **`TabPFN v3.5`**; khi nhiều biến vỏ não (`C2b`) hoặc thiếu tự nhiên (`C5`) em ưu tiên **`GLM+XGB` / `Baseline LR`**; và em thấy cần kiểm tra thêm độ bền ngoại viện `06` ở Mục 4.3.

---

### 4.2 Hướng nghiên cứu ưu tiên

* **Hướng ưu tiên số 1: Kiểm chứng ngoại viện & thích ứng miền trên `06_external_hospital.csv` (External Validation under Domain Shift & Heavy Missingness):**
  * **Cơ sở em chọn hướng này:** Qua phần EDA em thấy `06_external_hospital.csv` (`2.175` mẫu, `0 SYNTH_ID` trùng với `01`–`05`) có tuổi trung bình cao hơn rõ (`75.35` so với `73.46` ở `04`/`05`) và tỷ lệ thiếu 5 biến CSF/PET tăng lên **`22.90%–24.60%`** (gấp ~1,5 lần bảng `05`, với `192` ca thiếu ≥ 3 biomarker). Đồng thời ở đối chứng `C5`, em nhận thấy `CatBoost` và `TabPFN` bắt đầu phân hóa khá rõ khi số biomarker bị thiếu ≥ 2.
  * **Giả thuyết của em:** Khi chuyển sang bệnh viện ngoài có dịch chuyển tuổi và tỷ lệ thiếu biomarker nặng hơn, em dự đoán mô hình cây cổ điển (`CatBoost_tuned` native `NaN` và `ET_tuned` `Median + Indicator`) sẽ ít sụt `Macro-F1` ở phân nhóm thiếu nhiều biomarker hơn `TabPFN v3.5`, và một **ensemble lai có nhận thức mức độ thiếu** (`TabPFN + CatBoost`, vốn có 64/435 ca dự đoán khác nhau ở `C5`) sẽ cân bằng tốt cả `Macro-F1`, `MAUC` lẫn an toàn `AD ↔ CN`.
  * **Thí nghiệm em đề xuất:** Em huấn luyện trên toàn bộ dữ liệu nội bộ (`05_multimodal_missing.csv`, $n = 2.175$), đánh giá khóa cứng trên `06_external_hospital.csv` ($n = 2.175$) cho `CatBoost_tuned` (Native `NaN` vs `Median+Indicator`), `ET_tuned` và `TabPFN v3.5` (chạy bổ sung trên Kaggle GPU), rồi tách sai số theo nhóm tuổi (`AGE`) và số biomarker thiếu (`0, 1, 2, ≥ 3`).
  * **Tiêu chí giữ hay đổi hướng:** Nếu `Macro-F1` trên `06` giảm mạnh ở nhóm tuổi cao hoặc nhóm thiếu nhiều biomarker thì em ưu tiên hiệu chỉnh lại ngưỡng và trọng số theo phân bố tuổi cùng cơ chế blend phụ thuộc mức độ thiếu; nếu `Macro-F1` và calibration ổn định tương đương OOF nội bộ thì em chuyển sang hướng kết hợp đa nhiệm (`DX` + hồi quy `MMSE` từ bảng `02`).
  * **Giới hạn em nhận thấy:** Toàn bộ phân tích và mô hình hóa em làm ở đây đều trên bộ dữ liệu mô phỏng dựa trên ADNI (`ADNI_based_synthetic`); nên nếu đưa vào lâm sàng thật thì các ngưỡng quyết định và đóng góp tương đối của biomarker cần được hiệu chuẩn lại trước.

---

### 4.3 Kiểm chứng ngoại viện trên `06_external_hospital.csv` & Phân tích lỗi 6 họ mô hình

Em triển khai trực tiếp hướng kiểm chứng ngoại viện trên `06_external_hospital.csv` ($n = 2.175$, `0 SYNTH_ID` trùng, căn chỉnh trung bình `AGE` không giám sát). Em huấn luyện toàn bộ **6 họ mô hình** trên `05_multimodal_missing.csv` ($n = 2.175$) rồi đánh giá khóa cứng trên bộ 27 đặc trưng chung (**`All27`** = 20 biến `C5` + 7 thể tích thô/`ICV`), so với mốc **`Baseline_LR_All27` (`0.5437`)**, gồm cả **`TabPFN v3.5 Thinking Mode`** (`effort="max"`, [03e_part4_ext06_tabpfn_thinking_api.ipynb](notebooks/kaggle/03e_part4_ext06_tabpfn_thinking_api.ipynb)) và tầng **GLM + Residual Boosting** ([run_ext06_glm_boosting.py](src/launch_benchmarks/run_ext06_glm_boosting.py)). Bên dưới em cũng đối chiếu chi tiết cấu trúc lỗi của cả **6 họ mô hình** theo từng dạng nhầm lẫn và mức độ thiếu biomarker CSF/PET.

#### Bảng tổng hợp kiểm chứng ngoại viện `All27` trên `06_external_hospital.csv` ($n = 2.175$, `OOF-Tuned`)

| Mô hình / Cấu hình (`All27`, `OOF-Tuned`) | Thiết lập CV | OOF F1 | Ext06 F1 ↑ | `Δ` vs LR | Ext06 MAUC ↑ | Ext06 BCA ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Blend 0.7×TabPFN v3.5 Thinking + 0.3×CB_3Seed_All27`** | 5/10-fold | 0.6005 | **0.5646** | **+0.0209** | **0.7621** | N/A |
| **`Blend_CB3Seed+StackLocal`** ([run_ext06_boosted.py](src/launch_benchmarks/run_ext06_boosted.py)) | 10-fold | 0.5969 | **0.5646** | **+0.0209** | 0.7586 | **0.5590** |
| **`ModernNCA_Ens_All27`** *(GPU, #1 mô hình đơn)* | 5-fold | 0.5850 | 0.5636 | +0.0199 | 0.7523 | 0.5568 |
| **`TabPFN v3.5 Thinking (max)`** ([tabpfn_thinking_summary_All27_max.csv](results/part4_tabpfn_thinking_outputs/tabpfn_thinking_summary_All27_max.csv)) | 5-fold | 0.5990 | 0.5615 | +0.0178 | 0.7611 | 0.5521 |
| **`GLM+XGBoost_Optuna`** ([part4_ext06_glm_boosting_summary.csv](results/part4_ext06_outputs/part4_ext06_glm_boosting_summary.csv)) | 5-fold | 0.5992 | 0.5571 | +0.0134 | 0.7515 | 0.5512 |
| **`GLM+CatBoost_Optuna`** | 5-fold | 0.5944 | 0.5548 | +0.0111 | 0.7510 | 0.5500 |
| **`Blend_GLMBoostOpt+TabPFN(0.7)`** | 5-fold | **0.6018** | 0.5548 | +0.0111 | 0.7589 | 0.5438 |
| **`GLM_Optuna`** (`IterativeImputer` + ElasticNet) | 5-fold | 0.5941 | 0.5539 | +0.0102 | 0.7496 | 0.5510 |
| **`Spline_LogReg_All27`** ([run_ext06_baselines.py](src/launch_benchmarks/run_ext06_baselines.py)) | 5-fold | 0.5932 | 0.5528 | +0.0091 | 0.7480 | 0.5454 |
| **`GLM+LightGBM_Optuna`** | 5-fold | 0.5996 | 0.5525 | +0.0088 | 0.7513 | 0.5499 |
| **`RealMLP_TD_All27`** *(GPU NN)* | 5-fold | 0.5806 | 0.5490 | +0.0053 | 0.7510 | 0.5476 |
| **`Baseline_LR_All27`** *(Mốc đối chứng)* | 5-fold | 0.5927 | 0.5437 | 0.0000 | 0.7416 | 0.5415 |
| **`ET_All27`** ([run_ext06_part3_families.py](src/launch_benchmarks/run_ext06_part3_families.py)) | 5-fold | 0.5689 | 0.5419 | -0.0018 | 0.7493 | 0.5318 |
| **`LGBM_All27`** ([part4_ext06_part3_families_summary.csv](results/part4_ext06_outputs/part4_ext06_part3_families_summary.csv)) | 5-fold | 0.5818 | 0.5397 | -0.0040 | 0.7430 | 0.5355 |
| **`QDA_Reg03_All27`** | 5-fold | 0.5766 | 0.5223 | -0.0214 | 0.7363 | 0.5166 |
| **`Poly2_LogReg_All27`** | 5-fold | 0.5467 | 0.5154 | -0.0283 | 0.7171 | 0.5130 |

*(Ghi chú: Riêng `ET_All27` ở chế độ `Default` đạt `Ext06 Macro-F1 = 0.5527`, `BCA = 0.5440`, tốt hơn `OOF-Tuned` `0.5419`; kết quả GPU lưu tại [part4_ext06_modernnca_summary.csv](results/part4_gpu_outputs/part4_ext06_modernnca_summary.csv) & [part4_ext06_realmlp_summary.csv](results/part4_gpu_outputs/part4_ext06_realmlp_summary.csv).)*

![Đối chứng 6 họ mô hình trên External Hospital 06 (All27) vs Baseline LR](results/part4_charts/02_part4_ext06_all27_vs_lr.png)

![Ma trận nhầm lẫn của cả 6 họ mô hình trên External Hospital 06 (All27, OOF-Tuned)](results/part4_charts/04_part4_ext06_6family_confusion_matrices.png)

#### Đối chứng cấu trúc lỗi & độ nhạy dữ liệu thiếu giữa 6 họ mô hình trên `06` (`All27`)

Để giữ cùng cách phân tích với Phần 3.4 Tầng 2, em đối chiếu trực tiếp lỗi của **cả 6 đại diện họ mô hình** trên toàn bộ $n = 2.175$ mẫu ngoại viện `06` (theo từng cặp nhầm lẫn và theo số biomarker CSF/PET bị thiếu, gồm cả nhóm thiếu `AMYLOID_PET`, $n = 514$; dữ liệu gốc em lưu tại [part4_ext06_6families_error_summary.csv](results/part4_charts/part4_ext06_6families_error_summary.csv) từ script [generate_part4_ext06_6family_error_chart.py](analyses/generate_part4_ext06_6family_error_chart.py)):

| Họ mô hình (`All27`, `OOF-Tuned`) | Tổng lỗi (`%`) | `AD ↔ CN` | `MCI → CN` / `CN → MCI` | `AD → MCI` / `MCI → AD` | Đủ 5 | Thiếu `≥ 3` | Thiếu PET |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ModernNCA_Ens`** *(GPU NN)* | 900 (`41,4%`) | 44 | 236 / 286 | 192 / 142 | **38,4%** | 37,5% | 45,3% |
| **`TabPFN v3.5`** *(Thinking)* | 902 (`41,5%`) | 40 | 263 / 280 | 197 / 122 | 39,0% | 37,5% | 44,4% |
| **`GLM+XGB`** *(Optuna)* | 913 (`42,0%`) | 48 | 287 / 255 | 191 / 132 | 40,9% | **34,9%** | **43,2%** |
| **`Spline_LR`** *(Xác suất)* | 932 (`42,9%`) | **39** | 231 / 324 | 189 / 149 | 40,2% | 38,0% | 48,4% |
| **`ET_All27`** *(Cây)* | **888 (`40,8%`)** | 43 | 295 / 244 | 241 / 65 | **38,4%** | 35,9% | **43,2%** |
| **`Baseline LR`** *(Mốc chuẩn)* | 948 (`43,6%`) | 58 | 274 / 270 | 184 / 162 | 40,9% | 40,6% | 47,7% |

![Đối chứng cấu trúc lỗi giữa 6 họ mô hình trên External Hospital 06](results/part4_charts/03_part4_ext06_6family_error_comparison.png)

* **3 kết luận chính em rút ra từ kiểm chứng ngoại viện `06`:**
  1. **Đối chứng 6 họ mô hình với `Baseline_LR_All27` (`0.5437`):** Em thấy **`ModernNCA_Ens_All27` (GPU) dẫn đầu mọi mô hình đơn** với **`0.5636`** (`+0.0199` vs LR, `MAUC = 0.7523`, `BCA = 0.5568`, `44` ca `AD ↔ CN`), nhỉnh nhẹ hơn cả `TabPFN v3.5 Thinking (max)` (`0.5615`, `+0.0178`, `MAUC = 0.7611`). Theo sau là `GLM+XGBoost_Optuna` (`0.5571`, `+0.0134`), `Spline_LogReg_All27` (`0.5528`, `+0.0091`) và `RealMLP_TD_All27` (`0.5490`, `+0.0053`); khi blend lại thì đạt cao nhất **`0.5646`** (`+0.0209`, **`MAUC = 0.7621`**). Em cũng để ý `ET_All27` ít tổng lỗi nhất (`888` ca, `40,8%`) nhưng `Macro-F1` lại thấp hơn (`0.5419`, `-0.0018` vs LR) vì bỏ sót lớp hiếm `AD` (`241` ca `AD → MCI`).
  2. **An toàn lâm sàng & độ nhạy thiếu biomarker:** So với `Baseline LR` (`58` ca `AD ↔ CN`), em thấy `Spline_LR` (`39` ca) và `TabPFN v3.5 Thinking` (`40` ca) giảm khoảng `31%–33%` lỗi nhảy cóc; riêng blend `GLM + Residual Boosting` ([glm_boosting_best_params.json](results/part4_ext06_outputs/glm_boosting_best_params.json)) ghép `TabPFN` hạ xuống còn **`36` ca**. Trên nhóm thiếu `AMYLOID_PET` (`n = 514`), em quan sát mô hình tuyến tính và spline bị ảnh hưởng nặng nhất (`Spline_LR`: `48,4%`, `Baseline LR`: `47,7%`), trong khi `GLM+XGB` (`43,2%`), `ET_All27` (`43,2%`) và `TabPFN v3.5 Thinking` (`44,4%`) giữ độ bền tốt hơn `4–5` điểm phần trăm.
  3. **Về trần `~0.56–0.565` khi khóa `MMSE`:** Em kiểm tra thấy cả 6 họ mô hình khác nhau vẫn **sai giống nhau trên `581/2.175` ca (`26,71%`)**, trong đó **`517` ca** cả 6/6 mô hình đều đoán trùng đúng cùng một nhãn sai. Qua đó em thấy phần lỗi cốt lõi đến từ sự bất đồng giữa chỉ dấu sinh học (MRI/CSF/PET) với điểm nhận thức `MMSE` đang bị khóa (*Bayes error floor* của bảng `06`).

#### 5 ca bệnh tiêu biểu em lọc ra khi cả 6/6 họ mô hình đều đoán sai giống nhau trên `06`

*(Nguồn: [part4_ext06_5_shared_error_cases.csv](results/part4_charts/part4_ext06_5_shared_error_cases.csv); bảng đặt kèm **trung vị chuẩn của 3 lớp** trên `06` để tiện đối chiếu trực tiếp, còn `MMSE` chỉ dùng hậu kiểm, bị khóa khỏi đầu vào mô hình.)*

| ID (Thật → 6/6 đoán) | P(sai) TB | Tuổi | Hippo/ICV | Vent/ICV | ABETA / TAU | PET | MMSE (ẩn) & Lý do sai |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *Trung vị **CN** (`n = 824`)* | N/A | *74.7* | *0.00460* | *0.02280* | *847.1 / 256.9* | *1.394* | ***28.56*** *(mức nhận thức bình thường)* |
| *Trung vị **MCI** (`n = 974`)* | N/A | *75.5* | *0.00440* | *0.02580* | *783.4 / 267.9* | *1.457* | ***24.19*** *(suy giảm nhận thức nhẹ)* |
| *Trung vị **AD** (`n = 377`)* | N/A | *76.4* | *0.00420* | *0.02780* | *692.8 / 288.0* | *1.525* | ***18.51*** *(sa sút trí tuệ Alzheimer)* |
| `SYN_EXT_001312` (`AD → CN`) | 0.841 | 75.1 | 0.00493 | 0.03088 | 1000.6 / 140.9 | 1.323 | **18.14** (`AD`): biomarker giống `CN` (`ABETA` cao, `TAU` thấp). |
| `SYN_EXT_001045` (`CN → AD`) | 0.721 | 78.5 | 0.00421 | 0.03525 | 612.1 / 247.5 | 1.607 | **27.97** (`CN`): não teo và `PET` cao giống hệt `AD`. |
| `SYN_EXT_000734` (`AD → MCI`) | 0.633 | 72.3 | 0.00464 | 0.02474 | 799.4 / 249.6 | 1.408 | **19.52** (`AD`): toàn bộ MRI/CSF/PET nằm vùng `CN–MCI`. |
| `SYN_EXT_001356` (`MCI → CN`) | 0.898 | 74.0 | 0.00509 | 0.01975 | `NaN` / 332.5 | 1.388 | **25.11** (`MCI`): thiếu 2 bio (`ABETA`), MRI rất đẹp. |
| `SYN_EXT_001490` (`MCI → AD`) | 0.803 | 76.1 | 0.00374 | 0.03342 | 267.4 / 305.9 | `NaN` | **24.06** (`MCI`): thiếu `PET`, MRI và CSF giống `AD` nặng. |

---

## Tài liệu tham khảo & Phụ lục LLM

### Tài liệu tham khảo
1. Petersen, R. C. et al. (2010). *Alzheimer's Disease Neuroimaging Initiative (ADNI): clinical characterization*. **Neurology**, 74(3), 201–209. DOI: 10.1212/WNL.0b013e3181cb3e25 (docs/petersen2010.pdf).
2. Schaefer, A. et al. (2018). *Local-Global Parcellation of the Human Cerebral Cortex from Intrinsic Functional Connectivity MRI*. **Cerebral Cortex**, 28(9), 3095–3114. DOI: 10.1093/cercor/bhx179 (docs/bhx179.pdf).
3. Marinescu, R. V. et al. (2020/2021). *TADPOLE Challenge: Prediction of Longitudinal Evolution in Alzheimer's Disease* (docs/2001.09016v1.pdf, docs/2002.03419v2.pdf).
4. Valverde, S. et al. *Assessing the Accuracy and Reproducibility of PARIETAL: A Deep Learning Brain Extraction Algorithm* (docs/Assessing_the_Accuracy_and_Reproducibili.pdf).
5. Ye, H.-J., Yin, H.-H., & Zhan, D.-C. (2024). *Modern Neighborhood Components Analysis: A Deep Tabular Baseline Two Decades Later*. arXiv:2407.03257 (docs/2407.03257v1.pdf).
6. Ye, B. et al. (2026). *Evaluating TabPFN for Mild Cognitive Impairment to Alzheimer's Disease Conversion in Data-Limited Settings*. arXiv:2604.27195 (docs/2604.27195v2.pdf).
7. Kaggle Playground Series S6E11, 2nd Place Solution Writeup (ý tưởng `GLM + Residual Boosting`): https://www.kaggle.com/competitions/playground-series-s6e11/writeups/2nd-place-solution.

### Phụ lục: Nhật ký sử dụng LLM & Ví dụ tự kiểm chứng
* **Công cụ & Câu hỏi em đã dùng:** Em dùng LLM để tra cứu từ điển biến ADNIMERGE (FreeSurfer, Elecsys CSF, PET SUVR) và quy ước đặt tên 200 vùng vỏ não Schaefer 2018 (LH_/RH_, 7 mạng lưới Yeo).
* **Hỗ trợ tìm kiếm & phân tích tài liệu khoa học:** Em có sử dụng LLM để tìm kiếm và hỗ trợ đọc, phân tích các bài báo liên quan như **TADPOLE Challenge** (`docs/2001.09016v1.pdf`, `docs/2002.03419v2.pdf`), tài liệu dữ liệu **ADNI** (`docs/petersen2010.pdf`), **ModernNCA** (`docs/2407.03257v1.pdf`) và nghiên cứu **TabPFN** trên ADNI/TADPOLE (`docs/2604.27195v2.pdf`), sau đó tự kiểm chứng lại toàn bộ số liệu trên mã nguồn và tập dữ liệu thực tế.
* **Ví dụ em tự kiểm chứng & chỉnh sửa bằng dữ liệu:** Ban đầu em giả định Default_asymmetry = LH_Default_mean - RH_Default_mean, nhưng khi chạy kiểm tra thực tế trên 04_multimodal_complete.csv thì em thấy sai lệch tối đa tới 0,0896. Sau khi kiểm chứng lại, em tìm được công thức chính xác là chỉ số bất đối xứng chuẩn hóa (LH_Default_mean - RH_Default_mean) / ((LH_Default_mean + RH_Default_mean) / 2) với sai lệch tối đa chỉ 4,22e-08.
