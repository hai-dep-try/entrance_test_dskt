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
* Các tệp 01 đến 05 (gồm 01, 02, 03, 03b, 04, 05) có **tập SYNTH_ID trùng khớp 100%** (2.175 / 2.175 ID). Điều này cho phép ghép bảng (merge) 1-1 theo SYNTH_ID để kết hợp nhiều phương thức, nhưng đồng thời **bắt buộc phải chia train/validation/test nhất quán theo SYNTH_ID** nếu mở rộng sang nhiều tệp để tránh rò rỉ dữ liệu (*data leakage*).
* 06_external_hospital.csv có **0 SYNTH_ID trùng** với nhóm 01–05, phù hợp làm tập kiểm tra ngoại viện độc lập.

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

Để tránh rò rỉ dữ liệu khi dùng nhãn DX khảo sát đặc trưng, bảng 01 (2.175 mẫu) được chia phân tầng theo DX (SEED = 42) thành **tập phát triển dev_01 (80% = 1.740 mẫu)** và **tập kiểm tra nội bộ test_01 (20% = 435 mẫu)**:
* Phân bố dev_01: CN = 686 (39,43%), MCI = 775 (44,54%), AD = 279 (16,03%).
* Phân bố test_01: CN = 172, MCI = 194, AD = 69 (0 ID trùng giữa dev và test).

**3 phát hiện chính trên tập phát triển `dev_01`:**

![EDA trên dev_01: mất cân bằng lớp, chồng lấn MCI và đa cộng tuyến ICV](results/part1_eda_charts/01_eda_dev01_story.png)

1. **Mất cân bằng lớp `DX`:** `AD` chỉ chiếm `16,03%` (`n=279`), kém xa `MCI` (`44,54%`) và `CN` (`39,43%`).  
   **Quyết định:** chia `stratify=DX`, đánh giá bằng `Macro-F1`/`BCA`/Recall từng lớp và cân nhắc `class_weight="balanced"`.
2. **Teo não đơn điệu nhưng `MCI` chồng lấn mạnh:** `Hippocampus`/`Entorhinal` giảm và `Ventricles` tăng dần từ `CN → MCI → AD`, nhưng `std` nội bộ lớn hơn khoảng cách trung bình giữa các lớp ($\Delta\text{mean}/\text{std} \approx 0{,}63$); thang đo chênh tới $10^9$ lần.  
   **Quyết định:** giữ bộ 3 biến teo não cốt lõi, chuẩn hóa `StandardScaler`, kiểm chứng giả thuyết chồng lấn `MCI` ở Phần 3.4.
3. **Đa cộng tuyến gốc vs `*_ICV_ratio` & nhiễu cỡ hộp sọ:** Tương quan rất cao (`r = 0,84–0,98`) và `ICV` Nam (`1,546M`) > Nữ (`1,513M`).  
   **Quyết định:** ưu tiên dùng `*_ICV_ratio` trong mô hình tuyến tính, tránh đưa đồng thời cả 2 nhóm biến.

---

## 2. Đánh giá dữ liệu thiếu và nhiễu

### 2.1 Đối chiếu `04_multimodal_complete.csv` và `05_multimodal_missing.csv`

![Tỷ lệ thiếu 5 biến CSF/PET trên 05 vs 06 và theo nhóm DX](results/part2_missing_charts/01_missingness_05_vs_06.png)

* **Tỷ lệ thiếu tăng mạnh từ nội bộ sang ngoại viện:** Ở `05`, chỉ 5 biến CSF/PET bị thiếu (`13,75%–15,68%`, `1.174/2.175 = 53,98%` mẫu thiếu ≥1 biến; nhân khẩu học & MRI đủ 100%). Sang `06`, tỷ lệ này vọt lên `22,90%–24,60%` (`74,39%` mẫu thiếu ≥1 biến).
* **Giải thích `DX_AD_CN` trống:** Toàn bộ `969` ô thiếu ở `DX_AD_CN` ánh xạ **1-1 với `DX == MCI`** (nhãn nhị phân chỉ gán cho `AD` và `CN`).
* **Giả thuyết & giới hạn:** Thiếu gần với ngẫu nhiên độc lập theo từng xét nghiệm đắt/xâm lấn; nhóm `AD` thiếu nhỉnh hơn nhẹ ở `PTAU` (`19,35%`) và `FDG` (`17,56%`), cần kiểm định thêm nếu giả định `MAR`.

### 2.2 Kiểm tra nhiễu và tính nhất quán
1. **Dòng/ID trùng lặp:** 0 dòng trùng và 0 SYNTH_ID trùng trên cả 7 bảng.
2. **Nhất quán giữa cột gốc và cột dẫn xuất (Volume / ICV vs \*_ICV_ratio):** Sai lệch tuyệt đối tối đa trên bảng 01 chỉ là 5,35e-08 (0 dòng lệch > 1e-6).
3. **Miền giá trị & ngoại lệ (1.5 × IQR):** AGE (61,26–84,00), PTEDUCAT (11–19), MMSE (14,66–30,00, 0 giá trị ngoài [0, 30]), 0 thể tích $\le 0$. Tỷ lệ điểm ngoại lệ 1.5 × IQR ở các biến MRI dao động 0,92%–1,70% (phân bố tự nhiên, giữ nguyên).

### 2.3 Chiến lược xử lý dữ liệu thiếu cho 05
* **Lựa chọn đề xuất:** Với mô hình tuyến tính/khoảng cách, dùng SimpleImputer(strategy="median", add_indicator=True) (học median trên train, áp dụng lên val/test/dữ liệu mới); hoặc dùng mô hình cây xử lý NaN tự nhiên (HistGradientBoostingClassifier).
* **Rủi ro:** Điền median làm giảm phương sai của biến CSF/PET và có thể làm mờ ranh giới nếu tỷ lệ thiếu thay đổi mạnh ở dữ liệu mới (như ở 06_external_hospital.csv, tỷ lệ thiếu CSF/PET tăng lên 22,90%–24,60%).

---

## 3. Dự đoán nhãn DX và đánh giá

### 3.1 Thiết lập bài toán
* Dùng 01_mri_summary_dx.csv dự đoán 3 lớp CN, MCI, AD. Loại SYNTH_ID, DX_AD_CN (và không dùng MMSE).
* Nhóm đặc trưng sử dụng: 9 đặc trưng
### 3.2 Chia dữ liệu
Chia phân tầng theo DX giữ nguyên SYNTH_ID (SEED = 42):

| Tập dữ liệu | Tổng số mẫu | CN | MCI | AD |
| :--- | :---: | :---: | :---: | :---: |
| dev_01 (5-fold Stratified CV) | 1.740 | 686 | 775 | 279 |
| test_01 (Kiểm tra độc lập) | 435 | 172 | 194 | 69 |

### 3.3 Chỉ số đánh giá, 6 họ mô hình & Bảng so sánh kết quả trên Bảng 1 (`01_mri_summary_dx.csv`)

#### Bộ 3 chỉ số đánh giá thống nhất (tham khảo chuẩn TADPOLE Challenge, `docs/2002.03419v2.pdf`)
Do lớp `AD` chỉ chiếm `16,03%`, `Accuracy` dễ bị đánh lừa bởi các lớp đa số (`MCI`, `CN`). Do đó, toàn bộ các bảng `3.3`, `4.1`, `4.3` và `4.4` dùng thống nhất **3 chỉ số** (kèm **`CV / OOF Macro-F1`** ở `3.3` và `4.4` để kiểm tra chọn mô hình không rò rỉ dữ liệu):
* **Macro-F1 (chủ đạo):** Trung bình không trọng số của F1 trên 3 lớp `CN`, `MCI`, `AD` — cân bằng cả Precision và Recall, phạt nặng mô hình bỏ sót lớp hiếm `AD`.
* **MAUC (Macro One-vs-Rest ROC-AUC):** Đo chất lượng **xếp hạng xác suất trước khi cắt ngưỡng** (độc lập với `OOF-Tuned`), phản ánh nội lực tách lớp của bản thân mô hình.
* **BCA (Balanced Accuracy):** Trung bình Recall của 3 lớp **sau khi cắt ngưỡng** — dễ diễn giải lâm sàng (*"trung bình mỗi nhóm bệnh bắt đúng bao nhiêu %"*).

#### Giới thiệu 6 họ mô hình được đối chứng
1. **Tuyến tính (`Baseline LR`, `LR Tuned`):** Logistic Regression trên dữ liệu chuẩn hóa `StandardScaler` với `class_weight="balanced"` — làm mốc chuẩn (*baseline*) dễ diễn giải và kiểm tra ranh giới tuyến tính.
2. **Cây & GBDT (`RF`, `ET`, `HGB`, `LightGBM`, `CatBoost`):** Nhóm mô hình cây/boosting mạnh trên dữ liệu bảng; riêng `CatBoost` và `HGB` hỗ trợ xử lý `NaN` tự nhiên khi sang bảng `05`/`06`.
3. **Xác suất cổ điển phi tuyến (`Spline_LogReg`, `Poly2_LogReg`, `QDA_Reg03`):** Mở rộng mô hình xác suất/tuyến tính bằng spline mượt, tương tác bậc 2 và biên quyết định bậc 2 để nắm bắt phi tuyến nhẹ trên tập nhỏ mà không cần cây hay GPU.
4. **`GLM + Residual Boosting` (`GLM+XGB`, `GLM+CB`, `GLM+LGB`):** Ghép cây phần dư nông lên nền xác suất Logistic Regression — kết hợp tính ổn định hiệu chuẩn của mô hình tuyến tính với khả năng bắt phi tuyến cục bộ của GBDT.
5. **Tabular Neural Networks (`RealMLP_TD`, `ModernNCA_Ens`):** Mạng nơ-ron thiết kế riêng cho dữ liệu bảng (nhúng số học PLR, chuẩn hóa và neighborhood metric learning) nhằm đối chứng với cây và mô hình nền tảng.
6. **Tabular Foundation Models (`TabPFN v3.5`, `TabICL v2`, `Causilo 1.5`):** Mô hình Transformer **học theo ngữ cảnh (*in-context learning*)** được huấn luyện trước (*pretrain*) trên hàng triệu bảng dữ liệu tổng hợp. Riêng **`TabPFN v3.5`** đặc biệt phù hợp với bài toán y sinh cỡ nhỏ (`n ≈ 2.000`, `9–27` biến, nhiều nhiễu/chồng lấn) nhờ suy luận xác suất tốt, ít cần tinh chỉnh siêu tham số và xử lý được `NaN` tự nhiên.

Tất cả mô hình sử dụng **9 đặc trưng** (`AGE`, `PTGENDER`, `PTEDUCAT` + 6 `*_ICV_ratio`), đánh giá bằng 5-fold Stratified CV trên `dev_01` ($n = 1{,}740$) và kiểm tra độc lập trên `test_01` ($n = 435$), sắp xếp giảm dần theo **Test Macro-F1**:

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

*(Ghi chú: Bảng trên chọn 21 cấu hình đại diện tốt nhất cho từng mô hình cùng các mốc đối chứng `TabPFN v3.5 (Default)`, `Baseline LR` và `DummyClassifier`; toàn bộ 37 cấu hình chi tiết được lưu đầy đủ tại `results/benchmarks/`.)*

### 3.4 Phân tích kết quả và phân tích lỗi (quy trình 3 tầng)

Để đảm bảo nhất quán và bám sát `guide.md`, kết quả và lỗi trên `test_01` ($n = 435$) được phân tích từ tổng quan đến chi tiết theo **3 tầng** (so sánh bằng `Macro-F1`/`MAUC`/`BCA`, số mẫu `n` và trung vị trực quan, không phụ thuộc kiểm định thống kê phức tạp):

#### Tầng 1 — Đối chiếu 6 họ mô hình với `Baseline LR`

![Đối chiếu đại diện tốt nhất của 6 họ mô hình với Baseline LR trên test_01](results/part3_charts/01_part3_family_vs_baseline_lr.png)

* **Tuyến tính (`Baseline LR`):** `5-fold CV = 0.4620`, `Test Macro-F1 = 0.4875`, `MAUC = 0.7225`, `BCA = 0.5424` — mốc chuẩn dễ diễn giải, nhưng biên quyết định thẳng hạn chế trên dữ liệu chồng lấn.
* **Cây & GBDT (`ET_tuned`, `CatBoost`, `LGBM`, `RF_tuned`):** Đạt đỉnh ở `ET_tuned` (`0.5169`, `+0.0294`), theo sau là `CatBoost_tuned` (`0.5106`), `LGBM_tuned` (`0.5098`), `HGB` (`0.4990`) và `RF_tuned` (`0.4976`). Nhóm cây khó vượt ngưỡng `~0.51` vì phép cắt vuông góc theo từng trục kém phù hợp khi chỉ có 9 biến MRI liên tục chồng lấn mượt (ngoài ra `RF_default` bị overfit nặng và `CatBoost`/`LGBM` cho dự đoán rất giống nhau).
* **Xác suất cổ điển phi tuyến (`Spline_LogReg`, `Poly2_LogReg`, `QDA_Reg03`):** `Spline_LogReg` đạt `0.5518` (`+0.0643`, `MAUC = 0.7275`, `BCA = 0.5518`) nhờ bẻ cong mượt biên quyết định mà vẫn ít overfit trên tập dữ liệu nhỏ.
* **`GLM + Residual Boosting` (`GLM+XGB/CB/LGB`):** `GLM+XGB` đạt `0.5544` (`+0.0669`, `MAUC = 0.7231`, `BCA = 0.5581`) nhờ kết hợp nền xác suất tuyến tính ổn định với cây phần dư nông sửa các vùng phi tuyến cục bộ.
* **Tabular Neural Networks (`ModernNCA_Ens`, `RealMLP_TD`):** `ModernNCA_Ens` đạt **`5-fold CV = 0.5023` (cao nhất toàn bảng trên CV)** và `Test Macro-F1 = 0.5513` (`+0.0638`), bắt đúng `117/194` ca `MCI`.
* **Tabular Foundation Models (`TabPFN v3.5`, `TabICL v2`, `Causilo 1.5`):** Dẫn đầu toàn bảng với **`TabPFN v3.5 (OOF-Tuned)`** đạt **`Test Macro-F1 = 0.5743`** (`+0.0868`, `MAUC = 0.7350`, `BCA = 0.5689`; lưu ý riêng bước tối ưu ngưỡng `OOF-Tuned` giúp tăng từ `0.5229` lên `0.5743`).

#### Tầng 2 — Đối chứng cấu trúc lỗi giữa 6 đại diện mô hình

![So sánh phân bố lỗi trên test_01 giữa 6 đại diện mô hình](results/part3_charts/02_part3_error_comparison_6families.png)

* **So sánh tổng lỗi & lỗi nhảy cóc `AD ↔ CN`:** `TabPFN v3.5` sai ít nhất (`181/435 = 41,6%`, `12` ca `AD ↔ CN`), tiếp theo là **`ModernNCA_Ens` (`188` lỗi, `11` ca `AD ↔ CN` — thấp nhất trong 6 họ)**, `Spline_LogReg` (`191` lỗi, `17` ca), `GLM+XGB` (`194` lỗi, `14` ca), `ET_tuned` (`201` lỗi, `17` ca), và kém nhất là `Baseline LR` (`217` lỗi, **`36` ca `AD ↔ CN`**, gấp `3×` `TabPFN v3.5` và `3,3×` `ModernNCA_Ens`).
* **Chồng lấn lỗi:** Cả 6 họ mô hình khác bản chất này **sai giống nhau trên `130` ca** — xác nhận phần lỗi cốt lõi đến từ sự chồng lấn thông tin của dữ liệu MRI đơn thuần thay vì thuật toán.

#### Tầng 3 — Giải phẫu trực quan nguyên nhân lỗi trên mô hình dẫn đầu (`TabPFN v3.5`)

![Permutation Feature Importance và phân bố 181 ca sai của TabPFN v3.5](results/part3_charts/03_tabpfn_feature_importance_and_errors.png)

* **Dạng lỗi nổi bật (lượng hóa kèm số mẫu `n`):** Trong `181/435` ca sai của `TabPFN v3.5` ([tabpfn_test_preds.csv](results/tabpfn_test_preds.csv)), có tới **`93,4%` (`169/181`)** là nhầm giữa hai giai đoạn liền kề (`MCI → CN: 62`, `CN → MCI: 58`, `AD → MCI: 29`, `MCI → AD: 20`), chỉ **`12` ca (`6,6%`)** nhảy cóc `AD ↔ CN`. Đặc biệt lớp trung gian `MCI` (`n=194`) chiếm `82/181` ca sai (`45,3%`).
* **Kiểm tra giả thuyết bằng trung vị và biểu đồ hộp (lớp `MCI`, `n = 194`):** Nếu giả thuyết *"mô hình xếp nhầm `MCI` do chỉ số teo não nằm lệch về phía `CN` hoặc `AD`"* là đúng, thì phân bố 2 biến quan trọng nhất (`Hippocampus_ICV_ratio` và `Ventricles_ICV_ratio`) sẽ tách hẳn 3 nhóm `MCI → CN`, `MCI → MCI` và `MCI → AD`:

![Kiểm tra trực quan lỗi lớp MCI trên test_01 của TabPFN v3.5](results/part3_charts/04_tabpfn_mci_error_boxplot.png)

  * Nhóm đoán nhầm nhẹ hơn **`MCI → CN` (`n=62`):** trung vị `Hippocampus` **cao hơn** (`0.0047` vs `0.0043`) và `Ventricles` **nhỏ hơn** (`0.0212` vs `0.0256`) so với nhóm đoán đúng `MCI → MCI` (`n=112`).
  * Nhóm đoán nhầm nặng hơn **`MCI → AD` (`n=20`):** ngược lại có `Hippocampus` **thấp hơn hẳn** (`0.0039` vs `0.0043`) và `Ventricles` **giãn rộng hơn** (`0.0314` vs `0.0256`).
* **Phân biệt rõ điều quan sát được và giả thuyết giải thích:**
  * *Quan sát:* Top 3 biến teo não chiếm **`71,4%`** tầm quan trọng của mô hình; trên `test_01`, các ca `MCI` đoán sai đều có thể tích não/não thất lệch rõ về phía `CN` hoặc `AD`.
  * *Giả thuyết giải thích:* Giai đoạn trung gian `MCI` có sự chồng lấn tự nhiên trên MRI cấu trúc; mô hình đã học đúng xu hướng sinh học nhưng vẫn sai vì thiếu dấu ấn bệnh lý đặc hiệu hơn.
* **Bằng chứng mức từng bệnh nhân (đối chiếu 4 cặp Sai vs. Đúng gần giống nhất trên MRI, ghép `MMSE` từ bảng `02` và CSF/PET từ bảng `04`):**

| Cặp đối chiếu (Z-dist) | Ca SAI (SYNTH_ID, nhãn thật → đoán) | Ca ĐÚNG gần nhất (SYNTH_ID, nhãn) | Bằng chứng trên MRI vs. Biến ẩn ngoài Bảng 1 |
| :--- | :--- | :--- | :--- |
| AD->MCI vs MCI->MCI (0.494) | SYN_INT_001663 (AD -> MCI) | SYN_INT_001710 (MCI -> MCI) | Hippocampus gần trùng khớp (0.004331 vs 0.004330), xác suất đoán gần hệt (0.527 vs 0.528); chỉ khác ở biến ẩn MMSE (18.83 vs 25.03) và TAU (334.2 vs 223.8). |
| MCI->CN vs CN->CN (0.670) | SYN_INT_001572 (MCI -> CN) | SYN_INT_000289 (CN -> CN) | MRI rất gần (prob_CN 0.633 vs 0.637); ca sai có TAU (276.9 vs 199.5) và PTAU (25.3 vs 20.9) cao hơn, ABETA thấp hơn (749.9 vs 809.6). |
| AD->CN vs CN->CN (1.219) | SYN_INT_000214 (AD -> CN) | SYN_INT_001888 (CN -> CN) | Ca AD thậm chí có Hippocampus lớn hơn (0.00467 vs 0.00436); chỉ phân biệt được nhờ MMSE (19.39 vs 29.32), ABETA (659.4 vs 779.7) và PTAU (29.95 vs 20.83). |
| MCI->CN vs MCI->MCI (1.080) | SYN_INT_001922 (MCI -> CN) | SYN_INT_000784 (MCI -> MCI) | Giống nhau trên 8/9 biến (Hippocampus 0.004371 vs 0.004378), chỉ lệch ở biến số #1 Ventricles_ICV_ratio (0.0198 vs 0.0253) làm nhãn lật sang CN. |

* **Kết luận chuyển sang Phần 4:** Dù các họ mô hình mới cải thiện rất rõ so với `Baseline LR` (`+0.03` đến `+0.09` Test Macro-F1), điểm **5-fold CV** đều hội tụ quanh **`~0.49–0.50`** và **cả 6 họ mô hình đều sai giống nhau trên `130` ca** ở 9 biến MRI — khẳng định cần bổ sung dữ liệu đa phương thức (`APOE4`, vỏ não, CSF/PET) ở Phần 4.

---

## 4. Thí nghiệm do bạn đề xuất và hướng nghiên cứu

### 4.1 Thí nghiệm có đối chứng: Ablation đa phương thức & Đối chứng 6 họ mô hình với `Baseline LR`

* **Câu hỏi nghiên cứu & Giả thuyết:**
  1. Liệu việc mở rộng từ MRI cấu trúc (`01`) sang độ dày vỏ não rút gọn/đầy đủ (`03`/`03b`), di truyền + mạng lưới mặc định (`APOE4` + `Default`), và dấu ấn sinh học CSF/PET (`04`) có phá vỡ được trần hội tụ `Macro-F1 ~ 0.50–0.57` ở Phần 3 hay không?
  2. **So với mốc đối chứng duy nhất `Baseline LR`, đại diện mạnh nhất của 5 họ mô hình còn lại cải thiện được bao nhiêu** qua từng bộ đặc trưng (`C1` → `C5`), kể cả khi dữ liệu sinh học bị thiếu tự nhiên `13,75%–15,68%` (`05`)?
* **Thiết kế kiểm soát:**
  * **Yếu tố giữ cố định:** Cùng tập chia phân tầng theo `SYNTH_ID` (`SEED = 42`, `dev = 1.740`, `test = 435`), cùng quy trình 5-fold Stratified CV, cùng bộ tối ưu ngưỡng xác suất `OOF-Tuned` (Nelder-Mead tối đa hóa Macro-F1 trên OOF), và đánh giá thống nhất trên **3 chỉ số (`Macro-F1`, `MAUC`, `BCA`)**.
  * **Yếu tố thay đổi:** 6 cấu hình đặc trưng đầu vào và **6 họ mô hình** (**`Baseline LR`** làm mốc chuẩn, **`TabPFN v3.5`**, **`GLM+XGB`**, **`Spline_LogReg`**, **`ET_tuned`**, và **`RealMLP_TD`** chạy trên Colab GPU T4; riêng `ModernNCA_Ens` ghi chú thêm dưới bảng và dùng ở Mục 4.4, còn `CatBoost_tuned` giữ bổ sung ở Mục 4.3 để khảo sát xử lý `NaN` tự nhiên trên ngoại viện `06`):
    * **`C1_MRI_Baseline` (9 biến, bảng `01`):** Nhân khẩu học (`AGE`, `PTGENDER`, `PTEDUCAT`) + 6 tỉ lệ `*_ICV_ratio` — làm mốc đối chứng từ Phần 3.
    * **`C2a_Cortical_30` (33 biến, bảng `03`):** Nhân khẩu học + 30 vùng độ dày vỏ não rút gọn (`Limbic`/`Cont`, **bị mất** 6 tỉ lệ `*_ICV_ratio`).
    * **`C2b_Cortical_Full` (243 biến, bảng `03b`):** Giữ toàn bộ `C1` + 200 vùng độ dày vỏ não Schaefer + 34 đặc trưng tổng hợp/mạng lưới Yeo.
    * **`C3_MRI_APOE_Default` (15 biến, bảng `04` rút gọn):** `C1` + gen `APOE4` + 5 đặc trưng mạng lưới `Default` (chưa có CSF/PET).
    * **`C4_Multimodal_Complete` (20 biến, bảng `04`):** `C3` + 5 dấu ấn sinh học CSF/PET **đầy đủ 100%** (`ABETA`, `TAU`, `PTAU`, `AMYLOID_PET`, `FDG`).
    * **`C5_Multimodal_Missing` (20 biến, bảng `05`):** Đúng 20 biến như `C4` nhưng ở phiên bản **có dữ liệu thiếu tự nhiên** (`13,75%–15,68%` ở 5 biomarker CSF/PET).

#### Bảng so sánh 6 họ mô hình qua `C1 → C5` trên `test_01` ($n = 435$, `OOF-Tuned`, đối chứng `Baseline LR`)

| Cấu hình (số biến) | `Baseline LR` *(Mốc)* | `TabPFN v3.5` | `GLM+XGB` | `Spline_LogReg` | `ET_tuned` | `RealMLP_TD` *(GPU)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C1` — MRI (`9`)** *F1* | 0.5495 *(Def: 0.4875)* | **0.5743** | 0.5457 | 0.5525 | 0.5136 | 0.5239 |
| **`C2a` — Vỏ não (`33`)** *F1* | 0.4509 | 0.4545 | 0.4330 | 0.4484 | 0.4248 | **0.4851** |
| **`C2b` — Vỏ não đầy đủ (`243`)** *F1* | 0.6444 *(Def: 0.6489)* | — | **0.6513** | 0.5584 | 0.5471 | 0.6505 |
| **`C3` — +`APOE4`/`Default` (`15`)** *F1* | **0.5577** | 0.5436 | 0.5414 | 0.5275 | 0.5260 | 0.5217 |
| **`C4` — Đủ CSF/PET (`20`)** *F1* | 0.6110 | **0.6187** | 0.6151 | 0.6118 | 0.6030 | 0.6014 |
| **`C5` — Thiếu CSF/PET (`20`)** *F1* | 0.6200 | 0.6088 | 0.6113 | 0.5978 | 0.6046 | **0.6210** |
| **`C1` — MRI (`9`)** *MAUC / BCA* | 0.7224 / 0.5494 | **0.7351 / 0.5689** | 0.7229 / 0.5481 | 0.7275 / 0.5608 | 0.7137 / 0.5192 | 0.7242 / 0.5237 |
| **`C2b` — Vỏ não (`243`)** *MAUC / BCA* | 0.8266 / 0.6281 | — | 0.8259 / **0.6477** | 0.7808 / 0.5607 | 0.7521 / 0.5649 | **0.8338** / 0.6431 |
| **`C4` — Đủ CSF/PET (`20`)** *MAUC / BCA* | 0.8090 / 0.6071 | **0.8185** / 0.6208 | 0.8108 / **0.6264** | 0.8022 / 0.6150 | 0.7942 / 0.6047 | 0.8065 / 0.6043 |
| **`C5` — Thiếu CSF/PET (`20`)** *MAUC / BCA* | 0.7993 / 0.6119 | **0.8110** / 0.6141 | 0.8027 / 0.6025 | 0.7974 / 0.5880 | 0.7860 / 0.6160 | 0.7932 / **0.6343** |

*(Ghi chú: `ModernNCA_Ens` trên Colab GPU T4 đạt `C1=0.5514`, `C2a=0.4234`, `C2b=0.5341`, `C3=0.4996`, `C4=0.5406`, `C5=0.5654` — [part4_modernnca_ablation_summary.csv](results/part4_gpu_outputs/part4_modernnca_ablation_summary.csv); `RealMLP_TD` lưu tại [part4_realmlp_ablation_summary.csv](results/part4_gpu_outputs/part4_realmlp_ablation_summary.csv); `TabPFN v3.5` chưa chạy cấu hình `C2b` 243 cột do yêu cầu `TABPFN_TOKEN`.)*

#### 4 phát hiện chính rút ra từ đối chứng 6 họ mô hình với `Baseline LR`

![Ablation đa phương thức C1 → C5 giữa 6 họ mô hình và Baseline LR](results/part4_charts/01_part4_6families_ablation_vs_lr.png)

![Ma trận nhầm lẫn của TabPFN v3.5 trên C1, C4 và C5](results/part4_charts/03_tabpfn_confusion_c1_c4_c5.png)

1. **`C2b_Cortical_Full` (243 biến) bứt phá mạnh nhờ đặc trưng vỏ não đầy đủ:** Khi giữ lại `C1` + 200 vùng Schaefer, `GLM+XGB` (**`0.6513`**, `+0.0069` vs LR) và **`RealMLP_TD` GPU (`0.6505`, `+0.0061`, `MAUC = 0.8338` — đỉnh toàn dự án, chỉ `4` ca `AD ↔ CN`)** cùng `Baseline LR` (`0.6444`, Default `0.6489`) vượt xa `ET_tuned` (`0.5471`) tới `+0.10` Macro-F1. Ngược lại, `C2a_Cortical_30` sụt ở mọi họ (`0.42–0.49`; riêng `RealMLP_TD` dẫn đầu **`0.4851`**, `+0.0342` vs LR) do mất 6 tỉ lệ `*_ICV_ratio`.
2. **Trên MRI ít biến (`C1`), `TabPFN v3.5` dẫn đầu rõ** (`0.5743`, `+0.0248` vs `Baseline LR` `0.5495`), theo sau là `Spline_LogReg` (`0.5525`, `+0.0030`) và `ModernNCA_Ens` (`0.5514`, `+0.0019`); `RealMLP_TD` (`0.5239`) và `ET_tuned` (`0.5136`) đều kém mốc tuyến tính.
3. **Trên đa phương thức 20 biến (`C4`/`C5`), `Baseline LR` rất cạnh tranh:** Ở `C4`, `TabPFN v3.5` (`0.6187`, `+0.0077` vs LR, `MAUC = 0.8185`, `1` ca `AD ↔ CN`) và `GLM+XGB` (`0.6151`, `+0.0041`) nhỉnh nhẹ hơn `Baseline LR` (`0.6110`). Sang `C5`, **`RealMLP_TD` (`0.6210`, `+0.0010` vs LR, `BCA = 0.6343` — đỉnh toàn bảng)** vượt nhẹ `Baseline LR` (`0.6200`), còn `TabPFN v3.5` dẫn đầu **`MAUC` (`0.8110`)**.
4. **Bài học thực tiễn:** Ít biến (`C1`) ưu tiên **`TabPFN v3.5`**; nhiều biến vỏ não (`C2b`) hoặc thiếu tự nhiên (`C5`) ưu tiên **`RealMLP_TD` / `GLM+XGB` / `Baseline LR`**; cần kiểm chứng độ bền ngoại viện `06` (Mục 4.3–4.4).

---

### 4.2 Hướng nghiên cứu ưu tiên

* **Hướng ưu tiên số 1 — Kiểm chứng ngoại viện & thích ứng miền trên `06_external_hospital.csv` (External Validation under Domain Shift & Heavy Missingness):**
  * **Cơ sở từ phát hiện trước đó:** EDA cho thấy `06_external_hospital.csv` (`2.175` mẫu, `0 SYNTH_ID` trùng với `01`–`05`) có tuổi trung bình cao hơn rõ rệt (`75.35` so với `73.46` ở `04`/`05`) và tỷ lệ thiếu 5 biến CSF/PET tăng lên **`22.90%–24.60%`** (gấp ~1,5 lần bảng `05`, với `192` ca thiếu ≥ 3 biomarker). Đồng thời, đối chứng `C5` vừa chỉ ra sự phân hóa rõ rệt giữa `CatBoost` và `TabPFN` khi số biomarker bị thiếu ≥ 2.
  * **Giả thuyết:** Khi chuyển sang bệnh viện ngoài có dịch chuyển tuổi và tỷ lệ thiếu biomarker nặng hơn, mô hình cây cổ điển (`CatBoost_tuned` native `NaN` và `ET_tuned` `Median + Indicator`) sẽ ít sụt `Macro-F1` ở phân nhóm thiếu nhiều biomarker hơn `TabPFN v3.5`, và một **ensemble lai có nhận thức mức độ thiếu** (`TabPFN + CatBoost`, vốn có 64/435 ca dự đoán khác nhau ở `C5`) sẽ tối ưu đồng thời `Macro-F1`, `MAUC` và an toàn `AD ↔ CN`.
  * **Thí nghiệm đề xuất:** Huấn luyện trên toàn bộ dữ liệu nội bộ (`05_multimodal_missing.csv`, $n = 2.175$), đánh giá khóa cứng trên `06_external_hospital.csv` ($n = 2.175$) cho `CatBoost_tuned` (Native `NaN` vs `Median+Indicator`), `ET_tuned` và `TabPFN v3.5` (chạy bổ sung trên Kaggle GPU), giải phẫu sai số theo nhóm tuổi (`AGE`) và số biomarker thiếu (`0, 1, 2, ≥ 3`).
  * **Tiêu chí giữ hay đổi hướng:** Nếu `Macro-F1` trên `06` giảm mạnh ở nhóm tuổi cao hoặc nhóm thiếu nhiều biomarker, tiếp tục ưu tiên tái hiệu chỉnh ngưỡng/trọng số theo phân bố tuổi và cơ chế blend phụ thuộc mức độ thiếu; nếu `Macro-F1` và calibration giữ ổn định tương đương OOF nội bộ, có thể chuyển sang hướng kết hợp dự đoán đa nhiệm (`DX` + hồi quy `MMSE` từ bảng `02`).
  * **Giới hạn kết luận:** Toàn bộ phân tích và mô hình hóa hiện tại thực hiện trên bộ dữ liệu mô phỏng dựa trên ADNI (`ADNI_based_synthetic`); các ngưỡng quyết định và đóng góp tương đối của biomarker cần được hiệu chuẩn lại trên dữ liệu lâm sàng thực trước khi triển khai ngoài thực tế.

---

### 4.3 Kết quả kiểm chứng ngoại viện (`06_external_hospital.csv`) & Giải phẫu sai số (`E1–E5`)

Thực thi đúng đề xuất ở Mục 4.2, toàn bộ **3 họ mô hình (`TabPFN v3.5` trên Kaggle GPU T4, `CatBoost_tuned` và `ET_tuned` ở local)** đã được huấn luyện trên 100% tập nội bộ ($n = 2.175$) và đánh giá khóa cứng trên `06_external_hospital.csv` ($n = 2.175$, `OOF-Tuned`), tại [part4_external_hospital_tree_benchmark.ipynb](notebooks/legacy_archive/part4_external_hospital_tree_benchmark.ipynb), [part4_ext06_feature_engineering.ipynb](notebooks/legacy_archive/part4_ext06_feature_engineering.ipynb), [part4_ext06_error_taxonomy.ipynb](notebooks/04_part4_ext06_error_and_charts.ipynb) và [part4_tabpfn_ext06_kaggle.ipynb](notebooks/kaggle/03d_part4_ext06_tabpfn_gpu.ipynb).

#### Bảng tổng hợp hiệu năng trên `06_external_hospital.csv` ($n = 2.175$, `OOF-Tuned`)

| Mô hình / Cấu hình | Nguồn train | Ext06 Macro-F1 ↑ | Ext06 MAUC ↑ | Ext06 BCA ↑ |
| :--- | :---: | :---: | :---: | :---: |
| **`Blend_TabPFN_C5`** *(Native + MedianInd)* | `05` | **0.5585** | 0.7498 | 0.5503 |
| **`TabPFN_C4_Native`** | `04` (sạch) | 0.5555 | 0.7481 | **0.5506** |
| **`TabPFN_C5_Native`** | `05` | 0.5555 | 0.7495 | 0.5476 |
| **`TabPFN_C5_IterImp`** *(IterativeImp + 5 Flags)* | `05` | 0.5516 | **0.7505** | 0.5429 |
| **`TabPFN_C5_MedianInd`** | `05` | 0.5484 | 0.7493 | 0.5431 |
| **`CatBoost_C5_MedianInd`** *(#1 họ cây)* | `05` | 0.5471 | 0.7378 | 0.5447 |
| **`Blend_Best_CB_ET`** *(FE Pipeline)* | `05` | 0.5440 | 0.7412 | 0.5448 |
| **`Baseline_LR_C5`** *(Mốc đối chứng, 61 `AD ↔ CN`)* | `05` | 0.5430 | 0.7328 | 0.5451 |
| **`ET_C5_MedianInd`** | `05` | 0.5366 | 0.7343 | 0.5345 |
| **`CatBoost_C5_Native`** | `05` | 0.5307 | 0.7364 | 0.5415 |
| **`TabPFN_C3`** *(không biomarker)* | `04` | 0.5234 | 0.7293 | 0.5215 |
| **`CatBoost_C3`** *(không biomarker)* | `04` | 0.5184 | 0.7179 | 0.5211 |
| **`ET_C3`** *(không biomarker)* | `04` | 0.5140 | 0.7144 | 0.5098 |
| **`CatBoost_C4_Native`** | `04` (sạch) | 0.4939 | 0.7167 | 0.4951 |

#### Đối chứng phân loại 929 lỗi của `CatBoost_C5_MedianInd` với `TabPFN v3.5` và `ET_tuned`

| Nhóm lỗi của `CatBoost_C5_MedianInd` | Số ca (`%` / 929) | `ET_C5_MedianInd` sửa được | `Blend_TabPFN_C5` sửa được | Ý nghĩa chẩn đoán |
| :--- | :---: | :---: | :---: | :--- |
| **`E1_Threshold_Flip`** *(ngưỡng `OOF-Tuned` lật sai)* | 72 (`7.8%`) | 21 (`29.2%`) | **23 (`31.9%`)** *(Native/Iter: 26)* | 64/72 ca là `AD` bị `OOF-Tuned` của CatBoost ép nhầm sang `MCI` (`MMSE` trung vị `18.93`). Riêng `Blend_TabPFN_C5` có `0` ca bị phá `AD → MCI`. |
| **`E2_HighConf_BioCog_Discordance`** *(`max_prob ≥ 0.65`)* | 209 (`22.5%`) | 9 (`4.3%`) | **12 (`5.7%`)** | Giới hạn thông tin bất khả kháng khi sinh học (MRI/CSF/PET) bất đồng với nhận thức (`MMSE`) nhưng `MMSE` bị khóa. |
| **`E3_Missing_Key_Biomarker`** *(thiếu biomarker / `PET`)* | 282 (`30.4%`) | 46 (`16.3%`) | **57 (`20.2%`)** *(Native: 62)* | Thiếu `AMYLOID_PET` (`n=514`) đẩy lỗi CatBoost lên `45.72%`, trong khi `Blend_TabPFN_C5` chỉ ở mức `43.39%` (`Macro-F1 = 0.5337`). |
| **`E4_Borderline_Ambiguity`** *(`margin_raw < 0.15`)* | 173 (`18.6%`) | 32 (`18.5%`) | **33 (`19.1%`)** | Vùng xám ranh giới `CN ↔ MCI` hoặc `MCI ↔ AD`; có thể lọc qua cơ chế triage theo ngưỡng độ tin cậy. |
| **`E5_Model_Variance_Other`** | 193 (`20.8%`) | 23 (`11.9%`) | **28 (`14.5%`)** | Phương sai mô hình đơn lẻ; có thể giảm bằng ensemble đa họ (`TabPFN + CatBoost + ET`, tương quan đúng/sai `CB` vs `TabPFN` = `0.7344`). |
| **Tổng cộng** | **929 (`42.71%`)** | **131 (`14.1%`)** | **153 (`16.5%`)** | `Blend_TabPFN_C5` đạt tổng lỗi `905/2.175` (`41.61%`), lãi ròng **`+24` ca đúng** so với CatBoost (`153` cứu vs `129` sai lại). |

* **Kết luận cập nhật cho Phần 4:**

![Tổng quan OOF nội bộ vs ngoại viện 06 (Ext06)](results/part4_tabpfn_ext06_outputs/fig1_oof_vs_ext06_overview.png)

![So sánh phân loại 929 lỗi E1–E5 giữa CatBoost, ET và TabPFN](results/part4_ext06_outputs/fig_3m_1_error_taxonomy_comparison.png)

  1. **So với mốc `Baseline_LR_C5` (`0.5430`, `MAUC = 0.7328`, `61` ca `AD ↔ CN` — [run_ext06_lr_c5.py](src/launch_benchmarks/run_ext06_lr_c5.py)):** `Blend_TabPFN_C5` vượt rõ (**`+0.0155` F1**, `+0.0170` MAUC), `CatBoost_C5_MedianInd` nhỉnh nhẹ (`+0.0041` F1), còn `ET_C5_MedianInd` (`-0.0064`) và `CatBoost_C4_Native` (`-0.0491`, `110` ca `AD ↔ CN` do lệ thuộc `AMYLOID_PET`) kém hơn baseline.
  2. **`TabPFN v3.5` dẫn đầu toàn diện trên `06`:** `Blend_TabPFN_C5` đạt đỉnh `Macro-F1 = 0.5585`; `TabPFN_C5_IterImp` đạt đỉnh `MAUC = 0.7505`, `AD ↔ CN = 42`.
  3. **Trần hiệu năng khi khóa `MMSE`:** Nhóm `E2` gần như không cứu được (`4.3%–5.7%`), cho thấy khó vượt xa `~0.56` trên `06` nếu thiếu nhận thức (`MMSE`).

---

### 4.4 Thí nghiệm mở rộng trên `06_external_hospital.csv` (`All27`, `TabPFN v3.5 Thinking Mode` & `GLM + Residual Boosting`)

Để kiểm tra xem liệu việc bổ sung 7 biến thể tích MRI gốc (`All27` = 20 biến `C5` + 7 thể tích thô/`ICV`), bật cơ chế suy luận mở rộng (**`TabPFN v3.5 Thinking Mode`**, `effort="max"`, 5-fold OOF tại [03e_part4_ext06_tabpfn_thinking_api.ipynb](notebooks/kaggle/03e_part4_ext06_tabpfn_thinking_api.ipynb)), hoặc ghép tầng **GLM + Residual Boosting** (5-fold Optuna 2 giai đoạn tại [run_ext06_glm_boosting.py](src/launch_benchmarks/run_ext06_glm_boosting.py)) có phá vỡ được trần `Macro-F1 ~ 0.56` và vượt rõ **`Baseline_LR_All27`** ([run_ext06_baselines.py](src/launch_benchmarks/run_ext06_baselines.py)) hay không, các mô hình được huấn luyện trên `05_multimodal_missing.csv` ($n = 2.175$) và đánh giá khóa cứng trên `06_external_hospital.csv` ($n = 2.175$, căn chỉnh trung bình `AGE` không giám sát):

| Mô hình / Cấu hình (`All27`, `OOF-Tuned`) | Thiết lập CV | OOF F1 | Ext06 F1 ↑ | `Δ` vs LR | Ext06 MAUC ↑ | Ext06 BCA ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Blend 0.7×TabPFN v3.5 Thinking + 0.3×CB_3Seed_All27`** | 5/10-fold | 0.6005 | **0.5646** | **+0.0209** | **0.7621** | — |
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

* **3 kết luận chính từ thí nghiệm mở rộng:**

![Tổng quan TabPFN v3.5 Thinking Mode (All27, effort=max)](results/part4_tabpfn_thinking_outputs/fig_tabpfn_thinking_overview.png)

![Đối chứng 6 họ mô hình trên External Hospital 06 (All27) vs Baseline LR](results/part4_charts/02_part4_ext06_all27_vs_lr.png)

  1. **Cải thiện so với `Baseline_LR_All27` (`0.5437`):** **`ModernNCA_Ens_All27` (GPU) dẫn đầu mọi mô hình đơn** với **`0.5636`** (`+0.0199` vs LR, `MAUC = 0.7523`, `BCA = 0.5568`, `44` ca `AD ↔ CN`), vượt nhẹ cả `TabPFN v3.5 Thinking (max)` (`0.5615`, `+0.0178`, `MAUC = 0.7611`). Tiếp theo là `GLM+XGBoost_Optuna` (`0.5571`, `+0.0134`), `Spline_LogReg_All27` (`0.5528`, `+0.0091`), và `RealMLP_TD_All27` (`0.5490`, `+0.0053`). Ngược lại, `ET_All27` (`-0.0018`), `LGBM_All27` (`-0.0040`), `QDA_Reg03_All27` (`-0.0214`) và `Poly2_LogReg_All27` (`-0.0283`) tụt dưới mốc LR.
  2. **Cải thiện an toàn lâm sàng:** `GLM + Residual Boosting` (`depth = 2–3`, [glm_boosting_best_params.json](results/part4_ext06_outputs/glm_boosting_best_params.json)) khi ghép `TabPFN` hạ lỗi `AD ↔ CN` xuống kỷ lục **`36` ca**; blend `0.7×TabPFN Think + 0.3×CB_3Seed` đạt đỉnh **`0.5646`** (`+0.0209`, **`MAUC = 0.7621`**).
  3. **Xác nhận trần `~0.56–0.565`:** Mọi hướng mở rộng khi khóa `MMSE` đều hội tụ quanh ngưỡng này (*Bayes error floor* của bảng `06`).

---

## Tài liệu tham khảo & Phụ lục LLM

### Tài liệu tham khảo
1. Petersen, R. C. et al. (2010). *Alzheimer's Disease Neuroimaging Initiative (ADNI): clinical characterization*. **Neurology**, 74(3), 201–209. DOI: 10.1212/WNL.0b013e3181cb3e25 (docs/petersen2010.pdf).
2. Schaefer, A. et al. (2018). *Local-Global Parcellation of the Human Cerebral Cortex from Intrinsic Functional Connectivity MRI*. **Cerebral Cortex**, 28(9), 3095–3114. DOI: 10.1093/cercor/bhx179 (docs/bhx179.pdf).
3. Marinescu, R. V. et al. (2020/2021). *TADPOLE Challenge: Prediction of Longitudinal Evolution in Alzheimer's Disease* (docs/2001.09016v1.pdf, docs/2002.03419v2.pdf).
4. Valverde, S. et al. *Assessing the Accuracy and Reproducibility of PARIETAL: A Deep Learning Brain Extraction Algorithm* (docs/Assessing_the_Accuracy_and_Reproducibili.pdf).

### Phụ lục: Nhật ký sử dụng LLM & Ví dụ tự kiểm chứng
* **Công cụ & Câu hỏi đã dùng:** Tra cứu từ điển biến ADNIMERGE (FreeSurfer, Elecsys CSF, PET SUVR) và quy ước đặt tên 200 vùng vỏ não Schaefer 2018 (LH_/RH_, 7 mạng lưới Yeo).
* **Ví dụ kiểm chứng & chỉnh sửa bằng dữ liệu:** Giả định ban đầu cho rằng Default_asymmetry = LH_Default_mean - RH_Default_mean bị bác bỏ khi kiểm tra thực tế trên 04_multimodal_complete.csv (sai lệch tối đa 0,0896). Sau khi kiểm chứng lại, công thức chính xác là chỉ số bất đối xứng chuẩn hóa (LH_Default_mean - RH_Default_mean) / ((LH_Default_mean + RH_Default_mean) / 2) với sai lệch tối đa chỉ 4,22e-08.
