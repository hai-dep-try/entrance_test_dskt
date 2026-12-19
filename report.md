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

**3 phát hiện chính trên tập phát triển dev_01:**
1. **Phát hiện 1 — Mất cân bằng lớp ở DX:**
   * *Câu hỏi:* Tỷ lệ 3 lớp CN, MCI, AD có cân bằng không?
   * *Bằng chứng:* MCI chiếm 44,54%, CN chiếm 39,43%, trong khi AD chỉ chiếm 16,03%.
   * *Quyết định phân tích:* Chia dữ liệu phân tầng (stratify=DX), đánh giá bằng macro-F1, balanced accuracy và recall từng lớp; cân nhắc class_weight="balanced".
2. **Phát hiện 2 — Xu hướng teo não & giãn não thất đơn điệu từ CN -> MCI -> AD nhưng chồng lấn mạnh ở MCI:**
   * *Câu hỏi:* Các đặc trưng MRI tổng hợp phân tách 3 giai đoạn bệnh tốt đến đâu?
   * *Bằng chứng:* Trên dev_01, Hippocampus giảm dần (CN: 7.027,5 → MCI: 6.728,1 → AD: 6.432,3), Entorhinal giảm dần (3.615,0 → 3.450,3 → 3.269,2), Ventricles tăng dần (36.464,6 → 40.123,2 → 44.176,8). Tuy nhiên độ lệch chuẩn nội bộ (std của Hippocampus ~458–475) lớn hơn khoảng cách trung bình giữa các lớp (~296–299), và Ventricles bị lệch phải (mean > median).
   * *Quyết định phân tích:* Chọn Hippocampus, Entorhinal, Ventricles làm đặc trưng cốt lõi; chuẩn hóa thang đo (StandardScaler) do chênh lệch bậc độ lớn tới $10^9$ lần (WholeBrain ~1e6 vs \*_ICV_ratio ~4e-3). **Giả thuyết sơ bộ về lỗi (để kiểm chứng ở Phần 3.4, không phải kết luận chắc chắn):** ở mức đơn biến trên Hippocampus, tỷ số khoảng cách trung bình trên độ lệch chuẩn giữa hai lớp liền kề chỉ đạt $\Delta\text{mean}/\text{std} \approx 0{,}63$ (~296–299 so với std ~458–475), nên lớp MCI nằm kẹp giữa bị chồng lấn từ cả hai phía (CN ↔ MCI và MCI ↔ AD), trong khi CN và AD cách nhau gấp đôi (~595, khoảng ~1,3 std). Vì phân tích này chưa xét tương tác đa biến và chưa tính đến ảnh hưởng từ tỷ lệ lớp MCI lớn nhất (44,54%), đây chỉ là giả thuyết trước mô hình hóa để kiểm chứng lại bằng ma trận nhầm lẫn ở Phần 3.4.
3. **Phát hiện 3 — Đa cộng tuyến giữa thể tích gốc và \*_ICV_ratio & ảnh hưởng ICV theo giới tính:**
   * *Câu hỏi:* Có nên đưa đồng thời cả thể tích gốc và \*_ICV_ratio vào mô hình không?
   * *Bằng chứng:* Tương quan tuyến tính trên dev_01 rất cao (corr(Ventricles, Ventricles_ICV_ratio) = 0,9829, corr(Entorhinal, Entorhinal_ICV_ratio) = 0,8871, corr(Hippocampus, Hippocampus_ICV_ratio) = 0,8371). Đồng thời ICV của Male (1,546e6) lớn hơn Female (1,513e6).
   * *Quyết định phân tích:* Tránh đưa đồng thời cả hai nhóm biến vào mô hình tuyến tính để giảm đa cộng tuyến; nên thử nghiệm đối chứng giữa thể tích gốc và \*_ICV_ratio.

---

## 2. Đánh giá dữ liệu thiếu và nhiễu

### 2.1 Đối chiếu 04_multimodal_complete.csv và 05_multimodal_missing.csv
* **Tỷ lệ thiếu theo cột ở 05:** Chỉ thiếu ở 5 biến sinh học CSF/PET (FDG: 15,68%, AMYLOID_PET: 15,45%, PTAU: 14,53%, TAU: 14,44%, ABETA: 13,75%). Nhân khẩu học và MRI đủ 100%.
* **Tỷ lệ mẫu thiếu ít nhất 1 đặc trưng đầu vào:** 1.174 / 2.175 mẫu (53,98%).
* **Giải thích DX_AD_CN trống:** Bảng chéo DX vs DX_AD_CN trên cả 04 và 05 cho thấy **toàn bộ 969 ô thiếu ở DX_AD_CN tương ứng 1-1 với DX == MCI** (nhãn nhị phân chỉ gán cho AD và CN).
* **Mức thiếu theo nhóm DX trên tập dev của 05:**

| Nhóm DX | n | FDG | AMYLOID_PET | PTAU | TAU | ABETA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| AD | 279 | 17,56% | 17,20% | 19,35% | 15,05% | 16,49% |
| CN | 686 | 14,14% | 13,85% | 13,99% | 12,54% | 12,10% |
| MCI | 775 | 16,39% | 16,26% | 13,55% | 16,26% | 13,81% |

* *Giả thuyết & giới hạn:* Cơ chế thiếu gần với ngẫu nhiên độc lập theo từng xét nghiệm đắt/xâm lấn (nhưng AD có xu hướng thiếu nhỉnh hơn nhẹ ở PTAU/FDG, cần kiểm định thêm nếu dùng cơ chế MAR).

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

### 3.3 Xây dựng mô hình & Bảng so sánh kết quả trên Bảng 1 (01_mri_summary_dx.csv)
Tất cả mô hình sử dụng **9 đặc trưng** (AGE, PTGENDER, PTEDUCAT + 6 \*_ICV_ratio), đánh giá bằng 5-fold Stratified CV trên dev_01 ($n = 1{,}740$) và kiểm tra độc lập trên test_01 ($n = 435$):

|  Rank  | Mô hình                                                                                         | Cấu hình chính                                                              | Train Macro-F1 | 5-fold CV Macro-F1 | Test Macro-F1 | Test MAUC  |  Test BCA  | Test Accuracy |
| :----: | :---------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------- | :------------: | :----------------: | :-----------: | :--------: | :--------: | :-----------: |
| **1**  | **TabPFN v3.5 (OOF-Tuned)** ([tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb))       | tabpfn 10.3.0, GPU T4, OOF weights (AD: 1.380, CN: 0.827, MCI: 0.793)       |       —        |       0.4995       |  **0.5743**   |   0.7350   | **0.5689** |    0.5839     |
| **2**  | **TabPFN v3.5_32est (OOF-Tuned)** ([tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb)) | tabpfn 10.3.0, n_estimators=32, OOF weights (1.417/0.807/0.777)             |       —        |       0.4999       |    0.5545     |   0.7344   |   0.5569   |    0.5678     |
| **3**  | **TFM_Blend (OOF-Tuned)** ([tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb))         | Soft-voting (TabPFN_32est + TabICL_v2 + Causilo_1.5), OOF-Tuned             |       —        |       0.5004       |    0.5540     |   0.7358   |   0.5482   |    0.5678     |
| **4**  | **Causilo 1.5 (OOF-Tuned)** ([tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb))       | causilo 1.5.1, GPU T4, OOF weights (1.328/0.876/0.796)                      |       —        |       0.4985       |    0.5536     |   0.7352   |   0.5469   |    0.5655     |
| **5**  | **ModernNCA_Ens (OOF-Tuned)** ([nn_kaggle.ipynb](notebooks/kaggle/03a_part3_nn_realmlp_modernnca_gpu.ipynb))     | 5-seed PLR+ResMLP+SNS (sr=0.5, do=0.15, dh=128), OOF (1.465/0.756/0.779)    |       —        |     **0.5023**     |    0.5513     |   0.7138   |   0.5426   |    0.5678     |
| **6**  | **NN_Blend (OOF-Tuned)** ([nn_kaggle.ipynb](notebooks/kaggle/03a_part3_nn_realmlp_modernnca_gpu.ipynb))          | Soft-voting (RealMLP_TD + ModernNCA_Ens), OOF-Tuned                         |       —        |       0.4883       |    0.5513     |   0.7263   |   0.5491   |    0.5678     |
| **7**  | **Causilo 1.5 Light (OOF-Tuned)** ([tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb)) | causilo 1.5.1, mode="light", OOF weights (1.341/0.868/0.792)                |       —        |       0.4999       |    0.5509     |   0.7348   |   0.5452   |    0.5632     |
| **8**  | **TabICL v2 (OOF-Tuned)** ([tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb))         | tabicl 2.2.1 (v2-20260212), n_estimators=8, OOF weights (1.407/0.832/0.761) |       —        |       0.5005       |    0.5494     | **0.7363** |   0.5447   |    0.5632     |
| **9**  | **Causilo 1.5** ([tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb))                   | causilo 1.5.1, GPU T4, default argmax                                       |       —        |  0.4557 ± 0.0360   |    0.5370     |   0.7352   |   0.5191   |  **0.5931**   |
| **10** | **Causilo 1.5 Light** ([tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb))             | causilo 1.5.1, mode="light", default argmax                                 |       —        |  0.4559 ± 0.0345   |    0.5355     |   0.7348   |   0.5176   |    0.5908     |
| **11** | **TFM_Blend** ([tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb))                     | Soft-voting (TabPFN_32est + TabICL_v2 + Causilo_1.5), default               |       —        |       0.4528       |    0.5306     |   0.7358   |   0.5142   |    0.5908     |
| **12** | **RealMLP_TD (OOF-Tuned)** ([nn_kaggle.ipynb](notebooks/kaggle/03a_part3_nn_realmlp_modernnca_gpu.ipynb))        | pytabkit RealMLP_TD_Classifier, OOF weights (1.254/0.931/0.814)             |       —        |       0.4781       |    0.5259     |   0.7242   |   0.5256   |    0.5402     |
| **13** | **TabPFN v3.5** ([tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb))                   | tabpfn 10.3.0, GPU T4, default argmax                                       |       —        |  0.4559 ± 0.0370   |    0.5229     |   0.7350   |   0.5077   |    0.5862     |
| **14** | **TabICL v2** ([tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb))                     | tabicl 2.2.1 (v2-20260212), n_estimators=8, default argmax                  |       —        |  0.4549 ± 0.0371   |    0.5193     | **0.7363** |   0.5040   |    0.5816     |
| **15** | **ET_tuned** ([et_model.ipynb](notebooks/legacy_archive/et_model.ipynb))                        | class_weight="balanced", max_depth=12, min_samples_leaf=1                   |     0.9472     |  0.4789 ± 0.0220   |    0.5169     |   0.7137   |   0.5272   |    0.5379     |
| **16** | **TabPFN v3.5_32est** ([tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb))             | tabpfn 10.3.0, n_estimators=32, default argmax                              |       —        |  0.4553 ± 0.0372   |    0.5125     |   0.7344   |   0.4992   |    0.5793     |
| **17** | **CatBoost_tuned (OOF-Tuned)** (Local)                                                          | depth=4, l2_leaf_reg=7, Balanced, OOF (0.662/1.084/1.254)                   |     0.5656     |       0.4792       |    0.5106     |   0.7163   |   0.4978   |    0.5494     |
| **18** | **LGBM_tuned (OOF-Tuned)** (Local)                                                              | max_depth=3, num_leaves=15, reg_lambda=1.0, OOF (0.860/1.078/1.062)         |     0.6617     |       0.4730       |    0.5098     |   0.7104   |   0.5294   |    0.5149     |
| **19** | **CatBoost_tuned** (Local)                                                                      | depth=4, l2_leaf_reg=7, auto_class_weights="Balanced"                       |     0.5656     |  0.4511 ± 0.0272   |    0.5044     |   0.7163   |   0.5534   |    0.5126     |
| **20** | **RF_default_balanced** ([rf_model.ipynb](notebooks/legacy_archive/rf_model.ipynb))             | n_estimators=300, class_weight="balanced"                                   |     1.0000     |  0.4561 ± 0.0370   |    0.5037     |   0.6943   |   0.5018   |    0.5310     |
| **21** | **LGBM_tuned** (Local)                                                                          | max_depth=3, num_leaves=15, min_child_samples=20, class_weight="balanced"   |     0.6617     |  0.4600 ± 0.0176   |    0.5000     |   0.7104   |   0.5407   |    0.5057     |
| **22** | **HGB (Tuned)** ([hgb_model.ipynb](notebooks/legacy_archive/hgb_model.ipynb))                   | lr=0.05, max_depth=3, max_iter=200, min_samples_leaf=20, balanced           |     0.7016     |  0.4662 ± 0.0209   |    0.4990     |   0.7017   |   0.5388   |    0.5034     |
| **23** | **RF_tuned** ([rf_model.ipynb](notebooks/legacy_archive/rf_model.ipynb))                        | class_weight="balanced_subsample", max_depth=12, min_samples_leaf=5         |     0.8723     |  0.4695 ± 0.0333   |    0.4976     |   0.7077   |   0.5006   |    0.5172     |
| **24** | **RealMLP_TD** ([nn_kaggle.ipynb](notebooks/kaggle/03a_part3_nn_realmlp_modernnca_gpu.ipynb))                    | pytabkit RealMLP_TD_Classifier, default argmax                              |       —        |  0.4466 ± 0.0393   |    0.4966     |   0.7242   |   0.4827   |    0.5402     |
| **25** | **ET_default_none** ([et_model.ipynb](notebooks/legacy_archive/et_model.ipynb))                 | n_estimators=300, class_weight=None                                         |     1.0000     |  0.4536 ± 0.0321   |    0.4938     |   0.7071   |   0.4785   |    0.5471     |
| **26** | **NN_Blend** ([nn_kaggle.ipynb](notebooks/kaggle/03a_part3_nn_realmlp_modernnca_gpu.ipynb))                      | Soft-voting (RealMLP_TD + ModernNCA_Ens), default                           |       —        |       0.4293       |    0.4924     |   0.7263   |   0.4808   |    0.5632     |
| **27** | **LR (Tuned)** ([baseline_lr.ipynb](notebooks/legacy_archive/baseline_lr.ipynb))                | C=1.0, penalty="l1", class_weight="balanced"                                |       —        |       0.4636       |    0.4892     |   0.7231   |   0.5443   |    0.5034     |
| **28** | **Baseline LR** ([baseline_lr.ipynb](notebooks/legacy_archive/baseline_lr.ipynb))               | StandardScaler, class_weight="balanced", max_iter=1000                      |       —        |  0.4620 ± 0.0231   |    0.4875     |   0.7225   |   0.5424   |    0.5011     |
| **29** | **RF_default_none** ([rf_model.ipynb](notebooks/legacy_archive/rf_model.ipynb))                 | n_estimators=300, class_weight=None                                         |     1.0000     |  0.4434 ± 0.0456   |    0.4729     |   0.6971   |   0.4657   |    0.5425     |
| **30** | **ModernNCA_Ens** ([nn_kaggle.ipynb](notebooks/kaggle/03a_part3_nn_realmlp_modernnca_gpu.ipynb))                 | 5-seed PLR+ResMLP+SNS, default argmax                                       |       —        |  0.4082 ± 0.0361   |    0.4037     |   0.7138   |   0.4315   |    0.5425     |
| **31** | **DummyClassifier (Majority Baseline)** ([part3_benchmark_matrix.csv](src/launch_benchmarks/sweeps/part3_benchmark_matrix.csv)) | strategy="most_frequent" (lớp phổ biến nhất MCI)                            |       —        |       0.2054       |    0.2056     |   0.5000   |   0.3333   |    0.4460     |

### 3.4 Phân tích kết quả và phân tích lỗi
* **So sánh Baseline LR vs. Random Forest trên test_01:**
  * RF_default_none đạt Accuracy cao nhất (0.5425) nhờ ưu tiên lớp đa số (CN, MCI), nhưng bỏ sót nặng lớp thiểu số AD (Recall = 0.1739, BCA = 0.4657).
  * Khi bật class_weight và tinh chỉnh (RF_tuned), CV Macro-F1 tăng từ 0.4620 (LR) lên 0.4695, Test Macro-F1 tăng từ 0.4875 lên 0.4976 (RF_default_balanced đạt 0.5037), nhưng MAUC (0.7077) và BCA (0.5006) vẫn thấp hơn Baseline LR (MAUC = 0.7225, BCA = 0.5424).
  * RF_default_none và RF_default_balanced bị **overfit mạnh** (Train Macro-F1 = 1.0000 vs CV ~ 0.44–0.46); RF_tuned giảm được overfit (Train = 0.8723), nhưng ranh giới dữ liệu MRI đơn thuần vẫn giới hạn hiệu năng quanh Macro-F1 ~ 0.50.
* **Phân tích lỗi của RF_tuned (210 / 435 ca sai, 48.28%):**
  * MCI -> CN: 76 ca, CN -> MCI: 54 ca, AD -> MCI: 34 ca, MCI -> AD: 30 ca, CN -> AD: 10 ca, AD -> CN: 6 ca.
  * **Feature Importances (RF_tuned):** 3 biến quan trọng nhất khớp hoàn toàn với EDA: Hippocampus_ICV_ratio (0.1880), Entorhinal_ICV_ratio (0.1742), Ventricles_ICV_ratio (0.1589); thấp nhất là PTEDUCAT (0.0312) và PTGENDER_Male (0.0159).
* **Phân tích lỗi có kiểm chứng của ET_tuned (201 / 435 ca sai, 46.21%):**
  * **Dạng lỗi nổi bật:** Lớp MCI (n = 194) có tỷ lệ sai cao nhất với **108 / 194 ca sai (55.7%)**, gồm **74 ca MCI -> CN (38.1%)** và **34 ca MCI -> AD (17.5%)**.
  * **Kiểm tra giả thuyết bằng dữ liệu (so với MCI -> MCI, n = 86, Mann-Whitney U):**
    * Nhóm MCI -> CN (n = 74) có thể tích cấu trúc não cao hơn và não thất nhỏ hơn rõ rệt: Hippocampus_ICV_ratio (0.0047 vs 0.0043, p = 1.21e-15), Entorhinal_ICV_ratio (0.0024 vs 0.0022, p = 2.10e-11), MidTemp_ICV_ratio (0.0132 vs 0.0126, p = 3.67e-09), Ventricles_ICV_ratio (0.0221 vs 0.0249, p = 8.12e-05).
    * Nhóm MCI -> AD (n = 34) ngược lại có mức teo não sâu hơn và não thất giãn rộng hơn: Hippocampus_ICV_ratio (0.0041 vs 0.0043, p = 3.24e-10), Entorhinal_ICV_ratio (0.0021 vs 0.0022, p = 2.84e-07), WholeBrain_ICV_ratio (0.6429 vs 0.6666, p = 6.28e-07), Ventricles_ICV_ratio (0.0299 vs 0.0249, p = 4.18e-05).
    * Yếu tố nhân khẩu học (AGE) không khác biệt có ý nghĩa ở cả hai nhóm lỗi (p = 0.367 và p = 0.125).
  * **Diễn giải:** Quan sát trên test_01 cho thấy 2 nhóm lỗi của MCI bị kéo về hai phía đối lập theo đúng các chỉ số teo não trọng yếu; giả thuyết giải thích là sự chồng lấn tự nhiên của giai đoạn trung gian MCI trên dữ liệu MRI đơn thuần khiến mô hình dựa vào các ngưỡng cấu trúc não dễ xếp nhầm sang CN hoặc AD.
* **Phân tích Feature Importance & Lỗi có kiểm chứng của TabPFN v3.5 (OOF-Tuned) (181 / 435 ca sai, 41.61%, xem [tabcli-v2.ipynb](notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb) & [tabpfn_test_preds.csv](results/tabpfn_test_preds.csv)):**
  * **Permutation Feature Importance (Macro-F1, 20 lần lặp trên test_01):** Bộ ba chỉ số teo não cốt lõi chiếm tới **71.4%** tổng tầm quan trọng — khớp với cơ chế thoái hóa thần kinh (N) trong khung chẩn đoán Alzheimer lâm sàng (thang điểm MTA & giãn não thất thứ phát *ex-vacuo*):
    * Ventricles_ICV_ratio (26.4%, giảm 0.0703 ± 0.0189), Hippocampus_ICV_ratio (23.6%, 0.0627 ± 0.0165), Entorhinal_ICV_ratio (21.4%, 0.0568 ± 0.0173); tiếp theo là WholeBrain_ICV_ratio (6.9%), MidTemp_ICV_ratio (5.8%), AGE (5.2%), Fusiform_ICV_ratio (4.0%), PTEDUCAT (3.4%), PTGENDER (3.2%).
  * **Phân bố lỗi & kiểm định Mann-Whitney U:** **93.4% (169 / 181 ca sai)** là nhầm giữa hai giai đoạn liền kề (MCI -> CN: 62, CN -> MCI: 58, AD -> MCI: 29, MCI -> AD: 20), chỉ có 12 ca nhảy cóc (CN -> AD: 7, AD -> CN: 5). Cả 5 nhóm lỗi đều khác biệt rất có ý nghĩa trên đúng 3 đặc trưng đầu bảng (p < 3e-4 đến 6.5e-18):
    * MCI -> CN (n = 62) vs MCI -> MCI (n = 112): Hippocampus cao hơn (0.0047 vs 0.0043, p = 1.32e-14), Entorhinal cao hơn (0.0024 vs 0.0022, p = 3.67e-12), Ventricles nhỏ hơn (0.0212 vs 0.0256, p = 2.25e-10).
    * MCI -> AD (n = 20) vs MCI -> MCI (n = 112): Hippocampus thấp hơn (0.0039, p = 3.38e-11), Ventricles giãn rộng hơn (0.0314, p = 7.05e-07).
    * AD -> MCI (n = 29) & AD -> CN (n = 5) vs AD -> AD (n = 35): các ca AD bị bỏ sót đều có ít teo não hơn (Hippocampus 0.0043–0.0047 vs 0.0038, Ventricles 0.0246–0.0264 vs 0.0329, p < 3e-4).
    * CN -> MCI (n = 58) vs CN -> CN (n = 107): người bình thường nhưng có dấu hiệu teo nhẹ (Entorhinal 0.0022 vs 0.0025, p = 6.53e-18; Hippocampus 0.0043 vs 0.0047, p = 3.41e-17).
  * **Đối chiếu cặp bệnh nhân Sai vs. Đúng gần giống nhất (Z-Euclidean trên 9 đặc trưng MRI, ghép MMSE từ bảng 02 và CSF/PET từ bảng 04):**

| Cặp đối chiếu (Z-dist) | Ca SAI (SYNTH_ID, nhãn thật → đoán) | Ca ĐÚNG gần nhất (SYNTH_ID, nhãn) | Bằng chứng trên MRI vs. Biến ẩn ngoài Bảng 1 |
| :--- | :--- | :--- | :--- |
| AD->MCI vs MCI->MCI (0.494) | SYN_INT_001663 (AD -> MCI) | SYN_INT_001710 (MCI -> MCI) | Hippocampus gần trùng khớp (0.004331 vs 0.004330), xác suất đoán gần hệt (0.527 vs 0.528); chỉ khác ở biến ẩn MMSE (18.83 vs 25.03) và TAU (334.2 vs 223.8). |
| MCI->CN vs CN->CN (0.670) | SYN_INT_001572 (MCI -> CN) | SYN_INT_000289 (CN -> CN) | MRI rất gần (prob_CN 0.633 vs 0.637); ca sai có TAU (276.9 vs 199.5) và PTAU (25.3 vs 20.9) cao hơn, ABETA thấp hơn (749.9 vs 809.6). |
| AD->CN vs CN->CN (1.219) | SYN_INT_000214 (AD -> CN) | SYN_INT_001888 (CN -> CN) | Ca AD thậm chí có Hippocampus lớn hơn (0.00467 vs 0.00436); chỉ phân biệt được nhờ MMSE (19.39 vs 29.32), ABETA (659.4 vs 779.7) và PTAU (29.95 vs 20.83). |
| MCI->CN vs MCI->MCI (1.080) | SYN_INT_001922 (MCI -> CN) | SYN_INT_000784 (MCI -> MCI) | Giống nhau trên 8/9 biến (Hippocampus 0.004371 vs 0.004378), chỉ lệch ở biến số #1 Ventricles_ICV_ratio (0.0198 vs 0.0253) làm nhãn lật sang CN. |

  * **Diễn giải:** Quan sát trên các cặp bệnh nhân gần giống nhất cho thấy phần lỗi còn lại của TabPFN v3.5 mang tính bất khả kháng (irreducible overlap) khi chỉ nhìn vào 9 đặc trưng MRI cấu trúc, và chỉ có thể giải quyết triệt để bằng cách bổ sung các dấu ấn sinh học đặc hiệu bệnh lý (ABETA, TAU, PTAU, FDG, AMYLOID_PET) ở Phần 4.
* **Tổng kết Phần 3 (Đối chiếu 4 hệ mô hình trên 01_mri_summary_dx.csv):**
  * **1. Tabular Foundation Models (mạnh nhất):** Dẫn đầu toàn bảng với **TabPFN v3.5 (OOF-Tuned)** đạt **Test Macro-F1 = 0.5743** (+0.0574 so với ET_tuned, BCA = 0.5689, Accuracy = 0.5839, giảm còn 181/435 ca sai); **TabICL v2 (OOF-Tuned)** đạt Test Macro-F1 = 0.5494 và dẫn đầu **Test MAUC = 0.7363**; **Causilo 1.5** đạt Test Macro-F1 = 0.5536 (OOF-Tuned) và dẫn đầu **Test Accuracy = 0.5931** (Default).
  * **2. Tabular Neural Networks (đứng thứ 2, vượt toàn bộ cây & GBDT):** Trên Kaggle GPU T4 ([nn_kaggle.ipynb](notebooks/kaggle/03a_part3_nn_realmlp_modernnca_gpu.ipynb)), **ModernNCA_Ens (OOF-Tuned)** đạt **OOF CV Macro-F1 = 0.5023** (cao nhất toàn bảng trên CV) và **Test Macro-F1 = 0.5513** (MCI đúng **117 / 194** ca, F1 = 0.5693); **RealMLP_TD (OOF-Tuned)** đạt 0.5259 (MAUC = 0.7242). Tương quan xác suất giữa RealMLP_TD và ModernNCA_Ens là **0.8424** (AD: 0.9245, CN: 0.9215, riêng **MCI: 0.6811** rất đa dạng), giúp **NN_Blend (OOF-Tuned)** giữ Test Macro-F1 = 0.5513 nhưng tăng MAUC lên 0.7263 và BCA lên 0.5491.
  * **3. GBDT & Tree Ensembles:** Đạt đỉnh ở **ET_tuned** (0.5169), theo sau là **CatBoost_tuned** (OOF-Tuned) (0.5106, MAUC = 0.7163), **LGBM_tuned** (OOF-Tuned) (0.5098), **RF** (0.5037) và **HGB** (0.4990). Hai mô hình boosting LGBM_tuned và CatBoost_tuned có tương quan xác suất rất cao (**0.9244**, AD: 0.9643, CN: 0.9658, MCI: 0.8430), giải thích vì sao nhóm cây khó bứt phá vượt ngưỡng ~0.51 trên 9 đặc trưng MRI liên tục.
  * **4. Tuyến tính (LR Tuned):** Đạt Test Macro-F1 = 0.4892, nhưng vẫn giữ MAUC = 0.7231 và BCA = 0.5443 rất ổn định.
  * **Kết luận chuyển sang Phần 4:** Cả mô hình TFM (0.55–0.57) lẫn Neural Network (0.55) đều vượt rõ rệt nhóm cây truyền thống (0.50–0.52), nhưng biên độ cải thiện trên MRI đơn thuần đã hội tụ quanh OOF CV ~ 0.50 — xác nhận dữ liệu MRI đơn thuần đã được khai thác triệt để và tạo nền tảng để chuyển sang thí nghiệm đa phương thức + kiểm chứng domain shift ở Phần 4.

---

## 4. Thí nghiệm do bạn đề xuất và hướng nghiên cứu

### 4.1 Thí nghiệm có đối chứng: Ablation đa phương thức & Đối chứng 3 họ mô hình (`TabPFN v3.5`, `CatBoost_tuned`, `ET_tuned`)

* **Câu hỏi nghiên cứu & Giả thuyết:**
  1. Liệu việc mở rộng từ MRI cấu trúc (`01`) sang độ dày vỏ não rút gọn/đầy đủ (`03`/`03b`), di truyền + mạng lưới mặc định (`APOE4` + `Default`), và dấu ấn sinh học CSF/PET (`04`) có phá vỡ được trần hội tụ `Macro-F1 ~ 0.50–0.57` ở Phần 3 hay không?
  2. Khi dữ liệu sinh học bị thiếu tự nhiên ở mức 13,75%–15,68% mỗi biến (`05_multimodal_missing.csv`), mô hình cây cổ điển (`CatBoost_tuned` xử lý `NaN` tự nhiên, `ET_tuned` với `SimpleImputer(median, add_indicator=True)`) có giữ được phong độ so với mô hình nền tảng bảng (`TabPFN v3.5`) không?
* **Thiết kế kiểm soát:**
  * **Yếu tố giữ cố định:** Cùng tập chia phân tầng theo `SYNTH_ID` (`SEED = 42`, `dev = 1.740`, `test = 435`), cùng quy trình 5-fold Stratified CV, cùng bộ tối ưu ngưỡng xác suất `OOF-Tuned` (Nelder-Mead tối đa hóa Macro-F1 trên OOF), và đánh giá trên cùng 5 chỉ số (`Macro-F1`, `MAUC`, `BCA`, `Log-Loss`, số lỗi nhảy cóc nghiêm trọng `AD ↔ CN`).
  * **Yếu tố thay đổi:** Nhóm đặc trưng đầu vào qua 6 cấu hình (`C1` → `C5` + `C2b`) và 3 họ mô hình: **TabPFN v3.5** ([part4_tabpfn_experiments.ipynb](notebooks/kaggle/03c_part4_ablation_tabpfn_gpu.ipynb)), **CatBoost_tuned** ([part4_catboost_experiments.ipynb](notebooks/legacy_archive/part4_catboost_experiments.ipynb), [part4_c2b_catboost.ipynb](notebooks/legacy_archive/part4_c2b_catboost.ipynb)), và **ET_tuned** ([part4_et_experiments.ipynb](notebooks/legacy_archive/part4_et_experiments.ipynb)). Notebook tổng hợp biểu đồ đối chứng lưu tại [part4_catboost_vs_tabpfn_comparison.ipynb](notebooks/legacy_archive/part4_catboost_vs_tabpfn_comparison.ipynb).

#### Bảng so sánh kết quả Phần 4 trên `test_01` ($n = 435$, cấu hình `OOF-Tuned`)

| Cấu hình đặc trưng | Mô hình | Số đặc trưng | Test Macro-F1 | Test MAUC | Test BCA | Test Accuracy | Test Log-Loss ↓ | Lỗi `AD ↔ CN` ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C1_MRI_Baseline`** (`01`) | **TabPFN v3.5** | 9 | **0.5743** | **0.7351** | **0.5689** | **0.5839** | **0.8713** | 12 |
| | CatBoost_tuned | 9 | 0.5106 | 0.7163 | 0.4978 | 0.5494 | 0.9390 | **8** |
| | ET_tuned *(Default: 0.5169)* | 9 | 0.5136 | 0.7137 | 0.5192 | 0.5310 | 0.9218 | 17 |
| **`C2a_Cortical_30`** (`03`) | TabPFN v3.5 | 33 | 0.4545 | **0.6605** | 0.4508 | **0.4943** | **0.9544** | **15** |
| | **CatBoost_tuned** | 33 | **0.4581** | 0.6426 | **0.4573** | **0.4943** | 1.0183 | 25 |
| | ET_tuned *(Default: 0.4437)* | 33 | 0.4248 | 0.6381 | 0.4241 | 0.4529 | 1.0024 | 22 |
| **`C2b_Cortical_Full`** (`03b`) | **CatBoost_tuned** | 243 | **0.5539** | **0.7672** | 0.5637 | **0.5609** | **0.8410** | **4** |
| | ET_tuned *(Default: 0.5151)* | 243 | 0.5471 | 0.7521 | **0.5649** | 0.5563 | 0.8946 | 13 |
| **`C3_MRI_APOE_Default`** (`04` rút gọn) | **TabPFN v3.5** | 15 | **0.5436** | **0.7625** | **0.5647** | **0.5632** | **0.8136** | 9 |
| | CatBoost_tuned | 15 | 0.5303 | 0.7415 | 0.5354 | 0.5471 | 0.8874 | **8** |
| | ET_tuned *(Default: 0.5369)* | 15 | 0.5260 | 0.7429 | 0.5279 | 0.5609 | 0.8707 | 12 |
| **`C4_Multimodal_Complete`** (`04`) | **TabPFN v3.5** | 20 | **0.6187** | **0.8185** | **0.6208** | **0.6368** | **0.7260** | **1** |
| | ET_tuned | 20 | 0.6030 | 0.7942 | 0.6047 | 0.6299 | 0.8070 | 5 |
| | CatBoost_tuned | 20 | 0.5915 | 0.7956 | 0.5926 | 0.6046 | 0.7968 | 3 |
| **`C5_Multimodal_Missing`** (`05`) | TabPFN v3.5 | 20 | 0.6088 | **0.8110** | 0.6141 | **0.6230** | **0.7396** | **2** |
| | **CatBoost_tuned** | 20 | **0.6159** | 0.7856 | **0.6263** | **0.6230** | 0.8242 | 5 |
| | ET_tuned *(Default: 0.6086)* | 20 | 0.6046 | 0.7860 | 0.6160 | **0.6230** | 0.8193 | 7 |

*(Ghi chú: TabPFN v3.5 chưa chạy cấu hình `C2b` 243 cột trên Kaggle; số liệu `C1` của TabPFN v3.5 lấy từ [tabpfn_test_preds.csv](results/tabpfn_test_preds.csv).)*

#### 4 phát hiện chính rút ra từ đối chứng Phần 4
1. **Vì sao `C2a_Cortical_30` giảm mạnh so với `C1` ở cả 3 mô hình:** `03_cortical_thickness_reduced.csv` **thay thế** hoàn toàn 6 tỉ lệ MRI/ICV của `C1` bằng 30 vùng `Limbic`/`Cont`, làm mất các dấu ấn đặc hiệu nhất (single-feature AUC `AD vs CN`: `Hippocampus_ICV_ratio` = `0.8523`, `Entorhinal_ICV_ratio` = `0.8235`, `Ventricles_ICV_ratio` = `0.8146` so với đỉnh `LH_Cont_Par_3` = `0.7192` ở `C2a`) và bỏ sót mạng lưới `Default`. Khi giữ lại cả `C1` + 200 vùng + 34 đặc trưng mạng lưới ở `C2b_Cortical_Full`, cả `CatBoost` (`0.5539`) và `ET_tuned` (`0.5471`) đều bật tăng vượt `C1`, với 3 biến `*_ICV_ratio` đứng đầu split importance ở cả 2 mô hình.
2. **Dấu ấn sinh học CSF/PET (`C4`) phá vỡ trần hội tụ Phần 3:** Bổ sung `ABETA`, `TAU`, `PTAU`, `AMYLOID_PET`, `FDG` giúp cả 3 mô hình vượt ngưỡng `0.59–0.62`: **TabPFN v3.5** đạt đỉnh **`0.6187`**, **ET_tuned** vượt CatBoost ở `C4` (**`0.6030`** vs `0.5915`). Trên split importance của `ET_tuned` (`C4`), `AMYLOID_PET` (`12.3%`), `Hippocampus_ICV_ratio` (`7.2%`), `ABETA` (`7.1%`), `Entorhinal_ICV_ratio` (`6.6%`) và `APOE4` (`6.6%`) là nhóm chi phối mạnh nhất.
3. **Độ bền vững trước dữ liệu thiếu (`C4 → C5`):** Với mức thiếu 13,75%–15,68% ở 5 biomarker, cả 3 mô hình đều không sụp đổ. Khi giải phẫu theo số biomarker bị `NaN` trên tập Test của `C5`, cả **CatBoost** và **TabPFN** giữ vững khi thiếu 1 biomarker (`0.6265` vs `0.6501`, `n=175`), nhưng trên nhóm **thiếu ≥ 2 biomarker** (`n=65`), **TabPFN** rơi từ `0.6993` (`C4`) xuống `0.5986` (`-0.1007`), trong khi **CatBoost** giữ ổn định **`0.6456`** (`C4`: `0.6389`). Với `ET_tuned`, `SimpleImputer(median, add_indicator=True)` cũng giúp mô hình hầu như không sụt từ `C4 → C5` (`0.6030 → 0.6046`, 5 cột cờ `missingindicator_*` đóng góp tổng cộng ~`8.1%`).
4. **Đánh đổi giữa TFM (`TabPFN v3.5`) và cây cổ điển (`CatBoost_tuned`, `ET_tuned`):** `TabPFN v3.5` dẫn đầu nhất quán về chất lượng xếp hạng xác suất (**MAUC `0.8185` / `0.8110`**, **Log-Loss `0.7260` / `0.7396`**) và an toàn lâm sàng (chỉ **`1–2` ca lỗi `AD ↔ CN`** trên `C4`/`C5`, sau khi bật `OOF-Tuned` để khắc phục Recall `AD` thấp ở `Default`). Ngược lại, `CatBoost_tuned` và `ET_tuned` chạy nhanh trên CPU local, đạt `Macro-F1` rất cạnh tranh trên đa phương thức (`0.6159` và `0.6046–0.6086` ở `C5`), và `CatBoost` bền hơn khi bệnh nhân thiếu từ 2 biomarker trở lên.

---

### 4.2 Hướng nghiên cứu ưu tiên

* **Hướng ưu tiên số 1 — Kiểm chứng ngoại viện & thích ứng miền trên `06_external_hospital.csv` (External Validation under Domain Shift & Heavy Missingness):**
  * **Cơ sở từ phát hiện trước đó:** EDA cho thấy `06_external_hospital.csv` (`2.175` mẫu, `0 SYNTH_ID` trùng với `01`–`05`) có tuổi trung bình cao hơn rõ rệt (`75.35` so với `73.46` ở `04`/`05`, KS = `0.2308`, $p = 3.45 \times 10^{-51}$) và tỷ lệ thiếu 5 biến CSF/PET tăng lên **`22.90%–24.60%`** (gấp ~1,5 lần bảng `05`, với `192` ca thiếu ≥ 3 biomarker). Đồng thời, đối chứng `C5` vừa chỉ ra sự phân hóa rõ rệt giữa `CatBoost` và `TabPFN` khi số biomarker bị thiếu ≥ 2.
  * **Giả thuyết:** Khi chuyển sang bệnh viện ngoài có dịch chuyển tuổi và tỷ lệ thiếu biomarker nặng hơn, mô hình cây cổ điển (`CatBoost_tuned` native `NaN` và `ET_tuned` `Median + Indicator`) sẽ ít sụt `Macro-F1` ở phân nhóm thiếu nhiều biomarker hơn `TabPFN v3.5`, và một **ensemble lai có nhận thức mức độ thiếu** (`TabPFN + CatBoost`, vốn có 64/435 ca đúng lệch pha ở `C5` và Cohen's $\kappa = 0.76$) sẽ tối ưu đồng thời `Macro-F1`, `MAUC` và an toàn `AD ↔ CN`.
  * **Thí nghiệm đề xuất:** Huấn luyện trên toàn bộ dữ liệu nội bộ (`05_multimodal_missing.csv`, $n = 2.175$), đánh giá khóa cứng trên `06_external_hospital.csv` ($n = 2.175$) cho `CatBoost_tuned` (Native `NaN` vs `Median+Indicator`), `ET_tuned` và `TabPFN v3.5` (chạy bổ sung trên Kaggle GPU), giải phẫu sai số theo nhóm tuổi (`AGE`) và số biomarker thiếu (`0, 1, 2, ≥ 3`).
  * **Tiêu chí giữ hay đổi hướng:** Nếu `Macro-F1` trên `06` giảm mạnh ở nhóm tuổi cao hoặc nhóm thiếu nhiều biomarker, tiếp tục ưu tiên tái hiệu chỉnh ngưỡng/trọng số theo phân bố tuổi và cơ chế blend phụ thuộc mức độ thiếu; nếu `Macro-F1` và calibration giữ ổn định tương đương OOF nội bộ, có thể chuyển sang hướng kết hợp dự đoán đa nhiệm (`DX` + hồi quy `MMSE` từ bảng `02`).
  * **Giới hạn kết luận:** Toàn bộ phân tích và mô hình hóa hiện tại thực hiện trên bộ dữ liệu mô phỏng dựa trên ADNI (`ADNI_based_synthetic`); các ngưỡng quyết định và đóng góp tương đối của biomarker cần được hiệu chuẩn lại trên dữ liệu lâm sàng thực trước khi triển khai ngoài thực tế.

---

### 4.3 Kết quả kiểm chứng ngoại viện (`06_external_hospital.csv`) & Giải phẫu sai số (`E1–E5`)

Thực thi đúng đề xuất ở Mục 4.2, toàn bộ **3 họ mô hình (`TabPFN v3.5` trên Kaggle GPU T4, `CatBoost_tuned` và `ET_tuned` ở local)** đã được huấn luyện trên 100% tập nội bộ ($n = 2.175$) và đánh giá khóa cứng trên `06_external_hospital.csv` ($n = 2.175$, `OOF-Tuned`), tại [part4_external_hospital_tree_benchmark.ipynb](notebooks/legacy_archive/part4_external_hospital_tree_benchmark.ipynb), [part4_ext06_feature_engineering.ipynb](notebooks/legacy_archive/part4_ext06_feature_engineering.ipynb), [part4_ext06_error_taxonomy.ipynb](notebooks/04_part4_ext06_error_and_charts.ipynb) và [part4_tabpfn_ext06_kaggle.ipynb](notebooks/kaggle/03d_part4_ext06_tabpfn_gpu.ipynb).

#### Bảng tổng hợp hiệu năng trên `06_external_hospital.csv` ($n = 2.175$, `OOF-Tuned`)

| Mô hình / Cấu hình | Nguồn train | Macro-F1 ↑ | MAUC ↑ | Log-Loss ↓ | Lỗi `AD ↔ CN` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Blend_TabPFN_C5`** *(Native + MedianInd)* | `05` | **0.5585** | 0.7498 | 0.8525 | 44 |
| **`TabPFN_C4_Native`** | `04` (sạch) | 0.5555 | 0.7481 | 0.8569 | 49 |
| **`TabPFN_C5_Native`** | `05` | 0.5555 | 0.7495 | 0.8530 | 44 |
| **`TabPFN_C5_IterImp`** *(IterativeImp + 5 Flags)* | `05` | 0.5516 | **0.7505** | **0.8518** | **42** |
| **`TabPFN_C5_MedianInd`** | `05` | 0.5484 | 0.7493 | 0.8534 | 44 |
| **`CatBoost_C5_MedianInd`** *(#1 họ cây)* | `05` | 0.5471 | 0.7378 | 0.8978 | 60 |
| **`Blend_Best_CB_ET`** *(FE Pipeline)* | `05` | 0.5440 | 0.7412 | 0.8818 | 63 |
| **`ET_C5_MedianInd`** | `05` | 0.5366 | 0.7343 | 0.8841 | 62 |
| **`CatBoost_C5_Native`** | `05` | 0.5307 | 0.7364 | 0.8955 | 74 |
| **`TabPFN_C3` / `CatBoost_C3` / `ET_C3`** *(không biomarker)* | `04` | 0.5234 / 0.5184 / 0.5140 | 0.7293 / 0.7179 / 0.7144 | 0.8802 / 0.9281 / 0.9162 | 59 / 77 / 63 |
| **`CatBoost_C4_Native`** | `04` (sạch) | 0.4939 | 0.7167 | 0.9356 | 110 |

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
  1. **Giả thuyết ban đầu về `C4_Native` được kiểm chứng ngược lại:** Cây quyết định (`CatBoost_C4_Native`) sụp đổ nặng trên ngoại viện (`0.4939`, `110` ca `AD ↔ CN`) vì chia nhánh quá phụ thuộc `AMYLOID_PET` (`25.95%` importance), nhưng **`TabPFN_C4_Native` lại giữ vững `0.5555` (`49` ca `AD ↔ CN`)** nhờ cơ chế attention xử lý `NaN` tự nhiên.
  2. **TabPFN v3.5 dẫn đầu toàn diện trên ngoại viện `06`:** `Blend_TabPFN_C5` đạt đỉnh `Macro-F1 = 0.5585`, `TabPFN_C5_IterImp` đạt đỉnh `MAUC = 0.7505`, `Log-Loss = 0.8518` và giảm lỗi `AD ↔ CN` xuống còn **`42` ca**.
  3. **Trần hiệu năng khi thiếu `MMSE`:** Tỷ lệ sửa lỗi cực thấp ở nhóm `E2` (`4.3%–5.7%` ở cả `ET` lẫn `TabPFN`) chứng minh không thể vượt xa trần `Macro-F1 ~ 0.56` trên `06` nếu chỉ dựa vào MRI + CSF/PET mà không có biến đánh giá nhận thức (`MMSE`).

---

### 4.4 Thí nghiệm mở rộng trên `06_external_hospital.csv` (`All27`, `TabPFN v3.5 Thinking Mode` & `GLM + Residual Boosting`)

Để kiểm tra xem liệu việc bổ sung 7 biến thể tích MRI gốc (`All27` = 20 biến `C5` + 7 thể tích thô/`ICV`), bật cơ chế suy luận mở rộng (**`TabPFN v3.5 Thinking Mode`**, `effort="max"`, `thinking_metric="log_loss"`, 5-fold OOF tại [03e_part4_ext06_tabpfn_thinking_api.ipynb](notebooks/kaggle/03e_part4_ext06_tabpfn_thinking_api.ipynb)), hoặc ghép tầng **GLM + Residual Boosting** (5-fold Optuna 2 giai đoạn tại [run_ext06_glm_boosting.py](src/launch_benchmarks/run_ext06_glm_boosting.py)) có phá vỡ được trần `Macro-F1 ~ 0.56` hay không, các mô hình được huấn luyện trên `05_multimodal_missing.csv` ($n = 2.175$) và đánh giá khóa cứng trên `06_external_hospital.csv` ($n = 2.175$, căn chỉnh trung bình `AGE` không giám sát):

| Mô hình / Cấu hình (`All27`, `OOF-Tuned`) | Thiết lập CV | OOF Macro-F1 | OOF MAUC | Ext06 Macro-F1 ↑ | Ext06 MAUC ↑ | Ext06 Log-Loss ↓ | Lỗi `AD ↔ CN` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Blend 0.7×TabPFN v3.5 Thinking + 0.3×CB_3Seed_All27`** | 5-fold / 10-fold | 0.6005 | — | **0.5646** | **0.7621** | — | — |
| **`Blend_CB3Seed+StackLocal`** ([run_ext06_boosted.py](src/launch_benchmarks/run_ext06_boosted.py)) | 10-fold | 0.5969 | 0.7820 | **0.5646** | 0.7586 | **0.8390** | 51 |
| **`TabPFN v3.5 Thinking (max)`** ([tabpfn_thinking_summary_All27_max.csv](results/part4_tabpfn_thinking_outputs/tabpfn_thinking_summary_All27_max.csv)) | 5-fold | 0.5990 | 0.7858 | 0.5615 | 0.7611 | 0.8398 | 40 |
| **`GLM+XGBoost_Optuna`** ([part4_ext06_glm_boosting_summary.csv](results/part4_ext06_outputs/part4_ext06_glm_boosting_summary.csv)) | 5-fold | 0.5992 | 0.7841 | 0.5571 | 0.7515 | 0.8510 | 48 |
| **`GLM+CatBoost_Optuna`** | 5-fold | 0.5944 | 0.7829 | 0.5548 | 0.7510 | 0.8509 | 45 |
| **`GLM+LightGBM_Optuna`** | 5-fold | **0.5996** | 0.7841 | 0.5525 | 0.7513 | 0.8498 | 52 |
| **`GLM_Optuna`** (`IterativeImputer` + ElasticNet) | 5-fold | 0.5941 | 0.7812 | 0.5539 | 0.7496 | 0.8532 | 47 |
| **`Blend_GLMBoostOpt+TabPFN(0.7)`** | 5-fold | **0.6018** | **0.7867** | 0.5548 | 0.7589 | 0.8410 | **36** |

* **3 kết luận chính từ thí nghiệm mở rộng:**
  1. **`All27` và `TabPFN v3.5 Thinking (max)` lập kỷ lục mới về chất lượng xác suất:** Đơn mô hình `TabPFN v3.5 Thinking (max)` nâng `Ext06 MAUC` từ `0.7505` (bản thường) lên **`0.7611`** (`Log-Loss = 0.8398`, `AD ↔ CN = 40`). Khi blend với `CB_3Seed_All27_SqrtBal`, `Ext06 MAUC` đạt đỉnh **`0.7621`** (`Macro-F1 = 0.5646`).
  2. **`GLM + Residual Boosting` cải thiện độ hiệu chuẩn và an toàn lâm sàng:** Tham số tối ưu (`glm_boosting_best_params.json`, lưu tại [glm_boosting_best_params.json](results/part4_ext06_outputs/glm_boosting_best_params.json)) cho thấy cả 3 cây đều chọn `alpha ≈ 0.96–0.99` và độ sâu rất nông (`depth = 2–3`), giúp hạ rõ `Log-Loss` so với `GLM_Optuna` và giảm số ca nhảy cóc `AD ↔ CN` xuống mức thấp kỷ lục **`36` ca** khi ghép `TabPFN v3.5 Thinking`.
  3. **Củng cố giới hạn thông tin khi khóa `MMSE`:** Ngay cả khi mở rộng lên `All27`, tối ưu Optuna 2 giai đoạn và dùng `TabPFN v3.5 Thinking Mode` ở mức `effort="max"`, `Macro-F1` ngoại viện vẫn hội tụ quanh **`0.56–0.565`**, xác nhận `~0.56–0.57` là ngưỡng giới hạn thông tin (*Bayes error floor*) của dữ liệu bảng `06` khi không có biến nhận thức (`MMSE`).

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
