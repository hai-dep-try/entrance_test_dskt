# Ghi chú Q&A: Hiểu dữ liệu, Tài liệu & Tư duy làm bài Entrance Test

Tài liệu này tổng hợp lại toàn bộ các câu hỏi và giải đáp từ đầu quá trình làm việc với bộ dữ liệu `data/` theo [guide.md](guide.md) và [eda_analysis.ipynb](eda_analysis.ipynb).

---

## 1. Ý nghĩa các nhóm cột & "100 vùng trái – 100 vùng phải – 7 mạng lưới Yeo"
* **Cảm giác "mập mờ" là bình thường**: Dữ liệu là **mô phỏng (`ADNI_based_synthetic`)** nên không có metadata gốc đi kèm; đề bài kiểm tra khả năng tra cứu, suy luận và **kiểm chứng lại bằng số liệu** chứ không kiểm tra thuộc lòng neuroscience.
* **Cách hiểu đơn giản về 200 vùng vỏ não (`03b_cortical_thickness_full.csv`)**:
  * Bề mặt vỏ não được chia thành **200 "quận/huyện"** theo bản đồ **Schaefer 2018** (`docs/bhx179.pdf`): **100 vùng bán cầu trái (`LH_`)** và **100 vùng bán cầu phải (`RH_`)**. Mỗi cột là **độ dày vỏ não** tại vùng đó (mm).
  * 200 vùng được gom vào **7 cụm chức năng (Yeo 2011)**: `Vis` (thị giác), `SomMot` (cảm giác–vận động), `DorsAttn` & `SalVentAttn` (chú ý), `Limbic` (cảm xúc–trí nhớ), `Cont` (điều hành), `Default` (chế độ mặc định, liên quan mạnh đến trí nhớ).
* **Tóm tắt 7 tệp CSV**:
  * `01_mri_summary_dx.csv`: Nhân khẩu học + 7 thể tích MRI tổng hợp + 6 tỉ lệ `*_ICV_ratio` + `DX`, `DX_AD_CN` (bảng bắt buộc cho bài phân loại `DX`).
  * `02_mri_summary_mmse.csv`: Giống `01`, thay nhãn bằng điểm `MMSE` (dùng cho hồi quy mở rộng).
  * `03_cortical_thickness_reduced.csv`: 30 vùng vỏ não chọn lọc (`Limbic`, `Cont`) + nhãn.
  * `03b_cortical_thickness_full.csv`: Đủ 200 vùng vỏ não + MRI tổng hợp + các biến `*_mean` & `*_asymmetry` (254 cột).
  * `04_multimodal_complete.csv`: Đầy đủ 100% + thêm `APOE4` và 5 biến sinh học CSF/PET (`ABETA`, `TAU`, `PTAU`, `AMYLOID_PET`, `FDG`).
  * `05_multimodal_missing.csv`: Phiên bản bị thiếu dữ liệu của `04` (trên cùng 2.175 `SYNTH_ID`).
  * `06_external_hospital.csv`: Bệnh viện mô phỏng khác (**0 `SYNTH_ID` trùng** với `01`–`05`), dùng để kiểm tra *domain shift*.

---

## 2. `CN`, `MCI`, `AD` có phải 3 bệnh khác nhau không? Tại sao có bài bỏ `MCI`?
* **Không phải 3 bệnh khác nhau**, mà là **3 giai đoạn tiến triển** trên cùng một trục nhận thức:
  * `CN` (*Cognitively Normal*): Bình thường.
  * `MCI` (*Mild Cognitive Impairment*): Suy giảm nhận thức nhẹ (giai đoạn trung gian, vẫn tự sinh hoạt được).
  * `AD` (*Alzheimer's Disease*): Sa sút trí tuệ do Alzheimer.
* **Tại sao nhiều bài (và cột `DX_AD_CN`) bỏ `MCI`?** Vì `CN` và `AD` là hai cực đối lập rõ nhất nên dễ phân loại nhị phân, còn `MCI` là "vùng xám" chuyển tiếp chồng lấn mạnh với cả hai đầu.

---

## 3. Các bộ `OASIS (1–4)`, `ADNI`, `AIBL`, `PPMI` là ảnh não hay bảng CSV?
* Là **kho dữ liệu nghiên cứu lớn chứa CẢ HAI**:
  1. **Ảnh não 3D gốc** (MRI, PET định dạng `.nii`/`.dcm`) — có thể lấy ảnh lát cắt minh họa cho báo cáo.
  2. **Bảng CSV chỉ số đã trích xuất sẵn** (thể tích vùng não, điểm `MMSE`, xét nghiệm...) — giống dạng dữ liệu trong `data/`.
* **ADNI** là chuẩn gốc của bộ dữ liệu đang làm; **OASIS** dễ tải để minh họa; **AIBL** là phiên bản Úc; **PPMI** là kho dữ liệu tương tự cho bệnh Parkinson.

---

## 4. Kiểm chứng công thức `Default_asymmetry` (Ví dụ cho Phụ lục LLM)
* **Giả định ban đầu**: $\text{LH\_Default\_mean} - \text{RH\_Default\_mean}$ (hiệu thô).
* **Bị bác bỏ**: Khi kiểm tra trên `04_multimodal_complete.csv`, độ lệch tối đa lên tới **`0.0896`** (quá lớn, không thể là sai số làm tròn).
* **Công thức đúng**: Chỉ số bất đối xứng chuẩn hóa $\frac{\text{LH} - \text{RH}}{(\text{LH} + \text{RH}) / 2}$ cho sai lệch tối đa chỉ **`4.22e-08`**.

---

## 5. `train_test_split`: Tập `dev` là `train` hay `test`?
* Khi chia `01_mri_summary_dx.csv` (`2.175` mẫu) theo tỷ lệ `80/20` phân tầng theo `DX` (`random_state=42`):
  * **Tập `dev` (tập phát triển)** = phần **`train` (80% = 1.740 mẫu)** trả về từ `train_test_split`. Mọi thao tác EDA có dùng nhãn `DX`, chọn đặc trưng, chia tiếp `train/val` đều chỉ làm trên `dev`.
  * **Tập `test`** = phần **`test` (20% = 435 mẫu)** được khóa hoàn toàn đến bước đánh giá cuối cùng.

---

## 6. Tài liệu `ADNI / ADNIMERGE`, `TADPOLE` và các Repo GitHub
* **ADNI / ADNIMERGE**: Không phải tên một bài báo đơn lẻ, mà là bộ từ điển tổng hợp chuẩn của dự án ADNI. Bài báo gốc mô tả đoàn hệ là **Petersen et al. (2010)** (`docs/petersen2010.pdf`).
* **Paper `FDG-PET and CSF biomarker...` (Caminiti et al., 2018)**: Cùng chủ đề dùng FDG-PET & CSF tiên lượng MCI, nhưng làm trên 80 bệnh nhân ở Ý (không phải tài liệu định nghĩa cột ADNI).
* **Paper `Assessing_the_Accuracy_and_Reproducibili.pdf` (Valverde et al.)**: Đánh giá thuật toán tách não PARIETAL trên 3 máy MRI khác nhau (Siemens, GE, Philips), chứng minh **khác biệt máy quét/bệnh viện làm lệch thể tích `ICV` (`5.46–30.44 mL`)** — rất hữu ích để giải thích *domain shift* ở `06_external_hospital.csv`.
* **Cuộc thi TADPOLE (`docs/2001.09016v1.pdf`, `docs/2002.03419v2.pdf`)**:
  * **`D3` vs `D4`**: `D3` là tập đầu vào 1 thời điểm (*cross-sectional*, giống CSV của bạn); `D4` là tập test thu thập trong tương lai để chấm điểm.
  * **Các đội nổi bật**: `Frog` (hạng 1 tổng thể, dùng **XGBoost/Gradient Boosting**, tự xử lý `NaN` không cần điền thiếu); `GlassFrog` (dùng mô hình thống kê `MSM` trên bộ biến tối giản của `D3`); `NICVICOROB-mean` (đội nộp sau khi mở benchmark liên tục trên `tadpole.grand-challenge.org`, dùng *ensemble* lấy trung bình).
  * **Tại sao lâu không tổ chức tiếp & paper cũ >5 năm?** Vì TADPOLE là thi dự đoán tương lai thật (mất 3–4 năm chờ dữ liệu ADNI-3), sau đó chuyển thành benchmark mở liên tục (`tadpole.grand-challenge.org`). Các paper nền (`2010`, `2018`, `2020–2021`) là chuẩn mực cho dữ liệu bảng ADNI; nghiên cứu mới hơn chuyển sang ảnh 3D hoặc xét nghiệm máu.
* **Repo GitHub tham khảo**: `noxtoby/TADPOLE`, `ucl-pond/MedICSS-TADPOLE`, `aramis-lab/AD-ML`, `Clinovia/mci-ad-prediction`. *(Lưu ý: nếu xem notebook Kaggle cần loại `MMSE` khỏi đầu vào khi dự đoán `DX` theo đúng `guide.md`).*

---

## 7. Tại sao bảng `05_multimodal_missing.csv` thiếu nhiều dữ liệu (`53.98%`)?
* Các cột nhân khẩu học, `APOE4`, MRI tổng hợp trong `05` **đủ 100%**.
* Chỉ thiếu **5 xét nghiệm sinh học đắt/xâm lấn**: CSF (`ABETA` 13.75%, `TAU` 14.44%, `PTAU` 14.53% — phải chọc dò tủy sống) và PET (`AMYLOID_PET` 15.45%, `FDG` 15.68% — chi phí cao).
* Do mỗi cột thiếu độc lập ~14–16%, xác suất thiếu ít nhất 1 trong 5 xét nghiệm là $1 - (1 - 0.15)^5 \approx 55\%$ (thực tế đo được **`53.98%`** = `1.174/2.175` dòng). Bảng `04` là bản đầy đủ đối chứng cho `05`.

---

## 8. Mục đích bài test & Tư duy từ cell `groupby("DX")[key_features]`
* **Mục đích bài test**: Kiểm tra **tư duy nghiên cứu khoa học (*research mindset*)** — Phần 1–2 là quan sát hiện tượng; Phần 3 là dựng chuẩn nền & phân tích lỗi; Phần 4 là tự đặt câu hỏi, thiết kế thí nghiệm có đối chứng (chỉ đổi 1 yếu tố) và đề xuất hướng nghiên cứu tiếp theo.
* **5 suy luận từ cell `dev_01.groupby("DX")[key_features].agg(["mean", "std", "median"])`**:
  1. `PTEDUCAT` (`~16.04`) và `ICV` (`~1.53e6`) gần như không đổi giữa 3 lớp → ít tín hiệu phân loại độc lập; `Hippocampus`, `Entorhinal`, `Ventricles` dịch chuyển đơn điệu rõ rệt.
  2. Với `Hippocampus`, khoảng cách giữa các lớp (`~296–299`) nhỏ hơn `std` (`~458–475`) → `MCI` chồng lấn mạnh với `CN` và `AD` (dự báo trước lỗi nhầm ở `MCI`).
  3. `Ventricles` có `mean > median` ở cả 3 lớp → phân bố lệch phải (*right-skewed*).
  4. Thang đo chênh nhau tới $10^9$ lần (`WholeBrain ~1e6` vs `Hippocampus_ICV_ratio ~4e-3`) → bắt buộc chuẩn hóa (`StandardScaler`) cho mô hình tuyến tính.
  5. `AGE` tăng nhẹ theo bệnh (`72.87 → 73.63 → 74.42`) → cần lưu ý nhiễu tuổi khi đánh giá sang bệnh viện ngoài `06` (tuổi trung bình `75.35`).


---

## Đề xuất đặc trưng & chỉ số đánh giá cho Phần 3 (dự đoán `DX` trên `01_mri_summary_dx.csv`)

1. **Loại bỏ cột gây rò rỉ hoặc không mang thông tin:**
   - Bỏ `SYNTH_ID` (mã định danh) và `DX_AD_CN` (biến nhị phân suy ra trực tiếp từ `DX`, gây data leakage 100%).
   - Nếu mở rộng ghép thêm bảng khác, cần cân nhắc bỏ `MMSE` nếu muốn đánh giá thuần túy khả năng phân loại từ cấu trúc MRI.
2. **Chọn bộ `*_ICV_ratio` thay vì đưa cả thể tích thô + tỷ lệ:**
   - EDA trên `dev_01` ($n=1{,}740$) cho thấy tương quan giữa thể tích thô và `*_ICV_ratio` rất cao (`Ventricles`: $r=0.9829$, `Entorhinal`: $r=0.8871$, `Hippocampus`: $r=0.8371$, `Fusiform`: $r=0.7547$, `MidTemp`: $r=0.7491$). Đưa cả hai vào mô hình tuyến tính sẽ gây đa cộng tuyến.
   - `ICV` chênh lệch theo giới tính (Nữ mean $1.5132 \times 10^6$, Nam mean $1.5459 \times 10^6$) nhưng gần như không đổi giữa các nhóm bệnh. Dùng 6 biến `*_ICV_ratio` + `AGE`, `PTGENDER`, `PTEDUCAT` (9 đặc trưng) giúp khử nhiễu kích thước hộp sọ.
3. **Tiền xử lý & xử lý mất cân bằng lớp:**
   - Mã hóa `PTGENDER` bằng `OneHotEncoder(drop="if_binary")`.
   - Chuẩn hóa thang đo bằng `StandardScaler` trong `Pipeline` (fit trên tập train) vì thang đo lệch tới 9 bậc độ lớn (`WholeBrain` $\sim 10^6$ vs `*_ICV_ratio` $\sim 10^{-3}$).
   - Dùng `class_weight="balanced"` do lớp `AD` chỉ chiếm $16.03\%$ trên `dev_01` (`CN` $39.43\%$, `MCI` $44.54\%$).
4. **Chỉ số đánh giá theo chuẩn TADPOLE & `guide.md`:**
   - Chỉ số bắt buộc: **`Macro-F1`** và **Ma trận nhầm lẫn (Confusion Matrix)**.
   - 2 chỉ số bổ sung theo chuẩn 2 bài báo TADPOLE (`2001.09016v1.pdf`, `2002.03419v2.pdf`): **`MAUC` (`roc_auc_ovr`)** (đo khả năng phân tách xác suất) và **`BCA` (`balanced_accuracy`)** (đo độ chính xác nhãn cứng có bù trừ mất cân bằng lớp).
