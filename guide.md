# Bài đánh giá đầu vào nhóm nghiên cứu

## Phân tích dữ liệu MRI mô phỏng và dự đoán nhãn chẩn đoán

Bạn nhận được bảy bảng dữ liệu mô phỏng trong thư mục `data/entrance_test/`. Hãy tìm hiểu mỗi bảng đại diện cho điều gì, xây dựng mô hình dự đoán nhãn `DX` và dùng kết quả phân tích để đề xuất bước nghiên cứu tiếp theo. Điểm tập trung vào độ kỹ của phân tích, chất lượng kiểm chứng, thiết kế thí nghiệm và cách trình bày. Một kết quả dự đoán khiêm tốn vẫn có thể đạt điểm cao nếu bạn giải thích được mô hình sai ở đâu và cần kiểm tra gì tiếp theo.

Bài làm cá nhân. Hạn nộp là **7 ngày kể từ lúc nhận đề**. Bạn có thể nộp sớm khi bài đã hoàn thiện. Dự trù **từ 9 giờ trở lên**, theo nhịp khoảng **1 giờ 30 phút mỗi ngày** trong sáu ngày. Bạn có thể dành ngày thứ bảy để kiểm tra lại và nộp. Thời lượng này là gợi ý để lập kế hoạch. Mô hình cơ bản chạy trên CPU là đủ.

Bạn có thể dành hai ngày đầu để đọc dữ liệu và tra cứu tên cột, ngày thứ ba để kiểm tra thiếu và nhiễu, hai ngày tiếp theo để dựng mô hình và phân tích lỗi, rồi dùng ngày thứ sáu để hoàn thiện thí nghiệm tự chọn và tổng hợp báo cáo. Nên ghi lại các phát hiện và quyết định ngay trong lúc làm để dễ đối chiếu khi viết.

## Dữ liệu được cấp

| Tệp | Nội dung để bắt đầu |
| --- | --- |
| `01_mri_summary_dx.csv` | Đặc trưng MRI tổng hợp và nhãn chẩn đoán. Đây là bảng dùng cho bài toán dự đoán bắt buộc. |
| `02_mri_summary_mmse.csv` | Đặc trưng MRI tổng hợp và điểm `MMSE`. Có thể dùng cho bài toán hồi quy mở rộng. |
| `03_cortical_thickness_reduced.csv` | Bộ đặc trưng độ dày vỏ não rút gọn. |
| `03b_cortical_thickness_full.csv` | Bộ đặc trưng MRI và độ dày vỏ não mở rộng. |
| `04_multimodal_complete.csv` | Phiên bản đa phương thức dùng để đối chiếu khi khảo sát dữ liệu thiếu. |
| `05_multimodal_missing.csv` | Phiên bản đa phương thức có dữ liệu thiếu. |
| `06_external_hospital.csv` | Bảng bệnh viện mô phỏng để khảo sát sự khác biệt giữa hai nguồn dữ liệu. |

## 1. Hiểu dữ liệu và phân tích khám phá (EDA)

- Lập bảng tổng quan cho cả bảy tệp. Ghi số dòng, số cột, các cột có thể làm đích dự đoán và số `SYNTH_ID` duy nhất. Kiểm tra mức độ trùng ID giữa các tệp và giải thích phát hiện đó ảnh hưởng thế nào đến việc ghép hoặc chia dữ liệu.
- Dùng LLM để tra tên cột và lập từ điển dữ liệu. Bao quát các nhóm cột chính như thông tin nhân khẩu học, MRI tổng hợp, tỉ lệ `_ICV_ratio`, độ dày vỏ não, biến sinh học và cột nhãn. Chọn vài cột đại diện cho mỗi nhóm nhiều chiều, chẳng hạn nhóm tên bắt đầu bằng `LH_` hoặc `RH_`. Ghi ý nghĩa giả định, vai trò, đơn vị nếu có căn cứ và cách bạn kiểm chứng bằng dữ liệu hoặc nguồn tham khảo. Đánh dấu các diễn giải còn chưa chắc chắn. Trong phụ lục, ghi công cụ, các câu hỏi đã dùng và ít nhất một ví dụ bạn đã kiểm tra hoặc chỉnh lại câu trả lời của LLM.
- Phân tích sâu bảng `01`. Mô tả số mẫu và tỷ lệ của từng lớp `DX`. Khảo sát phân bố của các biến bạn chọn, mối liên hệ giữa chúng với nhãn và ít nhất một quan hệ giữa các biến có thể ảnh hưởng đến cách chọn đặc trưng. Trình bày **2–3 phát hiện chính**. Với mỗi phát hiện, nêu câu hỏi, số liệu hoặc biểu đồ làm bằng chứng và quyết định phân tích mà phát hiện đó gợi ý. Khi dùng nhãn để tìm đặc trưng hoặc chỉnh mô hình, hãy thực hiện phân tích đó trên tập phát triển.

## 2. Đánh giá dữ liệu thiếu và nhiễu

- Đối chiếu `04` và `05` theo `SYNTH_ID`. Báo cáo số lượng và tỷ lệ thiếu theo cột, tỷ lệ mẫu thiếu ít nhất một **đặc trưng đầu vào** và những nhóm cột thường cùng thiếu nếu quan sát được. Hãy kiểm tra quan hệ giữa `DX` và `DX_AD_CN` để giải thích các ô trống ở `DX_AD_CN`. Phân tích mức thiếu theo ít nhất một nhóm phù hợp, chẳng hạn theo `DX` trên tập phát triển. Ghi rõ mẫu số khi so sánh theo nhóm. Nêu giả thuyết có thể giải thích mẫu thiếu và giới hạn của bằng chứng.
- Tìm dấu hiệu nhiễu hoặc bất nhất bằng ít nhất hai phép kiểm tra có lý do. Ví dụ, kiểm tra giá trị ngoài miền, dòng lặp, điểm ngoại lệ hoặc tính nhất quán giữa cột gốc và cột dẫn xuất. Trình bày số lượng bị ảnh hưởng, lý do giữ hay xử lý và thông tin bạn cần thêm để kết luận một giá trị là lỗi. Nếu các phép kiểm tra cho kết quả bình thường, báo cáo điều đó cùng tiêu chí đã dùng.
- Chọn một cách xử lý dữ liệu thiếu nếu dùng `05` để dự đoán. Giải thích cách áp dụng lên dữ liệu mới và rủi ro của lựa chọn đó. Bạn có thể kiểm chứng lựa chọn này trong thí nghiệm tự chọn.

## 3. Dự đoán nhãn `DX` và đánh giá

1. **Thiết lập bài toán.** Dùng `01_mri_summary_dx.csv` để dự đoán ba lớp `CN`, `MCI` và `AD`. Dùng `SYNTH_ID` để đối chiếu và chia dữ liệu. Loại ID, `DX_AD_CN` và các cột đích khác khỏi đầu vào mô hình. Ghi rõ nhóm đặc trưng được dùng. Nếu mở rộng sang các tệp khác, bài dự đoán `DX` chính chỉ được dùng các thông tin có sẵn trong kịch bản bạn mô tả và cần loại `MMSE` khỏi đầu vào để giữ cùng điều kiện so sánh.
2. **Chia dữ liệu.** Tạo tập phát triển và tập kiểm tra nội bộ với phân bố lớp hợp lý. Cách dễ triển khai là chia train/validation/test có phân tầng theo `DX` và ghi lại seed. Giữ các dòng thuộc cùng `SYNTH_ID` trong một phần chia, kể cả khi dùng nhiều tệp. Báo cáo số mẫu mỗi lớp trong từng phần. Học các tham số điền thiếu, chuẩn hóa, chọn đặc trưng và huấn luyện trên phần train. Chọn cấu hình trên validation rồi đánh giá cấu hình đã chốt trên test.
3. **Xây dựng mô hình.** So sánh một baseline đơn giản, chẳng hạn dự đoán lớp phổ biến nhất, với ít nhất hai mô hình học từ đặc trưng. Logistic regression và một mô hình cây là hai lựa chọn phù hợp. Nêu lý do chọn mô hình. Ghi nhóm đặc trưng, bước tiền xử lý và cấu hình chính của từng mô hình để người đọc kiểm tra được phép so sánh. Đánh giá các mô hình trên cùng mẫu kiểm tra.
4. **Phân tích kết quả.** Báo cáo macro-F1, ma trận nhầm lẫn và ít nhất một chỉ số bổ sung có giải thích. Có thể dùng balanced accuracy hoặc recall từng lớp. Chọn ít nhất một dạng lỗi nổi bật, lượng hóa bằng số mẫu hoặc tỷ lệ, rồi kiểm tra một giả thuyết về lỗi bằng dữ liệu. Ví dụ, chọn một lớp thường bị dự đoán nhầm và so sánh phân bố của một đặc trưng giữa nhóm dự đoán đúng và nhóm dự đoán sai trong lớp đó. Nêu số mẫu khi diễn giải các nhóm nhỏ và phân biệt điều quan sát được với giả thuyết giải thích.

## 4. Thí nghiệm do bạn đề xuất và hướng nghiên cứu

Chọn một câu hỏi xuất phát từ phát hiện của bạn. Ghi giả thuyết, thiết kế một so sánh nhỏ có đối chứng, rồi giải thích kết quả trả lời được phần nào của câu hỏi. Cho biết yếu tố nào thay đổi, yếu tố nào được giữ cố định và điều gì có thể ảnh hưởng đến kết luận. Bạn có thể dùng lại một mô hình ở phần 3. Nếu muốn đào sâu, hãy chọn một phép kiểm tra độ nhạy hoặc một đối chứng bổ sung có thể củng cố hay thay đổi kết luận. Một số hướng tham khảo gồm:

- So sánh thể tích MRI gốc với tỉ lệ theo `ICV`, hoặc đo phần thông tin MRI bổ sung so với mô hình chỉ dùng biến nhân khẩu học.
- So sánh `03` và `03b` trên cùng tập ID. Nêu nhóm đặc trưng thay đổi giữa hai cấu hình để kết luận đúng về phép so sánh.
- So sánh hai cách xử lý thiếu trên `05`, hoặc dùng `04` và `05` để đo ảnh hưởng của thiếu dữ liệu trên cùng mẫu. Dùng giá trị ở `04` làm đối chứng khi đánh giá. Khi dự đoán trên `05`, các giá trị đầu vào của mỗi mẫu phải lấy từ chính phiên bản thiếu, sau khi áp dụng cách xử lý đã chốt.
- Huấn luyện trên dữ liệu nội bộ rồi đánh giá trên `06` bằng các cột chung. Chốt trước tiền xử lý và cấu hình mô hình trên dữ liệu nội bộ, sau đó khảo sát xem sự thay đổi phân bố hoặc tỷ lệ thiếu có giúp giải thích kết quả hay không.
- Dùng `02` để dự đoán `MMSE`, so sánh với baseline hồi quy và chọn sai số phù hợp, chẳng hạn MAE. Báo cáo kết quả này theo thang điểm `MMSE` và giải thích riêng.

Kết thúc bằng **một hướng nghiên cứu ưu tiên**. Nêu phát hiện nào dẫn tới câu hỏi đó, giả thuyết, dữ liệu hoặc thí nghiệm bổ sung cần có, và kết quả nào sẽ khiến bạn giữ hoặc đổi hướng. Giới hạn kết luận trong phạm vi bộ dữ liệu mô phỏng.

## Bài nộp

- **Báo cáo** khoảng 6–8 trang phần chính hoặc độ dài tương đương. Trình bày câu hỏi, bằng chứng EDA, quyết định xử lý dữ liệu, thiết kế so sánh, kết quả, phân tích lỗi và hướng làm tiếp. Đặt bảng chi tiết, kiểm tra bổ sung và ghi chép sử dụng LLM ở phụ lục khi cần. Ghi nguồn tham khảo. Khi chọn nội dung đưa vào báo cáo, ưu tiên những chi tiết giúp người đọc kiểm tra lập luận hoặc hiểu một quyết định.
- **Notebook hoặc mã nguồn chạy được**, kèm hướng dẫn chạy, phiên bản thư viện chính, đường dẫn dữ liệu và seed hoặc danh sách ID theo phần chia. Người chấm cần tái tạo được các bảng, biểu đồ và kết quả chính.

| Tiêu chí | Điểm |
| --- | ---: |
| Hiểu dữ liệu, từ điển cột và EDA | 30 |
| Phân tích dữ liệu thiếu và nhiễu | 20 |
| Thiết kế thí nghiệm, baseline và mô hình | 15 |
| So sánh kết quả và phân tích lỗi | 10 |
| Thí nghiệm tự chọn và hướng nghiên cứu | 15 |
| Báo cáo và khả năng tái lập | 10 |
| **Tổng** | **100** |
