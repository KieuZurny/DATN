# CHƯƠNG 3. KẾT QUẢ MÔ PHỎNG, THỰC NGHIỆM VÀ ĐÁNH GIÁ

Chương này đánh giá liên kết OFDM và khả năng nhận dạng ba lớp QPSK, 16QAM, 64QAM từ các biểu diễn I/Q tại nhánh A, B và C. Các phép đo gồm kiểm chứng tầng vật lý, đánh giá checkpoint trên tập kiểm thử cố định, kiểm thử cấu hình mở rộng và đo độ trễ suy luận trên CPU. Kết quả phân loại được xem xét cùng tỷ lệ lỗi bit để phân biệt việc chọn đúng bộ giải điều chế với chất lượng khôi phục dữ liệu.

## 3.1. Môi trường thực nghiệm, kiểm thử phần mềm và thiết lập kịch bản

Thực nghiệm sử dụng bộ trọng số RAM đã được huấn luyện nối tiếp qua nhiều phiên. Ba checkpoint A, B và C được đóng băng để đánh giá trên cùng các khung kiểm thử, theo giao thức thiết lập tại Mục 2.2 và 2.3.

Bộ kiểm thử tự động chạy trong môi trường ảo của dự án ghi nhận 278 bài đạt, không có bài thất bại hoặc lỗi khởi tạo, với thời gian 108,08 giây. Phạm vi kiểm thử gồm các ràng buộc vật lý OFDM, hợp đồng dữ liệu, mô hình học sâu và dịch vụ backend, được phân nhóm tại Bảng 3.1.

*Bảng 3.1. Kết quả kiểm thử tự động của mã nguồn dùng cho thực nghiệm.*

| Phạm vi | Số bài | Đạt | Thất bại | Lỗi |
| --- | --- | --- | --- | --- |
| Tầng vật lý OFDM (Test/) | 67 | 67 | 0 | 0 |
| CNN (Cnn/tests/) | 131 | 131 | 0 | 0 |
| Backend (Web/backend/tests/) | 80 | 80 | 0 | 0 |
| Tổng | 278 | 278 | 0 | 0 |

Cấu hình phần cứng và giao thức dữ liệu được trình bày tại Bảng 3.2. GPU phục vụ đánh giá và sinh dữ liệu bằng PyTorch; CPU phục vụ quét mô phỏng NumPy và đo độ trễ. Dung lượng RAM trong bảng là giá trị hệ điều hành cung cấp cho tiến trình, có thể thấp hơn dung lượng lắp đặt trên máy.

*Bảng 3.2. Phần cứng, hạt giống và ngân sách dữ liệu của thực nghiệm.*

| Hạng mục | Giá trị |
| --- | --- |
| CPU | AMD Ryzen 5 5600H with Radeon Graphics; 6 nhân, 12 luồng |
| RAM hệ điều hành ghi nhận | 13,86 GiB |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU; 4,00 GiB VRAM |
| Phần mềm | Python 3.12.10; PyTorch 2.11.0+cu128; NumPy 2.5.4; pytest 9.1.1 |
| Hạt giống gốc / xác thực / kiểm thử | 2026 / 80001 / 90001 |
| Bộ xác thực / kiểm thử | 5.760 / 5.760 khung |
| Tensor A/B/C của mỗi bộ cố định | 39,38 MiB; chưa gồm nhãn và metadata |
| Ngân sách cấu hình sinh động hiện hành | 24.576 khung/epoch; batch 256; microbatch CUDA 128 |
| Số khung học tích lũy theo metadata | A: 3.600.384; B: 4.153.344; C: 3.201.024 |
| VRAM tensor đỉnh trong lịch sử | 2906,98 MiB |
| Đo độ trễ CPU | 1 luồng PyTorch; batch 1; warmup 10; 50 lượt đo |

*Ghi chú truy vết: Git `984b164`; OFDM `7715acdf44954977`; nguồn `thesis_ch3_20261209/provenance.json`; seed luồng A/B/C `380738 / 2026 / 153153753`; đo CPU `run_26c717f7d2`.*

Các hạt giống gốc, xác thực và kiểm thử được giữ riêng theo Mục 2.2.3. Mỗi bộ xác thực và kiểm thử có 5.760 khung được sinh trong RAM; A/B/C là ba biểu diễn ghép cặp của cùng khung. Hạt giống luồng ghi trong chú thích phản ánh phiên tạo checkpoint tốt nhất, còn hạt giống gốc trong Bảng 3.2 xác định bộ trọng số ban đầu.

Ba nhóm G1, G2, G3 giữ cấu hình tại Mục 2.2.1 và được đánh giá với tỷ trọng AWGN, Rayleigh bằng nhau. Mỗi nhóm có 1.920 khung, gồm 640 khung cho từng lớp, trên 16 mức SNR từ $-10$ đến $20$ dB, bước 2 dB. Mỗi tổ hợp nhóm, loại kênh, SNR và lớp điều chế có 20 khung.

Accuracy, Precision, Recall và Macro-F1 được tính theo Mục 2.3.4. Trong các ma trận nhầm lẫn, hàng biểu diễn nhãn thật và cột biểu diễn nhãn dự đoán.

SNR của bộ sinh CNN được quy chiếu theo công suất tín hiệu thu, còn quét NumPy của gói `ofdm/` quy chiếu theo công suất phát trung bình bằng 1. Với Rayleigh, công suất thu thay đổi giữa các khung nên cùng một trị số SNR danh định có thể tương ứng với hai cách đặt phương sai nhiễu khác nhau. Các đường cong vật lý và phân loại vì vậy được phân tích trong đúng giao thức của từng phép đo.

## 3.2. Kết quả kiểm chứng tầng vật lý liên kết OFDM

Hình 3.1 sử dụng một khung 16QAM trên kênh Rayleigh tại SNR bằng 15 dB, với tám ký hiệu payload và $L=512$. Nhánh A là chuỗi mẫu miền thời gian sau bỏ CP; I và Q dao động quanh gốc. Sau FFT, nhánh B biểu diễn các ký hiệu chịu biến đổi biên độ và pha theo đáp ứng kênh. Nhánh C đã qua ước lượng LS và cân bằng ZF, nên các điểm thu thể hiện rõ hơn cấu trúc của chòm sao phát, đồng thời vẫn còn độ phân tán do nhiễu và sai số ước lượng.

![Hình 3.1. Dạng sóng A và chòm sao B, C của cùng một khung 16QAM trên kênh Rayleigh tại 15 dB. Điểm tham chiếu ở C dùng cùng hệ số RMS với tín hiệu thu.](../figures/Hinh_3_1_Tin_hieu_chom_sao_ABC.png){width=6.0in}

Các điểm chòm sao lý tưởng trên hình C được chia cho đúng hệ số RMS của cửa sổ C, giữ cùng hệ tọa độ với dữ liệu đưa vào CNN. Phép chuẩn hóa dùng một hệ số cho cả I và Q; độ phân tán quanh điểm tham chiếu vì vậy được quan sát trên cùng thang biên độ. Khung minh họa được chọn theo thứ tự xuất hiện của lớp trong lượt sinh, không qua bước tìm khung có nhận dạng đúng.

Quét tầng vật lý sử dụng FFT 64, CP bằng 16, tám ký hiệu payload và kênh Rayleigh 8 tap. Mỗi tổ hợp điều chế, loại kênh và SNR chạy 200 khung, tạo tổng cộng 19.200 khung. Hạt giống 92001 được tách thành ba luồng sinh bit, kênh và nhiễu. BER tính từ tổng số bit sai chia tổng số bit phát; NMSE được lấy trung bình trong miền tuyến tính rồi chuyển sang dB. Cấu hình CP đủ dài loại bỏ ISI do đa đường trong phép quét này.

![Hình 3.2. BER giải điều chế biết trước nhãn và NMSE ước lượng LS theo SNR quy chiếu công suất phát. Mỗi điểm điều chế/kênh/SNR dùng 200 khung.](../figures/Hinh_3_2_BER_NMSE_OFDM.png){width=6.0in}

BER giảm khi SNR tăng, nhưng mức giảm khác nhau theo điều chế và kênh. Tại 20 dB trên AWGN, BER của 16QAM là 0,000620 và của 64QAM là 0,032129. Trên Rayleigh tại cùng SNR danh định, hai giá trị tương ứng là 0,033882 và 0,083397. Bộ cân bằng phải sử dụng ước lượng kênh từ preamble có nhiễu; các sóng mang suy hao sâu vẫn có thể tạo sai số lớn sau cân bằng. Vì vậy BER của hệ LS/ZF đo được không đồng nhất với BER của bộ giải điều chế biết chính xác đáp ứng kênh.

Ở QPSK/AWGN tại 20 dB, phép đo không ghi nhận lỗi trong 204.800 bit. Trên trục logarit, dấu tam giác tại mốc $3/N_{\mathrm{bit}}$ biểu diễn trường hợp không lỗi với cỡ mẫu này; các điểm còn lại thể hiện BER đo được.

NMSE LS tại 20 dB, sau khi gộp tuyến tính qua các điều chế, là -19,99 dB trên AWGN và -19,37 dB trên Rayleigh. Đường NMSE đi xuống theo SNR cho thấy ước lượng kênh cải thiện khi nhiễu preamble giảm. NMSE và BER mô tả hai sai số khác nhau: NMSE phản ánh độ chính xác đáp ứng kênh ước lượng, còn BER phụ thuộc thêm khoảng cách chòm sao và phép quyết định ký hiệu.

## 3.3. Kết quả huấn luyện và đánh giá mạng se_rescnn1d trên ba nhánh A, B, C

### 3.3.1. Hội tụ trên dòng dữ liệu sinh động

Ba mạng `se_rescnn1d` được huấn luyện riêng theo nhánh, sử dụng kiến trúc và quy trình tại Mục 2.3.2, 2.3.3 cùng miền sinh dữ liệu tại Mục 2.2.1. Hình 3.3 trình bày diễn biến loss và Validation Macro-F1 qua lịch sử huấn luyện đã lưu.

![Hình 3.3. Train Loss và trung bình Validation Macro-F1 của ba nhóm theo lịch sử huấn luyện nối tiếp. Dấu sao chỉ epoch của checkpoint best.pt được đánh giá.](../figures/Hinh_3_3_Duong_cong_huan_luyen_ABC.png){width=6.0in}

Lịch sử A/B/C có 208 / 220 / 200 bản ghi, với chỉ số epoch cuối tương ứng 208 / 220 / 201; các checkpoint tốt nhất được chọn tại epoch 175 / 134 / 152. Hình giữ các khoảng trống trong lịch sử nối tiếp. Đường validation thể hiện trung bình Macro-F1 của ba nhóm, còn dấu sao chỉ checkpoint được chọn theo tiêu chí ưu tiên nhóm yếu nhất tại Mục 2.3.3.

Dòng huấn luyện sinh hiện thực tín hiệu mới qua từng epoch và lô, còn bộ xác thực được giữ cố định để chọn checkpoint. Quá trình học dùng label smoothing bằng 0,05, AdamW, weight decay và Dropout theo Mục 2.3.3.

Train Loss của B và C giảm nhanh ở giai đoạn đầu, sau đó dao động quanh vùng thấp hơn A. Nhánh A vẫn khó tách ba lớp dù số khung học tăng. Các biến động loss ở giai đoạn sau đi cùng những phiên huấn luyện nối tiếp có thay đổi ngân sách mẫu, tốc độ học và hạt giống luồng.

Với ba lớp cân bằng, mô hình luôn dự đoán một lớp có Accuracy khoảng 33,3% và Macro-F1 khoảng 16,7%. Macro-F1 Test của A đạt 33,16% đến 36,19%, còn B và C đạt 61,96% đến 66,55%. Cả ba nhánh vượt mốc Macro-F1 của bộ phân loại hằng; riêng Accuracy của A vẫn gần mức chọn ngẫu nhiên.

### 3.3.2. So sánh ba nhánh trên tập kiểm thử cố định

*Bảng 3.3. Accuracy và Macro-F1 của từng checkpoint trên ba nhóm Test Seed 90001.*

| Nhánh | Nhóm | Số khung | Accuracy | Macro-F1 |
| --- | --- | --- | --- | --- |
| A | G1 | 1920 | 33,91% | 0,3316 |
| A | G2 | 1920 | 35,83% | 0,3398 |
| A | G3 | 1920 | 36,82% | 0,3619 |
| B | G1 | 1920 | 61,88% | 0,6238 |
| B | G2 | 1920 | 65,83% | 0,6655 |
| B | G3 | 1920 | 62,40% | 0,6309 |
| C | G1 | 1920 | 62,03% | 0,6196 |
| C | G2 | 1920 | 65,68% | 0,6605 |
| C | G3 | 1920 | 63,07% | 0,6340 |

Gộp 5.760 khung kiểm thử theo từng nhánh, Accuracy của A, B và C lần lượt là 35,52%, 63,37%, 63,59%. Hai nhánh B và C đều vượt A trên từng nhóm. Tại G1, B đạt 61,88% còn C đạt 62,03%; tại G2, các giá trị là 65,83% và 65,68%; tại G3 là 62,40% và 63,07%. Chênh lệch giữa B và C phụ thuộc nhóm và nhỏ hơn nhiều so với khoảng cách giữa hai nhánh này với A.

![Hình 3.4. Accuracy theo SNR của A, B và C trên từng nhóm kiểm thử cố định. Mỗi điểm trong một nhóm gộp 120 khung từ hai loại kênh.](../figures/Hinh_3_4_Accuracy_SNR_ABC.png){width=6.0in}

Ở SNR thấp, cả ba nhánh khó phân biệt các lớp; đường Accuracy dao động quanh mốc ngẫu nhiên. Khi SNR tăng, B và C cải thiện rõ hơn A. Trên G2, cửa sổ dài hơn cung cấp thêm quan sát cho tầng gộp thống kê, giúp tách lớp tốt hơn ở vùng SNR trung bình và cao.

Mỗi mẫu IFFT của nhánh A là tổng có trọng số của nhiều ký hiệu trên các sóng mang con. Theo xu hướng của định lý giới hạn trung tâm, phân bố biên của mẫu thời gian tiến gần Gauss đối với cả ba điều chế. Sau chuẩn hóa RMS, khác biệt về năng lượng trung bình giữa các khung cũng bị loại bỏ, khiến cấu trúc chòm sao khó quan sát trực tiếp tại A. Thông tin phân biệt còn lại nằm trong tương quan giữa mẫu và các thống kê bậc cao.

Nhánh B giữ thông tin trực tiếp hơn về ký hiệu sau FFT, đồng thời chịu biến đổi kênh chọn lọc tần số. Nhánh C khử một phần biến đổi này bằng LS/ZF, đổi lại tiếp nhận sai số ước lượng từ preamble và khuếch đại nhiễu tại các sóng mang suy hao. Vì vậy cân bằng kênh không bảo đảm C luôn nhận dạng tốt hơn B. Tại bộ kiểm thử đang xét, C nhỉnh hơn trên G1 và G3, còn B nhỉnh hơn trên G2.

*Bảng 3.4. Precision, Recall và F1 theo lớp khi gộp ba nhóm kiểm thử của từng nhánh.*

| Nhánh | Lớp | Precision | Recall | F1 | Số khung thật |
| --- | --- | --- | --- | --- | --- |
| A | QPSK | 0,4007 | 0,3109 | 0,3501 | 1920 |
| A | 16QAM | 0,3234 | 0,2870 | 0,3041 | 1920 |
| A | 64QAM | 0,3500 | 0,4677 | 0,4004 | 1920 |
| B | QPSK | 0,8796 | 0,6203 | 0,7276 | 1920 |
| B | 16QAM | 0,5695 | 0,6146 | 0,5912 | 1920 |
| B | 64QAM | 0,5480 | 0,6661 | 0,6013 | 1920 |
| C | QPSK | 0,7694 | 0,6672 | 0,7146 | 1920 |
| C | 16QAM | 0,5902 | 0,6083 | 0,5991 | 1920 |
| C | 64QAM | 0,5737 | 0,6323 | 0,6016 | 1920 |

![Hình 3.5. Ma trận nhầm lẫn của A, B và C, chuẩn hóa theo hàng. Mỗi lớp có 1.920 khung thật trên mỗi nhánh, gộp từ ba nhóm kiểm thử.](../figures/Hinh_3_5_Ma_tran_nham_lan_va_ban_do_3x3.png){width=6.0in}

Ma trận gộp trên toàn dải SNR và hai loại kênh cho thấy B và C vẫn nhầm lẫn giữa 16QAM và 64QAM. Hai lớp có nhiều mức biên độ và khoảng cách điểm nhỏ khi công suất trung bình được chuẩn hóa, nên dễ chồng lấn dưới tác động của nhiễu và sai số kênh.

### 3.3.3. Ảnh hưởng của độ dài khung, ISI và vùng SNR

Hình 3.6 phân tích nhánh C, có Accuracy gộp cao nhất trên tập Test. Ba vùng SNR gồm thấp từ $-10$ đến 0 dB, trung bình từ 2 đến 8 dB và cao từ 10 đến 20 dB. Accuracy từng vùng được tính từ tổng số dự đoán đúng và tổng số khung trong vùng.

![Hình 3.6. Phân tích nhánh có Accuracy gộp cao nhất theo nhóm và theo ba vùng SNR của tập kiểm thử cố định.](../figures/Hinh_3_6_Phan_tich_do_dai_ISI_va_vung_SNR.png){width=6.0in}

Trên nhánh C, Accuracy tại vùng thấp của G1/G2/G3 lần lượt là 37,22%, 35,56%, 37,22%; tại vùng trung bình là 55,42%, 64,17%, 58,96%; tại vùng cao là 91,25%, 96,81%, 91,67%. Lợi ích của G2 thể hiện rõ hơn tại vùng trung bình và cao. Khi nhiễu lớn, tăng cửa sổ từ 128 lên 512 mẫu chưa đủ để tạo mức tách lớp tương tự vùng SNR cao.

So sánh G2 với G3 cho thấy hiệu năng khác nhau trong điều kiện đồng thời đổi độ dài cửa sổ, CP và số tap. Vì vậy không thể lấy trực tiếp độ chênh giữa hai nhóm làm độ suy giảm chỉ do ISI. G3 còn gộp AWGN với Rayleigh, trong khi ISI do CP thiếu chỉ xuất hiện trên thành phần đa đường. Thử nghiệm CP bằng 0 ở mục 3.4 cung cấp thêm một phép kiểm chứng khi mức bảo vệ CP nằm ngoài tập giá trị huấn luyện; để định lượng riêng tác động của ISI vẫn cần một cặp thí nghiệm giữ nguyên các tham số còn lại.

## 3.4. Kiểm chứng cấu hình mở rộng, bộ thu mù và độ trễ

### 3.4.1. Kiểm thử cấu hình ngoài tập giá trị huấn luyện

Bộ sinh Test ngẫu nhiên được gọi trực tiếp, dùng cùng ba checkpoint đã cố định và các hạt giống mới từ 91001 đến 91007. Sáu phép đo tổng hợp tại Bảng 3.5 sử dụng cả AWGN và Rayleigh; lượt riêng tại 15 dB chỉ dùng Rayleigh để lấy các khung minh họa. Tổng số khung mới của bảy lượt là 12.600, được lưu dưới dạng kết quả JSON cùng cấu hình yêu cầu, không lưu toàn bộ dạng sóng lên đĩa.

*Bảng 3.5. Accuracy trên các cấu hình kiểm chứng mở rộng; mọi trường hợp dùng kênh 8 tap khi chọn Rayleigh.*

| Cấu hình | SNR (dB) | Khung; seed | A | B | C |
| --- | --- | --- | --- | --- | --- |
| L=1024; CP=16 | -10 đến 20 | 4800; 91001 | 38,62% | 68,81% | 65,98% |
| L=640; CP=6 | 7,5 | 600; 91002 | 36,83% | 77,50% | 73,00% |
| L=640; CP=6 | 24,0 | 600; 91003 | 45,00% | 100,00% | 100,00% |
| L=1536; CP=16 | 7,5 | 600; 91004 | 37,00% | 83,33% | 73,33% |
| L=1536; CP=16 | 24,0 | 600; 91005 | 55,00% | 100,00% | 100,00% |
| L=256; CP=0 | -10 đến 20 | 4800; 91006 | 35,88% | 57,19% | 58,08% |

Với $L=1024$, 16 ký hiệu payload đã có trong tập lựa chọn huấn luyện sinh động. Phép quét này đánh giá khả năng xử lý khung dài hơn các nhóm Test cố định, đồng thời dùng các hiện thực khung mới; nó không phải ngoại suy độ dài so với toàn miền huấn luyện. Với $L=640$, số ký hiệu payload bằng 10 chưa có trong tập lựa chọn, dù độ dài vẫn nằm giữa những giá trị đã học; CP bằng 6 cũng nằm ngoài tập CP huấn luyện. Với $L=1536$, số ký hiệu payload bằng 24 vượt giới hạn 16 của cấu hình huấn luyện, tạo phép kiểm chứng ngoại suy độ dài.

![Hình 3.7. Accuracy trên khung L=1024, cấu hình CP=0 và các cấu hình L=640, L=1536 tại 7,5 dB hoặc 24 dB.](../figures/Hinh_3_7_Test_ngoai_mien_L_va_CP.png){width=6.0in}

Tại 7,5 dB, B đạt 77,50% trên cấu hình $L=640$, CP bằng 6 và đạt 83,33% trên cấu hình $L=1536$, CP bằng 16; C đạt tương ứng 73,00% và 73,33%. SNR bằng 7,5 dB nằm trong miền liên tục huấn luyện, còn 24 dB vượt giới hạn trên 22 dB của miền này.

Ở 24 dB, B và C dự đoán đúng toàn bộ 600 khung của từng cấu hình $L=640$ và $L=1536$. Trên phép quét CP bằng 0, Accuracy gộp của A/B/C là 35,88%, 57,19%, 58,08%. Việc loại CP làm mất điều kiện bảo vệ trên Rayleigh; nửa số mẫu AWGN còn lại không chịu ISI đa đường.

### 3.4.2. Nhận dạng mù và khôi phục chuỗi bit

Bộ thu tích hợp CNN dùng nhãn dự đoán để chọn bộ giải ánh xạ cho tín hiệu C trước chuẩn hóa RMS. Chuỗi bit khôi phục được so với chuỗi phát của cùng khung. Bộ thu tham chiếu dùng đúng tín hiệu cân bằng đó và biết trước điều chế thật.

![Hình 3.8. Xác suất Softmax và BER của hai khung 16QAM, 64QAM trên Rayleigh tại 15 dB. N/A là trường hợp chọn sai bậc điều chế làm thay đổi số bit khôi phục.](../figures/Hinh_3_8_Bo_thu_mu_CNN_va_BER.png){width=6.0in}

Khung 16QAM có 2.048 bit phát. B và C nhận dạng đúng, với xác suất Softmax cho 16QAM lần lượt là 95,91% và 97,52%. BER của cả hai bằng BER tham chiếu, ở mức 0,084961. A chọn 64QAM và khôi phục 3.072 bit, khác độ dài chuỗi gốc, nên BER được ghi là N/A.

Ở khung 64QAM, B chọn 16QAM với xác suất 51,91%, còn C chọn đúng 64QAM với xác suất 91,03%. A cũng chọn đúng nhãn nhưng xác suất cho 64QAM chỉ là 36,93%, thể hiện mức phân biệt yếu hơn trên khung này. BER khi giải ánh xạ đúng bằng 0,159180 cho A, C và tham chiếu; nhiễu trên tín hiệu sau cân bằng vẫn gây lỗi bit.

Khi CNN chọn đúng nhãn, phép giải ánh xạ và BER trùng với bộ thu tham chiếu. Chức năng nhận dạng giúp chọn bộ giải điều chế cho payload khi thiếu thông tin nhãn; đồng bộ khung và các tham số OFDM được giả định đã biết.

### 3.4.3. Đánh đổi độ chính xác và độ trễ trên CPU

Độ trễ được đo trên CPU AMD Ryzen 5 5600H with Radeon Graphics, với một luồng PyTorch, batch size bằng 1, 10 lượt làm nóng và 50 lượt đo cho mỗi tổ hợp. Khoảng tính thời gian bắt đầu sau khi dữ liệu đầu vào và checkpoint đã sẵn sàng.

*Bảng 3.6. Độ trễ CPU theo nhánh và nhóm, đơn vị ms; p95 áp dụng cho DSP + CNN.*

| Nhóm | Nhánh | CNN riêng | DSP + CNN | p95 | Tham chiếu |
| --- | --- | --- | --- | --- | --- |
| G1 | A | 4,100 | 4,366 | 4,666 | 0,045 |
| G1 | B | 4,572 | 4,201 | 4,602 | 0,045 |
| G1 | C | 3,995 | 4,450 | 5,693 | 0,045 |
| G2 | A | 9,250 | 10,438 | 12,588 | 0,054 |
| G2 | B | 12,569 | 10,224 | 13,655 | 0,054 |
| G2 | C | 10,628 | 9,266 | 9,882 | 0,054 |
| G3 | A | 5,809 | 6,550 | 7,914 | 0,047 |
| G3 | B | 5,630 | 5,646 | 6,110 | 0,047 |
| G3 | C | 6,092 | 6,258 | 7,412 | 0,047 |

`CNN riêng` tính thời gian lan truyền thẳng mạng; `DSP + CNN` gồm trích xuất đầu vào theo nhánh, chuẩn hóa và phân loại. Mốc tham chiếu gồm bỏ CP, FFT, LS/ZF và giải ánh xạ khi đã biết điều chế. Các giá trị phản ánh chi phí nhận dạng điều chế và chi phí giải điều chế biết nhãn trên cùng máy đo.

![Hình 3.9. Độ trễ CPU và Accuracy G2 của ba nhánh với L=512. Thời gian CNN riêng và DSP + CNN được đo ở hai chuỗi lặp độc lập.](../figures/Hinh_3_9_Danh_doi_Accuracy_Do_tre_CPU.png){width=6.0in}

Với G2, độ trễ trung bình DSP + CNN của A/B/C lần lượt là 10,438, 10,224, 9,266 ms; p95 tương ứng là 12,588, 13,655, 9,882 ms. Mốc tham chiếu có trung bình 0,054 ms. Cả ba nhánh đều nằm trong vùng độ trễ xấp xỉ 9,3 đến 10,4 ms ở phép đo này.

Một số giá trị DSP + CNN nhỏ hơn thời gian CNN riêng vì hai chỉ số được đo bằng hai chuỗi lặp độc lập, chịu dao động lập lịch CPU và bộ nhớ đệm. Do đó, hiệu hai trung bình không biểu diễn riêng chi phí DSP.

## 3.5. Đối chiếu các thế hệ mô hình và nhận xét

*Bảng 3.7. Accuracy của các thế hệ mô hình trên bộ kiểm thử tương ứng của từng lượt, đơn vị %.*

| Mô hình | Nhóm | Khung/nhánh | A | B | C |
| --- | --- | --- | --- | --- | --- |
| Cơ sở | TH1 | 1440 | 34,44 | 50,49 | 48,06 |
| Cơ sở | TH2 | 1440 | 33,26 | 52,50 | 47,57 |
| Cơ sở | TH5 | 720 | 33,06 | 52,50 | 47,08 |
| Đa tỉ lệ | TH1 | 1440 | 34,17 | 59,10 | 55,07 |
| Đa tỉ lệ | TH2 | 1440 | 33,33 | 62,22 | 57,08 |
| Đa tỉ lệ | TH5 | 720 | 35,00 | 57,50 | 52,36 |
| SE, RAM | G1 | 1920 | 33,91 | 61,88 | 62,03 |
| SE, RAM | G2 | 1920 | 35,83 | 65,83 | 65,68 |
| SE, RAM | G3 | 1920 | 36,82 | 62,40 | 63,07 |

Kiến trúc cơ sở `legacy_cnn1d` có 50.499 tham số (`run_4f2c850ab1`; lặp lại khớp chỉ số ở `run_425fe78d48`) và kiến trúc đa tỉ lệ `multiscale_rescnn1d` có 117.315 tham số (`run_1a99054684`); hai thế hệ này được đối chiếu trên cùng nguồn `.npz` trong manifest. Kiến trúc `se_rescnn1d` có 534.427 tham số, dùng bộ trọng số RAM đã cố định của chương này.

Trên các bộ kiểm thử lịch sử cùng nguồn, mô hình đa tỉ lệ tăng Accuracy của B từ 50,49% lên 59,10% ở TH1, từ 52,50% lên 62,22% ở TH2 và từ 52,50% lên 57,50% ở TH5. A vẫn ở gần mốc ngẫu nhiên. Trong các lượt đã lưu, mô hình đa tỉ lệ khai thác biểu diễn sau FFT hiệu quả hơn mô hình cơ sở.

Các giá trị của `se_rescnn1d` được đặt cạnh hai thế hệ cũ để thể hiện mức hiệu năng thực tế và chi phí mô hình qua quá trình phát triển. Bộ RAM khác nguồn dữ liệu, cách quy chiếu SNR và một số tham số nhóm: G2 dùng $L=512$ thay cho 256; G3 dùng 10 tap và có cả AWGN, Rayleigh, còn TH5 lịch sử dùng Rayleigh 8 tap. Ngân sách huấn luyện của bộ RAM cũng tích lũy qua nhiều phiên. Vì vậy không diễn giải chênh lệch của hàng RAM như mức cải thiện chỉ do thêm khối SE. Một phép so sánh kiến trúc có kiểm soát cần huấn luyện và đánh giá lại các mô hình trên cùng giao thức, với nhiều hạt giống độc lập.

Trong phạm vi dữ liệu đã đo, biểu diễn miền tần số B và C cho khả năng nhận dạng cao hơn A, đặc biệt khi SNR tăng. Cân bằng LS/ZF giúp khôi phục hình học chòm sao nhưng có sai số riêng, nên ưu thế giữa B và C thay đổi theo điều kiện. Cửa sổ dài cải thiện kết quả ở nhiều mức SNR; các phép thử $L=640$, $L=1536$ cho thấy mô hình có thể xử lý độ dài chưa nằm trong tập lựa chọn huấn luyện, với mức chính xác còn phụ thuộc SNR và CP.

Các giới hạn còn lại gồm Accuracy thấp ở vùng nhiễu mạnh, sự nhầm lẫn 16QAM/64QAM, chất lượng nhánh A và chi phí suy luận CPU cao hơn bộ giải điều chế đã biết nhãn. Phần kết luận và hướng phát triển có thể tiếp tục từ các vấn đề này: thiết lập phép so sánh kiến trúc trên cùng bộ dữ liệu, bổ sung nhiều lượt huấn luyện độc lập, khảo sát đồng bộ không lý tưởng và kiểm chứng triển khai trên phần cứng đích.
