# CHƯƠNG 1. CƠ SỞ LÝ THUYẾT VỀ TRUYỀN THÔNG VÔ TUYẾN, ĐIỀU CHẾ SỐ VÀ CNN

Chương này trình bày ba nhóm nội dung nền tảng làm cơ sở cho đề tài: tổng quan về truyền thông vô tuyến, điều chế số và kỹ thuật ghép kênh OFDM; biểu diễn tín hiệu I/Q cùng tác động của kênh truyền, nhiễu và tỷ số tín hiệu trên nhiễu (SNR); bài toán nhận dạng điều chế tự động (AMC) và nguyên lý mạng nơ-ron tích chập (CNN). Thiết kế hệ thống, cấu hình mô phỏng, tổ chức dữ liệu và quy trình huấn luyện cụ thể được trình bày trong Chương 2.

# **1.1 Tổng quan về truyền thông vô tuyến và các dạng điều chế số**

## **1.1.1 Mô hình hệ thống truyền thông vô tuyến**

Một liên kết truyền thông vô tuyến cơ bản gồm ba khối chính là phía phát, kênh truyền và phía thu, như minh họa trong Hình 1.1. Ở phía phát, chuỗi bit thông tin được xử lý, điều chế và biến đổi thành dạng sóng phù hợp để phát vào môi trường vô tuyến. Khi truyền qua kênh vô tuyến, tín hiệu chịu ảnh hưởng của suy hao, đa đường (fading) và nhiễu cộng. Tại phía thu, tín hiệu quan sát được trải qua các bước thu nhận, xử lý và giải điều chế để khôi phục dữ liệu ban đầu [1], [4].

Trong định hướng phát triển hệ thống vô tuyến thích nghi thế hệ mới (5G/6G), các tham số truyền dẫn như bậc điều chế có thể thay đổi linh hoạt theo chất lượng kênh truyền nhằm cân bằng giữa tốc độ dữ liệu và độ tin cậy. Khả năng nhận biết phương thức điều chế ở phía thu là một bài toán nền tảng hỗ trợ thu nhận thích nghi khi thông tin báo hiệu không có sẵn hoặc cần giảm chi phí báo hiệu điều khiển [8], [9]. Trong phạm vi đồ án, hệ thống được khảo sát trên mô hình liên kết băng gốc cơ bản để tập trung vào bài toán phân loại điều chế.

![Hình 1.1 Sơ đồ khái quát của hệ thống truyền thông vô tuyến.](data:image/png;base64...)

*Hình 1.1 Sơ đồ khái quát của hệ thống truyền thông vô tuyến. Tự vẽ theo nguyên lý trong [1], [4].*

## **1.1.2 Nguyên lý điều chế số**

Điều chế số thực hiện ánh xạ từng nhóm bit đầu vào thành các ký hiệu thuộc một tập hữu hạn gọi là chòm sao tín hiệu (constellation). Mỗi ký hiệu được biểu diễn bằng một điểm trên mặt phẳng phức với hai trục trực giao là thành phần đồng pha (I – In-phase) và thành phần vuông pha (Q – Quadrature). Với chòm sao có $M = 2^b$ điểm, số bit biểu diễn bởi mỗi ký hiệu điều chế là $b = \log_2(M)$ [1], [2]. Hình 1.2 minh họa quy tắc ánh xạ từng cặp hai bit sang ký hiệu QPSK.

![Hình 1.2 Ví dụ ánh xạ từng nhóm hai bit sang ký hiệu QPSK.](data:image/png;base64...)

*Hình 1.2 Ví dụ ánh xạ từng nhóm hai bit sang ký hiệu QPSK. Tự vẽ theo [2], mục 5.1.3.*

Trong Hình 1.2, mỗi cặp bit tương ứng với một điểm QPSK xác định tọa độ $(I, Q)$; phía phát và phía thu cần sử dụng cùng quy tắc ánh xạ (chẳng hạn mã Gray) để giảm thiểu lỗi bit khi xảy ra quyết định nhầm sang điểm lân cận [2].

Trong hệ thống ghép kênh phân chia theo tần số trực giao (OFDM – Orthogonal Frequency Division Multiplexing), luồng ký hiệu điều chế tốc độ cao được phân bố song song lên nhiều sóng mang con trực giao nhau. Ở phía phát, biến đổi Fourier ngược nhanh (IFFT) tổng hợp các ký hiệu trên miền tần số thành dạng sóng miền thời gian, sau đó chèn tiền tố vòng (CP – Cyclic Prefix) bằng cách sao chép phần cuối của ký hiệu đặt lên đầu nhằm chống nhiễu liên ký hiệu (ISI) do trễ đa đường. Ở phía thu, sau khi loại bỏ CP, biến đổi Fourier nhanh (FFT) khôi phục các giá trị phức trên từng sóng mang con để phục vụ ước lượng kênh, cân bằng kênh và giải điều chế [4].

## **1.1.3 Các phương thức QPSK, 16QAM và 64QAM**

Ba phương thức điều chế số phổ biến trong các chuẩn thông tin vô tuyến hiện đại (như LTE, 5G NR và WLAN) là QPSK, 16QAM và 64QAM [2]. Hình 1.3 minh họa chòm sao lý tưởng đã chuẩn hóa năng lượng trung bình bằng 1 của ba phương thức này, và Bảng 1.1 tóm tắt các đặc trưng cơ bản của chúng.

QPSK sử dụng bốn trạng thái pha tương ứng bốn điểm chòm sao, biểu diễn 2 bit trên mỗi ký hiệu; trong trường hợp lý tưởng, bốn điểm có cùng biên độ và cách đều gốc tọa độ. Với điều chế biên độ vuông góc (QAM vuông), hai thành phần I và Q nhận các mức biên độ rời rạc tạo thành lưới điểm đối xứng: 16QAM có lưới $4 \times 4$ (16 điểm, 4 bit/ký hiệu) và 64QAM có lưới $8 \times 8$ (64 điểm, 6 bit/ký hiệu) [2], [3].

![Hình 1.3 Các chòm sao tham khảo QPSK, 16QAM và 64QAM có năng lượng ký hiệu trung bình bằng 1.](data:image/png;base64...)

*Hình 1.3 Các chòm sao tham khảo có năng lượng ký hiệu trung bình bằng 1. Tự vẽ theo [2], [3].*

*Bảng 1.1 So sánh ba phương thức điều chế được khảo sát*

| **Điều chế** | **Số điểm $M$** | **Bit/ký hiệu ($b$)** | **Đặc điểm chòm sao lý tưởng** |
| --- | --- | --- | --- |
| QPSK | 4 | 2 | Bốn điểm cùng biên độ, bốn trạng thái pha |
| 16QAM | 16 | 4 | Lưới vuông $4 \times 4$ điểm |
| 64QAM | 64 | 6 | Lưới vuông $8 \times 8$ điểm |

Bậc điều chế càng cao cho phép truyền tải nhiều bit hơn trên mỗi ký hiệu, nâng cao hiệu suất phổ. Tuy nhiên, khi chuẩn hóa về cùng năng lượng ký hiệu trung bình, khoảng cách Euclid tối thiểu giữa các điểm lân cận giảm nhanh khi tăng từ QPSK sang 16QAM và 64QAM. Như minh họa ở Hình 1.4 đối với 16QAM, nhiễu cộng làm các điểm thu phân tán quanh vị trí tham chiếu và dễ chồng lấn giữa các vùng quyết định ở mức nhiễu cao.

![Hình 1.4 Minh họa 16QAM lý tưởng và các lần quan sát có nhiễu.](data:image/png;base64...)

*Hình 1.4 Minh họa chòm sao 16QAM lý tưởng và các điểm quan sát có nhiễu.*

Cần phân biệt giữa tập điểm chòm sao lý tưởng tại bộ phát và các mẫu I/Q thu được sau kênh truyền. Tại máy thu, méo pha, suy hao biên độ do kênh đa đường và nhiễu cộng làm cấu trúc quan sát bị biến dạng đáng kể, tạo ra thách thức trực tiếp cho bài toán nhận dạng điều chế.

## **1.1.4 Liên hệ với hướng nghiên cứu của đề tài**

Các phương thức QPSK, 16QAM và 64QAM là ba lớp điều chế mục tiêu được khảo sát xuyên suốt đề tài. Sự khác biệt về cấu trúc biên độ, pha và phân bố thống kê của các điểm ký hiệu trên mặt phẳng phức là cơ sở vật lý cho phép phân biệt giữa ba lớp điều chế này.

Bài toán nhận dạng điều chế tự động đặt ra khi máy thu cần suy luận phương thức điều chế đang sử dụng từ chuỗi mẫu I/Q quan sát mà không biết trước cấu hình điều chế của phần dữ liệu. Mạng nơ-ron tích chập (CNN) được lựa chọn làm hướng tiếp cận học đặc trưng trực tiếp từ dữ liệu I/Q trong môi trường mô phỏng liên kết OFDM; các nguyên lý liên quan đến tín hiệu I/Q, kênh truyền và mạng CNN được trình bày chi tiết trong mục 1.2 và mục 1.3.

# **1.2 Biểu diễn tín hiệu I/Q, kênh truyền và ảnh hưởng của nhiễu/SNR**

## **1.2.1 Biểu diễn tín hiệu I/Q**

Ở băng gốc rời rạc, mỗi mẫu tín hiệu phức được biểu diễn dưới dạng [1]:

$$u[n] = I[n] + jQ[n] \tag{1.1}$$

trong đó $I[n]$ là phần thực (thành phần đồng pha), $Q[n]$ là phần ảo (thành phần vuông pha) và $j = \sqrt{-1}$. Một cửa sổ quan sát gồm $L$ mẫu phức liên tiếp có thể được tách thành hai hàng số thực song song, tạo thành ma trận kích thước $2 \times L$ như minh họa trong Hình 1.5.

Trong liên kết OFDM, tín hiệu băng gốc có thể được quan sát ở miền thời gian (dạng sóng tổng hợp sau IFFT, trước FFT tại máy thu) hoặc miền tần số (các giá trị phức trên từng sóng mang con sau FFT, trước hoặc sau cân bằng kênh) [4]. Dù cùng biểu diễn dưới dạng ma trận $2 \times L$, ý nghĩa vật lý của trục chiều dài $L$ thay đổi tùy theo vị trí lấy tín hiệu trong chuỗi xử lý thu.

![Hình 1.5 Ví dụ tách một cửa sổ I/Q thành hai hàng dữ liệu số thực.](data:image/png;base64...)

*Hình 1.5 Ví dụ tách một cửa sổ I/Q gồm $L$ điểm phức thành hai hàng dữ liệu số thực kích thước $2 \times L$.*

## **1.2.2 Mô hình tín hiệu thu và kênh truyền**

Trong mô hình băng gốc rời rạc với kênh bất biến theo thời gian trong một khung truyền, tín hiệu thu được mô tả bằng phép tích chập tuyến tính giữa tín hiệu phát và đáp ứng xung của kênh cộng với nhiễu [4], minh họa ở Hình 1.6:

$$y[n] = (h * x)[n] + w[n] \tag{1.2}$$

trong đó $x[n]$ là chuỗi tín hiệu phát, $h[n]$ là đáp ứng xung hữu hạn của kênh truyền, $w[n]$ là nhiễu cộng tại máy thu và $*$ ký hiệu phép tích chập.

![Hình 1.6 Mô hình tín hiệu thu gồm tác động của kênh truyền và nhiễu cộng.](data:image/png;base64...)

*Hình 1.6 Mô hình tín hiệu thu gồm tác động của kênh và nhiễu cộng. Tự vẽ theo nguyên lý trong [4].*

Hai mô hình kênh cơ sở được sử dụng để đánh giá trong đề tài (tóm tắt tại Bảng 1.2) gồm:

**AWGN (Nhiễu trắng Gaussian cộng).** Kênh lý tưởng không suy hao đa đường ($h[n] = \delta[n]$), tín hiệu thu có dạng $y[n] = x[n] + w[n]$. Nhiễu phức $w[n]$ tuân theo phân bố Gaussian tròn đối xứng, mật độ phổ công suất phẳng trong băng tần xét; hai thành phần I và Q độc lập nhau và mỗi thành phần có phương sai $P_n / 2$ [6].

**Rayleigh đa đường kèm nhiễu cộng.** Tín hiệu truyền qua nhiều đường có độ trễ và hệ số phức khác nhau. Khi môi trường tán xạ chiếm ưu thế và không có tia truyền thẳng trội (NLOS), mỗi hệ số tap là biến ngẫu nhiên Gaussian phức trung bình bằng 0, do đó biên độ tuân theo phân bố Rayleigh [7]. Hình 1.7 minh họa một hiện thực kênh đa đường Rayleigh 5 tap cùng đáp ứng tần số chọn lọc tương ứng trên các sóng mang con.

![Hình 1.7 Minh họa đáp ứng xung và đáp ứng tần số của một hiện thực kênh Rayleigh đa đường.](data:image/png;base64...)

*Hình 1.7 Minh họa đáp ứng xung năm tap và đáp ứng tần số theo sóng mang của một hiện thực kênh Rayleigh đa đường.*

*Bảng 1.2 Vai trò của hai mô hình kênh trong khảo sát*

| **Mô hình kênh** | **Tác động chính** | **Vai trò khảo sát** |
| --- | --- | --- |
| AWGN | Nhiễu cộng Gaussian, kênh đơn vị | Đánh giá tác động riêng của mức nhiễu/SNR |
| Rayleigh đa đường kèm AWGN | Trễ đa đường, fading chọn lọc tần số và nhiễu cộng | Đánh giá ảnh hưởng của méo kênh, ước lượng và cân bằng kênh |

Trên miền tần số của hệ thống OFDM (khi độ dài tiền tố vòng CP không nhỏ hơn độ trễ lớn nhất của kênh), phép tích chập tuyến tính trở thành phép nhân trên từng sóng mang con: $Y[k] = H[k]X[k] + W[k]$. Tại phía thu, đáp ứng kênh ước lượng $\hat{H}[k]$ có thể thu được bằng phương pháp bình phương tối thiểu (LS – Least Squares) dựa trên chuỗi tham chiếu (preamble) đã biết, sau đó bù kênh bằng bộ cân bằng Zero-Forcing (ZF) có điều hòa để hạn chế hiện tượng khuếch đại nhiễu tại các sóng mang bị suy hao sâu [4]. Tuy vậy, sai số ước lượng kênh và nhiễu dư sau cân bằng vẫn tồn tại và ảnh hưởng trực tiếp đến dữ liệu quan sát.

## **1.2.3 Nhiễu và tỷ số tín hiệu trên nhiễu**

Tỷ số tín hiệu trên nhiễu (SNR) đo tương quan giữa công suất tín hiệu $P_s$ và công suất nhiễu $P_n$ tại một điểm tham chiếu xác định, tính theo đơn vị decibel (dB) [6]:

$$\text{SNR}(\text{dB}) = 10 \log_{10}\left(\frac{P_s}{P_n}\right) \tag{1.3}$$

Ví dụ, mức $\text{SNR} = 10\text{ dB}$ tương ứng $P_s / P_n = 10$ và $\text{SNR} = 20\text{ dB}$ tương ứng $P_s / P_n = 100$. Với công suất tín hiệu chuẩn hóa $P_s = 1$, công suất nhiễu tương ứng lần lượt là $P_n = 0{,}1$ và $P_n = 0{,}01$. Cần phân biệt SNR trên mỗi mẫu tín hiệu với các tỷ số $E_s/N_0$ và $E_b/N_0$, vì việc quy đổi giữa chúng phụ thuộc vào tốc độ lấy mẫu, bậc điều chế, phần dư thừa của CP và mã hóa kênh [6]. Hình 1.8 minh họa độ phân tán của các ký hiệu 16QAM ở ba mức SNR khác nhau.

![Hình 1.8 Minh họa các ký hiệu 16QAM khi cộng nhiễu AWGN ở ba mức SNR.](data:image/png;base64...)

*Hình 1.8 Minh họa các ký hiệu 16QAM khi cộng nhiễu ở ba mức SNR (công suất tín hiệu trung bình bằng 1).*

Như quan sát trong Hình 1.8, khi SNR tăng, các cụm điểm thu tập trung rõ nét hơn quanh các vị trí chòm sao lý tưởng; ngược lại, ở SNR thấp, các đám mây điểm chồng lấn mạnh làm suy giảm khả năng phân biệt điều chế. Ngoài ra, trong kênh fading Rayleigh, công suất tín hiệu thu tức thời biến thiên ngẫu nhiên theo từng hiện thực kênh, nên SNR thu tức thời của một khung có thể sai khác so với mức SNR danh định đặt trước trong mô phỏng. Do đó, mọi kết quả đối chiếu cần gắn chặt với quy ước tham chiếu SNR thống nhất.

## **1.2.4 Ảnh hưởng của kênh và nhiễu/SNR đến nhận dạng điều chế**

Kênh truyền làm xoay pha và thay đổi biên độ của tín hiệu trên từng sóng mang, còn nhiễu cộng làm các điểm I/Q dao động ngẫu nhiên quanh tín hiệu gốc. Ở mức SNR thấp hoặc trong kênh đa đường có suy hao sâu, đặc trưng chòm sao của các điều chế bậc cao như 16QAM và 64QAM dễ bị che lấp và khó phân biệt hơn so với QPSK.

Để bộ phân loại khai thác được đặc trưng thống kê và cấu trúc cục bộ của tín hiệu thay vì dựa vào từng điểm rời rạc, đầu vào nhận dạng cần là một cửa sổ gồm nhiều mẫu I/Q liên tiếp. Tập dữ liệu huấn luyện phải bao phủ các điều kiện kênh và dải SNR trong phạm vi khảo sát, đồng thời phân bổ cân bằng giữa các lớp điều chế tại mọi mức SNR nhằm tránh hiện tượng mô hình học theo dấu hiệu nhiễu thay vì đặc điểm điều chế.

Khi đánh giá hiệu năng nhận dạng, việc phân tích độ chính xác (accuracy) theo từng mức SNR, theo từng loại kênh và thông qua ma trận nhầm lẫn cho cái nhìn đầy đủ hơn so với chỉ dùng một chỉ số tổng hợp duy nhất [5]. Mô hình kênh AWGN và Rayleigh đa đường là hai mô hình cơ sở hữu ích để phân tích nguyên lý và so sánh các phương án thiết kế ở Chương 2, dù chưa bao quát mọi hiệu ứng phần cứng trong môi trường vô tuyến thực tế.

# **1.3 Bài toán nhận dạng điều chế tự động và cơ sở mạng CNN**

## **1.3.1 Bài toán nhận dạng điều chế tự động**

Nhận dạng điều chế tự động (AMC – Automatic Modulation Classification) là bài toán xác định phương thức điều chế của tín hiệu thu mà không cần thông tin báo hiệu trước từ phía phát, nhằm hỗ trợ lựa chọn bộ giải điều chế thích hợp [8]. Hình 1.9 minh họa vị trí và vai trò của khối AMC trong luồng xử lý thu.

Đầu vào của bộ nhận dạng là một cửa sổ gồm $L$ mẫu tín hiệu phức được biểu diễn dưới dạng hai thành phần thực $I$ và $Q$ (kích thước $2 \times L$) như trình bày tại mục 1.2.1. Đầu ra dự đoán là nhãn phương thức điều chế của cửa sổ dữ liệu tương ứng.

![Hình 1.9 Vai trò của khối nhận dạng điều chế tự động trong một luồng thu tham khảo.](data:image/png;base64...)

*Hình 1.9 Vai trò của nhận dạng điều chế trong một luồng thu tham khảo.*

Cần phân biệt rõ nhiệm vụ của khối nhận dạng điều chế và khối giải điều chế. Giải điều chế ước lượng chuỗi ký hiệu và bit thông tin theo quy tắc ánh xạ đã chọn [1], [2]; ngay cả khi nhận dạng đúng phương thức điều chế, chuỗi bit giải điều chế vẫn có thể xuất hiện lỗi do nhiễu và fading. Vì vậy, độ chính xác phân loại (accuracy) và tỷ lệ lỗi bit (BER) đo lường hai khía cạnh khác nhau của hệ thống.

Trong phạm vi đề tài, tập lớp điều chế cần phân loại là $\mathcal{C} = \{\text{QPSK}, \text{16QAM}, \text{64QAM}\}$ gồm $K = 3$ lớp, ký hiệu lần lượt là $c_1, c_2, c_3$ và được mã hóa thành nhãn số nguyên $0, 1, 2$ trong chương trình. Đây là bài toán phân loại tập đóng (closed-set classification); các tín hiệu ngoài tập $\mathcal{C}$ sẽ vẫn bị gán vào một trong ba lớp trên nếu không bổ sung cơ chế phát hiện lớp lạ.

## **1.3.2 Các hướng tiếp cận nhận dạng điều chế**

Các phương pháp AMC thường được phân thành ba nhóm chính: dựa trên hàm hợp lý (likelihood-based), dựa trên đặc trưng thủ công (feature-based) và dựa trên học sâu (deep learning) [8], [9]. Hình 1.10 và Bảng 1.3 đối chiếu cách tổ chức cũng như đặc điểm áp dụng của ba hướng tiếp cận này.

![Hình 1.10 Các hướng tổ chức khối nhận dạng điều chế tự động.](data:image/png;base64...)

*Hình 1.10 Các hướng tổ chức khối nhận dạng điều chế. Tổng hợp theo [8] và [9].*

**Dựa trên hàm hợp lý.** Bộ nhận dạng xây dựng mô hình xác suất có điều kiện của tín hiệu thu ứng với từng giả thuyết điều chế và ra quyết định theo nguyên lý hợp lý cực đại. Cách tiếp cận này tối ưu về mặt lý thuyết khi biết rõ mô hình kênh và nhiễu, nhưng độ phức tạp tính toán cao và nhạy cảm với các tham số chưa biết [8].

**Dựa trên đặc trưng thủ công.** Hệ thống trích xuất trước các đặc trưng thống kê (như cumulant bậc cao, đặc trưng biên độ – pha tức thời, đặc trưng phổ) rồi đưa qua bộ phân loại truyền thống (cây quyết định, SVM, mạng nơ-ron nông). Hiệu quả phụ thuộc mạnh vào chất lượng thiết kế đặc trưng cho từng loại kênh [8].

**Dựa trên học sâu và CNN.** Mạng học sâu kết hợp đồng thời trích xuất đặc trưng và phân loại từ dữ liệu có nhãn. Với CNN, chuỗi mẫu I/Q được đưa trực tiếp dưới dạng tensor số thực; các tầng tích chập tự động học bộ lọc đặc trưng phục vụ phân biệt lớp điều chế [9]. Đối với tín hiệu OFDM, bước tiền xử lý trước mạng (như loại CP, FFT hoặc cân bằng kênh) có ảnh hưởng lớn đến dạng đặc trưng mà mạng học được [5].

*Bảng 1.3 Đối chiếu các hướng tiếp cận nhận dạng điều chế*

| **Hướng tiếp cận** | **Cơ sở ra quyết định** | **Điểm cần xem xét khi áp dụng** |
| --- | --- | --- |
| Hàm hợp lý | Mô hình xác suất theo giả thuyết | Nhạy cảm với tham số kênh chưa biết, chi phí tính toán |
| Đặc trưng thủ công | Đặc trưng thống kê thiết kế sẵn | Phụ thuộc kinh nghiệm thiết kế và điều kiện kênh |
| Học sâu (CNN) | Biểu diễn học trực tiếp từ dữ liệu | Chất lượng dữ liệu học, tiền xử lý và khả năng tổng quát |

### **Các nghiên cứu liên quan và hướng kế thừa**

Bảng 1.4 tổng hợp ba nghiên cứu tiêu biểu liên quan trực tiếp đến định hướng kỹ thuật của đề tài:

Nghiên cứu *Convolutional Radio Modulation Recognition Networks* của O'Shea và cộng sự [9] đề xuất biểu diễn tín hiệu băng gốc phức thành hai hàng thực I/Q và huấn luyện mạng tích chập để nhận dạng điều chế, cho thấy khả năng cạnh tranh so với các đặc trưng chuyên gia ở mức SNR thấp. Đề tài kế thừa cách biểu diễn dữ liệu I/Q có nhãn và tư duy đánh giá theo đường cong SNR, đồng thời phân biệt rõ bộ dữ liệu đơn sóng mang trong [9] với mô hình OFDM đa sóng mang của đồ án.

Trong *Over-the-Air Deep Learning Based Radio Signal Classification* [10], O'Shea và cộng sự mở rộng đánh giá trên nhiều điều kiện suy hao vô tuyến và dữ liệu thu thực tế qua phần cứng vô tuyến, phân tích tác động của sai lệch tần số và kênh đa đường. Công trình nhấn mạnh tầm quan trọng của việc đánh giá chi tiết theo từng điều kiện kênh và tránh suy diễn trực tiếp từ mô phỏng lý tưởng sang phần cứng thực.

Nghiên cứu của Kim và cộng sự [5] khảo sát nhận dạng điều chế trên tín hiệu OFDM thực tế (Wi-Fi 6 và 5G downlink), kết hợp ước lượng tham số OFDM, xử lý đồng bộ và đưa biểu đồ phân bố (histogram) biên độ – pha vào CNN. Công trình cho thấy vai trò quan trọng của xử lý tín hiệu OFDM trước khối học sâu; khác với cách tạo ảnh histogram trong [5], đồ án khảo sát trực tiếp đầu vào chuỗi I/Q hai kênh tại ba vị trí thu khác nhau của bộ thu OFDM.

*Bảng 1.4 Nội dung tham khảo từ các nghiên cứu liên quan*

| **Nguồn** | **Bối cảnh và đầu vào** | **Nội dung kế thừa cho đề tài** |
| --- | --- | --- |
| O'Shea và cộng sự [9] | Chuỗi I/Q và mạng tích chập | Biểu diễn dữ liệu I/Q, gán nhãn và phương pháp đối chiếu |
| O'Shea và cộng sự [10] | Mô phỏng và dữ liệu thu vô tuyến | Đánh giá theo điều kiện kênh và nhận diện giới hạn mô phỏng |
| Kim và cộng sự [5] | Tín hiệu OFDM; đặc trưng và histogram | Vai trò đồng bộ, cấu trúc OFDM và bước tiền xử lý thu |

Khi đối chiếu kết quả giữa các nghiên cứu AMC, cần xem xét đồng thời số lớp điều chế, mô hình kênh, dải SNR, thông tin đồng bộ giả định và cách tách dữ liệu đánh giá; không nên so sánh trực tiếp một con số accuracy tổng hợp giữa các thiết lập thực nghiệm khác nhau.

## **1.3.3 Học có giám sát và dữ liệu nhận dạng**

Trong học có giám sát (supervised learning), mỗi mẫu đầu vào $\mathbf{X}$ được ghép cặp với một nhãn đúng $y$; quá trình huấn luyện điều chỉnh tập trọng số của mạng nơ-ron nhằm cực tiểu hóa sai lệch giữa dự đoán của mô hình và nhãn thật [11], [18]. Hình 1.11 minh họa chu trình học có giám sát cho bài toán phân loại ba lớp điều chế, và Bảng 1.5 tóm tắt các thành phần của một mẫu dữ liệu trong đề tài.

![Hình 1.11 Nguyên lý học có giám sát cho bài toán nhận dạng ba lớp điều chế.](data:image/png;base64...)

*Hình 1.11 Nguyên lý học có giám sát cho ba lớp $c_1 = \text{QPSK}$, $c_2 = \text{16QAM}$ và $c_3 = \text{64QAM}$.*

*Bảng 1.5 Các thành phần của một mẫu dữ liệu trong đề tài*

| **Thành phần** | **Ý nghĩa** | **Cách sử dụng** |
| --- | --- | --- |
| Đầu vào $\mathbf{X}$ | Cửa sổ tín hiệu gồm hai hàng I và Q ($2 \times L$) | Đưa vào mạng CNN sau tiền xử lý chuẩn hóa |
| Nhãn $y$ | Một trong ba lớp $c_1, c_2, c_3$ (mã hóa $0, 1, 2$) | Dùng tính hàm mất mát khi huấn luyện và đối chiếu đánh giá |
| Thông tin đi kèm | Mã khung (`frame_id`), nhánh thu, SNR, loại kênh, mã tập | Phục vụ chia tập độc lập và phân tích chi tiết kết quả |

Mỗi mẫu học là một cửa sổ I/Q chứa $L$ điểm phức thay vì một điểm đơn lẻ, cho phép mạng khai thác phân bố biên độ, pha và tương quan dọc chuỗi. Các trường siêu dữ liệu (SNR, loại kênh, mã khung) chỉ dùng để quản lý thí nghiệm và phân tích kết quả, không đưa vào làm đầu vào của mạng phân loại.

## **1.3.4 Nguyên lý mạng CNN**

Mạng nơ-ron tích chập (CNN) sử dụng các bộ lọc có trọng số dùng chung trượt dọc theo đầu vào để trích xuất các mẫu đặc trưng cục bộ bất biến theo vị trí [12], [18]. Đối với chuỗi tín hiệu phức biểu diễn thành hai hàng I và Q, kiến trúc CNN một chiều (CNN 1D) là hướng tiếp cận tự nhiên với hai kênh đầu vào tương ứng thành phần thực I và phần ảo Q [9], [12].

**Tích chập và bộ lọc.** Xét một bộ lọc một chiều dài $H$ trên đầu vào hai kênh I/Q với bước trượt (stride) bằng 1, không đệm và hệ số giãn bằng 1. Giá trị đầu ra trước kích hoạt của bộ lọc thứ $f$ tại vị trí $t$ được tính theo phép tương quan chéo [12]:

$$z_{f}[t] = b_{f} + \sum_{h=0}^{H-1}\left(w_{f,I}[h]\,I[t+h] + w_{f,Q}[h]\,Q[t+h]\right) \tag{1.4}$$

trong đó $w_{f,I}, w_{f,Q}$ là trọng số bộ lọc trên hai kênh I và Q, $b_f$ là hệ số dịch (bias). Khi sử dụng $F$ bộ lọc độc lập, tầng `Conv1d` tạo ra $F$ kênh bản đồ đặc trưng (feature maps); bằng cách đệm biên đối xứng $p = (H - 1)/2$ (với $H$ lẻ), chiều dài chuỗi $L$ được bảo toàn sau phép tích chập. Hình 1.12 minh họa trực quan một bước tính tích chập trên hai kênh I/Q kết hợp hàm kích hoạt ReLU và phép gộp (pooling).

![Hình 1.12 Ví dụ tính tích chập một chiều trên hai kênh I/Q, qua ReLU và max pooling.](data:image/png;base64...)

*Hình 1.12 Ví dụ minh họa phép tính tích chập trên hai kênh I/Q, hàm kích hoạt ReLU và max pooling.*

**Hàm kích hoạt.** Hàm chỉnh lưu tuyến tính ReLU biến đổi phần tử $a$ thành $\max(0, a)$, giữ nguyên giá trị dương và triệt tiêu giá trị âm. Tính phi tuyến của ReLU giúp nhiều tầng mạng xếp chồng có thể biểu diễn các ranh giới phân loại phức tạp mà phép biến đổi tuyến tính đơn thuần không thực hiện được [11], [18]. Trong Hình 1.12, dãy đầu ra tích chập $[2;\, 4;\, -1;\, -4]$ sau ReLU trở thành $[2;\, 4;\, 0;\, 0]$.

**Pooling (Gộp đặc trưng).** Phép gộp nhằm nén thông tin dọc trục chuỗi và giảm độ nhạy với dịch chuyển cục bộ [13], [18]. *Max pooling* lấy giá trị lớn nhất trong từng cửa sổ cục bộ (ví dụ cửa sổ 2, bước 2 trong Hình 1.12 cho đầu ra $[4;\, 0]$), còn *Average pooling* tính giá trị trung bình. Đặc biệt, **gộp trung bình toàn cục** (Global Average Pooling – `AdaptiveAvgPool1d(1)`) lấy trung bình trên toàn bộ chiều dài $L$ của mỗi kênh đặc trưng để tạo ra một vector cố định kích thước $F$, giúp giảm mạnh số tham số ở tầng kết nối đầy đủ và giúp kiến trúc không phụ thuộc cứng vào chiều dài cửa sổ $L$ [12], [18].

### **Tổng hợp đặc trưng và tầng phân loại**

Hình 1.13 minh họa cấu trúc chức năng tổng quát của mạng CNN phân loại ba lớp điều chế. Sau các tầng trích xuất đặc trưng và bước tổng hợp (chẳng hạn gộp trung bình toàn cục kết hợp trải phẳng), vector đặc trưng được đưa qua các tầng kết nối đầy đủ (fully connected) để sinh ra ba điểm số chưa chuẩn hóa gọi là *logits* $(z_1, z_2, z_3)$ ứng với ba lớp $c_1, c_2, c_3$.

![Hình 1.13 Cấu trúc chức năng khái quát của mạng CNN nhận dạng ba lớp điều chế.](data:image/png;base64...)

*Hình 1.13 Cấu trúc chức năng khái quát của CNN nhận dạng ba lớp điều chế.*

Lớp có giá trị logit lớn nhất được chọn làm nhãn dự đoán. Khi cần biểu diễn kết quả dưới dạng phân bố xác suất không âm có tổng bằng 1, hàm Softmax được áp dụng lên vector logits [11], [18]:

$$p_{k} = \frac{e^{z_{k}}}{\sum_{j=1}^{3} e^{z_{j}}}, \quad k \in \{1, 2, 3\} \tag{1.5}$$

Giá trị Softmax thể hiện mức độ ưu tiên tương đối của mô hình giữa ba lớp trong tập đóng $\mathcal{C}$, không tự động tương đương với xác suất đã hiệu chuẩn tuyệt đối. Chi tiết kiến trúc CNN 1D triển khai cho đề tài được trình bày tại Chương 2.

## **1.3.5 Huấn luyện và suy luận**

Quá trình huấn luyện mạng nơ-ron diễn ra theo từng mini-batch: đưa một lô gồm $B$ mẫu qua mạng (lan truyền thẳng), tính giá trị hàm mất mát, tính đạo hàm riêng bằng lan truyền ngược (backpropagation) và cập nhật trọng số bằng thuật toán tối ưu. Một lượt duyệt toàn bộ tập huấn luyện gọi là một *epoch* [14], [18].

Đối với bài toán phân loại đơn nhãn ba lớp, hàm mất mát Cross-Entropy tiêu chuẩn trên một lô $B$ mẫu được định nghĩa như sau [15], [18]:

$$\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B} \ln p_{i,\, y_i} \tag{1.6}$$

trong đó $p_{i,\, y_i}$ là xác suất Softmax dự đoán cho nhãn thật $y_i$ của mẫu thứ $i$; xác suất dự đoán cho nhãn đúng càng nhỏ thì giá trị mất mát càng lớn. Ở dạng cập nhật hạ gradient cơ bản với tốc độ học $\eta$, tập tham số $\boldsymbol{\theta}$ tại bước $m$ được cập nhật theo:

$$\boldsymbol{\theta}_{m+1} = \boldsymbol{\theta}_{m} - \eta \nabla_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta}_{m}) \tag{1.7}$$

Trong thực hành học sâu, các thuật toán tối ưu thích nghi như Adam [19] thường được dùng thay cho hạ gradient cơ bản nhờ điều chỉnh bước cập nhật theo mô-men bậc nhất và bậc hai của gradient. Khi triển khai bằng `CrossEntropyLoss` trong PyTorch, đầu vào của hàm mất mát là trực tiếp vector logits và chỉ số lớp thật, không đặt thêm tầng Softmax trước hàm mất mát để bảo đảm ổn định số học [14], [15].

### **Chia tập dữ liệu và kiểm soát quá khớp**

Để đánh giá trung thực khả năng tổng quát hóa trên dữ liệu chưa gặp, tập dữ liệu được chia thành ba tập độc lập là *train*, *validation* và *test* với vai trò riêng biệt như trình bày ở Bảng 1.6 [16]. Tuyệt đối không sử dụng tập test để lựa chọn siêu tham số hay điểm dừng huấn luyện.

*Bảng 1.6 Vai trò của ba tập dữ liệu trong huấn luyện và đánh giá*

| **Tập dữ liệu** | **Vai trò** | **Cập nhật trọng số** |
| --- | --- | --- |
| Train | Học trọng số bộ lọc và tầng phân loại | Có |
| Validation | Theo dõi quá khớp, chọn siêu tham số và lưu checkpoint tốt nhất | Không |
| Test | Đánh giá độc lập hiệu năng cuối cùng của mô hình đã chọn | Không |

Với dữ liệu tín hiệu vô tuyến, các mẫu xuất phát từ cùng một khung phát hoặc cùng nguồn dữ liệu (chẳng hạn ba biểu diễn tại các nhánh thu khác nhau của cùng một khung) phải được phân vào cùng một tập theo nguyên tắc tách nhóm (group-level splitting) nhằm loại bỏ rò rỉ dữ liệu [16].

Hiện tượng quá khớp (overfitting) xảy ra khi mô hình ghi nhớ tốt tập huấn luyện nhưng suy giảm hiệu năng trên dữ liệu mới, thường biểu hiện qua việc *train loss* tiếp tục giảm trong khi *validation loss* bắt đầu tăng trở lại như minh họa ở Hình 1.14. Các biện pháp kiểm soát quá khớp phổ biến gồm tăng độ đa dạng dữ liệu, kiểm soát độ phức tạp mô hình, sử dụng **Dropout** (tắt ngẫu nhiên một tỷ lệ nơ-ron trong khi huấn luyện để giảm đồng thích nghi) [18] và dừng sớm (early stopping) dựa trên *validation loss*.

![Hình 1.14 Minh họa dấu hiệu quá khớp giữa train loss và validation loss.](data:image/png;base64...)

*Hình 1.14 Minh họa dấu hiệu quá khớp: train loss tiếp tục giảm trong khi validation loss tăng trở lại.*

Ở giai đoạn suy luận (inference), mô hình nạp lại bộ trọng số tốt nhất đã lưu, áp dụng đúng quy tắc tiền xử lý như khi huấn luyện, chuyển sang chế độ đánh giá (`eval`) để tắt Dropout (và cố định thống kê của các lớp chuẩn hóa theo lô nếu có), đồng thời tắt theo dõi gradient để tính dự đoán lớp [14].

## **1.3.6 Hướng áp dụng CNN vào đề tài**

Trong đề tài, mỗi cửa sổ tín hiệu phức dài $L$ mẫu được tách thành mảng số thực kích thước $2 \times L$ (hàng 0 chứa $I$, hàng 1 chứa $Q$). Khi ghép thành một mini-batch gồm $B$ cửa sổ, tensor đầu vào mạng CNN 1D có kích thước $B \times 2 \times L$ [12].

Để khảo sát ảnh hưởng của vị trí quan sát tín hiệu trong bộ thu OFDM đến hiệu năng nhận dạng, đề tài thiết kế so sánh ba nhánh dữ liệu trích từ cùng một khung thu: nhánh A (miền thời gian sau bỏ CP, trước FFT), nhánh B (miền tần số sau FFT, trước cân bằng kênh) và nhánh C (miền tần số sau ước lượng và cân bằng kênh). Mỗi nhánh được huấn luyện bởi một mô hình CNN độc lập có cùng kiến trúc và chính sách học nhằm đối chiếu công bằng.

Bước tiền xử lý cần bảo toàn cấu trúc hình học của chòm sao và tương quan giữa hai thành phần I/Q. Khi chuẩn hóa công suất theo từng cửa sổ (chuẩn hóa RMS), cả hai thành phần I và Q phải được chia cho cùng một hệ số vô hướng chung thay vì chuẩn hóa riêng rẽ từng kênh hoặc ép từng điểm phức về cùng biên độ. Thiết kế chi tiết của hệ thống OFDM, bộ dữ liệu và mạng CNN 1D được trình bày cụ thể trong Chương 2.

## **1.3.7 Các chỉ số đánh giá**

Đối với bài toán phân loại đơn nhãn ba lớp điều chế, hiệu năng mô hình được đánh giá toàn diện bằng các chỉ số: Accuracy, Precision, Recall, Macro-F1 và ma trận nhầm lẫn (confusion matrix) [17].

Độ chính xác tổng thể (Accuracy) là tỷ lệ giữa số cửa sổ dự đoán đúng $N_{\text{đúng}}$ và tổng số cửa sổ kiểm thử $N$:

$$\text{Accuracy} = \frac{N_{\text{đúng}}}{N} \tag{1.8}$$

Xét riêng từng lớp $k \in \{1, 2, 3\}$, gọi $TP_k$ là số mẫu lớp $k$ được dự đoán đúng, $FP_k$ là số mẫu lớp khác bị dự đoán nhầm thành lớp $k$ và $FN_k$ là số mẫu lớp $k$ bị dự đoán nhầm thành lớp khác. Precision, Recall và điểm $F1$ của lớp $k$, cùng chỉ số Macro-F1 trung bình đều qua ba lớp được tính theo [17]:

$$\text{Precision}_{k} = \frac{TP_{k}}{TP_{k} + FP_{k}}, \qquad \text{Recall}_{k} = \frac{TP_{k}}{TP_{k} + FN_{k}} \tag{1.9}$$

$$F1_{k} = \frac{2TP_{k}}{2TP_{k} + FP_{k} + FN_{k}}, \qquad \text{Macro-F1} = \frac{1}{3}\sum_{k=1}^{3} F1_{k} \tag{1.10}$$

Ma trận nhầm lẫn bố trí lớp thật theo hàng và lớp dự đoán theo cột: các ô trên đường chéo chính biểu thị số mẫu phân loại đúng, còn các ô ngoài đường chéo cho biết xu hướng nhầm lẫn giữa các cặp điều chế (ví dụ nhầm giữa 16QAM và 64QAM ở SNR thấp) [17]. Hình 1.15 minh họa cách đọc một ma trận nhầm lẫn giả định với 100 cửa sổ kiểm thử.

![Hình 1.15 Ma trận nhầm lẫn giả định của 100 cửa sổ và cách tính chỉ số cho lớp c₃.](data:image/png;base64...)

*Hình 1.15 Ma trận nhầm lẫn giả định của 100 cửa sổ và cách tính chỉ số cho lớp $c_3$. Mỗi ô ghi số đếm cửa sổ.*

Trong ví dụ minh họa ở Hình 1.15, $\text{Accuracy} = (45 + 21 + 12)/100 = 78{,}00\%$ và $\text{Macro-F1} \approx 73{,}80\%$. Hai giá trị khác nhau do sự chênh lệch phân bố mẫu và hiệu năng từng lớp. Khi báo cáo kết quả thực nghiệm, cần công bố rõ số mẫu từng lớp và quy ước xử lý trường hợp mẫu số bằng 0 (ví dụ đặt bằng 0 theo quy ước `zero_division=0` và ghi nhận trường hợp xảy ra).

### **Accuracy theo SNR và phân biệt với BER**

Độ chính xác tổng hợp trên toàn tập test có thể che lấp sự suy giảm hiệu năng ở vùng SNR thấp. Do đó, các dự đoán kiểm thử được nhóm theo từng mức SNR danh định $s$ để vẽ đường cong $\text{Accuracy}(s)$, như minh họa quy trình tổng hợp ở Hình 1.16. Khi so sánh giữa các nhánh thu hoặc các mô hình, cần đánh giá trên cùng một tập khung kiểm thử và công bố rõ số lượng mẫu tại mỗi mức SNR; nếu số mẫu giữa các mức SNR không đồng đều, Accuracy toàn tập là trung bình có trọng số theo số mẫu chứ không phải trung bình cộng đơn giản các điểm trên đường cong.

![Hình 1.16 Quy trình tổng hợp accuracy theo từng nhóm SNR.](data:image/png;base64...)

*Hình 1.16 Quy trình tính accuracy theo từng nhóm SNR danh định $s_1, s_2, s_3$.*

Cuối cùng, Bảng 1.7 đối chiếu sự khác biệt bản chất giữa Accuracy nhận dạng điều chế và tỷ lệ lỗi bit (BER).

*Bảng 1.7 Phân biệt accuracy nhận dạng điều chế và BER*

| **Tiêu chí** | **Accuracy nhận dạng (AMC)** | **Tỷ lệ lỗi bit (BER)** |
| --- | --- | --- |
| Đơn vị đánh giá | Cửa sổ tín hiệu có nhãn điều chế | Bit dữ liệu |
| Tử số | Số cửa sổ nhận đúng lớp điều chế | Số bit giải điều chế sai |
| Mẫu số | Tổng số cửa sổ được đánh giá | Tổng số bit hợp lệ được đối chiếu |
| Chiều mong muốn | Càng cao càng tốt | Càng thấp càng tốt |
| Câu hỏi trả lời | Mô hình xác định đúng loại điều chế không? | Liên kết khôi phục bit chính xác đến mức nào? |

Một cửa sổ được nhận dạng đúng điều chế vẫn có thể có nhiều bit giải điều chế sai khi nhiễu lớn, nên Accuracy và BER không thay thế nhau. Trong mô phỏng liên kết, BER đo khi bộ giải điều chế được cung cấp sẵn nhãn điều chế đúng đóng vai trò chỉ số kiểm chứng vật lý của liên kết (oracle BER), khác với BER của bộ thu sử dụng quyết định từ CNN (vì chọn sai bậc điều chế còn làm thay đổi số bit giải điều chế trên mỗi ký hiệu).

**Tiểu kết chương**

Chương 1 đã trình bày các cơ sở lý thuyết cốt lõi phục vụ đề tài, bao gồm mô hình hệ thống truyền thông vô tuyến, nguyên lý điều chế số (QPSK, 16QAM, 64QAM) cùng kỹ thuật ghép kênh OFDM; cách biểu diễn tín hiệu băng gốc I/Q và tác động của kênh AWGN, kênh Rayleigh đa đường cùng SNR; bài toán nhận dạng điều chế tự động, nguyên lý mạng CNN 1D, quy trình huấn luyện – kiểm soát quá khớp và hệ thống chỉ số đánh giá. Các nền tảng này là cơ sở trực tiếp để thiết kế hệ thống mô phỏng, chuẩn bị dữ liệu và xây dựng mô hình CNN ở Chương 2.

**Tài liệu tham khảo Chương 1**

[1] [MathWorks. Digital Baseband Modulation. Truy cập ngày 21/10/2026.](https://www.mathworks.com/help/comm/ug/digital-baseband-modulation.html)

[2] ETSI TS 138 211 V17.7.0 (2024-04). *5G; NR; Physical channels and modulation*. Mục 5.1 và 5.3.1.

[3] [MathWorks. Plot Signal Constellations. Truy cập ngày 21/10/2026.](https://www.mathworks.com/help/comm/ug/plot-signal-constellation.html)

[4] [MathWorks. OFDM Transmitter and Receiver. Truy cập ngày 21/10/2026.](https://www.mathworks.com/help/comm/ug/ofdm-transmitter-and-receiver.html)

[5] [B. Kim, C. Mecklenbräuker và P. Gerstoft. Deep Learning-based Modulation Classification of Practical OFDM Signals for Spectrum Sensing. arXiv:2403.19292, 2024.](https://arxiv.org/abs/2403.19292)

[6] [MathWorks. AWGN Channel. Truy cập ngày 21/10/2026.](https://www.mathworks.com/help/comm/ug/awgn-channel.html)

[7] [MathWorks. Fading Channels. Truy cập ngày 21/10/2026.](https://www.mathworks.com/help/comm/ug/fading-channels.html)

[8] [O. A. Dobre, A. Abdi, Y. Bar-Ness và W. Su. Survey of automatic modulation classification techniques: Classical approaches and new trends. *IET Communications*, 1(2), 137–156, 2007. DOI: 10.1049/iet-com:20050176.](https://researchwith.njit.edu/en/publications/survey-of-automatic-modulation-classification-techniques-classica/)

[9] [T. J. O'Shea, J. Corgan và T. C. Clancy. Convolutional Radio Modulation Recognition Networks. arXiv:1602.04105, 2016.](https://arxiv.org/abs/1602.04105)

[10] [T. J. O'Shea, T. Roy và T. C. Clancy. Over the Air Deep Learning Based Radio Signal Classification. arXiv:1712.04578, 2017.](https://arxiv.org/abs/1712.04578)

[11] [PyTorch. Build the Neural Network. PyTorch Tutorials. Truy cập ngày 22/10/2026.](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html)

[12] [PyTorch. Conv1d. Tài liệu API chính thức (phiên bản 2.11). Truy cập ngày 10/11/2026.](https://docs.pytorch.org/docs/2.11/generated/torch.nn.Conv1d.html)

[13] [PyTorch. Neural Networks. PyTorch Tutorials. Truy cập ngày 22/10/2026.](https://docs.pytorch.org/tutorials/beginner/blitz/neural_networks_tutorial.html)

[14] [PyTorch. Optimizing Model Parameters. PyTorch Tutorials. Truy cập ngày 22/10/2026.](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)

[15] [PyTorch. CrossEntropyLoss. Tài liệu API chính thức (phiên bản 2.11). Truy cập ngày 10/11/2026.](https://docs.pytorch.org/docs/2.11/generated/torch.nn.CrossEntropyLoss.html)

[16] [scikit-learn. Cross-validation: evaluating estimator performance. Truy cập ngày 22/10/2026.](https://scikit-learn.org/stable/modules/cross_validation.html)

[17] [scikit-learn. Metrics and scoring: quantifying the quality of predictions. Truy cập ngày 22/10/2026.](https://scikit-learn.org/stable/modules/model_evaluation.html)

[18] I. Goodfellow, Y. Bengio và A. Courville. *Deep Learning*. MIT Press, Cambridge, MA, USA, 2016.

[19] D. P. Kingma và J. Ba. Adam: A Method for Stochastic Optimization. *International Conference on Learning Representations (ICLR)*, 2015. arXiv:1412.6980.
