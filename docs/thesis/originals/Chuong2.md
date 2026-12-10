# CHƯƠNG 2. XÂY DỰNG MÔ HÌNH CNN NHẬN DẠNG ĐIỀU CHẾ TRÊN DỮ LIỆU I/Q

## 2.1 Xây dựng sơ đồ và quy trình hoạt động của hệ thống nhận dạng

### 2.1.1 Mục tiêu bài toán và phạm vi thiết kế

Hệ thống sử dụng mạng nơ-ron tích chập một chiều để xác định loại điều chế của phần dữ liệu (payload) trong khung OFDM. Bài toán phân loại tập đóng gồm QPSK, 16QAM và 64QAM, tương ứng với các chỉ số 0, 1 và 2. Mỗi khung dùng một loại điều chế cho toàn bộ payload. Đầu vào là cửa sổ băng gốc phức biểu diễn bằng hai thành phần I/Q; đầu ra gồm nhãn điều chế và xác suất của ba lớp tính từ logits của mạng.

Ba vị trí quan sát được bố trí trong chuỗi xử lý thu. Nhánh A lấy mẫu miền thời gian; nhánh B lấy mẫu miền tần số trước cân bằng; nhánh C lấy mẫu miền tần số sau ước lượng kênh LS và cân bằng ZF có điều hòa. Các biểu diễn của một khung có chung payload phát, hiện thực kênh và nhiễu, cho phép đối chiếu trực tiếp ảnh hưởng của vị trí lấy tín hiệu. Mỗi nhánh dùng một mạng SE-ResCNN1D có bộ trọng số riêng, trong khi cấu trúc và số tham số được giữ thống nhất.

Theo phạm vi tại Bảng 2.1, máy thu đã đồng bộ đúng khung, có độ lệch tần số sóng mang CFO = 0 và biết cấu trúc OFDM. Preamble BPSK cố định được dùng chung cho cả ba lớp để ước lượng kênh. Thông tin cần nhận dạng là loại điều chế payload. Bộ thu mù vì vậy chưa biết điều chế dữ liệu nhưng đã biết cấu trúc khung và tín hiệu tham chiếu.

Bảng 2.1 Phạm vi bài toán và các giả định thiết kế

| Nội dung | Thiết lập của hệ thống | Phạm vi áp dụng |
|:--|:--|:--|
| Tập lớp | QPSK (0), 16QAM (1), 64QAM (2); $K=3$ | Phân loại đơn nhãn, tập đóng; một nhãn cho toàn bộ payload của khung |
| Ba nhánh thu | A: sau bỏ CP; B: sau FFT; C: sau LS và ZF có điều hòa | Ba biểu diễn của cùng khung, ba mô hình có trọng số độc lập |
| Đồng bộ và tham chiếu | Đồng bộ khung lý tưởng; CFO = 0; một preamble BPSK chung | Biết cấu trúc khung và preamble, chưa biết điều chế payload |
| Kênh truyền | AWGN hoặc Rayleigh đa đường cộng AWGN; PDP đều hoặc mũ | Kênh được giữ cố định trong một khung và sinh lại giữa các khung |
| Cửa sổ quan sát | $L=N_{\mathrm{FFT}}N_{\mathrm{sym}}$; số ký hiệu payload có thể thay đổi | Kích thước bộ phân loại không phụ thuộc $L$; mỗi lô có chiều dài thống nhất |
| Điều kiện CP | Bao phủ hoặc ngắn hơn trễ cực đại của kênh | Có cấu hình đối chứng không ISI và cấu hình khảo sát ISI trên kênh đa đường |


Mô phỏng xét nhiễu cộng, kênh đa đường bất biến trong khung, độ dài quan sát và điều kiện bảo vệ của CP. Các sai lệch đồng bộ, biến thiên kênh theo thời gian trong khung và méo phần cứng RF nằm ngoài phạm vi khảo sát.

### 2.1.2 Sơ đồ khối liên kết OFDM và quan hệ tham số vật lý

Hình 2.1 mô tả chuỗi ánh xạ, phát OFDM, truyền qua kênh và trích xuất tín hiệu tại máy thu. Các phép IFFT/FFT và chèn CP tuân theo nguyên lý liên kết OFDM [4].

![Hình 2.1 Liên kết OFDM và ba vị trí trích xuất tín hiệu nhận dạng.](../figures/Hinh_2_1.png){width=6.25in}


Mỗi khung gồm một preamble và $N_{\mathrm{sym}}$ ký hiệu payload, với $N_{\mathrm{FFT}}=64$ sóng mang con và CP dài $N_{\mathrm{CP}}$ mẫu. Tổng số mẫu phát là $(1+N_{\mathrm{sym}})(N_{\mathrm{FFT}}+N_{\mathrm{CP}})$. Cửa sổ phân loại chỉ giữ phần hữu ích của payload, loại toàn bộ preamble và CP, rồi nối các đoạn theo thứ tự ký hiệu. Độ dài quan sát của ba nhánh là:

$$
L=N_{\mathrm{FFT}}\,N_{\mathrm{sym}}.
\tag{2.1}
$$


Hình 2.2 minh họa cấu trúc G1 với hai ký hiệu payload và $L=128$, đồng thời thể hiện bước đóng gói I/Q trình bày tại Mục 2.2.2.

![Hình 2.2 Cấu trúc khung G1, tách payload và đóng gói tensor hai kênh I/Q.](../figures/Hinh_2_2.png){width=6.25in}


Kênh Rayleigh gồm $N_{\mathrm{tap}}$ vạch trễ tại các chỉ số nguyên từ 0 đến $N_{\mathrm{tap}}-1$. Với kênh giữ cố định trong khung, CP bao phủ toàn bộ bộ nhớ kênh khi:

$$
N_{\mathrm{CP}}\geq N_{\mathrm{tap}}-1.
\tag{2.2}
$$


Điều kiện (2.2) cho phép biểu diễn tích chập tuyến tính qua kênh thành tích chập vòng trên phần hữu ích. Khi CP ngắn hơn trễ cực đại, ký hiệu trước xâm nhập cửa sổ FFT của ký hiệu sau, tạo ISI và ICI. Bộ sinh thực hiện tích chập trên toàn khung để giữ hiệu ứng này. Trên AWGN, đáp ứng kênh là xung đơn vị nên CP ngắn không tạo ISI do đa đường.

Các chòm sao payload có công suất ký hiệu trung bình $\mathbb E\{|X[k]|^2\}=1$; preamble BPSK có mô-đun đơn vị. IFFT/FFT dùng chuẩn trực chuẩn `ortho` để bảo toàn năng lượng. Với SNR danh định $s$ tính bằng dB, nhiễu Gauss phức được sinh theo:

$$
\begin{aligned}
\sigma_w^2&=P_{\mathrm{ref}}\,10^{-s/10},\\
w[n]&=\sqrt{\frac{\sigma_w^2}{2}}\bigl(z_I[n]+jz_Q[n]\bigr),
\quad z_I[n],z_Q[n]\sim\mathcal{N}(0,1).
\end{aligned}
\tag{2.3}
$$


Hai dãy Gauss thực $z_I$ và $z_Q$ độc lập. Luồng dữ liệu động mặc định dùng `snr_reference = received`: $P_{\mathrm{ref}}$ là công suất tín hiệu sau kênh, trước cộng nhiễu, tính trên từng khung. Chế độ `transmit` dùng mức công suất phát tham chiếu đơn vị. Ở chế độ thứ nhất, phương sai nhiễu thay đổi cùng công suất sau fading để giữ SNR đích của khung; ở chế độ thứ hai, fading làm SNR thực thu dao động. Vì vậy, điểm tham chiếu phải thống nhất khi đối chiếu kết quả [6].

Hệ số Rayleigh tại vạch trễ $\ell$ có phân bố Gauss phức trung bình không và công suất kỳ vọng $p_\ell$. PDP đều dùng $p_\ell=1/N_{\mathrm{tap}}$; PDP mũ dùng $p_\ell=\exp(-\ell)/\sum_{q=0}^{N_{\mathrm{tap}}-1}\exp(-q)$. Tổng công suất kỳ vọng của kênh bằng một. Công suất tức thời được phép biến thiên giữa các hiện thực, giữ đặc tính thăng giáng biên độ của fading [7].

### 2.1.3 Đặc điểm tín hiệu tại ba nhánh thu A, B và C

Các nhánh dùng chung khung nguồn theo Mục 2.1.1; điểm khác nhau là mức xử lý DSP trước CNN tại Bảng 2.2. Với nhánh A, chỉ số quan sát chạy theo mẫu thời gian. Với B và C, chỉ số chạy theo sóng mang con trong từng ký hiệu rồi chuyển sang ký hiệu tiếp theo. Các phép biến đổi giữ nguyên số phần tử $L$.

Ở nhánh A, một mẫu là tổng có trọng số của nhiều ký hiệu trên 64 sóng mang con, nên phân bố có xu hướng gần Gauss đối với cả QPSK và QAM. Cấu trúc các vòng chòm sao bị trộn trong phép tổng hợp đa sóng mang. Mạng phải khai thác mô-men bậc cao và tương quan cục bộ thay cho khoảng cách trực tiếp giữa các cụm điểm điều chế. Ưu điểm của vị trí này là lượng xử lý DSP trước nhận dạng thấp.

IFFT là phép biến đổi khả nghịch trên một ký hiệu, vì vậy cấu trúc điều chế vẫn nằm trong quan hệ liên hợp của chuỗi thời gian. Tuy nhiên, một bộ lọc cục bộ chỉ tiếp cận một phần quan hệ đó ở mỗi vị trí. Điều này giải thích sự khác biệt giữa lượng thông tin có trong toàn khung và mức độ thuận lợi để CNN trích xuất thông tin. Tăng chiều dài quan sát cung cấp thêm hiện thực mẫu cho bước gộp thống kê, đồng thời làm tăng chi phí xử lý của nhánh A.

Ở nhánh B, khi CP đủ dài, tín hiệu có dạng $Y_m[k]=H[k]X_m[k]+W_m[k]$. Trên AWGN, điểm thu chỉ chịu nhiễu cộng. Trên Rayleigh chọn lọc tần số, $H[k]$ gây biến thiên biên độ và xoay pha theo $k$. Các điểm thuộc một lớp điều chế bị trải thành nhiều cụm khác nhau theo đáp ứng kênh, trong khi tính tương quan của các sóng mang kề vẫn có thể cung cấp thông tin cho mạng. Với CP thiếu, mô hình trên từng sóng mang còn có thành phần ISI/ICI.

Ở nhánh C, preamble thu được biến đổi FFT và đối chiếu với tham chiếu để ước lượng đáp ứng theo LS. Một ước lượng dùng cho toàn bộ payload của khung. Cân bằng ZF có điều hòa được tính theo:

$$
\begin{aligned}
H_{\mathrm{LS}}[k]&=\frac{Y_{\mathrm{pre}}[k]}{X_{\mathrm{pre}}[k]},\\
\widehat X_m[k]&=\frac{Y_m[k]H_{\mathrm{LS}}^{*}[k]}
{|H_{\mathrm{LS}}[k]|^2+\varepsilon_{\mathrm{ZF}}},
\qquad \varepsilon_{\mathrm{ZF}}=10^{-6}.
\end{aligned}
\tag{2.4}
$$


Tại một sóng mang suy hao sâu, nhiễu và sai số của $H_{\mathrm{LS}}$ có thể tạo các giá trị lớn sau cân bằng. Hệ số $\varepsilon_{\mathrm{ZF}}$ chặn mẫu số tiến về không, còn sai số LS và méo dư vẫn đi vào nhánh C. Cân bằng một hệ số trên mỗi sóng mang xử lý tốt mô hình nhân khi CP đủ; phần nhiễu liên ký hiệu trong cấu hình CP thiếu đòi hỏi mạng học trên phân bố điểm đã bị méo.

Bảng 2.2 Đặc điểm biểu diễn và yêu cầu DSP trước CNN

| Nhánh | Biểu diễn đầu vào | Đặc điểm cần nhận dạng | Xử lý trước CNN |
|:--|:--|:--|:--|
| A | Mẫu thời gian sau bỏ CP | Dạng sóng tổng hợp đa sóng mang; chòm sao không quan sát trực tiếp | Tách khung, lấy payload hữu ích, chuẩn hóa RMS |
| B | Ký hiệu tần số sau FFT | Điểm thu chịu nhiễu và đáp ứng kênh theo tần số | Các bước của A và FFT từng ký hiệu payload |
| C | Ký hiệu tần số sau LS/ZF | Chòm sao đã được bù kênh, còn sai số ước lượng và nhiễu dư | FFT payload và preamble, LS, ZF có điều hòa, chuẩn hóa RMS |


Đáp ứng kênh thật, NMSE, EVM và BER tham chiếu được lưu riêng để chẩn đoán chất lượng mô phỏng. Tensor nhận dạng chỉ chứa I/Q tại vị trí tương ứng; nhãn thật được dùng để tính loss và chỉ số. Cách tổ chức này giữ tách biệt thông tin phục vụ kiểm chứng vật lý với đặc trưng của bộ thu.

### 2.1.4 Quy trình vận hành hai giai đoạn

Trong giai đoạn huấn luyện, bộ sinh tạo các lô khung mới trong RAM/GPU, mạng cập nhật trọng số rồi được chấm định kỳ để lựa chọn mô hình. Một epoch được xác định bằng ngân sách khung sinh mới. Cơ chế nguồn dữ liệu và phân vai được nêu tại Mục 2.2.3; vòng lặp cập nhật và dừng sớm được mô tả ở Mục 2.3.3.

Giai đoạn suy luận nạp trọng số đã chọn và chuyển mạng sang `eval()`, tắt theo dõi gradient. Dropout trở thành ánh xạ đồng nhất; BatchNorm sử dụng thống kê chạy đã lưu [14]. Đầu ra phục vụ hai mục đích: tính các chỉ số phân loại và chọn sơ đồ giải ánh xạ trong bộ thu mù. Việc xử lý đúng miền tín hiệu theo Mục 2.1.3 bảo đảm tensor đầu vào phù hợp với mô hình được nạp.

## 2.2 Thiết kế nguồn dữ liệu động, tiền xử lý I/Q và bộ đánh giá chuẩn

### 2.2.1 Miền sinh dữ liệu huấn luyện động và ba nhóm đánh giá chuẩn

Cấu hình GPU sinh 24.576 khung mỗi epoch với lô logic 256; cấu hình CPU tiết kiệm tài nguyên dùng 6.144 khung với lô 64. Cả hai có 96 lô trong một epoch đầy đủ. Dạng sóng được sử dụng rồi giải phóng, còn trọng số và chỉ số tổng hợp được lưu để theo dõi quá trình học.

Trong mỗi lô, $N_{\mathrm{sym}}$ được chọn từ $\{2,4,6,8,12,16\}$, cho $L\in\{128,256,384,512,768,1024\}$. CP được chọn từ $\{4,8,12,16\}$, số tia là số nguyên từ 2 đến 12 và PDP lấy dạng đều hoặc mũ. Một lô có cùng chiều dài và cấu hình vật lý để ghép thành tensor, còn hiện thực tín hiệu, nhãn và SNR thay đổi theo khung.

SNR được lấy trên khoảng liên tục $[-10,22]$ dB. Chế độ `mixed` phân nửa lô chẵn cho AWGN, nửa còn lại cho Rayleigh rồi xáo trộn vị trí. Nhãn được phân bổ tuần hoàn và hoán vị trong lô; ngân sách mỗi epoch là bội ba nên tổng số khung của các lớp cân bằng. Miền CP và số tia được lấy mẫu độc lập để bao gồm cả trường hợp được bảo vệ và trường hợp có ISI.

Ba nhóm đánh giá chuẩn ở Bảng 2.3 là G1, G2, G3, tương ứng với các định danh TH1, TH2, TH5 trong chương trình. Mỗi nhóm dùng ba lớp điều chế, hai kênh AWGN/Rayleigh và 16 mức SNR từ $-10$ đến $20$ dB, bước 2 dB. PDP được luân phiên giữa các ô SNR; mỗi ô kênh/SNR có một dạng PDP xác định.

Bảng 2.3 Cấu hình ba nhóm đánh giá chuẩn

| Nhóm và định danh | $N_{\mathrm{sym}}$ | $N_{\mathrm{CP}}$ | $N_{\mathrm{tap}}$ | $L$ | Vai trò khảo sát |
|:--|--:|--:|--:|--:|:--|
| G1 / TH1 | 2 | 16 | 8 | 128 | Cửa sổ ngắn; không ISI do đa đường khi CP bao phủ 7 mẫu trễ |
| G2 / TH2 | 8 | 16 | 8 | 512 | Cửa sổ dài; giữ CP và số tia như G1 |
| G3 / TH5 | 4 | 4 | 10 | 256 | CP ngắn hơn trễ cực đại 9 mẫu; có ISI trên kênh Rayleigh |


Ở ngân sách chuẩn, một nhóm gồm $3\times2\times16\times20=1.920$ khung, tức 20 khung cho mỗi tổ hợp lớp, kênh và SNR. Bộ xác thực có tổng 5.760 khung và bộ kiểm thử cũng có 5.760 khung. Việc ghép cặp các biểu diễn tuân theo Mục 2.1.3, vì vậy các số lượng trên tính theo khung vật lý.

Miền huấn luyện rộng tạo các tổ hợp vật lý mới qua từng lô, còn các nhóm chuẩn giữ những điểm khảo sát ổn định. Hai cách lấy dữ liệu có vai trò bổ sung: gradient được cập nhật từ phân bố điều kiện đã chọn, còn sự tiến bộ được theo dõi tại các cấu hình có thể đối chiếu giữa các epoch. Với ngân sách hữu hạn, tần suất xuất hiện từng tổ hợp vật lý phụ thuộc quá trình lấy mẫu; sự cân bằng nhãn của epoch được phân biệt với sự cân bằng mọi tổ hợp tham số.

G1 và G2 giữ CP cùng số tia, thay số ký hiệu payload từ 2 lên 8 để khảo sát độ dài quan sát. G3 khác G2 đồng thời ở $L$, CP và số tia, nên chênh lệch giữa hai nhóm không thể quy riêng cho ISI. Khi cần tách tác động của CP, phép kiểm thử bổ sung phải giữ nguyên $L$, số tia, PDP, kênh và SNR. Trong G3, ISI do CP thiếu xuất hiện ở phần Rayleigh; AWGN là đối chứng không đa đường.

### 2.2.2 Biểu diễn tensor hai kênh I/Q và chuẩn hóa năng lượng RMS

Gọi $u[l]$ là chuỗi phức dài $L$ của một nhánh. Biến thiên fading và các đỉnh sau cân bằng làm năng lượng cửa sổ thay đổi, có thể khiến mạng dựa quá nhiều vào thang biên độ. Hệ số RMS được tính từ toàn bộ cửa sổ và áp dụng chung cho phần thực, phần ảo:

$$
P_u=\frac{1}{L}\sum_{l=0}^{L-1}|u[l]|^2,
\qquad v[l]=\frac{u[l]}{\sqrt{P_u+\varepsilon_{\mathrm{norm}}}},
\qquad \varepsilon_{\mathrm{norm}}=10^{-12}.
\tag{2.5}
$$


Phép chia cho một số thực dương giữ góc pha và tỷ số biên độ giữa các điểm trong cùng cửa sổ, bảo toàn quan hệ giữa các vòng QAM. Công suất đầu ra bằng $P_u/(P_u+\varepsilon_{\mathrm{norm}})$, xấp xỉ một khi tín hiệu lớn hơn nhiều so với hằng số ổn định số. Hằng số $\varepsilon_{\mathrm{norm}}$ duy trì phép tính hữu hạn với cửa sổ có năng lượng rất nhỏ.

Chuẩn hóa cả cửa sổ chủ động loại bỏ mức công suất tuyệt đối để hạn chế việc nhận dạng dựa vào độ lợi thu. Với QAM, quan hệ giữa các điểm thuộc các vòng biên độ vẫn được giữ dưới cùng phép co giãn. Nếu chuẩn hóa riêng từng điểm, các vòng này sẽ bị đưa về cùng mô-đun; nếu dùng hệ số khác nhau cho I và Q, hình học chòm sao sẽ bị kéo theo hai trục. Do đó, một hệ số chung là lựa chọn phù hợp với đặc trưng cần giữ trong bài toán.

Chuỗi $v[l]$ được chuyển thành tensor `float32`, hàng 0 là thành phần I và hàng 1 là thành phần Q:

$$
T=\begin{bmatrix}
\operatorname{Re}v[0]&\operatorname{Re}v[1]&\cdots&\operatorname{Re}v[L-1]\\
\operatorname{Im}v[0]&\operatorname{Im}v[1]&\cdots&\operatorname{Im}v[L-1]
\end{bmatrix}\in\mathbb{R}^{2\times L}.
\tag{2.6}
$$


Một khung có kích thước $(2,L)$; một lô có kích thước $(B,2,L)$ như Hình 2.2. Thang RMS được xác định riêng cho cửa sổ đang xét, không cần ước lượng thống kê trên toàn bộ kho dữ liệu [16]. Với dữ liệu đã chuẩn hóa, tensor được sử dụng trực tiếp; với chuỗi phức thô, phép tính (2.5) được áp dụng một lần trước khi vào mạng.

### 2.2.3 Nguyên tắc tách biệt dữ liệu và kiểm soát tính hợp lệ

Train, validation và test có các hạt giống gốc cùng không gian sinh riêng. Khóa sinh kết hợp vai trò, hạt giống, chỉ số epoch hoặc nhóm và chỉ số lô hoặc ô điều kiện. Do đó, thay đổi ngân sách huấn luyện không tiêu thụ luồng của hai bộ đánh giá. Với cùng môi trường và cùng tọa độ luồng, cấu hình đã lưu cho phép tái tạo dữ liệu.

Bộ xác thực được giữ cố định để chọn `best.pt` và kiểm tra dừng sớm. Bộ kiểm thử có cùng cơ cấu nhóm nhưng dùng các hiện thực tín hiệu độc lập để báo cáo kết quả. Khi một cấu hình được điều chỉnh nhiều lần theo điểm test tùy chỉnh, kết luận cuối cùng cần dựa trên một bộ kiểm thử khác chưa tham gia điều chỉnh. Mã khung được tách theo vai trò, còn quan hệ giữa các biểu diễn tuân theo Mục 2.1.3.

Kiểm tra đầu vào gồm kích thước tensor, kiểu số thực, tính hữu hạn, miền nhãn và công suất sau RMS. Thứ tự QPSK, 16QAM, 64QAM phải thống nhất ở bộ sinh, mô hình, các cột xác suất và ma trận nhầm lẫn. Với nguồn có mã khung hoặc mã nguồn hiện thực, các mẫu chung nguồn phải được giữ trong cùng tập. Ngân sách học của các nhánh được đối chiếu bằng tổng số khung và chỉ số epoch đã hoàn tất.

Giao thức xác thực có định danh SHA-256 `benchmark_fingerprint`, bao gồm nguồn xác thực, số mẫu, phiên bản bộ sinh, điểm tham chiếu SNR, lưới SNR và cấu hình ba nhóm. Thông tin kiểm thử được lưu trong bản mô tả giao thức để đối chiếu khi chấm. Trong huấn luyện nối tiếp, nguồn và ngân sách validation/test được khóa cùng giao thức; thay đổi chúng yêu cầu thiết lập một thực nghiệm mới. Cách lưu này giữ cơ sở so sánh kỷ lục nhất quán giữa các phiên.

## 2.3 Thiết kế mạng CNN, quy trình huấn luyện và đánh giá mô hình

### 2.3.1 Môi trường thực nghiệm và tổ chức các phân hệ

Hệ thống được triển khai trên Windows 11, Python 3.12.10, PyTorch 2.11.0+cu128, NumPy 2.5.4 và scikit-learn 1.9.1. Máy thực nghiệm có CPU AMD Ryzen 5 5600H, RAM lắp đặt 16 GB và GPU NVIDIA GeForce RTX 3050 Laptop sử dụng CUDA 12.8. Bảng 2.4 nêu vai trò của các thành phần.

Bảng 2.4 Môi trường tính toán và tổ chức các phân hệ

| Thành phần | Công cụ hoặc cấu hình | Chức năng trong hệ thống |
|:--|:--|:--|
| Nền tảng | Windows 11; Python 3.12.10; CPU Ryzen 5 5600H; RAM 16 GB | Điều phối mô phỏng, lưu cấu hình, tiền xử lý và thực thi trên CPU |
| Tính toán GPU | RTX 3050 Laptop; PyTorch 2.11.0+cu128; CUDA 12.8 | Sinh lô OFDM bằng tensor, huấn luyện AMP và suy luận CNN |
| Mô phỏng vật lý | `ofdm/`, NumPy 2.5.4; bộ sinh vector hóa `Cnn/dynamic_ofdm.py` | Tạo payload, preamble, CP, kênh, nhiễu và ba biểu diễn thu đồng bộ |
| Mô hình học sâu | `Cnn/`, PyTorch, scikit-learn 1.9.1 | SE-ResCNN1D, luồng dữ liệu, huấn luyện, chọn trọng số và đánh giá |
| Điều phối và dữ liệu | FastAPI, SQLite, các dịch vụ backend | Quản lý tác vụ, trạng thái trọng số, kho `.npz` và kết quả kiểm thử |
| Giao diện thực nghiệm | React, TypeScript, Vite, Plotly | Thiết lập tham số, theo dõi hội tụ, xem kích hoạt mạng và đối chiếu kết quả |


Phân hệ mô phỏng thực hiện các phép DSP và sinh lô tensor trên thiết bị được chọn. Phân hệ học sâu tổ chức kiến trúc, cập nhật và chấm mô hình. Backend lưu cấu hình, trạng thái trọng số và kết quả; giao diện hỗ trợ thiết lập thực nghiệm cùng quan sát tín hiệu, kích hoạt mạng. Một điểm kiểm tra kích hoạt có thể gộp nhiều toán tử, nên số điểm quan sát được phân biệt với số tầng thực tế của mạng.

### 2.3.2 Kiến trúc mạng SE-ResCNN1D không phụ thuộc độ dài L

SE-ResCNN1D gồm phép tạo sáu kênh đặc trưng, Stem, ba khối phần dư có chú ý kênh, gộp bốn mô-men và bộ phân loại. Hình 2.3 biểu diễn luồng tổng thể cùng cấu trúc bên trong một khối SE-Res; Bảng 2.5 tổng hợp kích thước và số tham số. Việc bố trí mô hình theo nhánh tuân theo Mục 2.1.3.

![Hình 2.3 Kiến trúc SE-ResCNN1D và cấu trúc tích chập đa tỷ lệ, SE, residual trong một khối.](../figures/Hinh_2_3.png){width=6.25in}



Bảng 2.5 Cấu trúc SE-ResCNN1D và số tham số học theo khối

| Khối xử lý | Cấu hình chính | Kích thước đầu ra | Tham số |
|:--|:--|:--|--:|
| Đầu vào và đặc trưng I/Q | Hai kênh I/Q mở rộng thành sáu kênh bằng phép tính xác định | $(B,6,L)$ | 0 |
| Stem | Conv1d $6\to128$, $k=1$; GroupNorm 8 nhóm; GELU | $(B,128,L)$ | 1.152 |
| SE-Res 1 | $128\to128$; tích chập đa tỷ lệ và SE | $(B,128,L)$ | 54.064 |
| SE-Res 2 | $128\to192$; tích chập đa tỷ lệ và SE | $(B,192,L)$ | 118.152 |
| SE-Res 3 | $192\to256$; tích chập đa tỷ lệ và SE | $(B,256,L)$ | 227.168 |
| Gộp bốn mô-men, Flatten | Gộp theo $L$, bốn giá trị cho mỗi kênh trong 256 kênh | $(B,1024)$ | 0 |
| BatchNorm | 1.024 thành phần; momentum 0,05 | $(B,1024)$ | 2.048 |
| Tầng ẩn | Linear $1024\to128$; LayerNorm; GELU; Dropout 0,3 | $(B,128)$ | 131.456 |
| Tầng đầu ra | Linear $128\to3$ | $(B,3)$ | 387 |
| Tổng cộng | Không phụ thuộc chiều dài $L$ | $(B,3)$ | 534.427 |


Mỗi mạng có 534.427 tham số học. Các tầng tích chập giữ chiều dài $L$; sau phép gộp, đầu vào bộ phân loại có 1.024 thành phần cố định. Đặc điểm này cho phép sử dụng cùng cấu trúc với các lô có độ dài khác nhau, trong khi chi phí tính toán và bộ nhớ kích hoạt vẫn tăng theo $L$.

Đối với nhánh C, các sóng mang suy hao sâu có thể tạo gai biên độ sau ZF như phân tích tại Mục 2.1.3. RMS toàn cửa sổ khi đó bị ảnh hưởng bởi số ít điểm lớn, làm phần còn lại bị nén về gần gốc. Mạng bổ sung các đặc trưng dùng thang tỷ lệ tính từ biên độ đã cắt ngưỡng để hạn chế hiện tượng này. Với $I_l,Q_l$ là hai thành phần đầu vào, thang tỷ lệ được tính theo:

$$
\begin{aligned}
r_l&=\sqrt{I_l^2+Q_l^2+10^{-8}},\qquad
\bar r=\frac1L\sum_l r_l+10^{-6},\\
r_l^{\mathrm{clip}}&=\min(r_l,2{,}5\bar r),\qquad
a=\sqrt{\frac1L\sum_l(r_l^{\mathrm{clip}})^2+10^{-6}}.
\end{aligned}
\tag{2.7}
$$


Ngưỡng $2{,}5\bar r$ giữ phần biên độ phổ biến khi tính $a$, còn các điểm lớn hơn ngưỡng chỉ đóng góp ở mức đã chặn. Từ đó, sáu kênh đầu vào được xác định bằng:

$$
\begin{aligned}
I_l^{\mathrm{rob}}&=\operatorname{clip}(I_l/a,-4,4),\quad
Q_l^{\mathrm{rob}}=\operatorname{clip}(Q_l/a,-4,4),\\
r_l^{\mathrm{rob}}&=\operatorname{clip}(r_l/a,0,4),\quad
p_l^{\mathrm{rob}}=(r_l^{\mathrm{rob}})^2-1,\\
F_l&=[I_l,Q_l,I_l^{\mathrm{rob}},Q_l^{\mathrm{rob}},r_l^{\mathrm{rob}},p_l^{\mathrm{rob}}]^{\mathsf T}.
\end{aligned}
\tag{2.8}
$$


Hai kênh I/Q gốc giữ thông tin biên độ và pha đầy đủ; $I_{\mathrm{rob}},Q_{\mathrm{rob}}$ cung cấp biểu diễn đã chặn đỉnh; $r_{\mathrm{rob}},p_{\mathrm{rob}}$ đưa cấu trúc biên độ và công suất đến các bộ lọc. Việc kết hợp này cho phép mạng học từ cả tọa độ điểm và phân bố năng lượng, đồng thời giảm ảnh hưởng của vài ngoại lai đến các đặc trưng bổ sung. Phép biến đổi có 0 tham số học và được áp dụng thống nhất cho các nhánh.

Stem dùng Conv1d $6\to128$, $k=1$, GroupNorm 8 nhóm và GELU. Conv1d có 896 tham số, GroupNorm có 256 tham số tỷ lệ/dịch, tổng là 1.152. Phép tích chập tại từng vị trí kết hợp sáu đặc trưng trước khi các khối tiếp theo trích xuất quan hệ lân cận.

GroupNorm tính trung bình và phương sai trong từng nhóm kênh của mỗi khung, đồng thời theo chiều quan sát. Thống kê được tính lại từ đầu vào ở cả lúc học và suy luận.[^gn] Với $L$ thay đổi giữa các lô và các lô con có thể nhỏ, cách chuẩn hóa này không cần tích lũy một trung bình chạy chung cho các bản đồ đặc trưng có độ dài khác nhau. Hệ số tỷ lệ và dịch học được vẫn giữ khả năng điều chỉnh mức kích hoạt của từng kênh.

Thống kê của một nhóm được tính trên các kênh thuộc nhóm và các vị trí của cùng khung. Vì vậy, kích thước lô ít ảnh hưởng trực tiếp đến phép ước lượng hơn khi lấy thống kê chung giữa nhiều khung. Trong mạng này, số nhóm được chọn theo số kênh tại từng tầng, còn chiều dài được phép thay đổi. Cách bố trí giữ nhất quán quy tắc chuẩn hóa khi chuyển từ lô cửa sổ ngắn sang lô cửa sổ dài, đặc biệt trong quá trình chia lô để giới hạn VRAM.

Trong mỗi `SEResBlock1D`, ba đường song song có $(k,d)$ bằng $(1,1)$, $(5,1)$ và $(3,8)$; mỗi đường tạo $C_{\mathrm{out}}/4$ kênh. Bước trượt một và đệm đối xứng giữ chiều dài $L$. Đường $k=1$ kết hợp đặc trưng tại cùng tọa độ; trên B/C đó là thông tin điểm chòm sao. Đường $k=5$ khai thác tương quan các sóng mang kề hoặc mẫu thời gian kề. Đường $k=3,d=8$ lấy các vị trí cách xa hơn, có phạm vi cục bộ 17 điểm để kết hợp quan hệ trên khoảng rộng.

Ba thang quan sát bổ sung cho nhau: cửa sổ nhỏ giữ chi tiết tại từng điểm, còn cửa sổ rộng hơn biểu diễn biến thiên của đáp ứng kênh và méo dọc chuỗi. Trên A, trục đó là thời gian; trên B/C, các sóng mang của các ký hiệu được nối liên tiếp. Các cửa sổ đi qua ranh giới ký hiệu vì vậy có thể kết hợp hai đoạn payload.

Đường giãn cách chỉ có ba vị trí lấy mẫu của nhân nhưng bao phủ 17 vị trí đầu vào, giúp mở rộng phạm vi mà vẫn giữ số trọng số của nhân nhỏ. Các vị trí xen giữa được quan sát bởi đường nhân 5 và qua những khối đứng trước. Ghép các đường song song vì thế kết hợp độ phủ rộng với chi tiết liên tiếp. Gọi $\mathcal C_{k,d}$ là một đường tích chập, $\phi$ là GELU và GN là GroupNorm, khối được viết:

$$
\begin{aligned}
V&=\operatorname{Concat}_{C}\{\mathcal C_{1,1}(U),\mathcal C_{5,1}(U),\mathcal C_{3,8}(U)\},\\
Z&=\operatorname{GN}_2\!\left(\mathcal C_{1,1}^{\mathrm{merge}}
\bigl(\phi(\operatorname{GN}_1(V))\bigr)\right),\\
U_{\mathrm{out}}&=\phi\!\left(\mathcal S(U)+\operatorname{SE}(Z)\right).
\end{aligned}
\tag{2.9}
$$


Sau Concat, GroupNorm và GELU, phép Conv1d $1\times1$ hợp nhất các kênh về $C_{\mathrm{out}}$. GroupNorm tiếp theo điều chỉnh thang đầu ra trước SE. Số nhóm là ước lớn nhất của số kênh trong $\{8,4,2,1\}$. Đường tắt $\mathcal S$ dùng ánh xạ đồng nhất khi số kênh không đổi, hoặc Conv1d $1\times1$ khi cần đổi số kênh; nhờ đó tensor luôn tương thích cho phép cộng phần dư.

SE dùng trung bình dọc chiều dài để tạo mô tả toàn khung rồi tính hệ số trọng số của từng kênh theo nguyên lý Squeeze-and-Excitation.[^se] Phép tính là:

$$
\begin{aligned}
q_c&=\frac1L\sum_l Z_{c,l},\qquad
\boldsymbol\alpha=\operatorname{Sigmoid}\!\left(W_2\phi(W_1\boldsymbol q+b_1)+b_2\right),\\
[\operatorname{SE}(Z)]_{c,l}&=\alpha_c Z_{c,l},\qquad
C_{\mathrm{hidden}}=\max(1,\lfloor C/8\rfloor).
\end{aligned}
\tag{2.10}
$$


Hai tầng tuyến tính dùng tỷ lệ nén 8, GELU và Sigmoid. Trọng số $\alpha_c$ thay đổi theo khung và nhân vào toàn bộ chiều dài của kênh. Nhờ đó, các đặc trưng từ nhiều thang quan sát có thể được tái cân bằng theo điều kiện tín hiệu, trước khi cộng đường tắt và kích hoạt GELU. Sau ba khối SE-Res, tensor có kích thước $(B,256,L)$.

SE lấy thông tin toàn khung nhưng áp dụng một hệ số cho toàn bộ vị trí của mỗi kênh, nên vẫn giữ thứ tự của bản đồ đặc trưng. Đường residual chuyển tiếp trạng thái đầu vào, còn nhánh tích chập và SE học phần bổ sung vào trạng thái đó. Khi số kênh tăng, phép chiếu trên đường tắt giữ kích thước phù hợp cho cộng. Sự kết hợp giữa đường tắt và tái trọng số giúp khối điều chỉnh mức đóng góp của đặc trưng mà vẫn duy trì đường truyền tín hiệu trực tiếp.

`QuadMomentPool1d` rút chiều $L$ bằng bốn thống kê trên từng kênh. Gọi $h_c[l]$ là một kênh đặc trưng, trung bình và độ lệch chuẩn có điều hòa được tính bằng:

$$
\mu_c=\frac1L\sum_l h_c[l],\qquad
d_c[l]=h_c[l]-\mu_c,\qquad
\sigma_c=\sqrt{\frac1L\sum_l d_c[l]^2+\delta},\quad \delta=10^{-6}.
\tag{2.11}
$$


Phương sai dùng trung bình trên $L$. Thành phần thứ ba giữ dấu của mô-men trung tâm bậc ba và lấy căn bậc ba để đưa về thang biên độ:

$$
m_{3,c}=\frac1L\sum_l d_c[l]^3,\qquad
t_{3,c}=\operatorname{sgn}(m_{3,c})
\left[(|m_{3,c}|+\delta)^{1/3}-0{,}01\right].
\tag{2.12}
$$


Hằng số $0{,}01=\delta^{1/3}$ hiệu chỉnh giá trị tại gốc. Thành phần thứ tư là căn bậc bốn của mô-men chuẩn hóa đã kẹp biên:

$$
t_{4,c}=\left\{\frac1L\sum_l
\left[\operatorname{clip}\!\left(\frac{d_c[l]}{\sigma_c},-30,30\right)\right]^4
+\delta\right\}^{1/4}.
\tag{2.13}
$$


Bốn thành phần mô tả vị trí trung bình, độ phân tán, bất đối xứng có dấu và mức tập trung/đuôi của phân bố đặc trưng học. Việc giữ nhiều mô-men giúp bộ phân loại tiếp cận các khác biệt hình dạng mà chỉ lấy trung bình sẽ bỏ qua. Các phép căn và kẹp giới hạn thang số khi tính lũy thừa; trên CUDA, khối gộp tắt autocast và chuyển FP16/BF16 sang FP32. Kết quả ghép bốn vector của 256 kênh thành 1.024 thành phần, với 0 tham số học.

Khi $L$ tăng, mỗi mô-men được tính từ nhiều điểm hơn, nhưng mức ổn định còn phụ thuộc tương quan giữa các điểm sau tích chập. Các mô-men bậc cao nhạy với đỉnh lớn hơn trung bình, nên bước kẹp và tính ở FP32 hỗ trợ cả biểu diễn lẫn ổn định số. Sau gộp, các độ dài đều được đưa về cùng không gian đặc trưng, tạo vị trí thích hợp để chuẩn hóa giữa các khung trước tầng quyết định.

Sau gộp, BatchNorm1d chuẩn hóa riêng từng chiều của vector 1.024 phần tử trên lô, rồi học hệ số tỷ lệ và dịch; thống kê chạy được dùng khi suy luận.[^bn] Khác với GroupNorm ở phần tích chập, ở đây kích thước vector đã cố định với mọi $L$. Các mô-men, nhất là độ lệch chuẩn và thành phần bậc bốn, có thể mang mức nền dương lớn so với chênh lệch giữa các khung. Việc trừ trung bình và cân bằng phương sai giúp tầng Linear nhận rõ hơn phần biến thiên quanh nền đó.

Thiết kế này xử lý độ lệch mức nền của đặc trưng trước bộ phân loại. Khi chênh lệch tín hiệu giữa các lớp yếu, thành phần nền có thể làm logits cùng nghiêng về một lớp. Trên bộ ba lớp cân bằng, nếu mọi khung đều được gán vào một lớp thì Precision của lớp đó bằng $1/3$, Recall bằng 1, F1 bằng $1/2$; F1 hai lớp còn lại bằng 0, nên Macro-F1 bằng $1/6\approx16{,}7\%$ và Accuracy bằng $1/3\approx33{,}3\%$. Đây là mốc chẩn đoán sụp lớp; tác dụng của cơ chế chuẩn hóa được theo dõi cùng tỷ lệ dự đoán và ma trận nhầm lẫn.

BatchNorm dùng momentum 0,05 và có 2.048 tham số học. Vector tiếp tục qua Linear $1024\to128$, LayerNorm, GELU và Dropout 0,3; tầng ẩn có 131.456 tham số. Linear cuối $128\to3$ có 387 tham số, tạo ba logits $a_k$. Xác suất và nhãn suy luận là:

$$
p_k=\frac{\exp(a_k)}{\sum_{q=0}^{2}\exp(a_q)},\qquad
\widehat y=\underset{k\in\{0,1,2\}}{\operatorname{arg\,max}}\;p_k.
\tag{2.14}
$$


Trong huấn luyện, CrossEntropyLoss nhận trực tiếp logits và nhãn để tính LogSoftmax theo cách ổn định số [15]. Dropout hoạt động trong lúc học và được tắt theo chế độ suy luận đã nêu tại Mục 2.1.4.

### 2.3.3 Quy trình huấn luyện động và lựa chọn trọng số theo trường hợp yếu nhất

Các mô hình bắt đầu từ cùng trạng thái khởi tạo để giảm khác biệt do điểm xuất phát khi so sánh các biểu diễn tại Mục 2.1.3. Luồng dữ liệu động được tối ưu bằng AdamW với tốc độ học khởi đầu 0,001. Thành phần suy giảm trọng số được tách khỏi bước cập nhật thích nghi và lưu trong cấu hình.[^adamw] Hàm mất mát huấn luyện dùng làm trơn nhãn với $\alpha=0{,}05$:

$$
q_{i,k}=(1-\alpha)\,\mathbf1_{\{k=y_i\}}+\frac{\alpha}{3},\qquad
\mathcal L_{\mathrm{train}}=-\frac1B\sum_{i=1}^{B}\sum_{k=0}^{2}q_{i,k}\log p_{i,k}.
\tag{2.15}
$$


Làm trơn nhãn phân bổ một phần khối lượng mục tiêu cho các lớp còn lại, giảm mức thúc ép logits phải dồn hoàn toàn vào nhãn thật. Xác thực dùng CrossEntropyLoss với nhãn cứng. Vì hai mục tiêu khác nhau, diễn biến loss được xem cùng Accuracy và Macro-F1 để đánh giá hội tụ.

`CosineAnnealingLR` giảm tốc độ học theo từng phiên, từ $\eta_0$ đến $\eta_{\min}=0{,}01\eta_0$. Với $\eta_0=0{,}001$, mức tối thiểu là $10^{-5}$; lịch cho phiên gồm $T$ epoch có dạng:[^cosine]

$$
\eta_t=\eta_{\min}+\frac{\eta_0-\eta_{\min}}{2}
\left[1+\cos\left(\frac{\pi t}{T}\right)\right],\qquad 0\leq t\leq T.
\tag{2.16}
$$


Trên CUDA, AMP dùng autocast FP16 và GradScaler. Lô logic 256 được chia thành các lô con tối đa 128 khung; loss mỗi lô con được nhân theo tỷ lệ số mẫu trước khi tích lũy gradient cho một bước AdamW. BatchNorm tính thống kê trên từng lô con. Sau khi bỏ thang gradient, chuẩn được cắt tại `max_norm = 1,0`; loss hữu hạn được kiểm tra trước lan truyền ngược. CPU kiểm tra gradient NaN/Inf, còn GradScaler điều khiển bỏ qua bước cập nhật có gradient không hữu hạn trên CUDA.

Cấu hình khảo sát có thể đặt 50 epoch mỗi phiên, `patience = 8` và `min_delta = 10^{-4}`. Giao diện RAM khởi tạo ở 40 epoch, patience 12; các giá trị được đặt lại khi chạy cấu hình khảo sát. Số epoch của phiên được phân biệt với tổng số epoch đã học của bộ trọng số. Hình 2.4 nêu vòng lặp và hai quyết định điều khiển.

![Hình 2.4 Vòng lặp huấn luyện động, chọn trọng số và dừng sớm.](../figures/Hinh_2_4.png){width=5.5in}


Cuối mỗi epoch, mô hình được chấm trên các nhóm xác thực theo giao thức ở Mục 2.2.3. Gọi $f_{e,g}$ là Macro-F1 tại epoch $e$ của nhóm $g$, cặp điểm xếp hạng là:

$$
R_e=\left(\min_{g\in\{1,2,3\}}f_{e,g},\;
\frac13\sum_{g=1}^{3}f_{e,g}\right),\qquad
e^{*}=\underset{e}{\operatorname{arg\,max}}\;R_e.
\tag{2.17}
$$


So sánh ưu tiên thành phần thấp nhất; chỉ khi thành phần đó bằng nhau mới xét giá trị trung bình. Cách chọn này buộc một mức tăng ở nhóm thuận lợi phải được xem cùng điểm của nhóm yếu nhất. `best.pt` được thay khi cặp điểm tăng; trường hợp bằng điểm giữ trọng số đang có.

Cặp điểm $R_e$ tham gia bước lựa chọn sau epoch, còn gradient của mạng vẫn được tính từ hàm mất mát (2.15) trên các lô dữ liệu động. Như vậy, phân bố lấy mẫu quyết định điều kiện mà mô hình học, trong khi quy tắc max-min quyết định trạng thái nào được giữ để đánh giá. Khi phân tích đường cong huấn luyện, cần xem cả mức cải thiện theo loss và điểm từng nhóm để giải thích vì sao một epoch có loss thấp hơn vẫn có thể chưa vượt kỷ lục.

Dừng sớm dùng bộ đếm riêng. Bộ đếm được đặt lại nếu điểm thấp nhất tăng vượt `min_delta`, hoặc điểm trung bình tăng vượt ngưỡng khi điểm thấp nhất không giảm. Sau số epoch chờ bằng patience mà không đạt điều kiện đó, phiên kết thúc. Nhờ tách hai quy tắc, một cải thiện nhỏ vẫn được lưu dù chưa đủ lớn để khởi động lại thời gian chờ.

Trạng thái mới nhất, optimizer, tổng epoch và số khung được lưu trong `latest.pt` để tự động học tiếp đúng nhánh trên các khung mới. Kỷ lục `best.pt` được bảo toàn qua các phiên theo cùng giao thức xác thực. Cấu hình và lịch sử đi kèm trọng số giữ khả năng đối chiếu, tái lập thực nghiệm.

### 2.3.4 Đánh giá ma trận 3×3, kiểm thử cấu hình tùy ý và đối chiếu bộ thu

Mỗi mô hình được chấm lần lượt trên G1, G2 và G3, tạo chín tổ hợp ở Bảng 2.6. Các ô trên cùng hàng dùng một bộ trọng số cố định; các ô trên cùng cột dùng các biểu diễn của một nguồn khung theo Mục 2.1.3. Vai trò bộ kiểm thử tuân theo Mục 2.2.3.

Bảng 2.6 Ma trận kiểm thử ba mô hình trên ba nhóm độc lập

| Trọng số cố định | G1 / TH1: $L=128$ | G2 / TH2: $L=512$ | G3 / TH5: $L=256$ |
|:--|:--|:--|:--|
| CNN A | Biểu diễn A của G1 | Biểu diễn A của G2 | Biểu diễn A của G3 |
| CNN B | Biểu diễn B của G1 | Biểu diễn B của G2 | Biểu diễn B của G3 |
| CNN C | Biểu diễn C của G1 | Biểu diễn C của G2 | Biểu diễn C của G3 |


Với $N$ khung, Accuracy được tính theo:

$$
\operatorname{Accuracy}=\frac{1}{N}\sum_{i=1}^{N}\mathbf1_{\{\widehat y_i=y_i\}}.
\tag{2.18}
$$


Ma trận nhầm lẫn đặt nhãn thật theo hàng, nhãn dự đoán theo cột. Từ $TP_c$, $FP_c$ và $FN_c$ của lớp $c$, các chỉ số là:

$$
\begin{aligned}
\operatorname{Precision}_c&=\frac{TP_c}{TP_c+FP_c},\qquad
\operatorname{Recall}_c=\frac{TP_c}{TP_c+FN_c},\\
F1_c&=\frac{2\operatorname{Precision}_c\operatorname{Recall}_c}
{\operatorname{Precision}_c+\operatorname{Recall}_c}.
\end{aligned}
\tag{2.19}
$$


Macro-F1 lấy trung bình không trọng số trên ba lớp:

$$
\operatorname{Macro\!\text{-}\!F1}=\frac13\sum_{c=0}^{2}F1_c.
\tag{2.20}
$$


Các trường hợp mẫu số bằng 0 được gán giá trị chỉ số 0 [17]. Kết quả được tổng hợp chung và tách theo AWGN/Rayleigh, mức SNR. Ma trận phần trăm chuẩn hóa theo hàng thể hiện phân bố dự đoán của từng lớp thật, còn ma trận số đếm giữ thông tin về số mẫu. Đường Accuracy theo SNR dùng cùng nguồn dữ liệu giữa các nhánh; đường cao nhất tại mỗi SNR là đường bao của các điểm A/B/C. Mốc dự đoán ngẫu nhiên đều trên ba lớp là $1/3$, tương ứng khoảng 33,3%.

Hình 2.5 thể hiện cách sử dụng đầu ra để đánh giá phân loại và chọn giải ánh xạ trong bộ thu mù. Trọng số được giữ ở chế độ suy luận của Mục 2.1.4.

![Hình 2.5 Luồng đánh giá phân loại và đối chiếu BER của bộ thu mù tích hợp CNN.](../figures/Hinh_2_5.png){width=6.25in}


Bộ thu tham chiếu giải ánh xạ tín hiệu C theo loại điều chế đã biết. Bộ thu mù dùng nhãn dự đoán để chọn bộ giải ánh xạ trên cùng tín hiệu C. Khi còn chuỗi bit phát gốc và hai chuỗi có cùng độ dài, BER được tính theo:

$$
\operatorname{BER}=\frac{1}{N_b}\sum_{n=1}^{N_b}
\mathbf1_{\{\widehat b_n\ne b_n\}}.
\tag{2.21}
$$


Chọn sai bậc điều chế có thể làm thay đổi số bit trên mỗi ký hiệu; khi hai chuỗi khác độ dài, kết quả được ghi là không so được BER. Nhãn đúng vẫn có thể đi kèm lỗi bit do nhiễu, sai số LS và méo dư. Vì vậy, chỉ số phân loại mô tả quyết định điều chế, còn BER phản ánh thêm chất lượng khôi phục dữ liệu sau cân bằng và giải ánh xạ.

Chi phí tính toán được đo theo hai phạm vi có chạy làm nóng và lặp nhiều lần. Thời gian CNN chỉ tính lan truyền thẳng. Độ trễ toàn nhánh tính từ khung thu đã đồng bộ đến nhãn quyết định, gồm các bước DSP tương ứng tại Bảng 2.2, RMS, chuyển tensor khi có và suy luận. Trên GPU, CUDA được đồng bộ trước và sau khoảng đo. Kích thước lô, $L$, thiết bị và số lần lặp được ghi cùng kết quả để phân tích đánh đổi độ chính xác, độ trễ ở Chương 3.

Màn hình Sinh dữ liệu Test hỗ trợ cấu hình tùy ý trong miền bộ sinh, gồm các độ dài ngoài tập lựa chọn huấn luyện như $L=640$, hoặc chấm tệp `.npz` đã lưu trên split `test` hay `all`. Tệp được đọc trực tiếp sau kiểm tra ánh xạ lớp và hằng số RMS; chọn `all` chỉ là kiểm thử độc lập khi toàn bộ tệp chưa tham gia học. Metadata giữ điểm tham chiếu SNR để đối chiếu theo Mục 2.1.2. Các khung mẫu cung cấp dạng sóng, chòm sao và xác suất lớp; với tệp thiếu bit phát gốc, chỉ BER tham chiếu đã lưu được đọc lại, còn BER sau CNN được ghi là không đủ dữ liệu.

## 2.4 Kết luận chương

SE-ResCNN1D kết hợp đặc trưng I/Q hạn chế ngoại lai, tích chập đa tỷ lệ, chú ý kênh và gộp bốn mô-men để tạo bộ phân loại 534.427 tham số xử lý cửa sổ có độ dài thay đổi. GroupNorm chuẩn hóa các bản đồ đặc trưng theo từng khung; BatchNorm cân bằng vector thống kê trước tầng quyết định.

Luồng sinh dữ liệu động và giao thức đánh giá ba nhóm xác lập miền học, cơ sở chọn trọng số và các điều kiện kiểm thử. Kết quả được thu thập theo ma trận chín tổ hợp, đối chiếu với BER và hai phạm vi đo độ trễ. Chương 3 trình bày các kết quả trên dữ liệu sinh theo giao thức này.

[^se]: J. Hu và cộng sự. *Squeeze-and-Excitation Networks*. arXiv:1709.01507. https://arxiv.org/abs/1709.01507.

[^adamw]: I. Loshchilov và F. Hutter. *Decoupled Weight Decay Regularization*. ICLR, 2019. arXiv:1711.05101. https://arxiv.org/abs/1711.05101.

[^cosine]: PyTorch. *CosineAnnealingLR*, phiên bản 2.11. https://docs.pytorch.org/docs/2.11/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html. Truy cập ngày 09/12/2026.

[^gn]: PyTorch. *GroupNorm*, phiên bản 2.11. https://docs.pytorch.org/docs/2.11/generated/torch.nn.GroupNorm.html. Truy cập ngày 09/12/2026.

[^bn]: PyTorch. *BatchNorm1d*, phiên bản 2.11. https://docs.pytorch.org/docs/2.11/generated/torch.nn.BatchNorm1d.html. Truy cập ngày 09/12/2026.
