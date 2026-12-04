# CHƯƠNG 2. XÂY DỰNG MÔ HÌNH CNN NHẬN DẠNG ĐIỀU CHẾ TRÊN DỮ LIỆU I/Q

Trên cơ sở lý thuyết về điều chế số, tín hiệu I/Q, kênh truyền và mạng CNN 1D tại Chương 1, chương này trình bày toàn bộ quy trình xây dựng hệ thống nhận dạng điều chế tín hiệu số trong mô phỏng liên kết OFDM bằng Python. Nội dung gồm ba phần chính: xây dựng sơ đồ và quy trình hoạt động tổng thể của hệ thống (mục 2.1); chuẩn bị dữ liệu I/Q, tiền xử lý và chia tập dữ liệu (mục 2.2); thiết kế kiến trúc mạng CNN 1D, quy trình huấn luyện, suy luận và tổ chức mô phỏng (mục 2.3).

Toàn bộ chương trình mô phỏng liên kết OFDM và huấn luyện CNN trong đồ án được thiết kế theo hướng **tham số hóa linh hoạt** (thông qua các tệp cấu hình JSON, dòng lệnh và giao diện thực nghiệm), cho phép triển khai nhiều kịch bản kiểm thử khác nhau về quy mô dữ liệu, dải SNR, mô hình kênh, kiến trúc và siêu tham số huấn luyện. Các bộ thông số định lượng trình bày trong Chương 2 là **cấu hình cơ sở (baseline) tiêu biểu** — một trong nhiều kịch bản kiểm thử của đồ án, được dùng làm mốc chuẩn thống nhất để thiết lập đường ống xử lý và đối chiếu công bằng giữa các nhánh thu; các cấu hình biến thể và mở rộng sẽ được điều chỉnh và đánh giá chi tiết trong Chương 3.

# **2.1 Xây dựng sơ đồ và quy trình hoạt động của hệ thống nhận dạng**

## **2.1.1 Mục tiêu và cấu trúc tổng thể của hệ thống**

Mục tiêu của hệ thống là sử dụng mạng nơ-ron tích chập một chiều (CNN 1D) để phân loại ba phương thức điều chế QPSK, 16QAM và 64QAM từ một cửa sổ tín hiệu băng gốc I/Q thu được trong liên kết OFDM. Hệ thống gồm ba phân hệ liên kết chặt chẽ: phân hệ mô phỏng liên kết OFDM băng gốc, phân hệ tổ chức và tiền xử lý dữ liệu I/Q, và phân hệ huấn luyện – đánh giá – suy luận CNN. Trong mỗi khung truyền, toàn bộ phần dữ liệu (payload) sử dụng thống nhất một loại điều chế, còn các khung khác nhau mang nhãn thuộc các lớp điều chế khác nhau.

Ở giai đoạn khảo sát cơ sở, máy thu được giả định biết trước cấu trúc khung OFDM, kích thước FFT, độ dài tiền tố vòng (CP) và chuỗi tham chiếu (preamble), đồng thời điểm bắt đầu khung đã được căn chỉnh chính xác. Thông tin chưa biết đối với mạng CNN là phương thức điều chế của phần dữ liệu payload. Bài toán vì vậy có hỗ trợ đồng bộ khung cơ bản và tập trung làm rõ ảnh hưởng của vị trí quan sát tín hiệu, kênh truyền và mức nhiễu đến khả năng nhận dạng điều chế. Phạm vi và các giả định thiết kế được tóm tắt tại Bảng 2.1.

*Bảng 2.1 Phạm vi và các giả định của phương án thiết kế*

| **Nội dung** | **Quy ước thiết kế** | **Trạng thái** |
| --- | --- | --- |
| Tập lớp đầu ra | QPSK (0), 16QAM (1), 64QAM (2) | Phạm vi đề tài |
| Vị trí quan sát tín hiệu | Nhánh A (trước FFT); Nhánh B (sau FFT); Nhánh C (sau cân bằng) | Phạm vi khảo sát |
| Đồng bộ và cấu trúc khung | Biết ranh giới khung, cấu trúc OFDM và preamble cố định | Giả định cơ sở |
| Điều kiện kênh truyền | AWGN và Rayleigh đa đường có cộng nhiễu AWGN | Đã triển khai trong chuỗi `ofdm/` |
| Cấu hình thông số | Tham số hóa qua JSON (cấu hình cơ sở nêu tại mục 2.2 và 2.3) | Hỗ trợ nhiều kịch bản kiểm thử |

Liên kết được mô phỏng hoàn toàn bằng tín hiệu phức ở miền băng gốc. Phần preamble được thiết kế cố định và dùng chung cho cả ba lớp điều chế nhằm hỗ trợ ước lượng kênh mà không làm rò rỉ thông tin nhãn payload. Đầu ra của mô hình thuộc tập đóng gồm ba lớp đã định nghĩa; bài toán chưa bao gồm nhận diện lớp ngoài tập (open-set) hay lựa chọn phương án điều chế và mã hóa kênh (MCS).

## **2.1.2 Sơ đồ khối mô phỏng liên kết OFDM**

Sơ đồ tổng thể của hệ thống (Hình 2.1) được xây dựng từ chuỗi phát – kênh truyền – thu OFDM cơ bản [4], kết hợp với ba nhánh trích xuất dữ liệu độc lập phục vụ nhận dạng bằng CNN.

![Hình 2.1 Sơ đồ bộ phát OFDM, kênh truyền và bộ thu với ba nhánh CNN A, B, C. Tham chiếu đã biết được đưa vào khối ước lượng và cân bằng kênh.](data:image/png;base64...)

*Hình 2.1 Sơ đồ hệ thống nhận dạng tại ba vị trí thu. Liên kết OFDM tham khảo [4]; các nhánh trích xuất dữ liệu và mô hình CNN do nhóm thực hiện thiết kế.*

Luồng xử lý tín hiệu trong một khung truyền diễn ra như sau:

- **Bộ phát OFDM:** Chuỗi bit payload ngẫu nhiên được ánh xạ thành các ký hiệu điều chế (QPSK, 16QAM hoặc 64QAM) đã chuẩn hóa năng lượng ký hiệu trung bình bằng 1 và phân bố lên toàn bộ các sóng mang con. Một ký hiệu OFDM tham chiếu (preamble BPSK cố định, sinh từ hạt giống xác định và dùng chung cho mọi lớp) được ghép trước các ký hiệu payload. Từng ký hiệu OFDM trải qua biến đổi IFFT trực chuẩn (`norm="ortho"`) và chèn tiền tố vòng CP để tạo khung phát hoàn chỉnh [4].
- **Kênh truyền:** Chuỗi mô phỏng hỗ trợ kênh AWGN và kênh Rayleigh đa đường có cộng nhiễu AWGN. Trong cấu hình cơ sở, kênh Rayleigh gồm nhiều tap có hồ sơ công suất đều, hệ số kênh giữ bất biến trong suốt một khung và được sinh độc lập giữa các khung, với độ dài CP lớn hơn độ trễ lớn nhất của kênh nhằm tránh nhiễu liên ký hiệu (ISI). Mô hình giả định đồng bộ thời gian lý tưởng, sai lệch tần số sóng mang ($\text{CFO} = 0$) và sai lệch tần số lấy mẫu ($\text{SFO} = 0$).
- **Bộ thu OFDM và tách dữ liệu cho CNN:** Khung thu đã căn chỉnh được tách riêng từng ký hiệu và loại bỏ CP. Phần preamble chỉ được đưa vào khối ước lượng kênh bằng phương pháp bình phương tối thiểu (LS) và phục vụ cân bằng kênh Zero-Forcing (ZF) có điều hòa với hệ số $\varepsilon_{\text{ZF}}$ cho nhánh C; preamble và CP hoàn toàn bị loại khỏi cửa sổ đầu vào của CNN. Đáp ứng kênh thật, chuỗi bit phát và nhãn điều chế chỉ được lưu ở luồng chẩn đoán bên ngoài, tuyệt đối không đưa vào nhánh tạo đầu vào cho CNN.

## **2.1.3 Bố trí ba nhánh lấy dữ liệu cho CNN**

Trên cùng một khung thu (cùng hiện thực payload, cùng đáp ứng kênh và cùng mẫu nhiễu), hệ thống trích xuất đồng bộ ba biểu diễn I/Q tại ba vị trí xử lý khác nhau, tóm tắt tại Bảng 2.2:

- **Nhánh A (sau bỏ CP, trước FFT):** Đầu vào là chuỗi mẫu phức miền thời gian của phần hữu ích payload. Đây là dạng sóng OFDM tổng hợp từ toàn bộ các sóng mang con nên không tương ứng trực tiếp từng điểm với chòm sao QPSK/QAM. Khi triển khai suy luận riêng cho nhánh A, chuỗi xử lý không cần bước FFT hay cân bằng kênh, chỉ cần tách đúng ranh giới payload và loại bỏ CP.
- **Nhánh B (sau FFT, trước cân bằng kênh):** Đầu vào là các giá trị phức trên các sóng mang con sau biến đổi FFT trực chuẩn, khi tác động của đáp ứng kênh $H[k]$ vẫn còn hiện diện. Trong cấu hình cơ sở, toàn bộ các bin FFT của payload đều mang dữ liệu (chưa chèn pilot phân tán, chưa đặt guard band hoặc triệt sóng mang DC), được nối liên tiếp theo thứ tự ký hiệu OFDM và theo chỉ số FFT gốc (không áp dụng `fftshift`).
- **Nhánh C (sau cân bằng kênh):** Đầu vào là các ký hiệu miền tần số sau khi bù kênh bằng ước lượng LS từ preamble và bộ cân bằng ZF có điều hòa. Nhánh C sử dụng thêm bước xử lý tín hiệu và thông tin preamble so với nhánh A và B. Do vẫn chịu sai số ước lượng kênh và khuếch đại nhiễu ở các sóng mang suy hao sâu, hiệu năng thực tế giữa ba nhánh A, B và C được đánh giá khách quan bằng thực nghiệm thay vì giả định trước.

*Bảng 2.2 Đối chiếu ba nhánh trích xuất dữ liệu nhận dạng*

| **Nhánh** | **Miền biểu diễn I/Q** | **Các bước xử lý trước CNN** | **Thông tin phía thu cần biết** |
| --- | --- | --- | --- |
| A | Miền thời gian (dạng sóng tổng hợp) | Tách khung, bỏ CP, giữ phần payload | Ranh giới khung, kích thước FFT/CP, số ký hiệu payload |
| B | Miền tần số (chưa bù kênh) | Các bước của A + FFT trực chuẩn + nối các bin payload | Quy ước thứ tự ký hiệu và chỉ số FFT |
| C | Miền tần số (đã cân bằng kênh) | Các bước của B + ước lượng LS + cân bằng ZF có điều hòa | Bổ sung chuỗi preamble đã biết |

Để bảo đảm so sánh công bằng, ba biểu diễn A, B và C luôn được ghép cặp trên cùng một `frame_id` (cùng khung phát, kênh và nhiễu) và quan sát cùng vùng payload tương ứng. Ba mô hình CNN của ba nhánh sử dụng cùng kiến trúc, cùng khởi tạo trọng số ban đầu trong từng seed và cùng chính sách huấn luyện, nhưng được huấn luyện hoàn toàn độc lập với bộ trọng số riêng.

## **2.1.4 Quy trình hoạt động của hệ thống nhận dạng**

Hệ thống vận hành theo hai giai đoạn tách biệt: giai đoạn chuẩn bị dữ liệu – huấn luyện (Hình 2.2) và giai đoạn suy luận – đánh giá trên dữ liệu mới (Hình 2.3).

![Hình 2.2 Lưu đồ sinh dữ liệu theo khung, chia ba tập train/validation/test, huấn luyện ba CNN độc lập, chọn checkpoint theo validation và đánh giá cuối trên tập test.](data:image/png;base64...)

*Hình 2.2 Quy trình chuẩn bị dữ liệu và huấn luyện mô hình cho ba nhánh A, B, C. Nguyên tắc tách tập và tối ưu tham khảo [14], [16].*

**Giai đoạn chuẩn bị dữ liệu và huấn luyện:**

- Bộ phát mô phỏng sinh payload ngẫu nhiên độc lập cho từng khung, gắn mã định danh duy nhất `frame_id` và nhãn điều chế tương ứng. Ba cửa sổ A, B và C trích từ cùng khung thu kế thừa chung `frame_id`, nhãn và mã tập chia (`split`).
- Trong từng tổ hợp điều kiện `(điều chế, loại kênh, SNR)`, các khung được xáo trộn ngẫu nhiên và phân bổ vào ba tập `train`, `validation`, `test` theo tỷ lệ mục tiêu (mặc định 70/15/15). Khi cần mở rộng sang kịch bản tái sử dụng payload gốc qua nhiều điều kiện, hệ thống áp dụng kiểm tra khóa nhóm (`parent_frame_id` hoặc `realization_id`) để bảo đảm toàn bộ biến thể cùng nguồn nằm trong cùng một tập [16].
- Với từng nhánh A, B, C, mạng CNN được huấn luyện độc lập trên tập `train` bằng hàm mất mát và lan truyền ngược [14]. Tập `validation` được sử dụng sau mỗi epoch để theo dõi quá khớp, lưu trạng thái mô hình tốt nhất (`best.pt`) và kiểm tra điều kiện dừng sớm. Tập `test` được giữ độc lập hoàn toàn cho bước đánh giá cuối cùng sau khi đã cố định mô hình [16].

**Giai đoạn suy luận và đánh giá:**

![Hình 2.3 Lưu đồ suy luận từ khung thu mới qua xử lý theo nhánh, tiền xử lý I/Q, mạng CNN đã nạp trọng số đến nhãn điều chế dự đoán.](data:image/png;base64...)

*Hình 2.3 Quy trình suy luận trên dữ liệu mới. Cách thiết lập chế độ đánh giá đối chiếu với [14].*

- Đối với khung tín hiệu thu mới, hệ thống thực hiện chuỗi xử lý tín hiệu đúng với nhánh được chọn (A, B hoặc C), chuẩn hóa cửa sổ I/Q nhất quán với quy tắc đã lưu trong checkpoint, sau đó đưa tensor vào mô hình CNN tương ứng.
- Trong quá trình suy luận, mô hình chuyển sang chế độ đánh giá (`eval`) để cố định hành vi của các tầng như Dropout (và BatchNorm nếu có ở biến thể mở rộng), đồng thời tắt theo dõi gradient [14]. Nhãn thật (nếu có trong mô phỏng) không tham gia vào đường suy luận mà chỉ dùng để đối chiếu sau khi đã có dự đoán.
- Các kết quả dự đoán được lưu theo `frame_id`, nhánh thu, loại kênh và mức SNR để tổng hợp các chỉ số đánh giá (Accuracy, Macro-F1, ma trận nhầm lẫn và đường cong theo SNR). Chỉ số `ber_C` ghi trong siêu dữ liệu của bộ sinh dữ liệu được tính bằng bộ giải điều chế nhánh C khi biết trước loại điều chế phát (oracle BER), đóng vai trò kiểm chứng liên kết vật lý và được phân biệt rõ với Accuracy nhận dạng của CNN.

# **2.2 Chuẩn bị dữ liệu I/Q, tiền xử lý và chia tập dữ liệu**

Tiếp nối cấu trúc tại mục 2.1, mục này trình bày quy trình sinh dữ liệu OFDM, định dạng mẫu I/Q, chuẩn hóa RMS, chia tập và cơ chế kiểm tra tính toàn vẹn bộ dữ liệu trong mô-đun `ofdm/`. Vì đồ án hỗ trợ chạy nhiều cấu hình kiểm thử khác nhau (về số khung, dải SNR, số sóng mang hay mô hình kênh), các bảng thông số dưới đây trình bày **cấu hình cơ sở chuẩn** trong `ofdm/configs/ofdm_baseline.json` làm mốc tham chiếu chung; các cấu hình thử nghiệm mở rộng sẽ được ghi nhận cụ thể theo tệp siêu dữ liệu từng thí nghiệm ở Chương 3.

## **2.2.1 Sinh dữ liệu mô phỏng và gán nhãn điều chế**

Nguồn dữ liệu là liên kết OFDM băng gốc do nhóm xây dựng trong gói `ofdm/`. Với mỗi lớp điều chế trong tập `["QPSK", "16QAM", "64QAM"]`, bộ phát sinh số lượng bit ngẫu nhiên tương ứng bậc điều chế (2, 4 hoặc 6 bit/ký hiệu) sao cho cả ba lớp đều tạo cùng số lượng ký hiệu điều chế và cùng thời lượng khung. Bảng 2.3 tóm tắt các thông số của cấu hình cơ sở trong `ofdm/configs/ofdm_baseline.json`.

*Bảng 2.3 Cấu hình cơ sở của chuỗi mô phỏng OFDM và tổ chức dữ liệu (`ofdm/configs/ofdm_baseline.json`)*

| **Thành phần** | **Giá trị cấu hình cơ sở** | **Ý nghĩa** |
| --- | --- | --- |
| Tập lớp và ánh xạ nhãn | `QPSK = 0`, `16QAM = 1`, `64QAM = 2` | Thống nhất cho cả ba nhánh A, B, C |
| Kích thước FFT và CP | $N_{\text{FFT}} = 64$; $N_{\text{CP}} = 16$ mẫu | 80 mẫu/ký hiệu OFDM; chuẩn `norm="ortho"` |
| Payload mỗi khung | 2 ký hiệu OFDM; dùng đủ 64 sóng mang | $L = 128$ điểm phức mỗi cửa sổ |
| Preamble tham chiếu | 1 ký hiệu OFDM BPSK cố định (`preamble_seed = 42`) | Độc lập với nhãn payload, đặt ở đầu khung |
| Cấu trúc sóng mang | Không đặt DC rỗng, guard band hoặc pilot trong payload | Mô hình cơ sở đơn giản hóa |
| Mô hình kênh | AWGN và Rayleigh đa đường kèm AWGN | Ghép cặp A/B/C trên cùng khung thu |
| Tham số kênh Rayleigh | 8 tap ở độ trễ $0 \dots 7$ mẫu; PDP đều; tĩnh trong 1 khung | $N_{\text{CP}} = 16 > 7$ nên không phát sinh ISI |
| Dải SNR | Đầy đủ: 16 mức từ $-10$ đến $20\text{ dB}$ (bước $2\text{ dB}$); Demo: $0, 10, 20\text{ dB}$ | Lựa chọn theo chế độ sinh `full` hoặc `demo` |
| Hệ số điều hòa & chuẩn hóa | $\varepsilon_{\text{ZF}} = 10^{-6}$; $\varepsilon_{\text{norm}} = 10^{-12}$ | Ổn định bộ cân bằng ZF và phép chuẩn hóa RMS |
| Seed gốc và tỷ lệ chia | `seed = 2026`; `train / val / test = 70% / 15% / 15%` | Tái lập kết quả qua 4 luồng `SeedSequence` |

Các chòm sao QPSK, 16QAM và 64QAM đều được chuẩn hóa về năng lượng ký hiệu trung bình lý thuyết bằng 1. Khi kết hợp biến đổi IFFT/FFT trực chuẩn (`norm="ortho"`) và toàn bộ 64 sóng mang hoạt động, công suất mẫu phát tham chiếu bằng $P = 1$. Khi điều chỉnh số sóng mang hoạt động, độ dài FFT hoặc số ký hiệu payload ở các kịch bản kiểm thử khác, hệ thống tự động kiểm tra ràng buộc nhất quán giữa $L = N_{\text{FFT}} \times N_{\text{sym}}$ và điều kiện chống ISI ($N_{\text{CP}} \ge N_{\text{tap}} - 1$).

**Quy ước kênh và SNR.** Giá trị SNR lưu trong dữ liệu là mức **SNR danh định** tính theo công suất mẫu phát tham chiếu $P$, được phân biệt rõ với SNR thu tức thời của từng hiện thực fading cũng như tỷ số $E_b/N_0$ [6]. Với công suất tham chiếu $P$ và mức SNR danh định $s$ (dB), phương sai tổng của nhiễu phức $\sigma_w^2$ và mẫu nhiễu phức $w[n]$ được tạo theo công thức (2.1) và (2.2):

$$\sigma_{w}^{2} = P \cdot 10^{-s/10} \tag{2.1}$$

$$w[n] = \sqrt{\frac{\sigma_{w}^{2}}{2}}\left(z_{I}[n] + j z_{Q}[n]\right) \tag{2.2}$$

trong đó $z_I[n], z_Q[n] \sim \mathcal{N}(0, 1)$ độc lập nhau, do đó mỗi thành phần thực và ảo có phương sai $\sigma_w^2 / 2$. Đối với kênh Rayleigh cơ sở gồm 8 tap có hồ sơ công suất đều (PDP đều), mỗi tap có công suất kỳ vọng bằng $1/8$ và tổng công suất kỳ vọng của kênh bằng 1; biên độ mỗi tap tuân theo phân bố Rayleigh [7]. Các hiện thực kênh không bị ép chuẩn hóa về cùng độ lợi tức thời, nên `snr_measured_db` đo trên từng khung có thể dao động quanh `snr_nominal_db` và được lưu riêng trong siêu dữ liệu chẩn đoán.

![Hình 2.4 Quy trình sinh payload có nhãn cho từng khung, truyền qua kênh và nhiễu, trích xuất đồng bộ ba nhánh A, B, C và gán mã chia tập.](data:image/png;base64...)

*Hình 2.4 Quy trình tạo dữ liệu ghép cặp A/B/C theo từng `frame_id`. Ba biểu diễn kế thừa cùng nhãn điều chế và cùng mã chia tập.*

Hình 2.4 minh họa luồng tạo dữ liệu ghép cặp A/B/C. Từ hạt giống gốc (`seed = 2026` ở cấu hình cơ sở), bộ sinh tách thành bốn luồng ngẫu nhiên độc lập bằng `numpy.random.SeedSequence` cho việc tạo bit payload, tạo đáp ứng kênh, tạo nhiễu AWGN và chia tập dữ liệu, bảo đảm tính tái lập hoàn toàn khi lưu kèm cấu hình.

## **2.2.2 Cấu trúc mẫu dữ liệu và thông tin đi kèm**

Mỗi mẫu dữ liệu là một cửa sổ gồm $L$ điểm phức của phần payload (với cấu hình cơ sở, $L = 2 \times 64 = 128$), được tách thành mảng số thực hai hàng kiểu `float32`: hàng 0 lưu phần thực $I$ và hàng 1 lưu phần ảo $Q$. Tập gồm $N$ khung tạo ra ba mảng `A`, `B` và `C` có cùng kích thước $N \times 2 \times L$, như minh họa tại Hình 2.5.

![Hình 2.5 Biểu diễn cửa sổ I/Q gồm L điểm phức thành hai hàng số thực I và Q, ghép N cửa sổ thành mảng N × 2 × L cho mỗi nhánh.](data:image/png;base64...)

*Hình 2.5 Biểu diễn cửa sổ I/Q bằng hai kênh số thực kích thước $2 \times L$ và tổ chức thành mảng $N \times 2 \times L$.*

Ở nhánh A, các mẫu phức được nối theo thứ tự ký hiệu OFDM rồi theo chỉ số thời gian trong phần hữu ích. Ở nhánh B và C, các giá trị được nối theo thứ tự ký hiệu OFDM rồi theo chỉ số FFT gốc từ $0$ đến $N_{\text{FFT}} - 1$ (không `fftshift`). Cùng chỉ số hàng $i$ trên ba mảng `A`, `B`, `C` luôn tương ứng với cùng một `frame_id`. Các trường dữ liệu và siêu dữ liệu đi kèm được tóm tắt tại Bảng 2.4.

*Bảng 2.4 Thông tin dữ liệu và siêu dữ liệu đi kèm mỗi khung*

| **Trường dữ liệu** | **Ý nghĩa và vai trò sử dụng** |
| --- | --- |
| `A`, `B`, `C` | Ba mảng tensor `float32` kích thước $N \times 2 \times L$ đã chuẩn hóa RMS |
| `labels` và `mod_label` | Nhãn nguyên `0/1/2` tương ứng `QPSK/16QAM/64QAM`; không đưa vào đầu vào I/Q |
| `frame_ids` và `frame_id` | Mã định danh duy nhất từng khung; dùng ghép cặp A/B/C và kiểm tra tách tập |
| `mod_type` và `channel_type` | Tên điều chế và loại kênh (`awgn`/`rayleigh`) trong bản ghi `frame_records` |
| `snrs` và `snr_nominal_db` | Mức SNR danh định; SNR thực đo được lưu riêng ở trường `snr_measured_db` |
| `splits` và `split` | Mã tập `0/1/2` ứng với `train/val/test`, dùng chung cho cả ba nhánh |
| `channel_nmse`, `evm_B/C`, `ber_C`, `rms_A/B/C` | Chỉ số chẩn đoán vật lý của liên kết; chỉ dùng kiểm chứng, không cấp cho CNN |
| `config` và `seed` | Bản sao cấu hình đầy đủ và seed gốc giúp tái lập và kiểm tra tính tương thích |

## **2.2.3 Tiền xử lý và chuẩn hóa dữ liệu**

Bước tiền xử lý đầu tiên là tách chính xác vùng payload và loại bỏ CP cùng preamble khỏi đầu vào phân loại. Với cấu hình cơ sở (1 preamble và 2 ký hiệu payload, mỗi ký hiệu gồm 64 mẫu hữu ích và 16 mẫu CP), khung phát có tổng chiều dài $3 \times 80 = 240$ mẫu phức; đuôi tích chập phát sinh từ kênh đa đường được cắt bỏ theo đúng chiều dài khung, giữ lại đúng $2 \times 64 = 128$ điểm phức payload cho mỗi nhánh như minh họa tại Hình 2.6.

![Hình 2.6 Tách vùng payload từ khung OFDM gồm 1 preamble và 2 ký hiệu payload với FFT 64 và CP 16, tạo cửa sổ 128 điểm phức cho mỗi nhánh A, B, C.](data:image/png;base64...)

*Hình 2.6 Chọn vùng payload trong cấu hình cơ sở ($N_{\text{FFT}} = 64$, $N_{\text{CP}} = 16$, 1 preamble và 2 ký hiệu payload): khung phát dài 240 mẫu, mỗi nhánh A/B/C giữ lại cửa sổ 128 điểm phức.*

Sau khi tách cửa sổ phức, từng cửa sổ $u_{i,p}$ (khung thứ $i$, nhánh $p \in \{A, B, C\}$) được chuẩn hóa năng lượng hiệu dụng (RMS) về mức đơn vị bằng một hệ số vô hướng chung cho cả hai thành phần I và Q, theo công thức (2.3) và (2.4):

$$P_{i,p} = \frac{1}{L}\sum_{l=0}^{L-1} \left|u_{i,p}[l]\right|^{2} \tag{2.3}$$

$$v_{i,p}[l] = \frac{u_{i,p}[l]}{\sqrt{P_{i,p} + \varepsilon_{\text{norm}}}} \tag{2.4}$$

trong đó $L$ là độ dài cửa sổ ($L = 128$ ở cấu hình cơ sở), $l = 0, \dots, L-1$ là chỉ số mẫu và $\varepsilon_{\text{norm}} = 10^{-12}$ ngăn chia cho 0 khi gặp cửa sổ năng lượng gần bằng 0. Việc dùng chung một hệ số $\sqrt{P_{i,p} + \varepsilon_{\text{norm}}}$ cho cả $I$ và $Q$ giúp bảo toàn hoàn toàn tỷ lệ biên độ giữa các vòng điểm và góc pha của chòm sao — tránh méo cấu trúc chòm sao như khi chuẩn hóa riêng hai trục hoặc chuẩn hóa biên độ từng điểm.

Quy tắc chuẩn hóa RMS trên từng cửa sổ không phụ thuộc thống kê toàn tập nên được áp dụng nhất quán cho `train`, `validation`, `test` và giai đoạn suy luận (không gây rò rỉ thống kê giữa các tập [16]). Các mảng lưu trong tệp `.npz` đã ở trạng thái chuẩn hóa RMS; do đó, khi nạp dữ liệu từ `.npz` vào CNN tuyệt đối không chuẩn hóa lại lần thứ hai, còn đối với tín hiệu I/Q thô bên ngoài mới áp dụng đúng một lần hàm chuẩn hóa RMS trước khi dự đoán.

## **2.2.4 Chia tập huấn luyện, xác thực và kiểm thử**

Dữ liệu được phân tách thành ba tập `train`, `validation` và `test` với vai trò riêng biệt như đã trình bày ở mục 1.3.5 [16]. Đơn vị chia trong bộ sinh dữ liệu là từng khung (`frame_id`). Trong mỗi tổ hợp điều kiện `(điều chế, loại kênh, SNR)`, danh sách khung được xáo trộn bằng luồng ngẫu nhiên riêng rồi chia theo tỷ lệ mục tiêu 70/15/15; số lượng khung nguyên của mỗi tập được làm tròn bằng phương pháp phần dư lớn nhất (Hamilton) nhằm bảo đảm tổng số khung khớp chính xác. Cả ba nhánh A, B, C của cùng `frame_id` nhận chung một mã `split`, loại trừ hoàn toàn rò rỉ dữ liệu giữa các tập (Hình 2.7).

![Hình 2.7 Sơ đồ chia dữ liệu theo frame_id trong từng tổ hợp điều chế, loại kênh và SNR; ba biểu diễn A, B, C của cùng khung kế thừa cùng mã tập.](data:image/png;base64...)

*Hình 2.7 Quy trình chia dữ liệu theo `frame_id` trong từng tổ hợp điều kiện `(điều chế, kênh, SNR)` theo tỷ lệ 70/15/15.*

Do số lượng khung trên mỗi điều kiện (`--num-frames`) và chế độ SNR (`demo` hoặc `full`) có thể thay đổi linh hoạt cho nhiều bài kiểm thử trong đồ án, Bảng 2.5 minh họa một phép tính phân bổ trên **kịch bản kiểm thử nhỏ** gồm 20 khung/điều kiện với 3 lớp điều chế, 2 loại kênh và 3 mức SNR chế độ `demo` ($0, 10, 20\text{ dB}$), cho tổng cộng $N = 3 \times 2 \times 3 \times 20 = 360$ khung (mỗi điều kiện chia chính xác thành 14 khung train, 3 validation và 3 test).

*Bảng 2.5 Ví dụ phân bổ khung cho kịch bản kiểm thử nhỏ (360 khung, tỷ lệ 70/15/15)*

| **Tập dữ liệu** | **Số khung độc lập** | **Số mẫu ở mỗi nhánh (A, B hoặc C)** | **Tỷ lệ khung** |
| --- | --- | --- | --- |
| Train | 252 | 252 | 70% |
| Validation | 54 | 54 | 15% |
| Test | 54 | 54 | 15% |
| **Tổng** | **360** | **360** | **100%** |

Cần lưu ý ba mảng A, B, C tạo ra 1.080 tensor biểu diễn nhưng chỉ xuất phát từ 360 khung thu độc lập (không cộng gộp thành 1.080 khung). Tương tự, với cùng cấu trúc nhưng mở rộng sang dải đầy đủ 16 mức SNR (`full`): nếu chọn 10 khung/điều kiện sẽ thu được 960 khung, 20 khung/điều kiện thu được 1.920 khung, hoặc 100 khung/điều kiện thu được 9.600 khung. Quy mô thực tế của từng bộ dữ liệu phục vụ huấn luyện và đánh giá sẽ được công bố theo tệp siêu dữ liệu tương ứng tại Chương 3.

## **2.2.5 Lưu trữ và kiểm tra tập dữ liệu**

Mỗi bộ dữ liệu sinh ra được lưu thành một cặp tệp đồng bộ dưới thư mục `data/` (phân nhóm `data/demo/`, `data/smoke/` và `data/research/`): tệp nén `.npz` chứa các mảng `A`, `B`, `C`, `labels`, `snrs`, `frame_ids`, `splits` và tệp `_meta.json` đi kèm lưu cấu hình, danh sách SNR hiệu lực (`effective_snr_list`), loại kênh (`effective_channel_types`), tỷ lệ chia và danh sách `frame_records`.

Quy trình sinh và kiểm tra bộ dữ liệu qua dòng lệnh gói `ofdm` (chạy từ thư mục gốc dự án với `PYTHONPATH="."`) gồm các thao tác chính sau:

- **Chế độ tạo bộ kiểm thử nhanh (`demo`):** Chạy mô-đun `ofdm` với lệnh con `generate`, chọn cấu hình `ofdm/configs/ofdm_baseline.json`, cờ `--snr-mode demo` cùng tham số số khung `--num-frames` và thư mục đích `--output-dir` mới (chương trình từ chối ghi đè bộ dữ liệu cũ), tạo cặp tệp `ofdm_baseline_demo.npz` và `ofdm_baseline_demo_meta.json`.
- **Chế độ tạo bộ dải SNR đầy đủ (`full`):** Chuyển cờ sang `--snr-mode full` (16 mức SNR từ $-10$ đến $20\text{ dB}$) và chỉ định thư mục riêng dưới `data/research/`, tạo cặp tệp `ofdm_baseline_full.npz` và `ofdm_baseline_full_meta.json`.
- **Chế độ kiểm chứng vật lý tự động (`validate`) và kiểm tra dữ liệu CNN (`inspect-data`):** Chạy kiểm chứng 6 nhóm điều kiện vật lý của chuỗi OFDM và chạy kiểm định tính toàn vẹn dữ liệu trước khi huấn luyện theo các tiêu chí ở Bảng 2.6.

*Bảng 2.6 Các điều kiện kiểm tra bắt buộc đối với bộ dữ liệu trước khi huấn luyện*

| **Nhóm kiểm tra** | **Điều kiện cần đạt** |
| --- | --- |
| Kích thước và kiểu dữ liệu | Các mảng A, B, C đúng dạng $N \times 2 \times L$, kiểu `float32`, toàn bộ giá trị hữu hạn (không `NaN`/`Inf`). |
| Nhãn và ghép cặp A/B/C | Nhãn nằm trong $\{0, 1, 2\}$, khớp `mod_type`; cùng chỉ số hàng ở A/B/C có chung `frame_id` và mã `split`. |
| Độc lập giữa các tập | Không có bất kỳ `frame_id` (hoặc khóa nhóm nguồn nếu có) trùng lặp giữa `train`, `validation` và `test`. |
| Chuẩn hóa công suất và phân bố | Công suất trung bình mỗi cửa sổ sau chuẩn hóa RMS xấp xỉ 1; số lượng mẫu theo lớp, kênh, SNR khớp metadata. |
| Chuỗi vật lý và tính tái lập | Thu – phát không nhiễu đạt $\text{BER} = 0$, $\text{NMSE} \approx 0$; phương sai nhiễu AWGN trên I/Q khớp lý thuyết; cùng seed tái lập cùng dữ liệu. |

Với giao diện dữ liệu `.npz` và `_meta.json` đã chuẩn hóa này, phân hệ CNN tại mục 2.3 có thể trực tiếp nạp dữ liệu, kiểm chứng dấu vân tay tệp (`SHA-256`) và thay đổi kiến trúc hoặc siêu tham số huấn luyện mà vẫn bảo đảm đối chiếu trên đúng cùng một tập khung kiểm thử.

# **2.3 Thiết kế CNN, huấn luyện mô hình và mô phỏng bằng Python**

Trên cơ sở luồng tín hiệu ở mục 2.1 và giao diện dữ liệu I/Q ở mục 2.2, mục này trình bày môi trường thực thi, tổ chức mã nguồn Python, kiến trúc mạng CNN 1D, quy trình huấn luyện – lựa chọn mô hình và quy trình suy luận đã được triển khai hoàn chỉnh trong hai gói `ofdm/` và `Cnn/`. Tương tự mục 2.2, kiến trúc và bộ siêu tham số trình bày dưới đây là **cấu hình cơ sở chuẩn** (`Cnn/configs/cnn_baseline.json`) — một trong các cấu hình kiểm thử của đồ án, cho phép điều chỉnh linh hoạt trong các thí nghiệm so sánh hoặc tối ưu hóa ở Chương 3.

## **2.3.1 Môi trường Python và tổ chức chương trình**

Hệ thống được triển khai và kiểm thử trong môi trường ảo Python cô lập (`.venv`) trên nền tảng Windows 11 64-bit có hỗ trợ tăng tốc GPU CUDA. Bảng 2.7 ghi nhận cấu hình phần cứng và phiên bản các thư viện phần mềm chính đã được xác minh trực tiếp trong môi trường thực nghiệm của đồ án.

*Bảng 2.7 Cấu hình môi trường phần cứng và phần mềm thực nghiệm*

| **Thành phần** | **Thông số môi trường thực nghiệm** |
| --- | --- |
| Bộ xử lý (CPU) | AMD Ryzen 5 5600H (6 nhân, 12 luồng) |
| Bộ nhớ hệ thống (RAM) | 16 GB |
| Bộ xử lý đồ họa (GPU) | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, CUDA 12.8) |
| Hệ điều hành | Windows 11 Pro 64-bit |
| Môi trường Python & học sâu | Python 3.12.10; PyTorch 2.11.0+cu128 (hỗ trợ GPU CUDA) |
| Thư viện xử lý số & đánh giá | NumPy 2.5.4; scikit-learn 1.9.1; Matplotlib |

Trong chương trình, NumPy đảm nhiệm xử lý tín hiệu số và sinh tập dữ liệu OFDM; PyTorch đảm nhiệm định nghĩa mạng CNN 1D, lan truyền ngược, huấn luyện trên CPU/GPU và lưu nạp checkpoint; scikit-learn hỗ trợ tính ma trận nhầm lẫn và chỉ số Macro-F1; Matplotlib phục vụ vẽ biểu đồ chòm sao, đường cong học và đường cong Accuracy–SNR. Mọi lần huấn luyện đều tự động ghi lại phiên bản các thư viện, thiết bị tính toán và dấu vân tay `SHA-256` của tập dữ liệu nhằm bảo đảm khả năng tái lập và truy vết.

**Tổ chức chương trình.** Toàn bộ mã nguồn mô phỏng và học máy được tổ chức theo cấu trúc mô-đun rõ ràng trong thư mục gốc dự án (`ofdm/`, `Cnn/`, `Test/`, `data/`, `outputs/`), tóm tắt tại Bảng 2.8.

*Bảng 2.8 Cấu trúc các mô-đun phần mềm của hệ thống mô phỏng OFDM và CNN*

| **Mô-đun / Thư mục** | **Đầu vào chính** | **Đầu ra và trách nhiệm** |
| --- | --- | --- |
| `ofdm/configs/ofdm_baseline.json`, `ofdm/config.py` | Tham số OFDM, kênh, SNR, seed, tỷ lệ chia | Quản lý cấu hình JSON và đối tượng `OFDMConfig` kèm kiểm tra ràng buộc vật lý. |
| `ofdm/modulation.py` | Chuỗi bit hoặc ký hiệu, loại điều chế | Ánh xạ/giải ánh xạ QPSK, 16QAM, 64QAM chuẩn hóa năng lượng; tính EVM, BER. |
| `ofdm/transmitter.py` | Bit payload, `OFDMConfig`, nguồn ngẫu nhiên | Tạo preamble BPSK cố định, IFFT trực chuẩn, chèn CP và ghép khung phát. |
| `ofdm/channel.py` | Khung phát, loại kênh, SNR, nguồn ngẫu nhiên | Mô phỏng truyền qua kênh AWGN hoặc Rayleigh đa đường; ghi chẩn đoán kênh. |
| `ofdm/receiver.py` | Khung thu đã căn chỉnh, cấu trúc khung, preamble | Bỏ CP, FFT, ước lượng LS, cân bằng ZF có điều hòa; trích ba chuỗi thô A, B, C. |
| `ofdm/dataset.py`, `ofdm/__main__.py` | Cấu hình, số khung/điều kiện, chế độ SNR | Chuẩn hóa RMS, chia tập theo `frame_id`, lưu `.npz`/`_meta.json`; CLI `demo`/`validate`/`generate`. |
| `Cnn/configs/cnn_baseline.json`, `Cnn/config.py` | Siêu tham số học, kiến trúc, nhánh, danh sách seed | Quản lý cấu hình huấn luyện `TrainConfig` và kiểm tra tính hợp lệ tham số. |
| `Cnn/data.py` | Tệp `.npz` và `_meta.json`, tên nhánh A/B/C | Kiểm định tính toàn vẹn dữ liệu, kiểm tra chống rò rỉ nhóm, đóng gói `OFDMDataset` và `DataLoader`. |
| `Cnn/model.py` | Tensor `(B, 2, L)`, tham số kiến trúc | Định nghĩa mạng `CNN1D`, hàm chuẩn hóa thô `normalize_raw_iq`, API suy luận `predict` và đo độ trễ `benchmark_latency`. |
| `Cnn/train.py` | Dataset, `TrainConfig`, thư mục đầu ra | Khởi tạo trọng số chung theo seed, huấn luyện độc lập từng nhánh, lưu `best.pt`, `history` và `run_metadata.json`. |
| `Cnn/evaluate.py`, `Cnn/plots.py`, `Cnn/__main__.py` | Checkpoint `best.pt`, dataset kiểm thử, split | Kiểm chứng `SHA-256` dataset, tính Accuracy/Macro-F1/ma trận nhầm lẫn theo kênh và SNR, vẽ biểu đồ; CLI `inspect-data`/`train`/`evaluate`. |
| `Test/test_ofdm_*.py`, `Cnn/tests/test_cnn_*.py` | Các kịch bản kiểm thử đơn vị và tích hợp | Bộ kiểm thử tự động xác minh vật lý OFDM, hợp đồng dữ liệu, huấn luyện và đánh giá CNN. |

Bộ đọc dữ liệu trong `Cnn/data.py` đối chiếu chặt chẽ từng chỉ số `frame_id` giữa mảng `.npz` và `frame_records` trong `_meta.json`, tách đúng ba tập `train` (`split = 0`), `val` (`split = 1`) và `test` (`split = 2`), đồng thời giữ liên kết giữa tensor `float32`, nhãn `int64`, `frame_id`, `snr` và `channel_type` trong mọi lô huấn luyện. Mọi lần chạy đều ghi vào một thư mục riêng dưới `outputs/cnn/` và từ chối ghi đè kết quả cũ để bảo vệ lịch sử thí nghiệm.

## **2.3.2 Thiết kế kiến trúc CNN**

Kiến trúc cơ sở triển khai trong `Cnn/model.py` là mạng CNN một chiều (`CNN1D`) thao tác trực tiếp trên tensor đầu vào số thực hai kênh I/Q có kích thước $B \times 2 \times L$ (theo quy ước `Conv1d` của PyTorch [12]). Với cấu hình OFDM cơ sở tại mục 2.2 ($L = 128$), đầu vào có dạng $B \times 2 \times 128$. Kiến trúc này được thiết kế gọn nhẹ nhằm làm cấu hình cơ sở đối chiếu hiệu quả giữa ba nhánh A, B và C; số kênh lọc, kích thước nhân tích chập, số nơ-ron tầng ẩn và tỷ lệ Dropout đều có thể điều chỉnh qua cấu hình JSON ở các kịch bản kiểm thử mở rộng.

![Hình 2.8 Kiến trúc mạng CNN 1D cơ sở gồm hai khối tích chập trên hai kênh I/Q, gộp trung bình toàn cục và hai tầng kết nối đầy đủ cho ba logits đầu ra.](../figures/Hinh_2_8_Kien_truc_CNN1D.png)

*Hình 2.8 Kiến trúc mạng CNN 1D cơ sở với chiều dài cửa sổ $L = 128$ (`Cnn/model.py`).*

Hình 2.8 và Bảng 2.9 trình bày luồng kích thước tensor và số lượng tham số học qua từng tầng của mô hình cơ sở (tổng cộng 50.499 tham số học).

*Bảng 2.9 Cấu hình tầng, kích thước đầu ra và số tham số của mạng CNN 1D cơ sở ($L = 128$)*

| **Khối xử lý** | **Cấu hình chính** | **Kích thước đầu ra** | **Tham số học** |
| --- | --- | --- | --- |
| Đầu vào | Hai kênh số thực I và Q | $B \times 2 \times 128$ | 0 |
| Tích chập 1 (`conv1` + `relu1`) | `Conv1d(2 → 64, k=7, s=1, p=3)`; ReLU | $B \times 64 \times 128$ | 960 |
| Tích chập 2 (`conv2` + `relu2`) | `Conv1d(64 → 128, k=5, s=1, p=2)`; ReLU | $B \times 128 \times 128$ | 41.088 |
| Gộp toàn cục & trải phẳng | `AdaptiveAvgPool1d(1)`; `Flatten(start_dim=1)` | $B \times 128$ | 0 |
| Kết nối đầy đủ 1 (`fc1` + `relu3` + `dropout`) | `Linear(128 → 64)`; ReLU; `Dropout(0,3)` | $B \times 64$ | 8.256 |
| Tầng đầu ra (`fc2`) | `Linear(64 → 3)` (trả về logits thô) | $B \times 3$ | 195 |
| **Tổng cộng** | **Kiến trúc `CNN1D` cơ sở (`Cnn/model.py`)** | **3 logits mỗi cửa sổ** | **50.499** |

Quy trình lan truyền thẳng của mạng `CNN1D` được tổ chức gọn qua các bước xử lý tuần tự sau (triển khai trong `Cnn/model.py`):

- **Kiểm tra đầu vào:** Xác nhận tensor đầu vào có đúng 3 chiều `(B, 2, L)` với $B > 0$ và $L > 0$, trong đó kênh 0 là $I$ và kênh 1 là $Q$.
- **Trích xuất đặc trưng tầng 1:** Áp dụng `Conv1d` gồm 64 bộ lọc kích thước nhân $k = 7$, bước trượt $s = 1$, đệm đối xứng $p = 3$ (bảo toàn chiều dài $L = 128$) kèm hệ số dịch (bias), theo sau bởi hàm kích hoạt phi tuyến `ReLU`.
- **Trích xuất đặc trưng tầng 2:** Áp dụng `Conv1d` gồm 128 bộ lọc kích thước nhân $k = 5$, bước trượt $s = 1$, đệm đối xứng $p = 2$ (tiếp tục bảo toàn chiều dài $L = 128$) kèm bias, theo sau bởi hàm kích hoạt `ReLU`.
- **Tổng hợp đặc trưng bất biến độ dài:** Áp dụng gộp trung bình toàn cục `AdaptiveAvgPool1d(1)` để nén toàn bộ chiều dài $L$ của mỗi kênh thành một giá trị đại diện duy nhất, sau đó trải phẳng thành vector 128 chiều. Nhờ lớp này, kiến trúc không phụ thuộc cứng vào $L = 128$ mà vẫn hoạt động ổn định nếu thay đổi độ dài cửa sổ ở các bài kiểm thử khác.
- **Bộ phân loại và chống quá khớp:** Đưa vector 128 chiều qua tầng kết nối đầy đủ `Linear(128 → 64)`, kích hoạt `ReLU` và áp dụng `Dropout` với tỷ lệ $0{,}3$ (chỉ hoạt động khi huấn luyện) nhằm hạn chế quá khớp, cuối cùng qua tầng `Linear(64 → 3)` để xuất trực tiếp 3 giá trị logits chưa chuẩn hóa.

Kiến trúc cơ sở không sử dụng `MaxPool1d` giữa hai tầng tích chập để giữ nguyên độ phân giải dọc chuỗi trước khi tổng hợp toàn cục, đồng thời giữ mô hình gọn nhẹ với 50.499 tham số học. Cùng một lớp mạng được khởi tạo lại thành ba mô hình riêng cho ba nhánh A, B và C thay vì chia sẻ trọng số, do ý nghĩa vật lý của trục $L$ khác nhau giữa miền thời gian (nhánh A) và miền tần số (nhánh B, C). Cần lưu ý rằng việc nối hai ký hiệu OFDM liên tiếp thành một chuỗi $L = 128$ có thể tạo điểm chuyển tiếp tại ranh giới ký hiệu; đây là đặc điểm cần xem xét khi phân tích kết quả thực nghiệm ở Chương 3.

## **2.3.3 Quy trình huấn luyện và lựa chọn mô hình**

Mỗi mô hình được huấn luyện có giám sát bằng hàm mất mát `CrossEntropyLoss` (`reduction="mean"`) nhận trực tiếp tensor logits kích thước $B \times 3$ và vector nhãn số nguyên $\{0, 1, 2\}$, không đặt hàm Softmax trước hàm mất mát [15]. Thuật toán tối ưu sử dụng trong cấu hình cơ sở là **Adam** [19].

Nhằm hỗ trợ nhiều kịch bản kiểm thử trong đồ án (từ chạy thử nhanh *smoke test* đến huấn luyện cơ sở và thử nghiệm thay đổi siêu tham số), các tham số huấn luyện được đọc từ tệp JSON. Bảng 2.10 trình bày bộ siêu tham số của **cấu hình cơ sở** trong `Cnn/configs/cnn_baseline.json`.

*Bảng 2.10 Siêu tham số huấn luyện của cấu hình cơ sở (`Cnn/configs/cnn_baseline.json`)*

| **Thành phần** | **Giá trị cấu hình cơ sở** | **Vai trò** |
| --- | --- | --- |
| Hàm mất mát | `CrossEntropyLoss` (`reduction="mean"`) | Phân loại đơn nhãn ba lớp trực tiếp từ logits |
| Bộ tối ưu | `Adam` | Cập nhật thích nghi trọng số mạng theo gradient |
| Learning rate | `0,001` (cố định trong cấu hình cơ sở) | Bước cập nhật trọng số ban đầu |
| Weight decay | `0,0` (hỗ trợ cấu hình $> 0$ khi mở rộng) | Hệ số điều chuẩn L2 nếu cần trong các kịch bản mở rộng |
| Batch size | `64` (`drop_last=False`) | Số cửa sổ I/Q trong một mini-batch |
| Số epoch tối đa | `50` | Ngân sách học tối đa cho mỗi lần chạy |
| Dropout | `0,3` | Giảm quá khớp tại tầng ẩn kết nối đầy đủ |
| Dừng sớm (Early stopping) | `patience = 8`, ngưỡng `min_delta = 10⁻⁴` | Dừng sớm khi `val_loss` ngừng cải thiện đáng kể |
| Seed huấn luyện | `2026, 2027, 2028` | Đánh giá độ ổn định qua 3 lần khởi tạo và xáo trộn lô độc lập |
| Nạp dữ liệu | `num_workers = 0` | Bảo đảm ổn định và tái lập thứ tự lô trên Windows |

Một đặc điểm thiết kế quan trọng trong `Cnn/train.py` nhằm bảo đảm so sánh công bằng tuyệt đối là **kiểm soát khởi tạo trọng số chung theo từng seed**: với mỗi seed trong danh sách, chương trình khởi tạo một bản mẫu mạng `CNN1D` duy nhất lấy trạng thái trọng số ban đầu (`initial_state_dict`), sau đó nạp cùng bộ trọng số khởi đầu này cho cả ba nhánh A, B và C trước khi đặt lại bộ sinh ngẫu nhiên và huấn luyện độc lập từng nhánh. Toàn bộ ba seed đều chạy trên cùng một phiên bản bộ dữ liệu và cùng phân chia `train/val/test`.

![Hình 2.9 Vòng lặp huấn luyện theo epoch gồm cập nhật trên tập train, đánh giá trên validation, lưu checkpoint tốt nhất và kiểm tra điều kiện dừng sớm.](../figures/Hinh_2_9_Vong_huan_luyen.png)

*Hình 2.9 Lưu đồ vòng lặp huấn luyện và lựa chọn checkpoint theo tập validation (`Cnn/train.py`). Nguyên tắc tối ưu và tách tập đối chiếu [14], [16].*

Quy trình cập nhật trọng số và lựa chọn checkpoint trong mỗi epoch (minh họa ở Hình 2.9 và triển khai trong `Cnn/train.py`) được thực hiện theo các bước sau:

- **Thiết lập chế độ huấn luyện và duyệt lô (`train`):** Chuyển mô hình sang `model.train()`; duyệt từng mini-batch `(x, y)` từ `train_loader` (đã xáo trộn bằng `torch.Generator` gắn với seed hiện tại và đặt `drop_last=False`).
- **Lan truyền thẳng và kiểm tra số học:** Xóa gradient cũ bằng `optimizer.zero_grad()`, đưa lô dữ liệu lên thiết bị tính toán (GPU CUDA hoặc CPU), tính `logits` và hàm mất mát `CrossEntropyLoss`, đồng thời kiểm tra tính hữu hạn (`torch.isfinite`) của cả giá trị mất mát lẫn gradient mọi tham số để phát hiện sớm hiện tượng tràn số.
- **Lan truyền ngược và cập nhật trọng số:** Thực hiện `loss.backward()` và `optimizer.step()` theo thuật toán Adam. Mất mát và độ chính xác của cả epoch được tổng hợp có trọng số theo số mẫu thực tế của từng lô (bảo đảm độ chính xác khi lô cuối có kích thước nhỏ hơn `batch_size`).
- **Đánh giá trên tập xác thực (`validation`):** Chuyển mô hình sang `model.eval()` kết hợp `torch.no_grad()` để tính `val_loss` và `val_acc` có trọng số trên toàn bộ tập validation mà không cập nhật trọng số [14].
- **Quy tắc lưu `best.pt` và dừng sớm tách biệt:** Hệ thống luôn lưu checkpoint `best.pt` mỗi khi `val_loss` đạt mức nhỏ nhất tuyệt đối mới (`val_loss < best_val_loss`) để không bỏ lỡ trạng thái tốt nhất; trong khi đó, bộ đếm dừng sớm `epochs_no_improve` chỉ đặt lại về 0 khi mức giảm vượt ngưỡng `min_delta = 10⁻⁴` so với mốc tham chiếu, và kích hoạt dừng vòng học khi đạt `patience = 8` epoch liên tiếp không cải thiện đáng kể.

Tệp `best.pt` lưu dưới dạng từ điển tensor và siêu dữ liệu nguyên thủy (không lưu nguyên đối tượng Python để bảo đảm an toàn khi nạp với `weights_only=True`), gồm: `state_dict`, `model_config`, `class_mapping`, chiều dài cửa sổ `L`, `branch`, `training_seed`, `training_config`, `best_epoch`, `best_val_loss`, `best_val_acc`, thông tin chuẩn hóa `norm_info`, dấu vân tay tập dữ liệu `dataset_fingerprint` (`SHA-256` của cả `.npz` và `_meta.json`) và phiên bản các thư viện.

## **2.3.4 Quy trình chạy mô phỏng và kiểm tra trên Python**

Quy trình triển khai và thực nghiệm được tổ chức thành bốn giai đoạn nối tiếp có điều kiện nghiệm thu rõ ràng trước khi chuyển bước (Bảng 2.11). Các bước kiểm chứng vật lý và kiểm thử đơn vị đã được tự động hóa bằng `pytest` (trong `Test/` và `Cnn/tests/`) cùng các lệnh CLI của hai gói `ofdm` và `Cnn`.

*Bảng 2.11 Trình tự kiểm chứng và thực thi mô phỏng bằng Python*

| **Giai đoạn** | **Nội dung kiểm tra và thực thi** | **Tiêu chí đạt trước khi sang bước tiếp theo** |
| --- | --- | --- |
| 1. Kiểm chứng liên kết OFDM | Chạy `ofdm validate` và bộ test `Test/test_ofdm_*.py`: kiểm tra ánh xạ/giải ánh xạ, IFFT/FFT trực chuẩn, CP, LS–ZF không nhiễu và phương sai AWGN. | Không nhiễu đạt $\text{BER} = 0$, sai số $|Y - H \cdot X| < 10^{-12}$, $\text{NMSE} < 10^{-14}$; phương sai nhiễu I/Q khớp lý thuyết. |
| 2. Sinh và kiểm định bộ dữ liệu | Sinh bộ nhỏ (`smoke`/`demo`) và bộ nghiên cứu (`full`); chạy `Cnn inspect-data` kiểm tra định dạng, phân bố và tách tập. | Không trùng `frame_id` giữa `train/val/test`; đúng kích thước $N \times 2 \times L$, kiểu `float32`; công suất RMS $\approx 1$; không giá trị `NaN`/`Inf`. |
| 3. Kiểm thử đường ống học (Smoke test) | Chạy huấn luyện ngắn (ví dụ `Cnn/configs/cnn_smoke.json`) và bộ test `Cnn/tests/test_cnn_*.py`: kiểm tra forward/backward, lưu và nạp `best.pt`, đánh giá `evaluate`. | Loss và gradient hữu hạn; checkpoint nạp lại khớp dấu vân tay `SHA-256` và tái lập đúng kết quả đánh giá. |
| 4. Thực nghiệm khảo sát chính thức | Khóa phiên bản tập dữ liệu, cấu hình và tập test; chạy đầy đủ các nhánh A, B, C qua nhiều seed và tổng hợp kết quả. | Đầy đủ `best.pt`, lịch sử học, tệp dự đoán, chỉ số theo kênh/SNR và bảng so sánh đa seed để phân tích ở Chương 3. |

Do hệ thống cho phép tùy biến kịch bản dữ liệu và cấu hình huấn luyện, ma trận thí nghiệm tại Bảng 2.12 trình bày **kịch bản khảo sát cơ sở** triển khai trực tiếp theo `ofdm/configs/ofdm_baseline.json` và `Cnn/configs/cnn_baseline.json`. Trong kịch bản cơ sở này, mỗi mô hình nhánh được huấn luyện trên tập dữ liệu hỗn hợp gồm cả hai điều kiện kênh AWGN và Rayleigh (3 nhánh × 3 seed = 9 lượt chạy), sau đó mô-đun đánh giá tự động tính kết quả tổng hợp lẫn tách riêng cho từng kênh AWGN và Rayleigh tại mọi mức SNR. Ngoài kịch bản cơ sở này, cùng đường ống chương trình cũng hỗ trợ các bài kiểm thử mở rộng trong Chương 3 như: sinh hai tập dữ liệu tách riêng AWGN và Rayleigh để huấn luyện riêng biệt theo từng kênh (18 lượt chạy), thay đổi quy mô số khung, mở rộng/thu hẹp dải SNR hoặc tinh chỉnh kiến trúc và siêu tham số CNN.

*Bảng 2.12 Ma trận thí nghiệm của kịch bản khảo sát cơ sở*

| **Cấu hình kịch bản** | **Nhánh huấn luyện độc lập** | **Tập seed huấn luyện** | **Số lượt chạy** | **Phạm vi đánh giá trên tập test** |
| --- | --- | --- | --- | --- |
| Cơ sở đa kênh (AWGN + Rayleigh trong cùng bộ dữ liệu, 16 mức SNR từ $-10$ đến $20\text{ dB}$) | A, B và C (khởi tạo cùng trọng số ban đầu theo từng seed) | `2026, 2027, 2028` | 9 (3 nhánh × 3 seed) | Tổng hợp toàn tập; tách riêng kênh AWGN; tách riêng kênh Rayleigh; đường cong theo từng mức SNR |

Trong mọi phép đối chiếu giữa nhánh A, B và C, mô-đun `Cnn/evaluate.py` tự động kiểm tra ràng buộc bắt buộc: các mô hình được so sánh phải đánh giá trên **cùng thứ tự `frame_id`, cùng tập nhãn thật, cùng ánh xạ lớp, cùng tập seed và cùng kiến trúc mô hình**, loại bỏ nguy cơ so sánh khập khiễng giữa các lần chạy khác nhau.

## **2.3.5 Suy luận và lưu kết quả mô phỏng**

Ở giai đoạn suy luận và đánh giá kiểm thử, chương trình nạp đúng tệp `best.pt` của nhánh khảo sát và kiểm chứng tính tương thích dữ liệu trước khi dự đoán. Quy trình nạp mô hình và suy luận trên một cửa sổ hoặc lô I/Q mới (triển khai qua `load_model_checkpoint` trong `Cnn/evaluate.py` và `predict`, `normalize_raw_iq` trong `Cnn/model.py`) gồm các bước sau:

- **Nạp checkpoint an toàn:** Tải tệp `best.pt` với `weights_only=True` lên thiết bị đích, xác thực cấu trúc `model_config`, `state_dict` và `class_mapping`, khởi tạo lại đối tượng `CNN1D` đúng cấu hình đã lưu, nạp trọng số và chuyển sang chế độ `model.eval()`.
- **Kiểm chứng nguồn dữ liệu (khi đánh giá thực nghiệm):** Đối chiếu dấu vân tay `SHA-256` của cả tệp `.npz` lẫn `_meta.json`, kiểm tra chiều dài cửa sổ `L`, ánh xạ lớp và quy tắc chuẩn hóa RMS (`norm_epsilon`) khớp hoàn toàn với thông tin lưu trong checkpoint.
- **Chuẩn bị tensor đầu vào đúng quy ước:** Nếu dữ liệu lấy từ bộ `.npz` của chuỗi OFDM thì đưa trực tiếp dạng `(2, L)` hoặc `(B, 2, L)` vì đã được chuẩn hóa RMS; nếu là chuỗi phức hoặc mảng I/Q thô bên ngoài thì gọi `normalize_raw_iq` đúng một lần trước khi đưa vào `predict` để tránh chuẩn hóa lặp. Kiểm tra toàn bộ phần tử đều hữu hạn.
- **Thực thi suy luận và hậu xử lý:** Chạy truyền thẳng bên trong khối `torch.inference_mode()` để nhận vector `logits`, áp dụng hàm `Softmax` để lấy phân bố điểm xác suất giữa ba lớp và chọn chỉ số lớp dự đoán theo `argmax`, sau đó ánh xạ ngược sang tên điều chế (`QPSK`, `16QAM`, `64QAM`) theo `class_mapping` lưu trong checkpoint. Nhãn thật tuyệt đối không tham gia vào đường suy luận.

Cần lưu ý rằng các giá trị Softmax phản ánh mức độ ưu tiên tương đối trong tập ba lớp đã học, không tự động trở thành xác suất đã hiệu chuẩn; khi gặp tín hiệu ngoài tập ba lớp, mô hình vẫn gán vào một trong ba lớp do thiết kế phân loại tập đóng.

Toàn bộ kết quả của một lượt huấn luyện và đánh giá được lưu có cấu trúc trong `outputs/cnn/<tên_thí_nghiệm>/` theo Bảng 2.13 để phục vụ trực tiếp cho việc vẽ biểu đồ và phân tích ở Chương 3.

*Bảng 2.13 Các tệp kết quả lưu trữ tự động cho mỗi thí nghiệm (`Cnn/train.py` và `Cnn/evaluate.py`)*

| **Vị trí & Tệp kết quả** | **Nội dung và mục đích sử dụng** |
| --- | --- |
| `effective_config.json`, `dataset_manifest.json`, `training_summary.json` | Cấu hình huấn luyện hiệu lực, dấu vân tay và danh sách `frame_id` của từng tập dữ liệu, tóm tắt kết quả tốt nhất các nhánh/seed. |
| `branch_<X>/seed_<S>/best.pt` | Trọng số tại epoch có `val_loss` thấp nhất kèm `model_config`, ánh xạ lớp, quy tắc chuẩn hóa và dấu vân tay dataset. |
| `branch_<X>/seed_<S>/history.csv`, `history.json`, `training_curves.png` | Lịch sử từng epoch gồm `train_loss`, `train_acc`, `val_loss`, `val_acc`, `lr`, thời gian thực thi và biểu đồ hội tụ. |
| `branch_<X>/seed_<S>/run_metadata.json` | Trạng thái chạy, thiết bị, thời gian huấn luyện, số mẫu và danh sách `frame_id` của tập `train`/`val`. |
| `branch_<X>/seed_<S>/predictions_<split>.csv` | Dự đoán chi tiết từng khung: `branch`, `seed`, `frame_id`, nhãn thật, nhãn dự đoán, mức SNR, loại kênh và xác suất từng lớp. |
| `branch_<X>/seed_<S>/metrics_<split>.json`, `metrics_by_group_<split>.csv` | Accuracy tổng thể, Macro-F1, các mốc cơ sở (ngẫu nhiên $1/3$ và lớp đa số từ `train`), Accuracy theo từng mức SNR và từng kênh. |
| `branch_<X>/seed_<S>/confusion_matrix_{raw,norm}_<split>[_<kênh>].csv/.png` | Ma trận nhầm lẫn dạng số đếm và chuẩn hóa theo hàng (tổng thể và tách riêng từng kênh), dùng để suy ra Precision/Recall/F1 từng lớp. |
| `summary_comparison_<split>.csv`, `summary_aggregate_<split>.{csv,json}`, `accuracy_vs_snr_*.png` | Bảng đối chiếu chi tiết từng `(nhánh, seed)`, tổng hợp trung bình và độ lệch chuẩn qua các seed, cùng biểu đồ Accuracy–SNR so sánh A, B và C. |

**Tổng hợp chỉ số và phạm vi đo thời gian.** Các chỉ số Accuracy, Macro-F1, ma trận nhầm lẫn (lớp thật theo hàng, lớp dự đoán theo cột) cùng Precision, Recall và F1 từng lớp suy ra từ ma trận nhầm lẫn được tính thống nhất theo mục 1.3.7 [17], áp dụng quy ước `zero_division=0` cho Macro-F1 và gắn `N/A` cho hàng ma trận nhầm lẫn không có mẫu. Khi chạy nhiều seed trên cùng tập test, hệ thống tự động tính giá trị trung bình và độ lệch chuẩn giữa các seed (`summary_aggregate_<split>.json`) để đánh giá độ ổn định của quá trình huấn luyện. Ngoài ra, hàm `benchmark_latency` trong `Cnn/model.py` hỗ trợ đo thời gian suy luận theo phạm vi rõ ràng được phân tách tại Bảng 2.14.

*Bảng 2.14 Phạm vi các phép đo thời gian thực thi trong hệ thống*

| **Phép đo** | **Mốc bắt đầu và kết thúc** | **Thông tin cần ghi nhận kèm theo** |
| --- | --- | --- |
| Thời gian suy luận CNN (`benchmark_latency`) | Từ tensor đã chuẩn bị sẵn trên thiết bị đến đầu ra `logits` (không gồm xử lý tín hiệu OFDM). | `batch_size = 1`, thiết bị (`cpu`/`cuda`), số lượt làm nóng (`num_warmup`), số lượt đo (`num_runs`), trung bình và các phân vị p50/p95/p99. |
| Thời gian xử lý toàn nhánh | Từ khung thu đã căn chỉnh đến quyết định lớp của CNN (gồm các bước xử lý riêng của nhánh A, B hoặc C). | Tách CP, FFT, ước lượng/cân bằng (nếu là B/C), chuẩn hóa RMS và suy luận CNN. |
| Thời gian huấn luyện (`total_training_time_sec`) | Từ lúc bắt đầu vòng epoch 1 đến khi hoàn tất hoặc kích hoạt dừng sớm. | Số epoch thực tế đã chạy, kích thước tập train/val, thiết bị tính toán. |

Khi đo độ trễ trên GPU CUDA, chương trình thực hiện chạy làm nóng (mặc định 20 lượt) và gọi đồng bộ `torch.cuda.synchronize()` tại cả mốc bắt đầu và kết thúc của từng lượt đo (mặc định 100 lượt) để ghi nhận chính xác thời gian thực thi. Như đã lưu ý tại mục 1.3.7 và 2.1.4, trường `ber_C` trong siêu dữ liệu dữ liệu là oracle BER dùng kiểm chứng liên kết khi biết trước điều chế phát, không thay thế các chỉ số phân loại điều chế của CNN.

# **2.4 Kết luận chương**

Chương 2 đã hoàn thiện thiết kế và hiện thực bằng Python toàn bộ hệ thống mô phỏng liên kết OFDM và nhận dạng điều chế bằng mạng CNN 1D cho ba lớp QPSK, 16QAM và 64QAM. Ba biểu diễn tín hiệu I/Q tại nhánh A (miền thời gian trước FFT), nhánh B (miền tần số sau FFT) và nhánh C (miền tần số sau ước lượng LS và cân bằng ZF có điều hòa) được trích xuất đồng bộ từ cùng một khung thu, chuẩn hóa năng lượng RMS về mức đơn vị thành tensor kích thước $2 \times L$ và phân chia chặt chẽ theo `frame_id` nhằm loại bỏ rò rỉ dữ liệu.

Trên giao diện dữ liệu đã chuẩn hóa, chương đã xây dựng kiến trúc mạng `CNN1D` cơ sở (hai khối tích chập kết hợp gộp trung bình toàn cục và bộ phân loại có Dropout, tổng cộng 50.499 tham số học), quy trình huấn luyện công bằng với khởi tạo trọng số chung theo từng seed, cơ chế dừng sớm – lưu checkpoint an toàn có kiểm chứng dấu vân tay dữ liệu, cùng hệ thống xuất kết quả và đo độ trễ tự động. Toàn bộ chuỗi xử lý OFDM và CNN được tham số hóa linh hoạt, cho phép triển khai từ cấu hình cơ sở đến nhiều kịch bản kiểm thử mở rộng khác nhau; các kết quả thực nghiệm, phân tích ma trận nhầm lẫn và so sánh hiệu năng ba nhánh theo kênh và SNR sẽ được trình bày chi tiết trong Chương 3.
