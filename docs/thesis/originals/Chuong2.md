# CHƯƠNG 2. XÂY DỰNG MÔ HÌNH CNN NHẬN DẠNG ĐIỀU CHẾ TRÊN DỮ LIỆU I/Q

Trên cơ sở lý thuyết về điều chế số, biểu diễn băng gốc I/Q, kênh truyền vô tuyến và mạng tích chập một chiều (CNN 1D) tại Chương 1, chương này trình bày phương pháp thiết kế và hiện thực hóa hệ thống nhận dạng điều chế tự động trong liên kết OFDM bằng ngôn ngữ Python. Toàn bộ nội dung được triển khai theo một mạch tuần tự thống nhất từ tầng vật lý đến mô hình học sâu và giao diện thực nghiệm: thiết lập sơ đồ liên kết OFDM và cơ chế trích xuất đồng bộ ba nhánh tín hiệu A, B, C (mục 2.1); xây dựng bộ ba kịch bản dữ liệu tham số hóa (`TH1`, `TH2`, `TH5`), chuẩn hóa bảo toàn hình học I/Q và phân tách tập chống rò rỉ (mục 2.2); phân tích sâu chức năng từng khối trong kiến trúc `CNN1D`, cơ chế huấn luyện xen kẽ đa kịch bản, tiêu chí chọn mô hình theo trường hợp yếu nhất cùng quy trình đánh giá – suy luận trên bộ thu mù (mục 2.3).

Thay vì cố định vào một tập dữ liệu đơn lẻ, toàn bộ chuỗi mô phỏng vật lý (`ofdm/`), đường ống học sâu (`Cnn/`) và ứng dụng thực nghiệm trực quan (`Web/`) được thiết kế theo hướng **tham số hóa có kiểm soát ràng buộc**. Thiết kế này vừa bảo toàn khả năng kiểm chứng vật lý độc lập của liên kết phát – thu, vừa cho phép huấn luyện một mô hình CNN duy nhất cho mỗi nhánh học đồng thời qua nhiều độ dài cửa sổ quan sát và điều kiện nhiễu xuyên ký hiệu (ISI) khác nhau.

# **2.1 Xây dựng sơ đồ và quy trình hoạt động của hệ thống nhận dạng**

## **2.1.1 Mục tiêu bài toán và phạm vi thiết kế**

Mục tiêu cốt lõi của hệ thống là sử dụng mạng `CNN1D` để tự động phân loại phương thức điều chế của phần dữ liệu (payload) thuộc ba lớp QPSK, 16QAM và 64QAM trực tiếp từ một cửa sổ mẫu phức băng gốc I/Q thu được trong hệ thống OFDM. Trong mỗi khung truyền, các sóng mang con của phần payload sử dụng chung một sơ đồ điều chế, trong khi các khung khác nhau có thể mang điều chế khác nhau và chịu tác động của các điều kiện kênh, mức tỷ số tín hiệu trên nhiễu (SNR) cũng như độ dài vùng quan sát khác nhau.

Để cô lập rõ ảnh hưởng của vị trí trích xuất tín hiệu, độ dài quan sát và méo kênh đa đường đối với năng lực biểu diễn của CNN, máy thu ở giai đoạn này được giả định đã đồng bộ đúng thời điểm bắt đầu khung, biết cấu trúc tham số OFDM ($N_{\text{FFT}}$, $N_{\text{CP}}$, số ký hiệu payload $N_{\text{sym}}$) và biết chuỗi tham chiếu đầu khung (preamble) phục vụ ước lượng kênh. Thành phần duy nhất máy thu chưa biết là bậc điều chế của payload — thông tin mà bộ thu truyền thống bắt buộc phải được báo hiệu trước mới có thể giải ánh xạ bit đúng. Các quy ước biên của bài toán được xác lập tại Bảng 2.1.

*Bảng 2.1 Phạm vi bài toán và các giả định thiết kế hệ thống*

| **Khía cạnh thiết kế** | **Quy ước trong hệ thống** | **Ý nghĩa đối với mô hình hóa** |
| --- | --- | --- |
| Tập lớp phân loại ($K = 3$) | `QPSK` ($0$), `16QAM` ($1$), `64QAM` ($2$) | Phân loại tập đóng (closed-set), thống nhất chỉ số lớp ở mọi kịch bản |
| Vị trí quan sát phía thu | Nhánh A (trước FFT), Nhánh B (sau FFT), Nhánh C (sau cân bằng) | Đối chiếu trực tiếp đánh đổi giữa độ phức tạp DSP và độ tách lớp của CNN |
| Giả định đồng bộ & tham chiếu | Đồng bộ khung lý tưởng ($\text{CFO} = 0$); 1 ký hiệu preamble BPSK cố định | Preamble dùng chung cho cả 3 lớp nên hỗ trợ ước lượng kênh mà không rò rỉ nhãn |
| Mô hình kênh & kịch bản vật lý | Kênh AWGN và Rayleigh đa đường; hỗ trợ cả chế độ không ISI và có ISI | Đánh giá độ bền vững của CNN khi thay đổi cửa sổ quan sát $L$ và độ dài CP |

## **2.1.2 Sơ đồ khối liên kết OFDM và quan hệ tham số vật lý**

Sơ đồ tổng thể của hệ thống (Hình 2.1) kết hợp chuỗi phát – kênh truyền – thu OFDM băng gốc [4] với ba điểm trích xuất tín hiệu đồng bộ đưa vào ba mô hình CNN độc lập tương ứng với nhánh A, nhánh B và nhánh C.

![Hình 2.1 Sơ đồ bộ phát OFDM, kênh truyền và bộ thu với ba nhánh CNN A, B, C. Tham chiếu đã biết được đưa vào khối ước lượng và cân bằng kênh.](../figures/Hinh_2_1.png)

*Hình 2.1 Sơ đồ hệ thống nhận dạng tại ba vị trí thu. Liên kết OFDM tham khảo [4]; cơ chế trích xuất đồng bộ ba nhánh và mô hình CNN do nhóm thực hiện thiết kế.*

Trong mã nguồn gói `ofdm/`, hành vi vật lý của toàn liên kết không bị gán cứng mà được điều khiển thông qua mối liên hệ toán học giữa nhóm tham số cấu trúc khung trong lớp `OFDMConfig` (`ofdm/config.py`):

- **Quan hệ cấu trúc khung và độ dài cửa sổ quan sát:** Mỗi khung phát gồm 1 ký hiệu preamble ghép nối tiếp với $N_{\text{sym}}$ ký hiệu payload (`num_payload_symbols`), mỗi ký hiệu có $N_{\text{FFT}}$ sóng mang con (`nfft`) và gắn tiền tố vòng độ dài $N_{\text{CP}}$ mẫu (`cp_length`). Tổng số mẫu miền thời gian của khung phát là $(1 + N_{\text{sym}})(N_{\text{FFT}} + N_{\text{CP}})$, nhưng sau khi tách bỏ tiền tố vòng và ký hiệu tham chiếu ở phía thu, số mẫu phức hữu ích mang thông tin điều chế đưa vào cửa sổ phân loại của cả ba nhánh luôn thỏa mãn ràng buộc bất biến:

$$L = N_{\text{FFT}} \cdot N_{\text{sym}} \tag{2.1}$$

- **Quan hệ giữa độ trễ đa đường, tiền tố vòng và nhiễu xuyên ký hiệu (ISI):** Trên kênh Rayleigh đa đường gồm $N_{\text{tap}}$ vạch trễ rời rạc (`num_taps`, trải từ mẫu trễ $0$ đến $N_{\text{tap}} - 1$), phép tích chập tuyến tính với kênh chỉ biến đổi trọn vẹn thành tích chập vòng trên từng ký hiệu OFDM khi $N_{\text{CP}} \ge N_{\text{tap}} - 1$. Khi $N_{\text{CP}} < N_{\text{tap}} - 1$, đuôi đáp ứng xung của ký hiệu đứng trước tràn vào vùng lấy mẫu FFT của ký hiệu kế tiếp gây ra đồng thời nhiễu liên ký hiệu (ISI) và mất trực giao giữa các sóng mang con (ICI). Trong `OFDMConfig.validate()`, mối quan hệ này được kiểm soát tường minh bằng cờ `allow_isi`: mặc định hệ thống chặn mọi cấu hình vi phạm $N_{\text{CP}} < N_{\text{tap}} - 1$ để bảo vệ tính đúng đắn vật lý, và chỉ cho phép tạo kênh có ISI khi người dùng chủ đích bật `allow_isi = True` phục vụ kịch bản kiểm thử khắc nghiệt.
- **Bảo toàn công suất qua phép biến đổi trực chuẩn và định nghĩa SNR danh định:** Các chòm sao QPSK, 16QAM, 64QAM và chuỗi preamble BPSK (`preamble_seed = 42`) trong `ofdm/modulation.py` và `ofdm/transmitter.py` đều được chuẩn hóa về công suất ký hiệu trung bình bằng đơn vị ($\mathbb{E}[|X[k]|^2] = 1$). Kết hợp với cặp biến đổi IFFT/FFT trực chuẩn (`fft_norm = "ortho"`), công suất mẫu phát trung bình ở miền thời gian được giữ nguyên tại mức tham chiếu $P = 1$. Từ đó, tại mức SNR danh định $s$ (dB), hàm `add_awgn_noise` (`ofdm/channel.py`) xác định phương sai nhiễu phức $\sigma_w^2$ và sinh nhiễu Gauss phức đối xứng tâm theo công thức (2.2):

$$\sigma_{w}^{2} = P \cdot 10^{-s/10}, \qquad w[n] = \sqrt{\frac{\sigma_{w}^{2}}{2}}\left(z_{I}[n] + j z_{Q}[n]\right), \quad z_I[n], z_Q[n] \sim \mathcal{N}(0, 1) \tag{2.2}$$

Đối với kênh Rayleigh (`generate_rayleigh_taps`), mỗi vạch trễ được sinh độc lập theo phân bố Gauss phức $\mathcal{CN}(0, 1/N_{\text{tap}})$ sao cho tổng công suất kỳ vọng của kênh bằng $1$ nhưng không ép chuẩn hóa công suất tức thời từng khung, giữ đúng bản chất thăng giáng công suất thu thực tế [6], [7].

## **2.1.3 Bản chất tín hiệu tại ba nhánh A, B, C và hiện thực trong mã nguồn**

Điểm cốt lõi trong thiết kế bộ thu (`ofdm/receiver.py`) là từ cùng một tín hiệu thu miền thời gian `rx_signal` (cùng chuỗi bit phát, cùng đáp ứng kênh tức thời và cùng mẫu nhiễu cộng), hàm `process_rx_frame` trích xuất đồng thời ba chuỗi phức thô `raw_A`, `raw_B`, `raw_C` có cùng độ dài $L$ tương ứng với ba mức độ can thiệp xử lý tín hiệu số (DSP) khác nhau:

```python
# Trích lược luồng tách 3 nhánh đồng bộ trong ofdm/receiver.py (process_rx_frame)
preamble_time, payload_time = disassemble_frame(rx_signal, nfft, cp_length, num_payload_symbols)
raw_A = payload_time.reshape(-1)                          # Nhánh A: miền thời gian sau bỏ CP (L mẫu)

y_preamble_freq = ofdm_demodulate(preamble_time, norm=norm)
y_payload_freq = ofdm_demodulate(payload_time, norm=norm)
raw_B = y_payload_freq.reshape(-1)                        # Nhánh B: miền tần số sau FFT, chưa bù kênh

h_hat = estimate_channel_ls(y_preamble_freq, known_preamble_freq)
x_hat_payload = equalize_zf(y_payload_freq, h_hat, zf_epsilon=zf_epsilon)
raw_C = x_hat_payload.reshape(-1)                         # Nhánh C: miền tần số sau ước lượng LS & cân bằng ZF
```

Sự khác biệt về cấu trúc thống kê mà mạng CNN phải học trên ba nhánh này được đối chiếu tại Bảng 2.2 và phân tích cụ thể như sau:

- **Nhánh A — Tín hiệu miền thời gian sau bỏ CP (`raw_A`):** Hàm `disassemble_frame` cắt bỏ phần đuôi tích chập dư của kênh đa đường, loại bỏ toàn bộ ký hiệu preamble đầu khung và các đoạn CP, chỉ nối liên tiếp các đoạn hữu ích dài $N_{\text{FFT}}$ của $N_{\text{sym}}$ ký hiệu payload. Do mỗi mẫu miền thời gian là tổ hợp tuyến tính IFFT của $N_{\text{FFT}} = 64$ sóng mang con độc lập, theo định lý giới hạn trung tâm, biên độ phức của nhánh A tiến gần phân bố Gauss đối với cả QPSK, 16QAM và 64QAM, hoàn toàn không tạo thành các cụm điểm chòm sao tách rời trên mặt phẳng phức. Khi suy luận thực tế bằng nhánh A, máy thu tiết kiệm được toàn bộ chi phí tính FFT, ước lượng kênh và cân bằng kênh, nhưng mạng CNN buộc phải khai thác các đặc trưng tương quan cục bộ tinh vi dọc trục thời gian.
- **Nhánh B — Tín hiệu miền tần số trước cân bằng (`raw_B`):** Hàm `ofdm_demodulate` áp dụng biến đổi `np.fft.fft(..., norm="ortho")` chuyển từng ký hiệu payload về miền sóng mang con (giữ nguyên thứ tự chỉ số FFT tự nhiên $0 \dots N_{\text{FFT}}-1$). Khi không có ISI, mỗi sóng mang con có dạng $Y_m[k] = H[k] X_m[k] + W_m[k]$: trên kênh AWGN ($H[k] = 1$), cấu trúc chòm sao lộ diện trực tiếp; nhưng trên kênh Rayleigh chọn lọc tần số, đáp ứng phức $H[k]$ làm xoay pha và co giãn biên độ biến thiên liên tục giữa các sóng mang con. Do các bin tần số lân cận có tương quan kênh cao (vì $N_{\text{tap}} \ll N_{\text{FFT}}$), các bộ lọc tích chập cục bộ của CNN trên nhánh B phải tự học cách phân tách hình thái chòm sao khỏi biến thiên trơn của $H[k]$ mà không cần preamble.
- **Nhánh C — Tín hiệu miền tần số sau ước lượng LS và cân bằng ZF có điều hòa (`raw_C`):** Máy thu giải điều chế thêm ký hiệu preamble để ước lượng đáp ứng kênh bằng bình phương tối thiểu $\hat{H}_{\text{LS}}[k] = Y_{\text{pre}}[k] / X_{\text{pre}}[k]$ (`estimate_channel_ls`), sau đó khôi phục các sóng mang payload qua bộ cân bằng Zero-Forcing có điều hòa (`equalize_zf`) theo công thức (2.3):

$$\hat{X}_m[k] = Y_m[k] \cdot \frac{\hat{H}_{\text{LS}}^{*}[k]}{\left|\hat{H}_{\text{LS}}[k]\right|^{2} + \varepsilon_{\text{ZF}}} \tag{2.3}$$

Hệ số điều hòa $\varepsilon_{\text{ZF}} = 10^{-6}$ (`zf_epsilon`) liên kết trực tiếp với độ ổn định số học ở các hố suy hao sâu ($|\hat{H}_{\text{LS}}[k]| \to 0$): nếu không có $\varepsilon_{\text{ZF}}$, phép chia trực tiếp sẽ phóng đại cực đại nhiễu cộng tại sóng mang suy hao; ngược lại, nhờ thành phần điều hòa ở mẫu số, nhánh C khôi phục lại lưới điểm đồng tâm của QPSK/16QAM/64QAM ở vùng SNR trung bình – cao, đổi lại vẫn chịu nhiễu ước lượng kênh từ preamble ở vùng SNR thấp hoặc méo dư khi xuất hiện ISI.

*Bảng 2.2 Đối chiếu đặc trưng vật lý và yêu cầu xử lý trước CNN của ba nhánh thu*

| **Nhánh** | **Không gian biểu diễn** | **Cấu trúc tín hiệu đưa vào CNN** | **Chi phí DSP & tri thức cần biết trước CNN** |
| --- | --- | --- | --- |
| **A** | Miền thời gian | Dạng sóng tổng hợp đa sóng mang (gần Gauss, ẩn cấu trúc chòm sao) | Thấp nhất: chỉ tách khung và bỏ CP; không cần FFT hay preamble |
| **B** | Miền tần số (trước bù kênh) | Ký hiệu chòm sao bị xoắn pha và co giãn biên độ theo $H[k]$ | Trung bình: thêm 1 phép FFT trên các ký hiệu payload; không cần preamble |
| **C** | Miền tần số (sau LS + ZF) | Ký hiệu đã khử xoay pha kênh nhưng chịu nhiễu ước lượng & khuếch đại nhiễu | Cao nhất: thêm FFT preamble, ước lượng LS và nhân trọng số cân bằng ZF |

Trong hàm `simulate_single_frame` (`ofdm/dataset.py`), các đại lượng phục vụ kiểm chứng vật lý như đáp ứng kênh thật $H_{\text{true}}[k]$, sai số bình phương trung bình chuẩn hóa (`channel_nmse`), biên độ vector lỗi (`evm_B`, `evm_C`) và tỷ lệ lỗi bit giải điều chế cứng nhánh C khi biết trước điều chế thật (`ber_C`, tức *oracle BER*) được tách riêng vào từ điển siêu dữ liệu chẩn đoán. Toàn bộ thông tin này tuyệt đối không đi vào đường tạo tensor A, B, C của mạng CNN, bảo đảm tính khách quan hoàn toàn cho bài toán nhận dạng mù.

## **2.1.4 Quy trình vận hành hai giai đoạn của hệ thống**

Toàn bộ hệ thống vận hành theo hai pha độc lập giữa huấn luyện – tuyển chọn mô hình (Hình 2.2) và suy luận – kiểm thử đóng băng (Hình 2.3).

![Hình 2.2 Lưu đồ sinh dữ liệu theo khung, chia ba tập train/validation/test, huấn luyện ba CNN độc lập, chọn checkpoint theo validation và đánh giá cuối trên tập test.](../figures/Hinh_2_2.png)

*Hình 2.2 Quy trình chuẩn bị dữ liệu và huấn luyện mô hình cho ba nhánh A, B, C. Nguyên tắc tách tập và tối ưu tham khảo [14], [16].*

Ở **pha chuẩn bị dữ liệu và huấn luyện**, người dùng khởi tạo một lần các bộ dữ liệu tương ứng với những kịch bản vật lý cần khảo sát (mỗi bộ đều chứa sẵn ba biểu diễn A, B, C ghép cặp theo `frame_id` và đã chia tách rạch ròi ba tập `train`, `validation`, `test`). Khi huấn luyện một nhánh (A, B hoặc C), hệ thống khởi tạo một mạng `CNN1D` duy nhất cho nhánh đó, nạp xen kẽ từng lô (mini-batch) từ các kịch bản dữ liệu để cập nhật chung bộ trọng số, sau đó đánh giá riêng trên từng tập `validation` cuối mỗi epoch nhằm lưu lại checkpoint `best.pt` có hiệu năng trường hợp yếu nhất cao nhất.

![Hình 2.3 Lưu đồ suy luận từ khung thu mới qua xử lý theo nhánh, tiền xử lý I/Q, mạng CNN đã nạp trọng số đến nhãn điều chế dự đoán.](../figures/Hinh_2_3.png)

*Hình 2.3 Quy trình suy luận trên dữ liệu mới. Cách thiết lập chế độ đánh giá đối chiếu với [14].*

Ở **pha đánh giá và suy luận**, bộ trọng số trong ba tệp `best.pt` (của ba nhánh A, B, C) được đóng băng hoàn toàn (`model.eval()`, tắt gradient [14]) để kiểm thử chéo trên tất cả các tập `test` độc lập, đồng thời phục vụ nhận dạng từng khung thu mới hoặc ghép nối vào bộ thu mù hoàn chỉnh để tự động chọn bộ giải điều chế khôi phục chuỗi bit.

# **2.2 Thiết kế kịch bản dữ liệu, tiền xử lý I/Q và phân tách tập**

Tiếp nối cơ chế trích xuất tín hiệu ở mục 2.1, mục này trình bày cách tham số hóa các kịch bản dữ liệu nghiên cứu, phương pháp chuyển đổi – chuẩn hóa cửa sổ I/Q thành tensor đầu vào cho CNN, và cơ chế chia tập đảm bảo tính toàn vẹn toán học trong gói `ofdm/` và giao diện quản lý dữ liệu.

## **2.2.1 Ba kịch bản cấu hình mẫu (`TH1`, `TH2`, `TH5`) và khả năng tùy biến**

Để đánh giá toàn diện mô hình CNN không chỉ ở điều kiện lý tưởng mà cả khi thay đổi độ dài quan sát và khi vi phạm điều kiện bảo vệ tiền tố vòng, hệ thống xây dựng ba kịch bản cấu hình mẫu có thể tinh chỉnh trực tiếp tham số hoặc mở rộng sang cấu hình tùy chỉnh (triển khai đồng bộ giữa `ofdm/config.py` và màn hình Tạo tập dữ liệu `DatasetPage.tsx`), tổng hợp tại Bảng 2.3.

*Bảng 2.3 Ba kịch bản dữ liệu trọng tâm và mối liên hệ giữa các tham số cấu hình*

| **Kịch bản** | **Tham số vật lý đặc trưng** | **Cửa sổ CNN ($L$)** | **Mục tiêu khảo sát đối với CNN** |
| --- | --- | --- | --- |
| **TH1 — Cơ sở** | $N_{\text{FFT}} = 64$, $N_{\text{CP}} = 16$, $N_{\text{sym}} = 2$, AWGN & Rayleigh 8 tap, `allow_isi = False`, `seed = 3101` | $L = 128$ | Làm mốc tham chiếu chuẩn không có ISI ($N_{\text{CP}} = 16 > 7$) để đối chiếu ba nhánh A, B, C khi cửa sổ quan sát ngắn. |
| **TH2 — Mở rộng quan sát** | $N_{\text{FFT}} = 64$, $N_{\text{CP}} = 16$, $N_{\text{sym}} = 4$, AWGN & Rayleigh 8 tap, `allow_isi = False`, `seed = 3102` | $L = 256$ | Giữ nguyên điều kiện kênh của TH1 nhưng tăng gấp đôi $N_{\text{sym}}$ lên 4 ký hiệu nhằm đo lợi ích thống kê của cửa sổ dài khi phân tách 16QAM và 64QAM. |
| **TH5 — Nhiễu ISI** | $N_{\text{FFT}} = 64$, $N_{\text{CP}} = 4$, $N_{\text{sym}} = 4$, Rayleigh 8 tap, `allow_isi = True`, `seed = 3105` | $L = 256$ | Giữ cùng $L = 256$ như TH2 nhưng rút ngắn $N_{\text{CP}} = 4 < 7$ để đo trực tiếp mức suy giảm nhận dạng do ISI và ICI gây ra. |

Cách bố trí tham số giữa ba kịch bản tuân theo nguyên tắc **cô lập từng biến tác động**: cặp `(TH1, TH2)` chỉ thay đổi duy nhất tham số `num_payload_symbols` ($2 \to 4$, kéo theo $L: 128 \to 256$ theo công thức 2.1), còn cặp `(TH2, TH5)` giữ cố định $L = 256$ trên kênh Rayleigh 8 tap nhưng thay đổi cặp tham số liên kết `(cp_length: 16 -> 4, allow_isi: False -> True)`. Ở cấu hình đầy đủ (`snr_mode = "full"`), dải SNR quét qua 16 mức từ $-10\text{ dB}$ đến $20\text{ dB}$ với bước nhảy $2\text{ dB}$. Mỗi bộ dữ liệu dùng một hạt giống gốc (`seed`) riêng biệt và được hàm `generate_dataset` phân tách thành bốn luồng ngẫu nhiên độc lập qua `np.random.SeedSequence(seed).spawn(4)` (sinh bit phát, sinh kênh, sinh nhiễu và chia tập), nhờ đó ba bộ dữ liệu không trùng lặp hiện thực tín hiệu ngẫu nhiên nhưng vẫn tái lập chính xác tuyệt đối 100% khi chạy lại.

![Hình 2.4 Quy trình sinh payload có nhãn cho từng khung, truyền qua kênh và nhiễu, trích xuất đồng bộ ba nhánh A, B, C và gán mã chia tập.](../figures/Hinh_2_4.png)

*Hình 2.4 Quy trình tạo dữ liệu ghép cặp A/B/C theo từng `frame_id` sử dụng bốn luồng ngẫu nhiên độc lập từ `SeedSequence` (minh họa với cửa sổ cơ sở $L = 128$ của TH1).*

Khi người dùng chọn một mẫu (`TH1`, `TH2`, `TH5`) rồi thay đổi bất kỳ thông số nào (như $N_{\text{FFT}}$, $N_{\text{CP}}$, $N_{\text{sym}}$, số tap, danh sách SNR hay số khung mỗi tổ hợp điều kiện), dịch vụ `estimate_dataset_spec` tính trước tức thời độ dài cửa sổ $L$, tổng số mẫu và dung lượng bộ nhớ, đồng thời lưu nguyên vẹn từ điển `config` thực tế đã dùng vào tệp `_meta.json` của bộ dữ liệu đó để mọi bước huấn luyện, đánh giá và mô phỏng về sau tự động đọc lại đúng cấu hình vật lý của kịch bản.

## **2.2.2 Biểu diễn tensor hai kênh I/Q và chuẩn hóa năng lượng RMS**

Do các tầng tích chập tiêu chuẩn trong PyTorch thao tác trên trường số thực, mỗi cửa sổ phức độ dài $L$ sau khi cắt bỏ preamble và CP (minh họa cho cấu hình cơ sở $L = 128$ tại Hình 2.6) được ánh xạ thành ma trận thực hai hàng kiểu `float32`: hàng $0$ biểu diễn thành phần đồng pha $I = \operatorname{Re}\{v\}$ và hàng $1$ biểu diễn thành phần vuông pha $Q = \operatorname{Im}\{v\}$. Ghép $N$ khung thu tạo thành ba mảng tensor `A`, `B`, `C` có kích thước $(N, 2, L)$ như Hình 2.5.

![Hình 2.5 Biểu diễn cửa sổ I/Q gồm L điểm phức thành hai hàng số thực I và Q, ghép N cửa sổ thành mảng N × 2 × L cho mỗi nhánh.](../figures/Hinh_2_5.png)

*Hình 2.5 Cấu trúc tensor hai kênh số thực kích thước $2 \times L$ cho từng khung và mảng dữ liệu $N \times 2 \times L$.*

![Hình 2.6 Tách vùng payload từ khung OFDM gồm 1 preamble và 2 ký hiệu payload với FFT 64 và CP 16, tạo cửa sổ 128 điểm phức cho mỗi nhánh A, B, C.](../figures/Hinh_2_6.png)

*Hình 2.6 Minh họa tách vùng payload trên kịch bản cơ sở TH1 ($N_{\text{FFT}} = 64$, $N_{\text{CP}} = 16$, $N_{\text{sym}} = 2 \Rightarrow L = 128$); với TH2 và TH5 ($N_{\text{sym}} = 4$), vùng hữu ích mở rộng tương ứng lên $L = 256$.*

Trước khi tách hai hàng $I$ và $Q$, biên độ thăng giáng do suy hao kênh hoặc biến thiên công suất sau cân bằng ZF giữa các khung khác nhau phải được đưa về cùng một thang đo năng lượng để ổn định gradient cho mạng CNN. Trong `normalize_window_rms` (`ofdm/dataset.py`), từng cửa sổ phức $u_{i,p}[l]$ ($l = 0, \dots, L-1$) của khung $i$, nhánh $p \in \{A, B, C\}$ được chuẩn hóa năng lượng hiệu dụng (RMS) về mức đơn vị bằng **một hệ số vô hướng chung** cho cả phần thực và phần ảo theo công thức (2.4):

$$P_{i,p} = \frac{1}{L}\sum_{l=0}^{L-1} \left|u_{i,p}[l]\right|^{2}, \qquad v_{i,p}[l] = \frac{u_{i,p}[l]}{\sqrt{P_{i,p} + \varepsilon_{\text{norm}}}} \tag{2.4}$$

trong đó hằng số $\varepsilon_{\text{norm}} = 10^{-12}$ (`norm_epsilon`) bảo vệ phép chia khỏi suy biến số học khi công suất cửa sổ tiệm cận $0$. Thiết kế chuẩn hóa này giải quyết đồng thời hai yêu cầu kỹ thuật quan trọng:

1. **Bảo toàn hình học biên độ – pha của chòm sao:** Vì cả $\operatorname{Re}\{u_{i,p}\}$ và $\operatorname{Im}\{u_{i,p}\}$ cùng chia cho một mẫu số thực dương $\sqrt{P_{i,p} + \varepsilon_{\text{norm}}}$, góc pha của từng điểm mẫu và tỷ số khoảng cách giữa các vành năng lượng bên trong chòm sao 16QAM, 64QAM được giữ nguyên vẹn (không bị kéo méo elip như khi chuẩn hóa lệch phương sai từng trục $I, Q$, và không làm sụp đổ các vòng biên độ của QAM về đường tròn đơn vị như khi chuẩn hóa theo từng mẫu).
2. **Độc lập thống kê giữa các mẫu:** Phép chuẩn hóa tính hoàn toàn nội tại trên từng cửa sổ độ dài $L$, không cần ước lượng trung bình hay độ lệch chuẩn toàn cục trên tập huấn luyện, do đó loại bỏ hoàn toàn nguy cơ rò rỉ thống kê giữa tập `train`, `validation` và `test` [16], đồng thời áp dụng đồng nhất khi suy luận trực tuyến từng khung đơn lẻ.

## **2.2.3 Phân tách tập theo khung và kiểm định hợp đồng dữ liệu đa kịch bản**

Trong `ofdm/dataset.py`, đơn vị phân tách dữ liệu bắt buộc là mã định danh khung `frame_id` thay vì từng nhánh riêng lẻ (Hình 2.7). Bên trong mỗi tổ hợp điều kiện `(điều chế, kênh truyền, mức SNR)`, hàm `partition_frame_splits` xáo trộn ngẫu nhiên các khung và phân bổ vào ba tập `train` (`0`), `val` (`1`) và `test` (`2`) theo tỷ lệ `split_ratios = 70% / 15% / 15%` bằng quy tắc làm tròn phần dư lớn nhất (Hamilton), bảo đảm mọi lớp điều chế và mọi mức SNR đều hiện diện cân bằng tuyệt đối ở cả ba tập mà tổng số khung không bị sai lệch. Ba biểu diễn `A[i]`, `B[i]`, `C[i]` của cùng khung thứ $i$ nhận chung một nhãn `labels[i]` và một mã `splits[i]`.

![Hình 2.7 Sơ đồ chia dữ liệu theo frame_id trong từng tổ hợp điều chế, loại kênh và SNR; ba biểu diễn A, B, C của cùng khung kế thừa cùng mã tập.](../figures/Hinh_2_7.png)

*Hình 2.7 Cơ chế phân tầng và gán chung mã tập (`train/val/test`) theo `frame_id` cho cả ba nhánh A, B, C.*

Mỗi bộ dữ liệu lưu thành cặp tệp `.npz` (chứa các mảng `A`, `B`, `C`, `labels`, `snrs`, `frame_ids`, `splits`) và `_meta.json` (lưu cấu hình thực tế, ánh xạ lớp và bản ghi chẩn đoán từng khung). Để ba bộ dữ liệu khác nhau về cấu hình vật lý (`TH1`, `TH2`, `TH5`) có thể dùng chung trong cùng một lượt huấn luyện CNN, hàm `validate_dataset_bundle` (`ofdm/dataset.py`) kết hợp với `load_cnn_bundle` (`Cnn/data.py`) và `train_scenarios` (`Cnn/scenario_experiment.py`) thực thi chuỗi kiểm tra hợp đồng dữ liệu nghiêm ngặt bằng mã nguồn:

- **Tính toàn vẹn nội bộ từng bộ dữ liệu:** Xác nhận các mảng `A`, `B`, `C` có dạng `(N, 2, L)` kiểu `float32` hữu hạn, công suất trung bình mỗi cửa sổ xấp xỉ $1$, không giao nhau tập `frame_id` (và khóa nguồn `parent_frame_id` / `realization_id` nếu có) giữa `train`, `val`, `test`.
- **Tính tương thích liên kịch bản:** Cho phép ba bộ dữ liệu `TH1`, `TH2`, `TH5` khác nhau về $N_{\text{FFT}}$, $N_{\text{CP}}$, dải SNR, độ dài cửa sổ $L$ và `seed`, nhưng bắt buộc ba tệp `.npz` phải có mã băm `SHA-256` phân biệt (ngăn chọn nhầm trùng bộ dữ liệu), khớp chính xác thứ tự ánh xạ nhãn `["QPSK", "16QAM", "64QAM"]` và dùng chung hằng số chuẩn hóa `norm_epsilon` để thang biên độ đầu vào của mạng CNN hoàn toàn đồng nhất.

# **2.3 Thiết kế chức năng mạng CNN, huấn luyện đa kịch bản và đánh giá trên Python**

Dựa trên hợp đồng tensor `(N, 2, L)` đã thiết lập tại mục 2.2, mục này đi sâu giải thích kiến trúc phần mềm, cơ chế toán học – chức năng của từng khối bên trong mạng `CNN1D`, thuật toán huấn luyện xen kẽ batch qua ba kịch bản, quy tắc tuyển chọn mô hình theo trường hợp yếu nhất và cơ chế suy luận – đối chiếu bộ thu.

## **2.3.1 Môi trường thực thi và kiến trúc phân tầng mã nguồn**

Hệ thống được phát triển và kiểm chứng trong môi trường ảo Python 3.12 trên Windows 11 với khả năng tăng tốc song song qua GPU CUDA (Bảng 2.4). Mã nguồn được phân tách thành ba tầng độc lập để tránh phụ thuộc chéo: tầng mô phỏng vật lý `ofdm/` (chỉ dùng NumPy), tầng học sâu `Cnn/` (PyTorch, scikit-learn) và tầng dịch vụ – giao diện thực nghiệm `Web/` (FastAPI, SQLite, React/TypeScript).

*Bảng 2.4 Môi trường thực nghiệm và phân rã chức năng các mô-đun cốt lõi*

| **Phân hệ / Thành phần** | **Mô-đun đại diện trong mã nguồn** | **Vai trò trong chuỗi xử lý và thực nghiệm** |
| --- | --- | --- |
| **Nền tảng tính toán** | Python 3.12.10, PyTorch 2.11+cu128, NumPy 2.5, scikit-learn 1.9 | Thực thi trên AMD Ryzen 5 5600H (16 GB RAM) và GPU NVIDIA RTX 3050 Laptop (CUDA 12.8). |
| **Tầng vật lý & dữ liệu (`ofdm/`)** | `config.py`, `transmitter.py`, `channel.py`, `receiver.py`, `dataset.py` | Kiểm soát ràng buộc OFDM/ISI, mô phỏng phát – kênh – thu, chuẩn hóa RMS và xuất gói `.npz` + `_meta.json`. |
| **Tầng mô hình & học sâu (`Cnn/`)** | `config.py`, `data.py`, `model.py`, `train.py`, `evaluate.py`, `scenario_experiment.py` | Định nghĩa `CNN1D`, bộ nạp `OFDMDataset`, vòng học xen kẽ batch, chọn `best.pt` và xuất ma trận đánh giá 3×3. |
| **Tầng điều phối & Web (`Web/`)** | `dataset_service.py`, `cnn_service.py`, `cnn_activation_service.py`, `job_manager.py`, React UI | Tạo/chọn kịch bản trực quan, theo dõi tiến độ epoch nền, trực quan hóa kích hoạt 7 bước CNN và đối chiếu bộ thu mù. |

Mọi lượt huấn luyện đều tự động ghi nhận phiên bản thư viện (`get_library_versions`), cấu hình hiệu lực (`effective_config.json`) và mã băm `SHA-256` của từng bộ dữ liệu kịch bản (`scenario_manifest.json`) để bảo đảm truy vết chặt chẽ khi xuất kết quả sang Chương 3.

## **2.3.2 Phân tích sâu chức năng từng khối của mạng `CNN1D` và thể hiện trong code**

Kiến trúc mạng phân loại triển khai trong lớp `CNN1D` (`Cnn/model.py`) được thiết kế thống nhất cho cả ba nhánh A, B, C nhưng mỗi nhánh sở hữu một bộ trọng số riêng biệt. Sơ đồ luồng biến đổi tensor và phân bổ tham số được minh họa tại Hình 2.8 và tổng hợp định lượng cho chiều dài tổng quát $L$ tại Bảng 2.5.

![Hình 2.8 Kiến trúc mạng CNN 1D bất biến độ dài cửa sổ L.](../figures/Hinh_2_8_Kien_truc_CNN1D.png)

*Hình 2.8 Kiến trúc mạng `CNN1D` (50.499 tham số học).*

*Bảng 2.5 Luồng biến đổi tensor, vùng cảm thụ và cơ cấu tham số của mạng `CNN1D` theo độ dài tổng quát $L$*

| **Giai đoạn trong `CNN1D`** | **Tham số thiết kế & liên hệ cấu hình** | **Kích thước tensor đầu ra** | **Số tham số học** |
| --- | --- | --- | --- |
| Đầu vào hai kênh I/Q | `in_channels = 2` ($I$ ở kênh 0, $Q$ ở kênh 1) | $(B, 2, L)$ | $0$ |
| Khối tích chập 1 (`conv1` + `relu1`) | $C_1 = 64$, nhân lẻ $k_1 = 7$, $s = 1$, đệm $p_1 = (k_1 - 1)/2 = 3$ | $(B, 64, L)$ | $2 \times 64 \times 7 + 64 = 960$ |
| Khối tích chập 2 (`conv2` + `relu2`) | $C_2 = 128$, nhân lẻ $k_2 = 5$, $s = 1$, đệm $p_2 = (k_2 - 1)/2 = 2$ | $(B, 128, L)$ | $64 \times 128 \times 5 + 128 = 41.088$ |
| Gộp thống kê toàn khung (`pool` + `flatten`) | `AdaptiveAvgPool1d(1)` nối tiếp `Flatten(start_dim=1)` | $(B, 128)$ | $0$ |
| Tầng ẩn phân loại (`fc1` + `relu3` + `dropout`) | `fc1_units = 64`, kích hoạt `ReLU`, điều chuẩn `dropout_rate = 0,3` | $(B, 64)$ | $128 \times 64 + 64 = 8.256$ |
| Tầng đầu ra (`fc2`) | `Linear(64 -> num_classes)` với `num_classes = 3` (logits thô) | $(B, 3)$ | $64 \times 3 + 3 = 195$ |
| **Tổng hợp toàn mô hình** | **Độc lập hoàn toàn với chiều dài cửa sổ $L$ (`L = 128` hoặc `256`)** | **$(B, 3)$** | **50.499** |

Cấu trúc khởi tạo và quy trình lan truyền thẳng của mạng được hiện thực trực tiếp trong `Cnn/model.py` như sau:

```python
# Trích lược định nghĩa các khối chức năng và hàm forward trong Cnn/model.py (CNN1D)
pad1 = (conv1_kernel - 1) // 2   # k1 = 7 -> pad1 = 3: bảo toàn chiều dài L
self.conv1 = nn.Conv1d(in_channels, conv1_channels, kernel_size=conv1_kernel, stride=1, padding=pad1)
self.relu1 = nn.ReLU()

pad2 = (conv2_kernel - 1) // 2   # k2 = 5 -> pad2 = 2: tiếp tục bảo toàn chiều dài L
self.conv2 = nn.Conv1d(conv1_channels, conv2_channels, kernel_size=conv2_kernel, stride=1, padding=pad2)
self.relu2 = nn.ReLU()

self.pool = nn.AdaptiveAvgPool1d(1)
self.flatten = nn.Flatten(start_dim=1)
self.fc1 = nn.Linear(conv2_channels, fc1_units)
self.relu3 = nn.ReLU()
self.dropout = nn.Dropout(p=dropout_rate)
self.fc2 = nn.Linear(fc1_units, num_classes)

def forward(self, x: torch.Tensor) -> torch.Tensor:
    h = self.relu1(self.conv1(x))                 # (B, 2, L)   -> (B, 64, L)
    h = self.relu2(self.conv2(h))                 # (B, 64, L)  -> (B, 128, L)
    h = self.flatten(self.pool(h))                # (B, 128, L) -> (B, 128, 1) -> (B, 128)
    h = self.dropout(self.relu3(self.fc1(h)))     # (B, 128)    -> (B, 64)
    return self.fc2(h)                            # (B, 64)     -> (B, 3) [Logits thô]
```

Vai trò chức năng của từng khối và mối liên hệ giữa các tham số kiến trúc được giải thích sâu theo bốn cơ chế xử lý nối tiếp dưới đây:

1. **Kết hợp tương quan chéo đồng pha – vuông pha ngay từ tầng `conv1` (`in_channels = 2 -> conv1_channels = 64`):**
   Khác với việc biến đổi riêng lẻ kênh $I$ và kênh $Q$, mỗi nhân lọc thứ $c \in \{0, \dots, 63\}$ của `nn.Conv1d(2, 64, kernel_size=7)` sở hữu ma trận trọng số $W_c^{(1)} \in \mathbb{R}^{2 \times 7}$ quét đồng thời trên cả hai hàng $I$ và $Q$ tại từng vị trí trượt $l$:
   $$h_c^{(1)}[l] = \operatorname{ReLU}\!\left(b_c^{(1)} + \sum_{m=-3}^{3} \left(W_{c,0}^{(1)}[m]\,I[l+m] + W_{c,1}^{(1)}[m]\,Q[l+m]\right)\right) \tag{2.5}$$
   Nhờ tổng hợp tuyến tính hai thành phần trực giao trên cửa sổ lân cận $k_1 = 7$ mẫu kèm ngưỡng chỉnh lưu phi tuyến `ReLU`, tầng `conv1` đóng vai trò một họ 64 bộ dò góc pha – biên độ và đạo hàm sai phân cục bộ. Ràng buộc mã nguồn bắt buộc nhân tích chập là số lẻ (`conv1_kernel % 2 == 1`) liên kết trực tiếp với công thức đệm đối xứng `pad = (kernel - 1) // 2` và `stride = 1` để giữ chiều dài đầu ra luôn khớp chính xác bằng $L$.
2. **Mở rộng vùng cảm thụ phi tuyến và bảo toàn độ phân giải tại tầng `conv2` (`64 -> 128, k_2 = 5`):**
   Tầng `conv2` chiếm tỷ trọng tham số lớn nhất mạng ($41.088 / 50.499 \approx 81{,}4\%$), có nhiệm vụ tổ hợp chéo 64 đặc trưng sơ cấp thành 128 đặc trưng bậc cao. Khi ghép nối tiếp hai tầng tích chập có bước trượt bằng $1$ mà **không chèn tầng giảm mẫu `MaxPool1d` ở giữa**, vùng cảm thụ hiệu dụng (receptive field) của mỗi điểm kích hoạt tại đầu ra `relu2` mở rộng lên $R = k_1 + (k_2 - 1) = 7 + 4 = 11$ điểm liên tiếp trên chuỗi đầu vào mà không đánh mất độ phân giải vị trí:
   - *Trên nhánh A (miền thời gian):* vùng cảm thụ 11 mẫu bao phủ xấp xỉ $1/6$ chu kỳ ký hiệu OFDM ($N_{\text{FFT}} = 64$), cho phép mạng học phân bố đỉnh – trung bình cục bộ (liên quan đến PAPR và chuyển tiếp pha) cũng như dấu vết méo biên ký hiệu khi xuất hiện ISI ở kịch bản `TH5`.
   - *Trên nhánh B và C (miền tần số):* với kênh đa đường $N_{\text{tap}} = 8$ trên $N_{\text{FFT}} = 64$, băng thông mạch lạc của kênh trải rộng trên khoảng $N_{\text{FFT}} / N_{\text{tap}} = 8$ sóng mang con liên tiếp. Vùng cảm thụ 7 đến 11 sóng mang con nằm vừa khít trong phạm vi tương quan của đáp ứng tần số $H[k]$: ở nhánh B, `conv1` và `conv2` tận dụng sự biến thiên trơn của $H[k]$ giữa các bin kế cận để tự khử ảnh hưởng pha/biên độ kênh cục bộ và nhận diện mật độ lưới điểm; ở nhánh C (khi kênh đã được bù bởi ZF), cùng hai khối tích chập này kết hợp các hàm cắt ngưỡng `ReLU` để phân biệt mức độ phân tán mật độ điểm giữa 4 cụm của QPSK, 16 cụm của 16QAM và 64 cụm dày đặc của 64QAM.
3. **Tổng hợp thống kê toàn khung và tính bất biến độ dài $L$ nhờ `AdaptiveAvgPool1d(1)`:**
   Sau `relu2`, bản đồ đặc trưng có dạng $(B, 128, L)$ với $L$ thay đổi theo kịch bản ($L = 128$ ở `TH1` hoặc $L = 256$ ở `TH2`, `TH5`). Thay vì trải phẳng trực tiếp thành vector $128 \cdot L$ chiều (vốn làm số tham số tầng kế tiếp tăng vọt lên hơn một triệu và khóa cứng mô hình vào một độ dài duy nhất), khối `self.pool = nn.AdaptiveAvgPool1d(1)` thực hiện lấy trung bình cộng dọc toàn bộ chiều dài quan sát cho từng kênh đặc trưng $c \in \{0, \dots, 127\}$:
   $$g_c = \frac{1}{L}\sum_{l=0}^{L-1} h_c^{(2)}[l] \tag{2.6}$$
   Xét về bản chất toán học, vì $h_c^{(2)}[l]$ là các hàm phi tuyến của cặp $(I, Q)$, đại lượng $g_c$ chính là **ước lượng trung bình mẫu (empirical moment) của 128 thống kê đặc trưng phi tuyến học được trên toàn khung**. Cơ chế này mang lại đồng thời hai ưu điểm quyết định cho đồ án:
   - *Bất biến cấu trúc tham số theo $L$:* Dù đầu vào có $L = 128$ hay $L = 256$, đầu ra sau `self.flatten` luôn là vector $(B, 128)$ cố định, cho phép **cùng một mô hình 50.499 tham số** học xen kẽ và suy luận trực tiếp trên mọi kịch bản có tích $N_{\text{FFT}} \cdot N_{\text{sym}}$ khác nhau.
   - *Giảm phương sai nhiễu khi tăng độ dài quan sát:* Khi tăng cửa sổ từ $L = 128$ (`TH1`) lên $L = 256$ (`TH2`), sai số chuẩn của ước lượng trung bình $g_c$ giảm theo tỷ lệ $1/\sqrt{L}$, giúp ranh giới giữa hai lớp bậc cao gần nhau là 16QAM và 64QAM trở nên sắc nét hơn ở vùng SNR trung bình – cao.
4. **Nén không gian quyết định, chống quá khớp bằng `Dropout` và tách rời `Logits` – `Softmax`:**
   Vector thống kê 128 chiều được tầng `fc1` (`Linear(128 -> 64)`) và `relu3` chiếu sang không gian quyết định 64 chiều. Tầng `nn.Dropout(p=0.3)` ngẫu nhiên khóa $30\%$ nơ-ron trong lúc huấn luyện (`model.train()`), buộc bộ phân loại phải dựa trên tổ hợp phân tán của nhiều kênh đặc trưng thay vì phụ thuộc cực đoan vào một vài đặc trưng nhạy nhiễu của riêng một kịch bản; khi chuyển sang `model.eval()`, `Dropout` tự động trở thành phép ánh xạ đồng nhất để đầu ra suy luận hoàn toàn tất định. Cuối cùng, tầng `fc2` (`Linear(64 -> 3)`) xuất trực tiếp ba giá trị **logits thô** thay vì xác suất `Softmax`: thiết kế này cho phép hàm mục tiêu `nn.CrossEntropyLoss` tính gộp `LogSoftmax` theo mẹo ổn định số học *log-sum-exp* trong lúc học [15], trong khi phân bố xác suất `F.softmax(logits, dim=-1)` chỉ được tính tường minh ở hàm suy luận `predict()`. Toàn bộ kiến trúc cơ sở đạt đúng **50.499 tham số** (mốc gọn nhẹ hơn khoảng 5.000 tham số được giữ làm hướng thu gọn mô hình ở các thí nghiệm mở rộng).

## **2.3.3 Cơ chế huấn luyện xen kẽ batch đa kịch bản và chọn `best.pt` theo trường hợp yếu nhất**

Khác với cách huấn luyện từng bộ dữ liệu rời rạc (dễ dẫn tới mô hình chuyên biệt cho một cấu hình khung nhưng suy giảm mạnh khi đổi độ dài cửa sổ hoặc gặp ISI), quy trình huấn luyện trọng tâm triển khai trong `Cnn/scenario_experiment.py` (`train_scenarios`) và `Cnn/train.py` (`train_single_branch`) xây dựng **ba mô hình độc lập tương ứng với ba nhánh A, B, C; mỗi mô hình được huấn luyện chung trên cả ba kịch bản `TH1`, `TH2` và `TH5`**. Toàn bộ vòng lặp huấn luyện và chọn mô hình được thể hiện tại Hình 2.9.

![Hình 2.9 Lưu đồ huấn luyện xen kẽ batch qua ba kịch bản và chọn best.pt.](../figures/Hinh_2_9_Vong_huan_luyen.png)

*Hình 2.9 Lưu đồ huấn luyện xen kẽ batch và chọn `best.pt` theo Validation Macro-F1.*

Trong cấu hình huấn luyện chuẩn (`TrainConfig` tại `Cnn/config.py`), cả ba nhánh đều sử dụng bộ tối ưu **Adam** [19] với tốc độ học `learning_rate = 0,001`, kích thước lô `batch_size = 64`, tối đa `max_epochs = 50`, dừng sớm với `patience = 8`, `min_delta` $= 10^{-4}$ và cùng hạt giống huấn luyện `seed = 2026`. Ba cơ chế kỹ thuật then chốt trong mã nguồn bảo đảm tính công bằng và hội tụ ổn định gồm:

**1. Đồng bộ điểm xuất phát trọng số giữa ba nhánh A, B, C:**
Trước khi bước vào vòng lặp của từng nhánh với `seed = 2026`, hàm `train_scenarios` gọi `set_seed(seed)` (đặt lại đồng bộ hạt giống cho Python, NumPy, PyTorch CPU/CUDA và bật chế độ tất định `cudnn.deterministic = True`) để trích xuất cùng một từ điển trọng số khởi tạo `initial_state_dict` của `CNN1D`. Nhờ vậy, mô hình nhánh A, nhánh B và nhánh C xuất phát từ **cùng một điểm trong không gian 50.499 tham số**; mọi chênh lệch hội tụ sau huấn luyện đều phản ánh thuần túy lượng thông tin của tín hiệu đầu vào từng nhánh.

**2. Lịch lấy mẫu xen kẽ từng batch (`TH1 -> TH2 -> TH5`) với kích thước lô đồng nhất:**
Do `TH1` có $L = 128$ còn `TH2` và `TH5` có $L = 256$, không thể ghép lẫn các mẫu khác chiều dài vào chung một tensor 3 chiều duy nhất. Tuy nhiên, nếu lấy trọn một mini-batch từ một kịch bản trong mỗi bước cập nhật, mọi mẫu trong batch đó đều có chung $L$ (tạo tensor `[64, 2, 128]` cho `TH1` hoặc `[64, 2, 256]` cho `TH2`, `TH5`), và sau tầng `AdaptiveAvgPool1d(1)` tất cả đều quy về cùng không gian gradient của 50.499 tham số. Mặt khác, khi quy mô tập `train` của ba kịch bản chênh lệch (điển hình `TH5` chỉ khảo sát kênh Rayleigh nên số mẫu bằng một nửa `TH1` và `TH2`, dẫn tới số lô tự nhiên `3360 / 64 = 52,5` không nguyên), nếu chỉ lặp lại `DataLoader` thông thường sẽ phát sinh các lô dư kích thước nhỏ lặp đi lặp lại làm tăng phương sai gradient. Trong `Cnn/train.py`, vấn đề này được giải quyết bằng cặp hàm `_scenario_stream` và `_balanced_batches`:

```python
# Trích lược cơ chế cân bằng và xen kẽ batch TH1 -> TH2 -> TH5 trong Cnn/train.py
def _scenario_stream(loader, rounds: int, generator=None):
    if len(loader) >= rounds or not loader.batch_size:
        yield from loader
        return
    ds, n = loader.dataset, len(loader.dataset)
    bs = min(int(loader.batch_size), n)
    perms, total = [], 0
    while total < rounds * bs:
        perms.append(torch.randperm(n, generator=generator))
        total += n
    indices = torch.cat(perms)[: rounds * bs]
    for idx in range(rounds):
        chunk = indices[idx * bs : (idx + 1) * bs].tolist()
        yield loader.collate_fn([ds[i] for i in chunk])

def _balanced_batches(loaders, generator=None):
    rounds = max(map(len, loaders.values()))
    streams = {name: iter(_scenario_stream(loader, rounds, generator)) for name, loader in loaders.items()}
    for _ in range(rounds):
        for name in loaders:               # Luân phiên: Batch TH1 -> Batch TH2 -> Batch TH5
            yield next(streams[name])
```

Trong mỗi epoch, số vòng cập nhật `rounds` được căn theo tập lớn nhất; đối với tập nhỏ hơn, `_scenario_stream` nối tiếp các hoán vị ngẫu nhiên mới (`torch.randperm` điều khiển bởi `Generator` của seed) và cắt thành `rounds` lô đầy đặn cỡ `batch_size = 64`. Cả số lô thực tế sau cân bằng (`train_batches_per_scenario`) lẫn số lô gốc một lượt duyệt (`native_batches_per_scenario`) đều được ghi vào siêu dữ liệu checkpoint và lịch sử huấn luyện. Tại mỗi bước cập nhật trong `train_one_epoch`, chương trình kiểm tra nghiêm ngặt `torch.isfinite` cho cả giá trị hàm mất mát `CrossEntropyLoss` lẫn vector đạo hàm `param.grad` trước khi gọi `optimizer.step()` để chặn sớm mọi bất ổn số học.

**3. Chọn checkpoint `best.pt` theo Macro-F1 của kịch bản yếu nhất (*Worst-case Validation Macro-F1*):**
Cuối mỗi epoch, bộ trọng số vừa học xong được chuyển sang `model.eval()` (trong ngữ cảnh `torch.no_grad()`) để hàm `_validation_metrics` đo độc lập Loss, Accuracy và chỉ số cân bằng lớp **Macro-F1** trên từng tập xác thực `val_TH1`, `val_TH2` và `val_TH5`:

```python
# Trích lược quy tắc chấm điểm epoch và lưu best.pt trong Cnn/train.py (train_single_branch)
scenario_metrics = {
    name: _validation_metrics(model, loader, criterion, device, K)
    for name, loader in val_loaders.items()
}
scores = [m["macro_f1"] for m in scenario_metrics.values()]
rank = (min(scores), sum(scores) / len(scores))   # (Worst Macro-F1, Mean Macro-F1)

if rank > best_rank:
    best_rank = rank
    best_epoch = epoch
    best_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
```

Việc so sánh bộ đôi từ điển `rank = (F1_worst, F1_mean)` hiện thực hóa chính xác nguyên tắc **tối ưu hóa ngưỡng sàn bền vững (max-min)**: một epoch đạt điểm thành phần `85% / 84% / 70%` có điểm chọn `70%` sẽ vượt qua epoch đạt `90% / 88% / 55%` (điểm chọn `55%`), ngăn mô hình hy sinh kịch bản khó có ISI (`TH5`) để đổi lấy mức tăng nhỏ trên kịch bản dễ (`TH1`, `TH2`). Khi hai epoch có cùng `F1_worst` (ví dụ khi kịch bản `TH5` đã chạm trần vật lý do ISI), thành phần thứ hai `F1_mean` tự động đóng vai trò tiêu chí phá hòa ưu tiên mô hình có trung bình ba kịch bản cao hơn. Đồng thời, chương trình tách biệt điều kiện lưu `best.pt` (luôn cập nhật ngay khi `rank > best_rank`) với điều kiện đặt lại bộ đếm dừng sớm `epochs_no_improve` (yêu cầu mức tăng của `F1_worst`, hoặc của `F1_mean` khi `F1_worst` không giảm, phải vượt ngưỡng lọc nhiễu `min_delta` $= 10^{-4}$ trong vòng `patience = 8` epoch).

Tệp `best.pt` của mỗi nhánh được đóng gói an toàn từ các kiểu dữ liệu nguyên thủy và `state_dict` (tương thích `torch.load(..., weights_only=True)`), lưu giữ đầy đủ cấu hình kiến trúc `model_config`, nhánh thu, `training_seed`, `best_epoch`, điểm validation của từng kịch bản (`best_validation_by_scenario`) và từ điển truy vết ba bộ dữ liệu `scenario_datasets` (gồm cả `window_length` và mã băm `SHA-256`). Toàn bộ chuỗi KPI qua các epoch được xuất riêng ra `history.json` và `history.csv` để vẽ đường cong hội tụ.

## **2.3.4 Đánh giá ma trận 3×3, suy luận tách rời nhánh – kịch bản và đối chiếu bộ thu**

Sau khi hoàn tất huấn luyện cho ba nhánh A, B và C, hệ thống thu được **3 tệp checkpoint cố định** (`branch_A/seed_2026/best.pt`, `branch_B/seed_2026/best.pt`, `branch_C/seed_2026/best.pt`). Ở giai đoạn đánh giá cuối cùng (`evaluate_scenarios` trong `Cnn/scenario_experiment.py` gọi tới `evaluate_single_checkpoint` trong `Cnn/evaluate.py`), trọng số của từng checkpoint được đóng băng hoàn toàn và kiểm thử lần lượt trên cả ba tập `test` độc lập của `TH1`, `TH2` và `TH5`, tạo thành **ma trận 9 kết quả kiểm thử** theo Bảng 2.6.

*Bảng 2.6 Ma trận đánh giá kiểm thử 3×3 từ 3 checkpoint nhánh trên 3 tập test kịch bản*

| **Checkpoint nhánh (đóng băng trọng số)** | **Tập kiểm thử `TH1` ($L = 128$, không ISI)** | **Tập kiểm thử `TH2` ($L = 256$, không ISI)** | **Tập kiểm thử `TH5` ($L = 256$, Rayleigh có ISI)** |
| --- | --- | --- | --- |
| **CNN Nhánh A (`best.pt`)** | Nhánh A trên Test TH1 | Nhánh A trên Test TH2 | Nhánh A trên Test TH5 |
| **CNN Nhánh B (`best.pt`)** | Nhánh B trên Test TH1 | Nhánh B trên Test TH2 | Nhánh B trên Test TH5 |
| **CNN Nhánh C (`best.pt`)** | Nhánh C trên Test TH1 | Nhánh C trên Test TH2 | Nhánh C trên Test TH5 |

Trong cả ba ô trên cùng một hàng của Bảng 2.6, chương trình nạp **đúng cùng một bộ trọng số `best.pt`**: trước khi chạy suy luận, hàm `_verify_dataset_identity` đối chiếu mã băm `SHA-256` của tệp `.npz` và `_meta.json` tương ứng với kịch bản đang chấm trong `scenario_datasets` của checkpoint, xác nhận khớp thứ tự lớp và hằng số `norm_epsilon`. Kết quả của từng ô trong 9 tổ hợp được tổng hợp đầy đủ gồm Accuracy toàn cục, Macro-F1 (quy ước `zero_division = 0` [17]), Precision/Recall/F1 từng lớp, ma trận nhầm lẫn (hàng là nhãn thật, cột là nhãn dự đoán, cả tổng hợp lẫn tách riêng kênh AWGN/Rayleigh) và đường cong Accuracy theo từng mức SNR, xuất đồng thời ra `scenario_evaluation.json` và `scenario_evaluation.csv` phục vụ lập bảng và biểu đồ ở Chương 3.

**Cơ chế suy luận đơn khung tách rời Nhánh – Kịch bản và đối chiếu Bộ thu mù:**
Khi áp dụng vào nhận dạng một khung tín hiệu thực tế hoặc đối chiếu trên giao diện Web (`run_receiver_comparison` trong `Web/backend/services/cnn_service.py` và `build_activation_trace` trong `cnn_activation_service.py`), hệ thống tách bạch hoàn toàn hai lựa chọn:

1. **Chọn nhánh (`branch` $\in \{A, B, C\}$):** quyết định nạp checkpoint `best.pt` nào và trích xuất tín hiệu ở tầng DSP nào của máy thu.
2. **Chọn kịch bản hoặc bộ dữ liệu (`TH1`, `TH2`, `TH5` hoặc tùy chỉnh):** quyết định nạp cấu hình vật lý `OFDMConfig` đã lưu của kịch bản đó ($N_{\text{FFT}}$, $N_{\text{CP}}$, $N_{\text{sym}}$, `allow_isi`, loại kênh) để sinh/đọc khung thu và tạo cửa sổ có độ dài $L$ tương ứng. Bộ kiểm tra đầu vào đối chiếu $L$ của khung với tập `{source["window_length"]}` đã ghi nhận trong checkpoint; đối với tensor lấy từ `.npz` chương trình đưa thẳng vào mô hình, còn đối với chuỗi mẫu thô mới thu bên ngoài hàm `normalize_raw_iq` được gọi đúng một lần như quy ước tại mục 2.2.2 rồi thực thi truyền thẳng trong khối `torch.inference_mode()`.

Trên cùng một khung thu mô phỏng có lưu chuỗi bit phát gốc `tx_bits`, dịch vụ `run_receiver_comparison` đặt cạnh nhau hai luồng khôi phục dữ liệu: **Bộ thu truyền thống** (phải giả định trước một loại điều chế để giải ánh xạ `raw_C`) và **Bộ thu mù tích hợp CNN** (dùng nhãn điều chế do CNN dự đoán để tự động chọn bộ giải ánh xạ `demodulate_symbols(raw_C, predicted_mod)` rồi đo tỷ lệ lỗi bit `ber_after_cnn`). Phép đối chiếu này làm nổi bật mối quan hệ thực tiễn giữa nhận dạng và giải điều chế: nếu bộ thu truyền thống giả định sai bậc điều chế, luồng bit khôi phục hoàn toàn sai lệch độ dài hoặc nhiễu loạn; trong khi đó CNN cho phép tự động mở khóa đúng bộ giải ánh xạ mà không tốn tài nguyên báo hiệu điều chế đường xuống, đồng thời chỉ rõ giới hạn vật lý rằng nhận dạng đúng nhãn điều chế là điều kiện cần nhưng tỷ lệ lỗi bit cuối cùng vẫn phụ thuộc mức SNR và méo kênh tại nhánh C.

Cuối cùng, để đánh giá chi phí tính toán thực tế giữa ba nhánh, mô-đun `Cnn/model.py` cung cấp hai hàm đo thời gian bổ trợ nhau (có giai đoạn chạy làm nóng `warmup` và đồng bộ `torch.cuda.synchronize()` khi đo trên GPU): hàm `benchmark_latency` chỉ đo riêng thời gian lan truyền thẳng qua mạng `CNN1D`, còn hàm `benchmark_branch_pipeline_latency` đo trọn vẹn độ trễ toàn nhánh từ lúc nhận khung thu đã đồng bộ đến khi ra quyết định điều chế (bao gồm tách CP ở nhánh A; cộng thêm FFT ở nhánh B; và cộng thêm FFT preamble, ước lượng LS cùng cân bằng ZF ở nhánh C), cung cấp cơ sở định lượng đầy đủ để đánh giá đánh đổi độ chính xác – độ trễ tại Chương 3.

# **2.4 Kết luận chương**

Chương 2 đã xây dựng hoàn chỉnh từ kiến trúc hệ thống đến mã nguồn thực thi bằng Python cho bài toán nhận dạng điều chế tự động ba lớp QPSK, 16QAM và 64QAM trong liên kết OFDM băng gốc. Ở phía xử lý tín hiệu và dữ liệu, hệ thống trích xuất đồng bộ ba biểu diễn A (miền thời gian sau bỏ CP), B (miền tần số trước cân bằng) và C (miền tần số sau ước lượng LS và cân bằng ZF có điều hòa) trên cùng khung thu, chuẩn hóa năng lượng RMS bằng hệ số vô hướng chung bảo toàn hình học I/Q và tổ chức thành ba kịch bản chuẩn có thể tùy biến (`TH1` cơ sở $L=128$, `TH2` mở rộng cửa sổ $L=256$, `TH5` kênh Rayleigh có ISI với $N_{\text{CP}}=4, L=256$) đảm bảo phân tách chặt chẽ `train/validation/test` theo `frame_id`.

Ở phía mô hình học sâu, kiến trúc `CNN1D` (50.499 tham số) kết hợp hai khối tích chập trích xuất tương quan cục bộ $I/Q$ với tầng gộp thống kê toàn khung `AdaptiveAvgPool1d(1)` bất biến độ dài $L$, cho phép huấn luyện một mô hình duy nhất trên mỗi nhánh học xen kẽ từng batch từ cả ba kịch bản và tuyển chọn checkpoint `best.pt` theo Macro-F1 của kịch bản yếu nhất. Toàn bộ quy trình tạo/chọn dữ liệu, huấn luyện, đóng băng đánh giá ma trận 3×3 (3 checkpoint × 3 tập test = 9 kết quả kiểm thử), đo độ trễ toàn nhánh và đối chiếu bộ thu mù đã được tích hợp đồng bộ trên cả CLI lẫn giao diện Web và vượt qua đầy đủ bộ kiểm thử tự động, sẵn sàng phục vụ các thực nghiệm định lượng và phân tích chuyên sâu tại Chương 3.
