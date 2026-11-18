# Giải thích cấu hình OFDM baseline cho người mới

Tài liệu này giải thích file [ofdm_baseline.json](ofdm_baseline.json), theo các giá trị và mã nguồn hiện tại. Bạn có thể mở hai file cạnh nhau để đọc từng thông số.

## 1. Baseline dùng để làm gì?

Baseline là cấu hình ban đầu được chọn làm mốc so sánh. Ta cố định cách phát tín hiệu, đường truyền mô phỏng và cách xử lý ở máy thu. Sau này, khi thay đổi một thành phần, ta so sánh với mốc này để biết ảnh hưởng của thay đổi đó.

Trong dự án, mục tiêu là tạo tín hiệu OFDM mang dữ liệu QPSK, 16QAM hoặc 64QAM, rồi tạo dữ liệu cho mạng nơ-ron tích chập (CNN) học cách nhận biết ba kiểu điều chế này.

Ví dụ: đầu vào là một đoạn tín hiệu thu, đầu ra mong muốn là nhãn `16QAM`. Khôi phục từng bit đã phát là một bài toán khác; bộ mô phỏng cũng làm việc đó để kiểm tra chất lượng phát–thu.

File JSON cấu hình bộ mô phỏng và quá trình tạo dữ liệu. Kiến trúc, số vòng huấn luyện và kết quả nhận dạng của CNN phải được xác định riêng.

## 2. Điều chế, ký hiệu và mẫu tín hiệu

Máy tính lưu thông tin bằng các bit `0` và `1`. Để truyền bằng sóng, máy phát cần biến những bit đó thành các trạng thái của tín hiệu. Cách biến đổi này gọi là **điều chế**.

Hai đặc điểm của sóng được dùng ở đây là **biên độ** (độ mạnh) và **pha** (vị trí trong một chu kỳ dao động). Mỗi trạng thái được chọn để biểu diễn một nhóm bit gọi là một **ký hiệu điều chế**.

| Kiểu điều chế | Số trạng thái | Số bit trong một ký hiệu |
|---|---:|---:|
| QPSK | 4 | 2 |
| 16QAM | 16 | 4 |
| 64QAM | 64 | 6 |

Ví dụ, nhóm hai bit có bốn khả năng `00`, `01`, `10`, `11`. QPSK gán bốn khả năng này cho bốn trạng thái pha. QAM dùng các tổ hợp biên độ và pha để có nhiều trạng thái hơn.

Khi vẽ các trạng thái trên mặt phẳng I/Q, ta được **chòm sao tín hiệu**. Bạn có thể xem I và Q như tọa độ ngang và dọc của một điểm. QPSK có bốn điểm, 16QAM có lưới 4 × 4 điểm, 64QAM có lưới 8 × 8 điểm.

Với cùng năng lượng trung bình, nhiều điểm hơn thường đồng nghĩa với các điểm gần nhau hơn. Vì vậy, điều chế bậc cao mang nhiều bit hơn mỗi ký hiệu nhưng dễ bị nhiễu làm nhầm sang điểm bên cạnh hơn.

**Mẫu tín hiệu** là một giá trị tín hiệu tại một thời điểm lấy mẫu. Một mẫu không đồng nghĩa với một bit hay một ký hiệu điều chế. Mỗi mẫu băng gốc trong dự án được biểu diễn bằng hai số I và Q.

## 3. OFDM tổ chức tín hiệu như thế nào?

OFDM chia việc truyền dữ liệu cho nhiều **sóng mang con** hoạt động song song. Trong baseline, có 64 sóng mang con; mỗi sóng mang con mang một ký hiệu QPSK hoặc QAM trong một khoảng truyền OFDM.

Cần phân biệt:

- **Ký hiệu điều chế:** một điểm chòm sao trên một sóng mang con.
- **Ký hiệu OFDM:** một khối tín hiệu tổng hợp từ cả 64 sóng mang con.

IFFT ở máy phát tổng hợp các sóng mang con thành dạng sóng theo thời gian. FFT ở máy thu tách chúng trở lại. Bạn chưa cần học công thức để hiểu vai trò của hai phép biến đổi này.

```text
Bit → Điều chế QPSK/QAM → Xếp lên 64 sóng mang con
    → IFFT → Thêm CP → Truyền qua kênh
    → Bỏ CP → FFT → Cân bằng kênh
```

Baseline dùng cả 64 vị trí sóng mang cho dữ liệu payload, kể cả vị trí DC ở tần số băng gốc bằng 0. Nó chưa dành riêng các vị trí trống ở biên phổ (guard) hay các tín hiệu tham chiếu xen trong payload (pilot). Đây là cấu hình giản lược để thực nghiệm ban đầu.

## 4. Giải thích từng trường trong JSON

### `schema_version`: `"1.0.0"`

Phiên bản của cấu trúc cấu hình, phục vụ quản lý định dạng dữ liệu. Đây không phải phiên bản chuẩn vô tuyến hay một tham số điều chế.

### `description`

Chuỗi mô tả mục đích của cấu hình. Bạn có thể viết bằng tiếng Việt để ghi chú chung; trường này không thay đổi cách tạo tín hiệu.

### `modulations`: `["QPSK", "16QAM", "64QAM"]`

Ba kiểu điều chế dùng cho phần dữ liệu. Mỗi khung được tạo với một kiểu trong danh sách; tập dữ liệu chứa các khung thuộc cả ba kiểu.

Với thứ tự hiện tại, nhãn số là `QPSK → 0`, `16QAM → 1`, `64QAM → 2`. Đổi thứ tự danh sách sẽ đổi cách gán nhãn số.

Các chòm sao được chuẩn hóa có năng lượng trung bình lý thuyết bằng 1 để so sánh ở cùng mức năng lượng.

### `nfft`: `64`

Kích thước FFT/IFFT. Trong baseline này, nó tương ứng với 64 sóng mang con và 64 mẫu thời gian hữu ích trong một ký hiệu OFDM.

Con số này không có nghĩa là 64 bit. Số bit còn phụ thuộc kiểu điều chế.

### `cp_length`: `16`

Độ dài **tiền tố vòng (CP)**, tính bằng mẫu. Máy phát sao chép 16 mẫu cuối của mỗi ký hiệu OFDM rồi đặt lên đầu ký hiệu đó.

Tín hiệu có thể phản xạ qua nhiều đường và đến máy thu lệch thời gian, giống tiếng vang. CP tạo khoảng đệm, giúp tránh ảnh hưởng của ký hiệu trước lên phần hữu ích của ký hiệu sau khi độ dài CP đủ bao phủ độ trễ kênh và máy thu đồng bộ đúng.

Một ký hiệu OFDM khi phát có `16 + 64 = 80 mẫu`. CP là phần lặp lại, không mang thêm bit dữ liệu độc lập và không loại bỏ nhiễu ngẫu nhiên.

### `num_payload_symbols`: `2`

Số ký hiệu OFDM mang dữ liệu trong một khung. **Payload** nghĩa là phần dữ liệu cần truyền. Con số 2 không bao gồm preamble ở đầu khung.

### `preamble_type`: `"bpsk_fixed"`

Preamble là đoạn tín hiệu mẫu đã biết trước ở cả máy phát và máy thu. Baseline đặt một ký hiệu OFDM làm preamble đầu khung, với các giá trị BPSK `+1` hoặc `-1` trên 64 sóng mang con.

Máy thu so sánh preamble nhận được với mẫu đã biết để ước lượng đường truyền làm tín hiệu biến dạng thế nào, rồi dùng kết quả đó để bù cho payload.

Preamble giống nhau cho cả ba lớp điều chế và không nằm trong cửa sổ phân loại CNN. BPSK dùng cho preamble không phải lớp nhận dạng thứ tư. Mã tạo preamble hiện thực hiện trực tiếp loại cố định này; đổi riêng tên trường không tạo ra một loại preamble mới.

### `preamble_seed`: `42`

Giá trị khởi tạo bộ tạo số ngẫu nhiên dùng để tạo chuỗi preamble cố định. Cùng giá trị này và cùng kích thước FFT sẽ tạo lại cùng chuỗi. Số 42 không phải số mẫu hay mức SNR.

### `fft_norm`: `"ortho"`

Quy ước chuẩn hóa FFT/IFFT. Với `ortho`, phép biến đổi bảo toàn tổng năng lượng giữa biểu diễn thời gian và tần số, giúp giữ cách tính công suất nhất quán.

Nên giữ giá trị này khi dùng baseline, vì cách chuẩn hóa năng lượng và các phép tính liên quan đang được xây dựng theo quy ước đó.

### `channel_types`: `["awgn", "rayleigh"]`

Hai mô hình đường truyền được mô phỏng riêng:

| Giá trị | Điều gì xảy ra với tín hiệu? | Hình dung |
|---|---|---|
| `awgn` | Tín hiệu được cộng nhiễu Gauss trắng | Âm thanh có tiếng xì nền |
| `rayleigh` | Tín hiệu bị tác động bởi đa đường, thay đổi biên độ và pha, rồi cộng nhiễu | Âm thanh có tiếng vang và tiếng xì |

Trong kênh Rayleigh, các hệ số kênh giữ nguyên trong một khung và được lấy ngẫu nhiên độc lập giữa các khung.

### `num_taps`: `8`

Số thành phần trễ rời rạc của kênh Rayleigh đa đường. Bạn có thể hình dung tín hiệu nhận được là tổng của tám bản sao, có độ trễ từ 0 đến 7 mẫu, mỗi bản sao có mức mạnh yếu và pha riêng.

Độ trễ lớn nhất là `8 − 1 = 7 mẫu`. CP dài 16 mẫu nên đủ bao phủ độ trễ này. Tham số này dùng cho kênh Rayleigh; trường hợp AWGN dùng đường truyền đơn lý tưởng rồi cộng nhiễu.

### `pdp`: `"uniform"`

PDP mô tả cách phân bố công suất trung bình theo các thành phần trễ. `uniform` nghĩa là tám thành phần có cùng công suất trung bình, mỗi thành phần bằng `1/8`.

Đây là trung bình qua nhiều lần lấy kênh ngẫu nhiên. Trong một khung cụ thể, tám thành phần không nhất thiết mạnh bằng nhau và tổng công suất không nhất thiết đúng bằng 1.

### `snr_db_range`: từ `−10` đến `20`, bước `2` dB

Danh sách 16 mức SNR để có thể khảo sát từ nhiễu mạnh đến nhiễu yếu. **SNR** là tỷ lệ công suất tín hiệu tham chiếu so với công suất nhiễu.

| SNR | Tỷ lệ công suất tín hiệu tham chiếu / nhiễu |
|---|---:|
| −10 dB | 0,1 lần |
| 0 dB | 1 lần |
| 10 dB | 10 lần |
| 20 dB | 100 lần |

Trong mã hiện tại, công suất phát tham chiếu bằng 1 và công suất nhiễu được tính bằng `1 / 10^(SNR_dB / 10)`. Với kênh Rayleigh, tín hiệu thu còn bị fading nên SNR đo được của từng khung có thể khác SNR tham chiếu.

**Lựa chọn dải SNR:** lệnh `generate` mặc định dùng `demo_snr_db`. Thêm `--snr-mode full` để dùng toàn bộ `snr_db_range`, hoặc `--snr-mode demo` để chọn rõ bộ nhỏ. Khi gọi API `generate_dataset`, có thể truyền `snr_list=config.snr_db_range` để dùng danh sách đầy đủ. Metadata lưu danh sách SNR thực dùng trong `effective_snr_list`.

### `demo_snr_db`: `[0.0, 10.0, 20.0]`

Ba mức SNR dùng cho tập dữ liệu nhỏ của lệnh `generate` hiện tại. Nếu gọi `generate_dataset` mà không truyền `snr_list`, hàm cũng dùng ba mức này.

Các đồ thị của lệnh `demo` hiện có mức SNR riêng trong mã: 15 dB cho hình dạng sóng/chòm sao và `[0, 5, 10, 15, 20]` dB cho đường cong hiệu năng. Đổi `demo_snr_db` không tự thay các mức vẽ đó.

### `zf_epsilon`: `1e-6`

`1e-6` nghĩa là `0.000001`. Đây là số nhỏ thêm vào mẫu số khi **cân bằng kênh Zero-Forcing (ZF)**.

Cân bằng kênh là cố gắng bù sự co giãn biên độ và xoay pha do đường truyền gây ra. Nếu một sóng mang bị suy hao rất mạnh, phép bù gần như phải chia cho một số rất nhỏ. Epsilon giúp phép tính ổn định hơn, nhưng vẫn có thể xảy ra khuếch đại nhiễu; nó không bảo đảm khôi phục tín hiệu hoàn hảo.

### `norm_epsilon`: `1e-12`

Số nhỏ `0.000000000001` dùng trong bước chuẩn hóa RMS, giúp tránh chia cho 0 khi cửa sổ tín hiệu có năng lượng bằng 0 hoặc rất nhỏ.

Mỗi cửa sổ được đưa về RMS xấp xỉ 1. Hai thành phần I và Q được chia cho cùng một hệ số để giữ quan hệ hình học giữa chúng. Bước này điều chỉnh mức tín hiệu tổng thể, không xóa nhiễu hay sửa méo kênh.

### `seed`: `2026`

Giá trị khởi tạo ngẫu nhiên chung để có thể tái lập thí nghiệm. Bộ tạo dữ liệu tách nó thành các luồng ngẫu nhiên cho bit, kênh, nhiễu và chia tập.

Giữ nguyên cấu hình, seed và cách chạy giúp tạo lại cùng dữ liệu. Đổi seed tạo một lần lấy ngẫu nhiên khác. `preamble_seed` là giá trị riêng để giữ preamble cố định.

### `split_ratios`: `train = 0.70`, `val = 0.15`, `test = 0.15`

Tỷ lệ chia dữ liệu dự kiến:

- **Train, 70%:** cho mô hình học.
- **Validation, 15%:** theo dõi quá trình học và chọn cấu hình mô hình.
- **Test, 15%:** đánh giá mô hình sau khi đã chọn xong.

Tổng ba tỷ lệ phải bằng 1. Khi số khung ít, số lượng thực tế cần làm tròn nên tỷ lệ có thể lệch một chút.

Việc chia được thực hiện ở cấp khung: các nhánh A, B, C của cùng một khung luôn thuộc cùng tập. Điều này tránh đưa những biểu diễn khác nhau của cùng khung vào cả tập học và tập kiểm tra.

### `allow_isi`: `false`

ISI là hiện tượng ký hiệu trước gây ảnh hưởng lên ký hiệu sau. Khi giá trị là `false` và có kênh Rayleigh, bộ kiểm tra cấu hình yêu cầu:

```text
cp_length >= num_taps − 1
```

Với baseline: `16 >= 8 − 1`, điều kiện được đáp ứng. Nếu CP quá ngắn, chương trình từ chối cấu hình. Đặt `true` chỉ cho phép chạy trường hợp đó để nghiên cứu ISI, không tự loại bỏ ISI.

### `payload_window_length`: `128`

Độ dài cửa sổ hữu ích lấy từ payload, không gồm CP và preamble. Nó phải bằng:

```text
nfft × num_payload_symbols = 64 × 2 = 128
```

Ở nhánh A, đây là 128 mẫu thời gian. Ở nhánh B và C, đây là 128 giá trị sóng mang con ghép từ hai ký hiệu OFDM.

Mỗi giá trị có hai thành phần I và Q nên mỗi nhánh tạo một mảng `(2, 128)`, kiểu `float32`: hàng đầu là I, hàng sau là Q. Đó là 256 số thực mô tả tín hiệu, không phải 256 bit.

## 5. Ghép các thông số thành một khung cụ thể

Một khung có một preamble và hai ký hiệu OFDM mang dữ liệu:

```text
[CP 16 + Preamble 64] [CP 16 + Payload 1: 64] [CP 16 + Payload 2: 64]
       80 mẫu                80 mẫu                 80 mẫu
```

Tổng độ dài khung phát là `(1 + 2) × (16 + 64) = 240 mẫu`. Cửa sổ phân loại chỉ lấy phần hữu ích của hai payload nên còn 128 giá trị ở mỗi nhánh.

Mỗi khung có `2 × 64 = 128` vị trí ký hiệu điều chế mang dữ liệu:

| Điều chế payload | Phép tính | Số bit dữ liệu mỗi khung |
|---|---|---:|
| QPSK | 128 × 2 | 256 |
| 16QAM | 128 × 4 | 512 |
| 64QAM | 128 × 6 | 768 |

Số bit thay đổi nhưng độ dài khung phát và kích thước đầu vào CNN vẫn giữ nguyên. Muốn đổi số mẫu thành thời gian, cần biết thêm tốc độ lấy mẫu; 240 mẫu tự nó chưa cho biết bao nhiêu giây.

## 6. Ba nhánh A, B, C quan sát điều gì?

```text
Tín hiệu thu → Bỏ CP và tách payload → A
                                      │
                                     FFT
                                      │
                                      B
                                      │
                  Cân bằng bằng kênh ước lượng từ preamble
                                      │
                                      C
```

| Nhánh | Dữ liệu được lấy ở đâu? | Điều cần hình dung |
|---|---|---|
| A | Sau bỏ CP, trước FFT | Dạng sóng tổng hợp của các sóng mang theo thời gian |
| B | Sau FFT, trước cân bằng | Các sóng mang đã tách ra nhưng còn méo do kênh |
| C | Sau cân bằng | Các điểm tín hiệu đã được cố gắng đưa về vị trí ban đầu |

Cả ba được trích từ cùng một khung, cùng kênh và cùng lần nhiễu. Nhánh C dùng preamble thu được và preamble đã biết để ước lượng kênh; không dùng nhãn điều chế, bit payload hay kênh thật để tạo đầu vào.

Mục đích thực nghiệm là kiểm tra CNN nhận dạng điều chế tốt đến đâu ở từng vị trí xử lý. Hiệu quả thực tế của A, B và C cần được đo sau khi huấn luyện.

## 7. Những điểm cần nhớ khi sửa cấu hình

- Nếu đổi `nfft` hoặc `num_payload_symbols`, cập nhật `payload_window_length` bằng tích hai số đó. Mã hiện yêu cầu `nfft` là số nguyên dương và là lũy thừa của 2.
- Nếu tăng số tap Rayleigh, kiểm tra lại CP có đủ bao phủ `num_taps − 1` mẫu trễ hay không.
- Khi thay các mức SNR của `generate`, chọn đúng `--snr-mode`: `demo` đọc `demo_snr_db`, `full` đọc `snr_db_range`.
- `--num-frames` là số khung cho **mỗi tổ hợp** điều chế × kênh × SNR. Ví dụ, 10 khung/tổ hợp với cấu hình chạy nhỏ hiện tại tạo `3 × 2 × 3 × 10 = 180 khung`, mỗi khung có đủ A, B, C.
- Baseline giả định đồng bộ thời gian lý tưởng, không lệch tần số sóng mang và không lệch tốc độ lấy mẫu. Đây là các giả định trong hệ thống hiện tại, không phải các trường tùy chỉnh sẵn có trong JSON.
- JSON chuẩn không nhận chú thích `//` hay `/* ... */`. Có thể dùng `description` cho ghi chú chung và file Markdown này để giải thích chi tiết.

Các phần mã dùng để đối chiếu: [cấu hình](../config.py), [máy phát](../transmitter.py), [kênh](../channel.py), [máy thu](../receiver.py), [tạo dữ liệu](../dataset.py), [lệnh chạy](../__main__.py).
