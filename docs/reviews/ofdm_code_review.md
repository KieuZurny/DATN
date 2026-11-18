> Tài liệu lưu trữ theo thời điểm viết. Không dùng nguyên nội dung này để triển khai lại bản hiện tại hoặc kết luận lỗi vẫn còn. Đường dẫn, lệnh chạy và phạm vi chức năng hiện hành xem [README dự án](../../README.md).

# Rà soát mã tham khảo và phần OFDM còn thiếu

Ngày rà soát: 04/11/2026. Phạm vi: mã và bản thảo có sẵn trong workspace; chưa triển khai hoặc chỉnh sửa pipeline OFDM.

## Trạng thái hiện tại

- `src/` và `Test/` đang trống: chưa có mã đồ án hoặc kiểm thử OFDM riêng để đánh giá từ đầu đến cuối.
- `references/CommPy/` cung cấp khối điều chế và các hàm phát/thu tham khảo, nhưng có lỗi chạy được tái hiện bên dưới.
- `references/radioml-dataset/` là bộ sinh dữ liệu điều chế dựa trên GNU Radio; script đang xét không triển khai chuỗi phát–thu OFDM của đồ án.
- `cnn_sources.md` đang là file rỗng, chưa có chỉ dẫn nguồn hay cấu hình CNN.
- Bản thảo `text/1_1.md`, mục 1.2.4 yêu cầu so sánh A/B/C; tập lớp, FFT/CP và mô hình kênh vẫn chưa chốt. Các giá trị trong prompt đi kèm là đề xuất, không phải yêu cầu đã được duyệt.

## Các phát hiện cần xử lý

| Mức | Vị trí | Phát hiện và tác động |
| --- | --- | --- |
| Chặn chạy | `CommPy/commpy/modulation.py:268–277`, `ofdm_tx` | Ép kích thước thành `float`, rồi truyền vào `zeros` và slice. Gọi với Nfft=64, Nsc=52, CP=16 đã phát sinh `TypeError` tại `zeros(64.0, ...)`. |
| Chặn chạy | `CommPy/commpy/modulation.py:294`, `ofdm_rx` | Dùng `-nsc / 2` và `nsc / 2` trong slice; Python 3 tạo số thực. Đã tái hiện `TypeError: slice indices must be integers...`. |
| Sai nhiễu phức | `CommPy/commpy/channels.py:701`, `awgn` | Kiểm tra `isinstance(input_signal[0], complex)` không nhận `np.complex64` trong môi trường thử. Nhiễu chỉ xuất hiện ở I, Q có phương sai bằng 0. Có thể làm sai phân bố dữ liệu dù tổng công suất nhiễu vẫn cho SNR gần giá trị đặt. |
| Sai trường hợp biên | `CommPy/commpy/modulation.py:279` | Khi sửa lỗi kiểu số để hỗ trợ CP=0, biểu thức `[-cp_length:]` trở thành `[-0:]`, lấy toàn ký hiệu. Cần nhánh riêng cho CP=0; nhận xét này từ đọc mã, chưa phải chạy thành công hàm gốc. |
| Cần quy ước công suất | `CommPy/commpy/modulation.py:170,261` | Modem lưu `Es` và tạo các mức QAM nhưng không tự chia chòm sao cho căn năng lượng trung bình. Cần chuẩn hóa nhất quán khi so sánh các lớp và đặt SNR. |
| Không đúng mô hình kênh mục tiêu | `CommPy/commpy/channels.py:181–220`, `SISOFlatChannel.propagate` | Nhân từng mẫu với hệ số sinh theo từng mẫu, không thực hiện tích chập FIR đa đường. Không thay trực tiếp cho kênh cố định trong một khung khi kiểm tra mô hình Y[k]=H[k]X[k]. |
| Không chạy nguyên trạng trên Python 3 | `radioml-dataset/generate_RML2016.10a.py:7,26,79` | Có `cPickle`, `print` kiểu Python 2 và `file()`. Phân tích cú pháp bằng Python 3 đã dừng ở dòng 26. |
| Thiếu thành phần trong thư mục tham khảo | `radioml-dataset/transmitters.py:4,6` | Phụ thuộc GNU Radio và `mapper`; không thấy module `mapper` trong thư mục này. Chưa kiểm tra có được cài bên ngoài hay không. |
| Chú thích không khớp phép tính | `radioml-dataset/generate_RML2016.10a.py:64–66` | Chú thích nói chuẩn hóa năng lượng về 1, nhưng thực tế chia cho `sum(abs(x))`, tức chuẩn L1. Không dùng nguyên đoạn này làm chuẩn hóa RMS. |

Các số dòng tham chiếu bản file tại ngày rà soát; mã nguồn tham khảo được giữ nguyên.

## Kiểm tra thực tế đã chạy

Môi trường kiểm tra: Python 3.12.10 trong `.venv`, NumPy 2.5.4. Các hàm `ofdm_tx`, `ofdm_rx`, `awgn` được lấy nguyên thân hàm bằng AST và thực thi với các tên NumPy cần thiết. Cách này kiểm tra riêng lỗi hàm, chưa kiểm chứng toàn bộ cơ chế import hay bộ test của CommPy.

```text
ofdm_tx(ones((52,1), complex), 64, 52, 16)
  TypeError: expected a sequence of integers or a single integer, got '64.0'

ofdm_rx(ones(80, complex), 64, 52, 16)
  TypeError: slice indices must be integers or None or have an __index__ method

awgn: 100000 mẫu bằng 1, SNR=10 dB, numpy.random.seed(42)
  complex64:  var(I_noise)=0.10018, var(Q_noise)=0.00000
  complex128: var(I_noise)=0.05009, var(Q_noise)=0.04989

RadioML: ast.parse(generate_RML2016.10a.py)
  SyntaxError tại dòng 26: Missing parentheses in call to 'print'
```

Chưa chạy mô phỏng OFDM toàn chuỗi, đo BER, sinh dataset hoặc huấn luyện CNN vì chưa có mã đồ án. Không coi các kiểm tra nhỏ trên là bằng chứng hệ thống đã hoạt động.

## Cần bổ sung để xây phần OFDM

1. **Cấu hình thực nghiệm:** lớp điều chế, FFT/CP, số ký hiệu mỗi khung, bin dữ liệu/pilot/null, preamble, SNR, mô hình kênh và giả định đồng bộ.
2. **Chuỗi phát–kênh–thu:** ánh xạ có chuẩn hóa, IFFT/FFT, CP đúng, AWGN phức, tích chập FIR, ước lượng từ preamble/pilot và cân bằng có bảo vệ suy hao sâu.
3. **Đầu ra A/B/C:** lấy từ cùng khung và nhiễu, thứ tự mẫu rõ ràng, chuẩn hóa có tài liệu, không dùng nhãn hoặc H_true cho nhánh C thực nghiệm.
4. **Dataset tái lập:** schema, seed, metadata, chia tập theo khung/nhóm phụ thuộc và lưu/nạp. Tránh tách cửa sổ gần nhau của cùng hiện thực sang các tập khác nhau.
5. **Kiểm chứng vật lý:** khôi phục không nhiễu, BER/EVM, SNR đo, đáp ứng FIR, sai số ước lượng và test chống rò rỉ dữ liệu.
6. **Hướng dẫn chạy:** phụ thuộc riêng, lệnh demo nhỏ, lệnh sinh dữ liệu và giới hạn mô phỏng.

Điểm cần quyết định sớm: với guard và pilot, A có Nfft mẫu thời gian trong một ký hiệu còn B/C thường chỉ giữ Ndata ký hiệu. Cùng đặt L=128 không tự bảo đảm cùng lượng dữ liệu. Prompt đề xuất baseline giản lược dùng đủ 64 bin cho payload và preamble riêng để kiểm chứng A/B/C cùng L trước; cấu hình gần hệ thống thực tế cần được thiết kế và báo cáo riêng.

## Các mặc định đề xuất trong prompt

| Hạng mục | Đề xuất khởi đầu, có thể thay đổi |
| --- | --- |
| Điều chế | QPSK, 16QAM, 64QAM; năng lượng chòm sao trung bình bằng 1 |
| OFDM | FFT=64, CP=16, 2 ký hiệu payload/khung |
| Tài nguyên payload | Dùng đủ 64 bin, gồm DC; không guard/pilot trong baseline giản lược |
| Tham chiếu | 1 ký hiệu preamble BPSK đã biết trên tất cả bin; độc lập nhãn |
| Kênh | AWGN; Rayleigh FIR 8 tap, cố định trong khung |
| Đồng bộ | Thời gian lý tưởng, CFO=0 |
| Dữ liệu CNN | A/B/C cùng shape (N,2,128), metadata riêng |
| SNR | -10 đến 20 dB, bước 2; demo 0/10/20 dB |
| Chia tập | Theo nhóm khung 70/15/15 khi đủ mẫu |

Trước thực nghiệm chính thức, cần chốt tính phù hợp của baseline giản lược, số khung mỗi lớp/SNR/kênh, tài nguyên máy và kế hoạch đánh giá CNN. Các quyết định này không cản việc xây và kiểm chứng pipeline nhỏ.

## Giới hạn tài liệu

- `sources.md` liên kết hai DOCX `1_1.docx`, `1_2.docx`, nhưng các file này không hiện diện trong `originals` tại lúc kiểm tra; bản Markdown vẫn có.
- Có `Đe_cuong_DATN_N25.pdf`, nhưng chưa đọc được nội dung trong lượt này: môi trường Python không có bộ đọc PDF dùng được, còn bản thư viện trích xuất cũ trong TEMP không cung cấp `fitz.open` khi thử. Phạm vi prompt được đối chiếu với hai bản thảo Markdown, chưa xác nhận theo PDF đề cương.
- Chưa có lựa chọn kiến trúc CNN trong `cnn_sources.md`; phần này có thể bổ sung sau khi đầu ra OFDM ổn định.

Prompt triển khai đầy đủ: [ofdm_build_prompt.md](../specifications/ofdm_build_prompt.md).
