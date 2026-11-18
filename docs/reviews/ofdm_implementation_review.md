> Tài liệu lưu trữ theo thời điểm viết. Không dùng nguyên nội dung này để triển khai lại bản hiện tại hoặc kết luận lỗi vẫn còn. Đường dẫn, lệnh chạy và phạm vi chức năng hiện hành xem [README dự án](../../README.md).

# Rà soát bản triển khai OFDM

Ngày: 04/11/2026. Phạm vi: `src/ofdm`, `Test`, `configs/ofdm_baseline.json`, `README.md`. Đây là rà soát bản triển khai mới; bản `ofdm_code_review.md` trước đó đánh giá mã tham khảo CommPy/RadioML.

Không chỉnh sửa mã nguồn trong lượt rà soát. Demo kiểm tra được ghi riêng vào `.tmp/ofdm-review/default-demo`.

## Kết quả đã chạy

- `.venv/Scripts/python.exe -m pytest Test -q` với `PYTHONPATH=src`: **54 passed**. Lần đầu sandbox chặn thư mục tạm của pytest; chạy lại với quyền được cấp đã hoàn thành.
- `python -m ofdm validate`: cả 6 nhóm kiểm tra hiện có báo đạt.
- `python -m ofdm demo --output-dir .tmp/ofdm-review/default-demo`: chạy thành công và tạo đủ 3 hình.
- Đã chạy thêm các trường hợp đổi FFT norm, CP quá dài, tùy chỉnh tập điều chế, tỷ lệ chia tập, bit không hợp lệ, đường dẫn cấu hình không tồn tại và dải SNR.

Các kết quả mặc định cho thấy pipeline nhỏ hoạt động trong phạm vi được kiểm thử. Chưa huấn luyện CNN hoặc kiểm chứng hiệu năng phân loại.

## Phát hiện

### 1. P1 — Đổi FFT norm làm sai SNR được gán cho dataset

Vị trí: `src/ofdm/config.py:135`, `src/ofdm/dataset.py:147`, `src/ofdm/channel.py:141` và phần gọi `add_awgn_noise` trong `apply_channel`.

Cấu hình cho phép `ortho`, `backward`, `forward`. Với các chòm sao năng lượng trung bình bằng 1, các quy ước IFFT này cho công suất mẫu thời gian khác nhau, nhưng `simulate_single_frame` luôn để `reference_tx_power=1.0` mặc định khi gọi kênh. Vì thế công suất nhiễu không đổi theo quy ước FFT.

Tái hiện với QPSK, Nfft=64, 1000 ký hiệu payload, SNR đặt 10 dB:

| FFT norm | Công suất payload | SNR đo trên khung tại kênh AWGN |
| --- | ---: | ---: |
| ortho | 1 | 9.999 dB |
| backward | 0.015625 | -8.063 dB |
| forward | 64 | 28.061 dB |

Đề xuất: chỉ cho phép `ortho` trong baseline, hoặc tính công suất tham chiếu danh định theo FFT norm/Nfft và dùng nhất quán ở kênh. Không điều chỉnh nhiễu theo độ suy hao tức thời của Rayleigh.

### 2. P2 — CP dài hơn Nfft được chấp nhận nhưng bộ phát chèn thiếu mẫu

Vị trí: `src/ofdm/config.py:96`, `src/ofdm/transmitter.py:76`.

`OFDMConfig(cp_length=65)` với Nfft=64 được chấp nhận. Lát `time_symbol[-65:]` chỉ lấy được 64 mẫu. Khung 3 ký hiệu được cấu hình dài 387 mẫu nhưng bộ phát trả 384; bộ thu báo thiếu mẫu.

Đề xuất: baseline từ chối CP > Nfft tại cấu hình và API bộ phát, hoặc triển khai phép lặp tuần hoàn đủ độ dài nếu muốn hỗ trợ trường hợp này.

### 3. P2 — Demo và validate phụ thuộc cứng vào tập lớp mặc định

Vị trí: `src/ofdm/__main__.py:59`, `:145`, `:150`, `:215`.

Đã gọi `run_demo` với cấu hình hợp lệ chỉ chứa QPSK và nhận `KeyError: '16QAM'`, do khung minh họa vẫn yêu cầu 16QAM nhưng nhãn được tra trong `config.modulations`. Phần in BER cũng truy cập cứng ba lớp và NMSE chỉ được thu thập cho QPSK. `validate` tương tự dùng cứng 16QAM ở bước kiểm tra FIR. Demo còn chọn Rayleigh ngay cả khi cấu hình chỉ chọn AWGN.

Đề xuất: chọn lớp/kênh từ cấu hình và in kết quả theo các lớp thực tế; hoặc tách cấu hình minh họa cố định, công bố rõ và không tra nhãn bằng cấu hình người dùng không tương thích.

### 4. P2 — Đường dẫn cấu hình sai âm thầm chuyển sang mặc định

Vị trí: `src/ofdm/__main__.py:305`.

Nếu người dùng truyền `--config` tới file không tồn tại, chương trình vẫn dùng `OFDMConfig()` và chạy. Đã tái hiện bằng cách gọi `main` với đường dẫn không tồn tại và thay hàm thực thi bằng bộ ghi nhận cấu hình. Việc này có thể sinh dữ liệu theo thông số khác ý định mà không báo lỗi.

Đề xuất: file được chỉ định không tồn tại phải gây lỗi rõ ràng. Ngoài ra, `OFDMConfig.from_dict` tại `config.py:150` đang bỏ qua khóa lạ; cần báo lỗi hoặc cảnh báo để tránh bỏ qua tên tham số gõ sai.

### 5. P2 — Phân bổ split có thể trả quá số khung yêu cầu

Vị trí: `src/ofdm/dataset.py:234`, `src/ofdm/config.py:139`.

Với 3 khung và tỷ lệ train/val/test = 0.5/0.5/0, làm tròn riêng cho ra 2 khung train + 2 val, n_test=-1. Python nhân list với số âm tạo list rỗng nên lỗi bị che và hàm trả **4 split cho 3 khung**. Bộ sinh chỉ dùng 3 phần tử đầu sau shuffle, làm sai phân bổ đã tính.

Cấu hình cũng chỉ kiểm tra tổng tỷ lệ; tỷ lệ 1.2/-0.2/0 vẫn được chấp nhận.

Đề xuất: kiểm tra từng tỷ lệ hữu hạn và thuộc [0,1], số khung là số nguyên dương; dùng cách phân bổ đảm bảo tổng số lượng luôn đúng N và nêu rõ khi tập nhỏ không đủ chia cả ba tập.

### 6. P2 — Dải SNR thực nghiệm chưa có đường sử dụng qua CLI generate

Vị trí: `src/ofdm/dataset.py:274`, `src/ofdm/__main__.py:271`.

`snr_db_range` hiện chỉ được khai báo trong cấu hình, không được dùng để sinh dữ liệu. Cả API mặc định lẫn CLI generate lấy `demo_snr_db`. Đã đặt `snr_db_range=[-10,-5]` nhưng nhận dữ liệu tại `[0,10,20]`.

CLI hiện được mô tả là sinh tập nhỏ nên việc lấy dải demo phù hợp cho bước thử; hạn chế là người dùng không thể chọn dải thực nghiệm chỉ bằng sửa trường `snr_db_range` như ý nghĩa của trường này. Đề xuất thêm lựa chọn demo/full hoặc tham số SNR, dùng dải thực nghiệm khi yêu cầu và lưu cấu hình có hiệu lực vào metadata.

### 7. P3 — Kiểm tra validate chưa thực hiện đúng phép kiểm Y=H*X được in ra

Vị trí: `src/ofdm/__main__.py:207`.

`h_test` và `H_true` được tạo rồi bỏ, không dùng trong `res_fir`, và không có phép so sánh trực tiếp Y với H*X. Thay vào đó, kiểm tra chỉ đo BER/NMSE của một khung khác tại SNR=100 dB. Tương tự, bước được gọi là không nhiễu vẫn thêm nhiễu ở 100 dB.

Bộ pytest đã có phép kiểm FIR trực tiếp trong `Test/test_ofdm_channel.py`, nên đây là sai lệch của lệnh validate và mô tả, không phải bằng chứng phép kiểm FIR chưa từng được chạy. Đề xuất cho validate thực thi đúng phép kiểm xác định, không nhiễu, thay vì lấy SNR cao làm thay thế.

### 8. P3 — Bộ ánh xạ chưa từ chối bit ngoài 0/1

Vị trí: `src/ofdm/modulation.py:105` và trước khi thực hiện ánh xạ.

Docstring nói bit không hợp lệ gây ValueError, nhưng `modulate_bits(np.array([0,2]), 'QPSK')` trả khoảng `0.7071-2.1213j`, nằm ngoài chòm sao. Bộ sinh nội bộ hiện chỉ tạo bit 0/1 nên đường chạy mặc định không gặp lỗi này.

Đề xuất: kiểm tra giá trị bit trước khi ánh xạ và thêm trường hợp hồi quy cho bit âm, 2 và NaN.

### 9. P3 — Lưu/nạp chưa kiểm tra schema như mô tả

Vị trí: `src/ofdm/dataset.py:390`.

`load_dataset` đọc mọi mảng có trong NPZ và trả metadata rỗng nếu thiếu JSON. Chưa xác thực phiên bản schema, khóa bắt buộc, độ dài/shape/dtype, giá trị split hoặc sự khớp metadata. Kiểm thử roundtrip hiện chỉ kiểm tra dữ liệu hợp lệ do chính chương trình ghi ra.

Đề xuất: xác thực tối thiểu khi nạp trước khi đưa dữ liệu vào bước huấn luyện, hoặc mô tả API rõ là bộ nạp chưa kiểm tra.

## Thứ tự xử lý đề xuất

Sửa SNR/FFT norm trước, sau đó tính hợp lệ của CP và cấu hình, phân bổ split, rồi khả năng dùng cấu hình tùy chỉnh trong CLI. Bổ sung kiểm thử hồi quy cho các lỗi đã tái hiện. Làm rõ demo/full và validate trước khi dùng kết quả trong báo cáo hoặc sinh tập lớn.
