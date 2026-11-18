> Tài liệu lưu trữ theo thời điểm viết. Không dùng nguyên nội dung này để triển khai lại bản hiện tại hoặc kết luận lỗi vẫn còn. Đường dẫn, lệnh chạy và phạm vi chức năng hiện hành xem [README dự án](../../README.md).

# Prompt sửa giao diện OFDM & CNN Lab

Hãy chỉnh sửa ứng dụng OFDM & CNN Lab hiện có trong repository này. Người dùng thấy giao diện xuất hiện quá nhiều code và chi tiết triển khai. Mục tiêu là giúp người học chọn tham số, chạy thí nghiệm và đọc biểu đồ dễ dàng, đồng thời vẫn truy cập được dữ liệu kỹ thuật khi cần.

Đây là yêu cầu triển khai cải tiến trên ứng dụng hiện tại. Đọc mã, thực hiện thay đổi, kiểm tra và bàn giao; không dừng ở bản đề xuất thiết kế.

## 1. Phạm vi và các phần phải giữ

- Đọc `AGENTS.md` áp dụng, `Web/README.md`, `docs/specifications/ofdm_cnn_web_build_prompt.md`, toàn bộ trang trong `Web/frontend/src/pages/`, các component, `styles/app.css`, API client và kiểu dữ liệu thực tế.
- Giữ React + TypeScript + Vite + Plotly và backend hiện có. Đặt toàn bộ mã giao diện, tài liệu và kiểm thử web trong `Web/`.
- Tái sử dụng `src/ofdm`; không viết lại DSP, không đổi công thức, seed, định dạng dataset hoặc API chỉ để phục vụ bố cục.
- Giữ các luồng mô phỏng khung, quét SNR, kiểm thử, sinh/kiểm tra dữ liệu, lịch sử, so sánh, xuất kết quả và khả năng hủy tác vụ hiện có. Nếu chức năng đang có lỗi, báo rõ và sửa đúng phạm vi thay vì che bằng giao diện.
- Giữ dữ liệu thật và trạng thái CNN trung thực. Không thêm số liệu, đồ thị, checkpoint hoặc kết quả huấn luyện giả.
- Giữ file prompt gốc và file prompt này. Chưa triển khai thêm bộ huấn luyện CNN trong lần chỉnh giao diện.

## 2. Sửa nội dung khoa học trước khi tinh giản

Đối chiếu trực tiếp `src/ofdm/receiver.py` và `dataset.py`, rồi sửa mô tả không nhất quán trong Tổng quan, biểu đồ và từ điển:

- A: payload thu ở miền thời gian, sau bỏ CP và trước FFT; đã chịu ảnh hưởng của kênh/nhiễu. Không gọi A là tín hiệu phát lý tưởng.
- B: dữ liệu sau FFT, trước cân bằng, ở miền tần số.
- C: dữ liệu sau ước lượng kênh LS và cân bằng ZF có điều hòa, vẫn ở miền tần số. Không mô tả C có bước IFFT sau cân bằng.
- Khi giải thích ZF, dùng đúng công thức hiện có `Y * conj(H_hat) / (abs(H_hat)**2 + zf_epsilon)`; không mô tả epsilon như một phép cắt biên độ khác với mã.
- Không phủ chòm sao QPSK/QAM lên phân bố mẫu thời gian A. Với B/C, chòm sao tham chiếu phải cùng hệ tọa độ/thang chuẩn hóa với dữ liệu đang xem.
- Mọi so sánh A/B/C thuộc cùng một khung. Bật trợ giúp, chuyển tab hoặc đổi cách hiển thị không được mô phỏng lại.
- Giải thích seed và mã khung theo hành vi thực tế. Không hứa chỉ từ một `frame_id` là có thể tái tạo chính xác khung nếu hệ thống chưa hỗ trợ.

## 3. Quy tắc hiển thị chung

Chia thông tin thành ba mức:

1. **Mặc định:** thao tác chính, tham số cần chọn, trạng thái và biểu đồ/chỉ số giúp hiểu thí nghiệm.
2. **Nâng cao:** seed, epsilon, tham số kênh chi tiết, tùy chọn nhập/xuất cấu hình và thông tin tái lập. Mặc định thu gọn.
3. **Thông tin kỹ thuật:** JSON đầy đủ, log, traceback, tên hàm test, mã nội bộ, fingerprint và môi trường. Chỉ hiện sau khi người dùng chủ động mở; có sao chép/tải xuống.

Không xóa hàng loạt các thẻ `<code>` chỉ để giảm cảm giác kỹ thuật. Ký hiệu khoa học như FFT, CP, SNR, I/Q, BER, EVM, NMSE, X[k] và H[k] vẫn cần xuất hiện đúng chỗ. Tập trung loại bỏ chi tiết triển khai không giúp người dùng quyết định thao tác.

Yêu cầu cụ thể:

- Không hiển thị mặc định mã Python, khối JSON, API route, đường dẫn máy chủ, tên hàm backend, chuỗi SHA dài, mã màu hex hoặc enum tác vụ/trạng thái.
- JSON cấu hình hiện đã có nút chuyển chế độ; giữ khả năng này trong phần Nâng cao, không thay form cơ bản bằng JSON.
- Dùng tiếng Việt ngắn gọn cho nhãn và trạng thái. Tạo ánh xạ nhãn dùng chung trong frontend; không đổi giá trị API.
- Ví dụ: `single_frame` → “Mô phỏng một khung”; `succeeded` → “Hoàn tất”; `run_id` → “Mã lần chạy”; `zf_epsilon` → “Hệ số ổn định cân bằng” trong phần nâng cao.
- Hai chế độ dữ liệu nên ghi “Trước chuẩn hóa” / “Sau chuẩn hóa”, kèm giải thích ngắn. Tránh gọi dữ liệu thu chưa chuẩn hóa là tín hiệu phát gốc.
- Nút chính dùng tên ngắn như “Chạy mô phỏng”, “Chạy kiểm thử”, “Tạo dữ liệu”. Gộp các nút tải định dạng thành menu “Xuất kết quả”.
- Lỗi chính cần nêu vấn đề và cách xử lý bằng lời dễ hiểu; log/stack trace để trong phần kỹ thuật. Không giấu lỗi hoặc biến lỗi thành kết quả thành công.

## 4. Chỉnh từng màn hình

### Tổng quan

- Giữ trạng thái kết nối, ba hành động chính, cấu hình cơ bản và các lần chạy gần đây.
- Rút gọn phần giới thiệu thành 1–2 câu. Thay danh sách tên job bằng các chức năng có tên dễ hiểu.
- Giữ sơ đồ phát → kênh → thu và mô tả ngắn A/B/C đúng vật lý.
- Bỏ mã màu hex khỏi phần mô tả nhánh. Chuyển phiên bản Python/NumPy, Git fingerprint, đường dẫn và epsilon vào thông tin kỹ thuật/nâng cao.
- Khi chưa chạy kiểm thử, ghi “Chưa chạy”; không lấy kết quả trong README làm trạng thái hiện tại.

### Phòng thí nghiệm OFDM

- Bố cục ưu tiên bảng chọn gọn bên trái và biểu đồ lớn bên phải. Một nút “Chạy mô phỏng” nổi bật.
- Form cơ bản: điều chế, kênh, SNR, số sóng mang FFT, độ dài CP và số ký hiệu dữ liệu. Seed, epsilon, preamble seed, tùy chọn ISI và JSON để trong Nâng cao.
- Thông số dẫn xuất như L và tổng số mẫu chỉ đọc, tính từ cấu hình thực tế. `fft_norm='ortho'` đã bị khóa trong baseline thì không dùng ô cho nhập giá trị tùy ý.
- Đổi phụ đề như “Chạy trực tiếp hàm simulate_single_frame” thành mô tả ích lợi, ví dụ “Quan sát tín hiệu trước và sau cân bằng”.
- Đổi tên tab ngắn: “Sóng mang”, “Khung thời gian”, “A/B/C”, “Kênh”, “Quét SNR”. Đưa mô tả dài và công thức vào trợ giúp tại chỗ.
- Mỗi tab ưu tiên 1–2 biểu đồ chính; phần phân tích bổ sung có thể thu gọn. Giữ màu A xanh dương, B cam, C tím, nhãn trục và đơn vị; tỷ lệ I/Q 1:1 và tùy chọn cùng giới hạn khi so sánh B/C.
- Không cắt điểm ngoài giới hạn mà không báo. Không vẽ giá trị BER=0 thành một BER dương rồi trình bày như số đo thật; nếu dùng giới hạn hiển thị trục log phải chú thích rõ.
- Khi cấu hình đang chọn khác cấu hình kết quả, giữ cảnh báo “Tham số đã thay đổi, cần chạy lại”; không gán kết quả cũ cho tham số mới.

### Bộ kiểm thử

- Hiển thị nhóm test theo mục đích: điều chế, FFT/CP, kênh/nhiễu, ước lượng/cân bằng và dữ liệu.
- Tên dễ hiểu là nhãn chính; tên hàm Python và JUnit XML nằm trong chi tiết kỹ thuật.
- Tóm tắt trạng thái, số test thực, thời gian và lỗi cần xử lý. Chỉ hiển thị giá trị đo/kỳ vọng nếu báo cáo thật có các trường đó.
- Giữ chi tiết lỗi theo từng test, raw log mặc định thu gọn và nút tải báo cáo.

### Dữ liệu

- Luồng chính: chọn thông số → xem số khung/dung lượng ước tính → tạo dữ liệu → xem danh sách → mở một khung.
- Ưu tiên bộ chọn tệp khi nhập dataset; nhập đường dẫn trên máy chủ là tùy chọn nâng cao.
- Tóm tắt bằng tên dataset, số khung, điều chế, kênh, SNR và phân bố train/validation/test. Mã đầy đủ, SHA-256, schema và metadata JSON ở phần kỹ thuật.
- Tiêu đề trình xem chỉ cần “Xem một khung”; không in endpoint GET hoặc cặp tên biến `(dataset_id, frame_id)` trong phụ đề chính. Vẫn giữ các ID trong dữ liệu và phần chi tiết để truy vết chính xác.
- Khi xem A, chỉ vẽ dạng sóng/phân bố mẫu thời gian phù hợp; không gắn chòm sao tham chiếu QAM vào A.

### CNN

- Khi chưa có runner, hiển thị rõ “Chưa có bộ huấn luyện CNN”, lý do và checklist dữ liệu/checkpoint cần có.
- Thay DatasetManifest/ModelManifest JSON và Python TrainerAdapter/EvaluatorAdapter bằng thẻ tóm tắt khả năng sẵn sàng.
- Chuyển mã minh họa và hợp đồng đầy đủ vào tài liệu trong `Web/`, có liên kết từ mục “Tài liệu kỹ thuật”. Không đặt chúng thành nội dung chính của tab Huấn luyện/Đánh giá.
- Giữ các hành động chưa được backend hỗ trợ ở trạng thái vô hiệu hóa kèm lý do.

### Lịch sử và so sánh

- Dùng ngày giờ, loại thí nghiệm, cấu hình rút gọn và trạng thái làm thông tin nhận diện; ID đầy đủ vẫn có trong chi tiết.
- Thay JSON metrics/config ở màn hình thường bằng bảng nhãn–giá trị và bảng khác biệt cấu hình.
- Tách metrics đúng loại tác vụ; không gọi BER là accuracy CNN và không gộp chúng vào một cột “độ chính xác”.
- Log, môi trường, fingerprint và JSON gốc nằm trong “Thông tin kỹ thuật” mặc định đóng, có sao chép/tải xuống.

### Trợ giúp và hình thức chung

- Khi bấm dấu hỏi tại một tham số, mở đúng khái niệm đó trước; không buộc người dùng đọc toàn bộ từ điển.
- Mỗi giải thích gồm vài câu, một ví dụ ngắn; công thức đầy đủ mở thêm khi cần.
- Giữ nền sáng, màu trung tính và biểu đồ làm trọng tâm. Dùng font thường cho văn bản; monospace cho giá trị cần đối chiếu hoặc phần kỹ thuật.
- Tăng độ dễ đọc của nội dung chính khoảng 14–16px, khoảng cách và phân cấp tiêu đề nhất quán. Tránh nhiều banner dài, chữ in hoa, emoji và nút cạnh tranh nhau.
- Dùng được ở 1440px và 1024px; màn hình nhỏ xếp nội dung thành một cột. Tránh cuộn ngang toàn trang; bảng/lưới lớn có vùng cuộn riêng.

## 5. Tiêu chí nghiệm thu và bàn giao

1. Người mới có thể chọn điều chế/kênh/SNR, chạy và đọc biểu đồ mà không phải xem JSON hoặc hiểu tên hàm Python.
2. Sáu màn hình mặc định không chứa khối mã Python/JSON, API route, đường dẫn máy chủ, SHA dài hoặc mã màu hex. Chi tiết kỹ thuật vẫn mở và tải được khi có nhu cầu.
3. Toàn bộ mô tả và lớp phủ biểu đồ A/B/C khớp với chuỗi xử lý thật trong `src/ofdm`.
4. Form cơ bản, Nâng cao và JSON dùng cùng trạng thái cấu hình đã xác thực, không mất giá trị khi chuyển chế độ. Thông số dẫn xuất không cho nhập tùy ý.
5. Không làm thay đổi kết quả tính toán, mất nguồn gốc run/frame, mất chức năng xuất kết quả hoặc che lỗi backend.
6. Kiểm tra trạng thái chưa có dữ liệu, đang chạy, lỗi, hoàn tất, đổi tham số chưa chạy lại và CNN chưa triển khai.
7. Kiểm tra trực tiếp các luồng chính ở 1440px và 1024px nếu có công cụ trình duyệt; chụp ảnh các màn hình sau sửa. Nếu chưa có công cụ, nói rõ phần chưa xác minh.
8. Chạy frontend production build. Chạy kiểm thử hiện có phù hợp với thay đổi; chỉ bổ sung kiểm thử có ý nghĩa cho hành vi mới hoặc lỗi đã sửa.

Bàn giao danh sách tệp đã sửa, ảnh giao diện nếu đã kiểm tra được, kết quả kiểm tra thực tế và những phần còn hạn chế. Giải thích ngắn các nội dung đã đưa vào Nâng cao/Thông tin kỹ thuật. Không tuyên bố đã chạy hoặc đã đạt những kiểm tra chưa thực hiện.
