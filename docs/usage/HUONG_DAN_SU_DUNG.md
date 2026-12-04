# Hướng dẫn sử dụng OFDM & CNN Lab

Tài liệu dành cho người sử dụng web để học nguyên lý OFDM, kiểm thử bộ mô phỏng, tạo dữ liệu và quản lý thực nghiệm nhận dạng điều chế QPSK/16QAM/64QAM.

**Phạm vi hiện tại:** mô phỏng OFDM, sinh và kiểm tra dataset, huấn luyện/đánh giá CNN bằng PyTorch và so sánh kết quả. Dataset dùng chung nằm dưới `data/`; checkpoint và số liệu CNN nằm dưới `outputs/cnn/`, runtime Web nằm dưới `outputs/web/`.

## Mục lục

1. [Mở web và bắt đầu](#1-mở-web-và-bắt-đầu)
2. [Thứ tự sử dụng đề xuất](#2-thứ-tự-sử-dụng-đề-xuất)
3. [Module Tổng quan](#3-module-tổng-quan)
4. [Module Mô phỏng phát – thu](#4-module-mô-phỏng-phát--thu)
5. [Module Kiểm chứng thuật toán](#5-module-kiểm-chứng-thuật-toán)
6. [Module Tập dữ liệu](#6-module-tập-dữ-liệu)
7. [Module Nhận dạng CNN](#7-module-nhận-dạng-cnn)
8. [Module Lịch sử & Đối chiếu](#8-module-lịch-sử--đối-chiếu)
9. [Đọc chỉ số và xuất kết quả](#9-đọc-chỉ-số-và-xuất-kết-quả)
10. [Bài thực hành đầu tiên](#10-bài-thực-hành-đầu-tiên)
11. [Xử lý tình huống thường gặp](#11-xử-lý-tình-huống-thường-gặp)

## 1. Mở web và bắt đầu

Tại terminal ở gốc `Code/`, với các phụ thuộc đã cài:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Web\scripts\start-backend.ps1
```

Mở **http://127.0.0.1:8000/** sau khi đã build frontend; giữ terminal chạy và dùng `Ctrl+C` để dừng. Khi sửa giao diện, dùng cổng **5173** để tự cập nhật hoặc build lại cho cổng 8000.

Các bước cài đặt, chạy frontend, build và xử lý lỗi `.venv`/PowerShell nằm trong [Web README](../../Web/README.md). Phần dưới tập trung vào thao tác trong các module.

## 2. Thứ tự sử dụng đề xuất

| Bước | Module | Mục tiêu |
|---|---|---|
| 1 | Tổng quan | Xem cấu hình, tình trạng hệ thống và chức năng hiện có. |
| 2 | Kiểm chứng thuật toán | Thẩm định các mô hình toán học & giải thuật DSP trước khi thực nghiệm. |
| 3 | Mô phỏng phát – thu | Chạy một khung hoặc quét SNR, quan sát chuỗi phát - thu và các nhánh A/B/C. |
| 4 | Tập dữ liệu | Sinh tập dữ liệu đa điều kiện, kiểm tra phân bố và xem từng khung tín hiệu. |
| 5 | Nhận dạng CNN | Huấn luyện mạng CNN 1D, đánh giá Accuracy vs SNR và chạy máy thu mù (Blind Receiver). |
| 6 | Lịch sử & Đối chiếu | Tra cứu, đối chiếu 2–4 lần chạy, trích xuất cấu hình và tải kết quả thực nghiệm. |


Khi mới làm quen, giữ FFT = 64, CP = 16, hai ký hiệu dữ liệu và seed = 2026. Thay một tham số mỗi lần để dễ nhận biết ảnh hưởng.

## 3. Module Tổng quan

### 3.1. Dùng để làm gì?

Đây là màn hình giới thiệu và điều hướng nhanh. Nó tóm tắt cấu hình đang nạp, chuỗi xử lý tín hiệu, tình trạng kiểm thử, số dataset và các lần chạy gần đây.

### 3.2. Đọc bốn ô thông số

| Thông số baseline | Cách hiểu |
|---|---|
| FFT = 64 | Phép IFFT/FFT dùng 64 điểm. Baseline sử dụng cả 64 bin cho dữ liệu payload. |
| CP = 16 mẫu | Mỗi ký hiệu OFDM có 64 mẫu hữu ích và 16 mẫu CP, tổng 80 mẫu. |
| Khung = 240 mẫu | Một preamble và hai ký hiệu dữ liệu: `(1 + 2) × (64 + 16)`. |
| Cửa sổ L = 128 | Hai ký hiệu dữ liệu sau khi bỏ CP: `2 × 64` giá trị phức cho mỗi nhánh. |

Mỗi nhánh được đưa về tensor `(2,128)`: hàng 0 là thành phần I, hàng 1 là Q. Đây là **128 giá trị phức**, không phải 128 bit và không phải hai anten.

### 3.3. Các nút nhanh

- **Chạy mô phỏng:** mở module **Mô phỏng phát – thu**. Các tham số FFT/CP được lấy từ cấu hình đang nạp. Muốn tự chọn điều chế/kênh/SNR, mở tab Mô phỏng phát – thu và dùng form tại đó.
- **Chạy kiểm chứng:** chuyển tới module **Kiểm chứng thuật toán** để xác thực các mô hình toán học và giải thuật DSP.
- **Tạo tập dữ liệu:** chuyển tới module **Tập dữ liệu** để tạo tập demo hoặc tập dữ liệu huấn luyện đa điều kiện.

Các số dẫn xuất thay đổi theo cấu hình. Những ví dụ 240/128/180 ở trên chỉ đúng với các điều kiện vừa nêu.

Các nút dấu **?**, **Giải thích chi tiết A / B / C** và **Từ điển khái niệm** mở phần giải thích tại chỗ. **Thông tin kỹ thuật & Tham số nâng cao** chứa seed, epsilon và môi trường chạy.

## 4. Module Mô phỏng phát – thu

### 4.1. Chạy một khung

1. Chọn **Điều chế**: bắt đầu với 16QAM để dễ quan sát chòm sao.
2. Chọn **Mô hình kênh**: AWGN để xem ảnh hưởng nhiễu; Rayleigh để xem thêm ảnh hưởng đa đường.
3. Nhập **SNR**, ví dụ 15 dB.
4. Giữ **Số sóng mang FFT = 64**, **Độ dài CP = 16**, **Số ký hiệu dữ liệu / khung = 2**.
5. Bấm **Chạy mô phỏng** và đợi tác vụ hoàn tất.
6. Đọc chỉ số và chuyển giữa các tab. Các tab của lần mô phỏng này dùng cùng một khung; đổi tab không tạo một thí nghiệm mới.

Nếu sửa tham số sau khi đã có kết quả, web có thể hiện **“Tham số đã thay đổi, cần chạy lại”**. Biểu đồ lúc đó vẫn thuộc cấu hình cũ; bấm Chạy mô phỏng để có kết quả mới.

### 4.2. Tab A/B/C

| Nhánh | Vị trí lấy tín hiệu | Cách đọc |
|---|---|---|
| A | Payload thu sau bỏ CP, trước FFT. | Xem dạng sóng thời gian I/Q; đã chịu kênh và nhiễu. Không coi là chòm sao QAM trực tiếp. |
| B | Sau FFT, trước cân bằng. | Xem các điểm thu trên sóng mang, có thể bị xoay pha/co giãn do kênh. |
| C | Sau ước lượng LS từ preamble và cân bằng ZF có điều hòa. | Xem các điểm sau bù kênh; vẫn ở miền tần số. |

Thử các điều khiển:

- **Sau chuẩn hóa / Trước chuẩn hóa:** đổi hệ tọa độ của dữ liệu đang xem. Chuẩn hóa làm công suất trung bình mỗi cửa sổ xấp xỉ 1; không thể suy ra công suất thu tuyệt đối chỉ từ hình sau chuẩn hóa.
- **Cùng giới hạn trục B và C:** giúp so sánh hai biểu đồ trên cùng thang đo.
- **Hiện chòm sao tham chiếu (B & C):** bật/tắt các điểm điều chế lý tưởng để kiểm chứng. Đây là thông tin đối chiếu trong mô phỏng.
- Dùng thao tác zoom và đưa con trỏ lên điểm để đọc tọa độ; dùng chức năng đặt lại trục của biểu đồ khi cần.

Đánh giá bằng BER/EVM/NMSE thực đo. Không kết luận C luôn tốt hơn B ở mọi khung hoặc mọi mức SNR chỉ từ hình vẽ.

### 4.3. Tab Sóng mang

Dùng để liên hệ ký hiệu điều chế với vị trí sóng mang và ký hiệu OFDM:

1. Chọn ký hiệu dữ liệu cần xem.
2. Chọn một ô hoặc sóng mang trên lưới.
3. Đọc giá trị I/Q và nhóm bit tương ứng nếu được hiển thị.
4. Chú ý nhãn để phân biệt preamble với payload và cách đặt trục của lưới.

Với baseline, mỗi ký hiệu payload có 64 giá trị điều chế. IFFT kết hợp các giá trị đó thành 64 mẫu thời gian; không có quan hệ “một sóng mang ứng với riêng một mẫu thời gian”.

### 4.4. Tab Khung thời gian

- Chọn ký hiệu muốn quan sát theo nhãn trên giao diện.
- Xem đầu ra IFFT và đoạn CP được sao chép từ cuối ký hiệu lên đầu.
- Phân biệt preamble, CP và các ký hiệu dữ liệu trong toàn khung.

Khi chưa có tốc độ lấy mẫu, trục thời gian là **chỉ số mẫu**, không tự hiểu là giây. Các cửa sổ A/B/C không chứa CP và preamble.

### 4.5. Tab Kênh

- Xem các đường truyền/tap theo độ trễ.
- Đối chiếu đáp ứng kênh ước lượng LS với kênh thực dùng trong mô phỏng.
- Đọc NMSE và điều kiện CP so với độ trễ cực đại.

Kênh thực chỉ là thông tin kiểm chứng. Bộ thu dùng preamble đã biết để ước lượng kênh; không dùng kênh thật hay nhãn điều chế để tạo nhánh C.

Với 8 tap trễ từ 0 đến 7 mẫu, CP = 16 đủ dài theo giả định đồng bộ lý tưởng của baseline. Không giảm CP dưới độ trễ cực đại khi chưa chủ đích nghiên cứu ISI.

### 4.6. Tab Quét SNR

1. Chọn mô hình kênh.
2. Đặt **Số khung / mức SNR**, ví dụ 5 cho lần thử nhỏ.
3. Nhập **Dải SNR**, ví dụ `0, 10, 20`.
4. Bấm **Chạy quét SNR**.
5. Xem các chỉ số được trình bày và xuất kết quả khi cần.

Số khung mỗi điểm được dùng cho từng điều chế tại mỗi mức SNR. Nếu có ba điều chế, ba mức SNR và 5 khung, tổng là `3 × 3 × 5 = 45` khung cho kênh được chọn.

Nhập toàn bộ giá trị SNR là số hợp lệ, ngăn cách bằng dấu phẩy. Một đường cong ít khung chỉ dùng kiểm tra đường chạy; số khung nhỏ có thể làm kết quả dao động và không đơn điệu.

### 4.7. Tùy chọn nâng cao

Mở khi cần đổi seed, chỉ số khung, số tap, preamble seed, epsilon hoặc cấu hình JSON. Nên lưu bản sao cấu hình trước khi thử nhiều biến thể.

- **Seed:** dùng để tái lập thí nghiệm trong cùng điều kiện chạy.
- **Chỉ số khung:** chọn khung theo cơ chế mô phỏng hiện tại; khi mới học giữ giá trị nhỏ.
- **Hệ số ổn định cân bằng:** tham số số học của ZF có điều hòa.
- **Hệ số ổn định chuẩn hóa:** tránh chia cho 0 khi chuẩn hóa cửa sổ.
- **Nhập/Xuất cấu hình, bản sao đã lưu:** phục vụ lưu và khôi phục cấu hình. Nhập JSON xong cần kiểm tra cấu hình hợp lệ trước khi chạy.

Hai epsilon có vai trò khác nhau. Không thay chúng chỉ để làm chòm sao đẹp hơn.

## 5. Module Kiểm chứng thuật toán

### Cách sử dụng

1. Chọn chạy toàn bộ hoặc chọn một nhóm kiểm thử giải tích.
2. Bấm **Chạy kiểm chứng** hoặc **Chạy nhóm này**.
3. Đợi hoàn tất rồi đọc số bài đạt/lỗi/bỏ qua, thời gian và từng trường hợp.
4. Mở chi tiết khi có lỗi; mở **Thông tin kỹ thuật & Nhật ký kiểm thử** để xem log.
5. Dùng **Xuất kết quả** để tải báo cáo có sẵn.

| Nhóm kiểm thử | Câu hỏi được kiểm tra |
|---|---|
| Điều chế | Ánh xạ/giải ánh xạ có đúng và chòm sao có năng lượng đúng quy ước không? |
| Chuỗi phát–thu, FFT/CP | Khép vòng lý tưởng có khôi phục dữ liệu và đúng chiều dài khung không? |
| Kênh/nhiễu | FIR, AWGN, SNR và thống kê Rayleigh có đúng điều kiện kiểm tra không? |
| Ước lượng/cân bằng | LS và ZF có hoạt động đúng trong các trường hợp kiểm thử không? |
| Dữ liệu | Shape, chuẩn hóa, seed, chia tập và lưu/nạp có nhất quán không? |

Lấy số lượng test từ lần chạy thực tế. **Test đạt không đồng nghĩa CNN đạt accuracy cao**, cũng không bảo đảm mọi tình huống giao diện đều đã được kiểm tra. Lệnh kiểm thử trong web chủ yếu phục vụ lõi OFDM; bộ kiểm thử web được mô tả riêng trong [README](../../Web/README.md).

## 6. Module Tập dữ liệu

### 6.1. Tạo một dataset nhỏ

1. Đặt **Tên bộ dữ liệu**, ví dụ `ofdm_demo_01`.
2. Chọn **Chế độ dải SNR**: Demo, Đầy đủ hoặc Tùy chỉnh.
3. Nhập **Số khung mỗi điều kiện**, ví dụ 5. Chỉ dùng số nguyên dương.
4. Chọn các kênh cần đưa vào dữ liệu.
5. Đọc ước tính tổng khung, chia tập và dung lượng trước khi chạy.
6. Bấm **Tạo dữ liệu**, đợi hoàn tất rồi kiểm tra dataset trong danh sách và trạng thái run ở Lịch sử.

Công thức số khung:

`N = số điều chế × số kênh × số mức SNR × số khung mỗi điều kiện`

Ví dụ: ba điều chế, hai kênh, SNR `0, 10, 20` và 5 khung mỗi điều kiện tạo **90 khung**, không phải 5 khung tổng cộng.

Dung lượng tối thiểu riêng A/B/C là `N × 3 × 2 × L × 4 byte`. Con số này chưa tính metadata, bộ nhớ tạm và các tệp khác; kích thước NPZ nén trên đĩa có thể khác.

### 6.2. Xem và kiểm tra dataset

1. Chọn dataset trong **Danh sách dữ liệu**.
2. Xem phân bố điều chế, kênh, SNR và train/validation/test.
3. Đọc **Báo cáo chất lượng & Phân bố dữ liệu**.
4. Trong **Xem một khung**, nhập chỉ số khung có trong dataset và dùng nút xem bên cạnh.
5. Quan sát dạng sóng A và chòm sao B/C của khung đó.

Các nhánh của cùng một khung phải ở cùng một tập train/validation/test. Với dataset nhỏ, có thể có tập hoặc lớp thiếu mẫu; kiểm tra điều này trước khi dùng cho CNN. Tỷ lệ cấu hình không bảo đảm mọi tập đều có đủ từng lớp nếu số lượng quá ít.

Dataset NPZ hiện lưu A/B/C **sau chuẩn hóa**. Nếu thấy “Không có dữ liệu chẩn đoán”, đó là vì dataset không lưu trace đầy đủ như tín hiệu phát/thu trước chuẩn hóa, lưới phát hay tap kênh. Dùng Phòng thí nghiệm để tạo một lần chạy có trace; không coi đó là tái tạo chính xác khung trong dataset nếu chưa có cơ chế xác nhận.

### 6.3. Nhập dataset có sẵn

1. Chuẩn bị cặp tệp cùng bộ: `ten_dataset.npz` và `ten_dataset_meta.json`.
2. Ở **Kiểm tra dữ liệu có sẵn**, chọn tệp NPZ và tệp metadata đi kèm.
3. Bấm **Tải lên và kiểm tra**.
4. Nếu có lỗi, đọc lý do; không tự thay metadata của dataset khác để vượt kiểm tra.
5. Nếu hợp lệ, chọn dataset vừa đăng ký trong danh sách để xem.

Mục **Tùy chọn nâng cao: Kiểm tra theo đường dẫn máy chủ** dùng cho tệp đã nằm trên máy chạy backend. Đường dẫn trên máy khác không mặc nhiên được backend đọc được.

### 6.4. Tải dữ liệu

Dùng **Tải xuống** hoặc **Xuất kết quả** của dataset. Giữ NPZ và metadata JSON cùng nhau, cùng tên bộ; lưu thêm báo cáo chất lượng khi dùng trong đồ án.

## 7. Module Nhận dạng CNN

### Ba khu vực chức năng chính

1. **Khu vực 1 — Tập dữ liệu .npz & Bảng phân tách Split:**
   - Chọn bộ dữ liệu `.npz`, kiểm tra kích thước mẫu `(2, 128)` và phân tách 3 tập độc lập:
     - **Tập Train (0):** Dùng tính gradient và cập nhật trọng số mạng.
     - **Tập Validation (1):** Đánh giá sau mỗi epoch để chọn checkpoint tối ưu `best.pt` và dừng sớm.
     - **Tập Test (2):** Giữ kín hoàn toàn; chỉ dùng đánh giá độ chính xác tổng quát hóa.
2. **Khu vực 2 — Huấn luyện & Đánh giá CNN trên 3 nhánh A / B / C:**
   - Chọn nhánh tín hiệu: `A` (sau bỏ CP), `B` (sau FFT), `C` (sau cân bằng ZF), hoặc `ALL` (cả 3 nhánh).
   - Thiết lập số epoch, batch size, learning rate, patience dừng sớm và thiết bị tính toán.
   - Bấm **Bắt đầu huấn luyện CNN** để chạy mô hình PyTorch thực tế với thanh tiến trình trực tiếp.
   - Xem kết quả tại 3 tab con: Đường cong học (Loss/Accuracy), So sánh A/B/C & Accuracy vs SNR, và Ma trận nhầm lẫn.
3. **Khu vực 3 — Đối chiếu Hai Luồng Thu (Blind Receiver Demo):**
   - Đặt song song **Bộ thu truyền thống (không có CNN)** và **Bộ thu thông minh (tích hợp CNN phía thu)**.
   - Khảo sát nhận dạng kiểu điều chế từ vector I/Q `(2, 128)`. Đọc xác suất, kết quả đúng/sai và BER; dự đoán đúng điều chế không bảo đảm BER bằng 0 khi còn nhiễu hoặc fading.

Khi xem lượt CNN nhiều seed, dùng **Seed của checkpoint** để chọn đúng kết quả. Nút đánh giá Test chạy mọi checkpoint trong lượt; seed đang chọn điều khiển biểu đồ và mô hình dùng để đối chiếu một khung. Bộ train hiện hỗ trợ Adam và chọn checkpoint bằng validation loss.

Chọn nhánh có checkpoint trước khi đối chiếu. Nếu không nạp được checkpoint, Web báo lỗi. Trong chế độ dataset, BER sau CNN là N/A vì NPZ không lưu bit phát; không tái mô phỏng một khung khác để thay thế. Nhận dạng đúng điều chế không đồng nghĩa bit được khôi phục hoàn toàn.

### Tab Trực quan CNN

Tab này theo dõi một khung A/B/C đi qua ba CNN độc lập; không ghép ba nhánh thành đầu vào 6 kênh.

1. Mở **Nhận dạng CNN → Trực quan CNN**. Chọn mô phỏng hoặc dataset và Frame ID hợp lệ.
2. Khi chưa có checkpoint, chọn **Xem kiến trúc** rồi bấm **Xem kiến trúc và đầu vào**. Chỉ có sơ đồ baseline và tín hiệu thật, không có dự đoán giả.
3. Để suy luận, chuyển sang **Suy luận từ checkpoint thật**, chọn lượt train và seed, bấm **Tính kết quả**. Chọn nút **Nhánh A/B/C** để xem từng mạng trên cùng khung.
4. Dùng **Phát/Tạm dừng**, **Trước/Tiếp**, **Phát lại**, thanh bước hoặc bấm trực tiếp vào lớp. Ở bước Softmax, vùng bên phải hiển thị logits, xác suất và nhãn dự đoán. Phím ←/→ và Space hoạt động khi vùng sơ đồ có tiêu điểm; chế độ giảm chuyển động dùng từng bước.
5. Bản đồ màu lấy mẫu tối đa 8 kênh × 48 vị trí; thống kê và suy luận dùng toàn bộ tensor. Đường nối là luồng dữ liệu, không phải trọng số. Hoạt ảnh phát lại một lượt đã tính, không phải train trực tiếp hoặc phép đo thời gian.
6. Mở **Loss / Accuracy đã lưu** nếu checkpoint có history. Lịch sử đúng theo nhánh/seed và không chạy theo hoạt ảnh. Checkpoint cấu hình ≤ 2 epoch được ghi là chạy thử khi có metadata xác nhận.
7. Dùng **Toàn màn hình** khi trình bày. Nếu trình duyệt chặn Fullscreen API, ứng dụng chuyển sang chế độ trình chiếu phủ cửa sổ; nhấn Esc hoặc nút thoát để quay lại. Thay nguồn/khung/mô hình/seed sẽ bỏ kết quả cũ và cần tính lại. Nhánh thiếu checkpoint hiện rõ lỗi, không dùng nhãn thật làm dự đoán thay thế.

Xác suất của một khung không phải accuracy của mô hình. Tab này không tính BER và không tự huấn luyện; cần thí nghiệm đủ dữ liệu trước khi kết luận về chất lượng CNN.

## 8. Module Lịch sử & Đối chiếu

### Xem một lần chạy

1. Dùng bộ lọc **Loại thí nghiệm**, **Trạng thái**, **Kênh truyền** hoặc tìm kiếm theo tiêu đề.
2. Chọn một bản ghi trong danh sách.
3. Đọc **Chi tiết lần chạy**: chỉ số, cấu hình thực nghiệm và danh sách tệp.
4. Mở **Thông tin kỹ thuật** khi cần xem log, mã run, môi trường hoặc JSON đầy đủ.

### So sánh 2–4 lần chạy

1. Đánh dấu các bản ghi cần so sánh, tối thiểu 2 và tối đa 4.
2. Bấm **So sánh ... lần chạy đã chọn**.
3. Đọc bảng khác biệt cấu hình trước khi so sánh chỉ số.
4. Chú ý khác biệt điều chế, kênh, SNR, seed, số khung, dataset hoặc split.
5. Dùng **Đóng bảng so sánh** để quay lại xem danh sách khi cần.

Để khảo sát một yếu tố, chỉ thay yếu tố đó giữa các lần chạy. Ví dụ so sánh 16QAM/Rayleigh ở 10 dB và 20 dB, giữ các tham số khác tương đương. Một cặp khung đơn chỉ là ví dụ quan sát; dùng quét nhiều khung để đánh giá thống kê.

Các trạng thái cần đọc đúng:

| Trạng thái | Ý nghĩa |
|---|---|
| Đang chờ / Đang chạy | Chưa có kết quả cuối cùng. |
| Hoàn tất | Tác vụ đã thực thi xong; vẫn cần đọc chỉ số và cấu hình. |
| Thất bại / Lỗi | Đọc chi tiết lỗi; không coi tệp dở dang là kết quả hoàn chỉnh. |
| Đã hủy | Tác vụ không hoàn tất theo quy trình bình thường. |
| Bị gián đoạn | Tác vụ mất tiến trình hoặc bị ngắt, ví dụ backend khởi động lại. |

## 9. Đọc chỉ số và xuất kết quả

| Chỉ số/khái niệm | Cách hiểu |
|---|---|
| SNR danh định | Mức tín hiệu/nhiễu cấu hình theo quy ước công suất của mô phỏng, đơn vị dB. |
| SNR đo được | Giá trị đo từ hiện thực tín hiệu/nhiễu; có thể khác giá trị danh định, nhất là với fading. |
| BER | Số bit giải sai chia tổng bit so sánh. Ví dụ 2/100 = 0,02 = 2%. |
| EVM | Sai lệch tương đối của ký hiệu thu so với ký hiệu phát; thường hiển thị theo %. |
| NMSE | Sai số ước lượng kênh so với kênh thật trong mô phỏng; nhỏ hơn nghĩa là ước lượng gần hơn trong cùng phép so sánh. |
| Seed | Tham số khởi tạo bộ sinh ngẫu nhiên; cần lưu cùng cấu hình và phiên bản mã để tái lập. |
| Preamble | Ký hiệu đã biết để hỗ trợ ước lượng kênh; không phải payload đưa vào cửa sổ phân loại. |

BER, EVM và NMSE là chỉ số bộ thu/lớp vật lý. Accuracy và F1 là chỉ số phân loại CNN, chỉ có ý nghĩa khi đã có mô hình và đánh giá thật.

Nhấn **Xuất biểu đồ**, **Xuất kết quả** hoặc **Tải xuống** tại vùng đang xem. Các lựa chọn phụ thuộc loại tác vụ và tệp thực tế đã tạo:

- **PNG:** đưa vào báo cáo hoặc slide.
- **SVG:** hình vector, phù hợp phóng to và biên tập.
- **CSV:** bảng số liệu cho Excel hoặc công cụ phân tích.
- **JSON:** cấu hình, metadata hoặc chỉ số có cấu trúc.
- **NPZ:** mảng dữ liệu/trace phục vụ xử lý bằng Python, tùy loại lần chạy.
- **XML:** báo cáo kiểm thử khi có.

Khi dùng kết quả trong đồ án, lưu kèm cấu hình, mã run/dataset, seed, số khung/bit và định nghĩa chỉ số. Dữ liệu runtime mặc định nằm trong `outputs/web/`; không xóa thư mục này nếu còn cần lịch sử và tệp kết quả.

## 10. Bài thực hành đầu tiên

1. **Tổng quan:** xác nhận baseline FFT 64, CP 16, hai ký hiệu dữ liệu, khung 240 mẫu và L = 128.
2. **Bộ kiểm thử:** chạy toàn bộ; đọc kết quả thật và lỗi nếu có.
3. **Phòng thí nghiệm:** chạy 16QAM/Rayleigh tại 15 dB, seed 2026.
4. **A/B/C:** xem trước/sau chuẩn hóa; bật cùng giới hạn trục B/C; đọc BER, EVM và NMSE.
5. **Sóng mang, Khung thời gian, Kênh:** chọn một ký hiệu/sóng mang để liên hệ dữ liệu phát, IFFT, CP và ảnh hưởng kênh.
6. **Quét SNR:** chọn `0, 10, 20`, 5 khung mỗi điểm cho lần chạy nhỏ.
7. **Dữ liệu:** tạo dataset tên `ofdm_demo_01`, chế độ Demo, 5 khung mỗi điều kiện, hai kênh. Với ba điều chế và ba mức SNR sẽ có 90 khung.
8. **Dữ liệu:** xem phân bố/split, mở một khung, tải NPZ và metadata.
9. **Lịch sử:** chọn hai lần mô phỏng cùng loại để xem khác biệt cấu hình và chỉ số.
10. **CNN:** chọn bộ `cnn_smoke_216_v1` có đủ train/validation/test, huấn luyện thử 2 epoch và đánh giá checkpoint trên tập test. Chọn một lượt chạy mới; không dùng accuracy của bộ smoke làm kết quả chính thức. Đối chiếu các biểu đồ và mã dataset của lượt đã lưu.

## 11. Xử lý tình huống thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Web không kết nối máy chủ | Kiểm tra cửa sổ backend, đúng cổng và thông báo lỗi. Kiểm tra trực tiếp `/api/capabilities` nếu cần xác nhận API hoạt động. |
| Đổi tham số nhưng biểu đồ chưa đổi | Bấm Chạy mô phỏng; biểu đồ cũ không tự biến thành kết quả của cấu hình mới. |
| Dataset không có raw/lưới phát/tap | Đây là giới hạn của dataset NPZ hiện tại; dùng Phòng thí nghiệm cho các quan sát chẩn đoán. |
| Tập test/validation không có mẫu | Xem số lượng và tỷ lệ chia; tăng dữ liệu ở lần sinh tiếp theo, kiểm tra lại phân bố. |
| Nút huấn luyện/đánh giá CNN bị khóa | Kiểm tra dataset được chọn, số mẫu các split, cấu hình học, phụ thuộc PyTorch và checkpoint phù hợp với lượt đánh giá. |
| Chạy lâu | Xem số khung và số tổ hợp; bắt đầu bằng tập nhỏ. Theo dõi trạng thái và nhật ký tác vụ; hủy huấn luyện có thể cần chờ epoch hiện tại kết thúc. |
| Muốn đọc lỗi chi tiết | Mở lần chạy trong Lịch sử và phần Thông tin kỹ thuật/nhật ký tương ứng. |

### Đọc kết quả và tìm dữ liệu

- Dataset phải giữ cặp `.npz` và `_meta.json` cạnh nhau; không sửa metadata của bộ đã huấn luyện rồi xem đó là cùng một bộ dữ liệu.
- Chọn bộ cụ thể trong [danh mục dữ liệu](../../data/README.md). Bộ demo 90 khung không có test; bộ smoke chỉ phục vụ kiểm tra quy trình.
- Đọc kết quả từ đúng lần chạy, nhánh, seed và split. Accuracy CNN và BER sau giải điều chế là hai chỉ số khác nhau.
- Các [review lịch sử](../reviews/ofdm_cnn_code_ui_review.md) phản ánh thời điểm viết; không mặc định mọi lỗi ghi trong review vẫn còn ở bản hiện tại.
