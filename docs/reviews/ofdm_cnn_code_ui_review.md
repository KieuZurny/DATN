> Tài liệu lưu trữ theo thời điểm viết. Không dùng nguyên nội dung này để triển khai lại bản hiện tại hoặc kết luận lỗi vẫn còn. Đường dẫn, lệnh chạy và phạm vi chức năng hiện hành xem [README dự án](../../README.md).

# Đánh giá logic và giao diện OFDM & CNN Lab

Ngày đánh giá: 10/11/2026. Phạm vi: mã hiện tại trong `Web/`, các kiểm thử OFDM và backend, API HTTP thật và giao diện production build trên Chrome headless. Báo cáo này không sửa mã ứng dụng.

## Kết quả tổng quát

Các luồng cơ bản đã chạy được với dữ liệu thật. Giao diện đã cải thiện đáng kể sau đợt tinh giản: phần nâng cao/JSON được thu gọn, mô tả A/B/C đúng hơn, A được trình bày theo miền thời gian và B/C có chòm sao riêng. Tuy nhiên, quản lý trạng thái và nguồn gốc thí nghiệm vẫn có lỗi có thể khiến người dùng đọc nhầm kết quả hoặc nhận thông báo thành công sai.

Ưu tiên sửa các lỗi P1 trước khi dùng web làm công cụ thực nghiệm chính thức. P2 là các lỗi tiếp theo liên quan hàng đợi và khả năng tái lập.

## 1. P1 — Tạo dataset thất bại nhưng giao diện báo thành công

- Vị trí: `Web/frontend/src/pages/DatasetPage.tsx:151`, `:169`; `Web/frontend/src/api/client.ts:99`.
- Tái hiện trên trình duyệt: vào Dữ liệu, nhập số khung mỗi điều kiện bằng 0, bấm Tạo dữ liệu.
- Thực tế: backend ghi run `failed`, lỗi `num_frames_per_condition must be a positive integer, got 0`; giao diện lại hiện “Đã tạo bộ dữ liệu thành công ( khung).”
- Nguyên nhân: `createJob` chỉ kiểm tra HTTP status, không kiểm tra trạng thái job/run. API có thể trả HTTP 200 với job thất bại. Trang Dữ liệu luôn đặt thông báo thành công sau khi request trả về. Phần ước lượng còn tự đổi 0 thành 1, nên không cảnh báo đúng giá trị chuẩn bị gửi.
- Sửa: kiểm tra số nguyên dương ở form và backend trước khi khởi chạy; xử lý `failed/cancelled/interrupted` theo trạng thái tác vụ; chỉ báo thành công khi run thực sự `succeeded`. Giữ số khung ước lượng và số gửi đi nhất quán.

[Ảnh minh chứng](../../.tmp/ofdm-web-review-20261110/dataset-zero-result.png)

## 2. P1 — Lựa chọn hiển thị khác tham số gửi đi sau khi nhập cấu hình

- Vị trí: `Web/frontend/src/pages/OfdmLabPage.tsx:57`, `:93`, `:299`.
- Tái hiện: nhập JSON hợp lệ chỉ có `modulations=["QPSK"]` và `channel_types=["awgn"]`, rồi chạy mô phỏng.
- Thực tế: dropdown hiển thị QPSK và AWGN nhưng request vẫn dùng giá trị state cũ 16QAM/Rayleigh. Backend ghi thất bại: “Kiểu điều chế '16QAM' không nằm trong config.modulations (['QPSK']).” Giao diện không hiện banner lỗi tương ứng.
- Nguyên nhân: effect cập nhật cấu hình không đồng bộ `modType`, `channelType` và `sweepChannel` với danh sách lựa chọn mới. Giá trị state có thể không còn trong các option mà trình duyệt đang hiển thị. Xử lý job thất bại cũng gặp vấn đề ở mục 1.
- Sửa: khi cấu hình thay đổi, giữ lựa chọn hiện tại nếu còn hợp lệ, nếu không thì chọn giá trị hợp lệ đầu tiên. Xác thực lựa chọn ngay trước request. Áp dụng cùng nguyên tắc với `selectedChannels` ở trang Dữ liệu.

[Ảnh sau khi chạy cấu hình bị lệch](../../.tmp/ofdm-web-review-20261110/restricted-config-result.png)

## 3. P1 — Tải lại trang khôi phục lần chạy cũ thay vì mới nhất

- Vị trí: `Web/frontend/src/App.tsx:112`; thứ tự dữ liệu tại `Web/backend/repositories/db.py:372`.
- Tái hiện: có hai run thành công, run mới QPSK/AWGN 30 dB và run cũ 16QAM/Rayleigh 15 dB. Tải lại trang rồi mở Phòng thí nghiệm.
- Thực tế: API trả run 30 dB trước, nhưng giao diện hiển thị kết quả 16QAM/15 dB của run cũ.
- Nguyên nhân: effect giữ giá trị state ban đầu là null trong suốt vòng lặp. Mỗi bản ghi cùng loại đều vượt qua điều kiện `!latestSingleFrameRun`, rồi ghi đè kết quả của bản ghi trước. Danh sách sắp xếp mới → cũ nên bản ghi cũ thắng.
- Sửa: chọn bản ghi đầu tiên phù hợp cho mỗi loại bằng biến cục bộ hoặc `find()`, rồi tải một lần. Đồng bộ nhãn cấu hình kết quả và giữ cảnh báo nếu form đang khác kết quả đã khôi phục.

[Ảnh kết quả cũ được khôi phục](../../.tmp/ofdm-web-review-20261110/restored-old-run.png)

## 4. P2 — Chế độ sync bỏ qua giới hạn worker; giao diện chưa dùng đầy đủ cơ chế job nền

- Vị trí: `Web/backend/workers/job_manager.py:191`; ví dụ phía frontend tại `Web/frontend/src/pages/DatasetPage.tsx:161` và `OfdmLabPage.tsx:308`.
- Backend tạo executor có `max_workers=1`, nhưng `sync=True` gọi worker trực tiếp trên thread xử lý request. Chỉ `sync=False` mới vào executor.
- Phép thử cô lập dùng hai caller và worker giả lập ngắn để đếm mức đồng thời: ghi nhận 2 worker đang hoạt động dù cấu hình giới hạn là 1. Phép thử này kiểm tra điều phối, không thay đổi hay giả lập kết quả OFDM trên ứng dụng.
- Frontend hiện gửi `sync=True` cho các thao tác chính, giữ request cho đến khi xong. Các trang chưa gọi API theo dõi/hủy đã có trong client, nên chưa có luồng tiến độ và khôi phục job đang chạy hoàn chỉnh.
- Sửa: đưa mọi tác vụ nặng vào cùng hàng đợi có giới hạn; trả job ID sớm; dùng polling/SSE và nút hủy; khôi phục việc theo dõi sau reload. Nếu giữ sync cho kiểm thử, nó cũng cần chờ kết quả qua executor thay vì chạy ngoài giới hạn.

## 5. P2 — Quét lại dataset làm mất liên kết run và đổi thời điểm đăng ký

- Vị trí: `Web/backend/services/dataset_service.py:339`, `:371`, `:393`; ghi DB tại `Web/backend/repositories/db.py:519`.
- Discovery gọi import/validate lại mọi file tìm được, kể cả file đã đăng ký. Hàm import dùng lại dataset ID nhưng ghi `run_id=None` và `created_at=now` khi discovery không truyền run.
- Tái hiện trong dữ liệu review riêng: một dataset có run nguồn `run_066e74403f`; sau discovery, `run_id` trở thành null và thời điểm đăng ký đổi.
- Ảnh hưởng: mất nguồn gốc sinh dữ liệu, danh sách có thể thay đổi thứ tự dù dữ liệu không đổi; đọc capabilities/datasets còn tải, kiểm tra và hash lại tập dữ liệu.
- Sửa: discovery cần bỏ qua file không đổi; cập nhật có chủ đích các trường được phép và bảo toàn run nguồn, tên đã đặt, thời điểm tạo. Có thể cache theo đường dẫn/size/mtime, sau đó dùng hash khi cần xác minh thay đổi.

## 6. P2 — seed_override=0 bị ghi sai trong metadata lần chạy

- Vị trí: `Web/backend/workers/job_manager.py:161`; seed thực dùng tại `Web/backend/adapters/ofdm_adapter.py:316`.
- Tái hiện qua HTTP thật: `seed_override=0` chạy thành công, summary ghi `seed_used=0`, nhưng bản ghi run lại ghi `seed=2026`.
- Nguyên nhân: dùng toán tử `or`, khiến số 0 hợp lệ bị coi là thiếu.
- Sửa: phân biệt rõ `None` với 0 và lấy metadata từ cấu hình/seed thực tế. Thêm kiểm tra hồi quy cho seed bằng 0.

## Nhận xét giao diện

### Các điểm đã tốt hơn

- Tham số chính và nút Chạy mô phỏng dễ tìm; phần nâng cao mặc định thu gọn.
- Không còn đặt các khối Python/manifest JSON lớn làm nội dung chính của trang CNN.
- A/B/C có tên miền tín hiệu rõ hơn; A là waveform, B/C là chòm sao, màu các nhánh nhất quán.
- Cấu hình dẫn xuất như độ dài cửa sổ và số mẫu đã được trình bày gọn, chỉ đọc.
- Trang CNN phản ánh đúng việc chưa có runner và chưa có checkpoint; không hiển thị accuracy giả.
- Không phát hiện tràn ngang toàn trang trong 5 màn đã chụp ở 1440px và 1024px.

### Những phần nên chỉnh tiếp

1. Ở 1024px, toàn bộ form chuyển thành một khối cao nằm trước biểu đồ. Người dùng phải cuộn khá xa mới thấy kết quả. Nên có thanh tham số gọn hoặc thu gọn cấu hình sau khi chạy, vẫn giữ nút sửa rõ ràng.
2. Trang Tổng quan còn nhiều đoạn mô tả A/B/C và các bảng trạng thái cùng lúc. Giữ giải thích ngắn ở đây, chuyển diễn giải dài sang trợ giúp, đưa lần chạy gần nhất và kết quả lên dễ thấy hơn.
3. Trang CNN còn đưa thông điệp backend dài ra trực tiếp, gồm tên `TrainerAdapter`, `ModelManifest`, đường dẫn tài liệu và chuỗi phân bố lớp dạng dictionary. Dùng nhãn ngắn và bảng/badge cho phân bố lớp, chuyển các tên nội bộ sang phần kỹ thuật.
4. Hai biểu đồ B/C nên căn đều tiêu đề, dòng công suất và vùng vẽ để so sánh dễ hơn. Hiện tiêu đề nhánh C có thể xuống dòng và làm vùng vẽ lệch nhau.
5. Trạng thái đang chạy, thất bại, hủy và kết quả cũ cần có component trình bày nhất quán. Ưu tiên sửa tính đúng của thông báo trước khi thêm hiệu ứng hoặc trang trí.

[Tổng quan 1440px](../../.tmp/ofdm-web-review-20261110/overview-1440.png) · [Phòng thí nghiệm 1440px](../../.tmp/ofdm-web-review-20261110/lab-1440.png) · [Phòng thí nghiệm 1024px](../../.tmp/ofdm-web-review-20261110/lab-1024.png) · [CNN 1440px](../../.tmp/ofdm-web-review-20261110/cnn-1440.png)

## Xác minh đã thực hiện

- Pytest hiện có: **70 passed in 8.39s**; gồm bộ OFDM và backend. Dữ liệu tạm tách khỏi `outputs/web` đang dùng.
- Frontend production build: thành công. Bundle JavaScript chính khoảng **4.96 MB**, gzip **1.50 MB**; Vite có cảnh báo chunk lớn. Đây là cơ hội tối ưu tải trang, không phải lỗi build.
- HTTP thật trên localhost:18080 với SQLite/artifacts riêng: mô phỏng một khung thành công, quét 2 điểm SNR với 1 khung/điểm thành công, sinh dataset 3 khung thành công.
- Chrome headless: chụp 5 màn Tổng quan/Phòng thí nghiệm/Dữ liệu/CNN/Lịch sử ở hai chiều rộng 1440 và 1024px. Không ghi nhận uncaught JavaScript exception trong các lần kiểm tra này.
- Tái hiện riêng ba lỗi giao diện ở mục 1–3 và các probe seed/hàng đợi/discovery ở mục 4–6. Test đạt không phủ hết các trường hợp này.
- Lưu ý phạm vi: test backend hiện dùng client gọi trực tiếp route handler, nên chưa thay thế bộ kiểm tra ASGI/HTTP/lifespan đầy đủ. Đánh giá này không phải chứng nhận toàn bộ chức năng, hiệu năng hay khả năng tổng quát hóa CNN.

Minh chứng thô ở `.tmp/ofdm-web-review-20261110/`: `pytest-results.xml`, `http-results.json`, `logic-results.json`, `browser-results.json`, `interaction-results.json`, script tái hiện và ảnh chụp. Máy chủ review chỉ dùng dữ liệu tạm; không chỉnh sửa các tệp mã nguồn ứng dụng trong đợt đánh giá này.
