> Tài liệu lưu trữ theo thời điểm viết. Không dùng nguyên nội dung này để triển khai lại bản hiện tại hoặc kết luận lỗi vẫn còn. Đường dẫn, lệnh chạy và phạm vi chức năng hiện hành xem [README dự án](../../README.md).

# Kết quả tối ưu và kiểm thử OFDM/CNN/Web

Ngày thực hiện: 12/11/2026.

Đã triển khai các tối ưu trong mã nguồn hiện tại và kiểm tra cả luồng dòng lệnh lẫn giao diện Web. Bộ kiểm thử chung đạt **174/174**. Dữ liệu, checkpoint và kết quả đã có được giữ nguyên.

## Các thay đổi đã thực hiện

| Phần | Thay đổi | Kết quả trực tiếp |
| --- | --- | --- |
| CNN | Nạp và kiểm tra bundle dữ liệu một lần, dùng lại cho các nhánh và seed trong cùng lần chạy | Cấu hình huấn luyện 3 seed × 3 nhánh giảm từ 10 lần nạp bundle xuống 1 lần |
| Đánh giá CNN | Dùng chung bundle giữa các checkpoint của cùng lần đánh giá | Giảm giải nén NPZ lặp lại; vẫn kiểm tra danh tính dữ liệu và cấu hình chuẩn hóa với checkpoint |
| Web backend | Adapter dùng lại bundle; trình xem frame có bộ nhớ đệm LRU, tối đa 2 bundle và 128 MiB | Các yêu cầu xem frame liên tiếp không phải giải nén lại cùng dữ liệu; cache hết hiệu lực khi NPZ hoặc metadata JSON thay đổi |
| Web frontend | Chỉ tải trang phụ và thư viện biểu đồ khi cần | JavaScript tải ban đầu giảm từ 5.012.270 xuống 194.147 byte, tương đương 96,13% |
| Khôi phục lịch sử trên Web | Chọn lần chạy phù hợp trước khi gọi API, giới hạn yêu cầu và tránh ghi đè kết quả mới | Giảm yêu cầu dư khi mở giao diện, giữ đúng trạng thái lần chạy |
| Mã không dùng | Bỏ import, khai báo TypeScript, hai adapter placeholder và nhánh xử lý cũ không còn chạy | Giữ lại các file và giao tiếp đang được sử dụng |
| Cài đặt và kiểm thử | Thêm `requirements-all.txt`, cập nhật README và bộ chạy kiểm thử chung | Một lệnh kiểm tra cả OFDM, CNN và Web backend; đầu ra kiểm thử nằm riêng trong `.tmp` |

Cache backend có kiểm thử cho thay đổi metadata, yêu cầu đồng thời, giới hạn bộ nhớ và tránh sửa dữ liệu cache qua response. Dataset vượt giới hạn được đọc bình thường, không đưa vào cache.

Plotly vẫn có chunk khoảng 4,68 MB và được tải khi cần biểu đồ. Mức giảm 96,13% tính riêng JavaScript tải lúc mở trang; không phải mức giảm tổng dung lượng toàn bộ ứng dụng.

## Kiểm tra đã hoàn thành

| Kiểm tra | Kết quả |
| --- | --- |
| Bộ kiểm thử chung qua `Web/scripts/run-tests.ps1` | **174 passed**, gồm 61 OFDM, 90 CNN và 23 Web backend |
| Kiểm chứng vật lý qua `python -m ofdm validate` | Cả 6 nhóm kiểm chứng đạt |
| Luồng dòng lệnh thực tế | Sinh dữ liệu → kiểm tra dữ liệu → huấn luyện → đánh giá; cả 4 bước trả mã 0 |
| Dữ liệu chạy thử | 360 mẫu mỗi nhánh A/B/C, kích thước `(360, 2, 128)`, chia train/validation/test là 252/54/54 |
| Đầu ra CNN chạy thử | Cả 3 nhánh lưu được checkpoint và sinh 54 dự đoán test mỗi nhánh |
| TypeScript và Vite | Build thành công; bật kiểm tra khai báo và tham số chưa dùng |
| Trình duyệt Chrome thực tế | Điều hướng các trang và tab CNN, hiển thị 3 biểu đồ OFDM, tải PNG/SVG thành công; không ghi nhận lỗi JavaScript hoặc HTTP ngoài dự kiến |
| Tương thích thư viện | `pip check`: không có phụ thuộc bị hỏng |
| Bảo toàn đầu ra đã có | SHA-256 của **193 file** không thay đổi, không thiếu file |

Các kiểm thử bổ sung kiểm tra số lần nạp dữ liệu, dữ liệu giữa các nhánh/split, hủy huấn luyện, khởi tạo trọng số và kiểm tra checkpoint. Không chỉ kiểm tra việc chạy được hàm.

Lần huấn luyện chạy thử dùng cấu hình nhỏ và CPU nhằm kiểm tra toàn bộ đường đi của dữ liệu và đầu ra. Kết quả này không dùng để kết luận về độ chính xác phân loại hoặc thay thế thí nghiệm đầy đủ của đề tài. Chưa đo thời gian tăng tốc trên dataset lớn; kết quả chắc chắn ở đây là giảm số lần nạp dữ liệu.

## Những phần được giữ nguyên

- Thuật toán OFDM và ý nghĩa dữ liệu các nhánh A/B/C.
- Kiến trúc CNN hiện có: 2 lớp Conv1D, 50.499 tham số học được; cấu hình mặc định, seed và cách chia dữ liệu.
- Cơ chế kiểm tra dữ liệu đầu vào, checkpoint và chuẩn hóa.
- Dữ liệu, checkpoint, kết quả huấn luyện/đánh giá và cơ sở dữ liệu đã có. Các lần kiểm thử dùng thư mục chạy riêng.
- Môi trường `.venv`, `node_modules` và mã nguồn tham khảo.

## Cách kiểm tra lại

Mở PowerShell tại thư mục gốc dự án:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Web\scripts\run-tests.ps1
```

Thêm `-Detailed` nếu cần hiển thị từng kiểm thử. Script chọn môi trường Python của dự án, chạy cả ba nhóm, trả mã thoát của pytest và khôi phục biến môi trường sau khi chạy.

Nếu cài trên máy hoặc môi trường mới:

```powershell
python -m pip install -r requirements-all.txt
```

Không cần cài lại thư viện trong môi trường hiện tại vì bộ kiểm thử và `pip check` đã đạt.

## Bản sao và bằng chứng

Tất cả đường dẫn dưới đây tính từ thư mục gốc dự án:

- Bản sao mã nguồn trước khi sửa: `.tmp/optimization-20261112/backups/`.
- Kết quả build: `.tmp/optimization-20261112/frontend_build_report.json`.
- Kết quả luồng dòng lệnh: `.tmp/optimization-20261112/latest_smoke_report.json`.
- Kết quả trình duyệt và ảnh chụp: `.tmp/optimization-20261112/browser-smoke/`.
- Danh sách băm gốc: `.tmp/optimization-20261112/protected_artifacts_before.json`.
- Đối chiếu bảo toàn: `.tmp/optimization-20261112/protected_artifacts_after.json`.

Báo cáo `Ra_soat_va_de_xuat_toi_uu_code.md` và CSV đi kèm là ảnh chụp hiện trạng trước khi tối ưu ngày 11/11/2026. Các ứng viên trong đó không còn là danh sách việc chưa làm. Báo cáo này ghi nhận phần triển khai đã hoàn thành ngày 12/11/2026.
