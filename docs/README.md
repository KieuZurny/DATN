# Tài liệu đề tài

| Cần tìm | Vị trí |
|---|---|
| Cài đặt, chạy thử và cấu trúc chung | [README dự án](../README.md) |
| Cây thư mục có thứ tự trong VS Code | [Workspace](../OFDM_CNN_Lab.code-workspace), [cách mở](../README.md#xem-cây-thư-mục-trong-vs-code) |
| Sử dụng sáu module web | [Hướng dẫn sử dụng](usage/HUONG_DAN_SU_DUNG.md) |
| Chạy backend/frontend | [Web README](../Web/README.md) |
| Huấn luyện và đánh giá CNN | [CNN README](../Cnn/README.md) |
| Chọn bộ dữ liệu | [Danh mục dữ liệu](../data/README.md) |
| Sao lưu, khôi phục và đề xuất dọn file | [Sao lưu và dọn dẹp](usage/SAO_LUU_VA_DON_DEP.md) |
| Thay đổi cấu trúc ngày 15/11/2026 | [Báo cáo migration](reviews/structure_migration_20261115.md) |
| Hiểu cấu hình OFDM | [Giải thích baseline](../ofdm/configs/ofdm_baseline.md) |
| Nguồn nghiên cứu | [Nguồn tham khảo](../references/README.md), [nguồn CNN](../references/cnn_sources.md) |

`specifications/` giữ prompt và đặc tả thiết kế cũ. `reviews/` giữ báo cáo rà soát tại thời điểm viết. Không dùng nguyên prompt cũ để triển khai lại bản hiện tại. Khi cần sửa chức năng, dùng README hiện hành và mã nguồn làm căn cứ; review cũ không mặc định là danh sách lỗi còn tồn tại.

`thesis/originals/` chứa các bản Word hiện có. `archive/` giữ gói tài liệu ZIP để đối chiếu. Những bản trích hoặc bản chỉnh sửa nhắc trong review cũ có thể không còn trong cây hiện tại.

Mã nguồn hiện tại nằm trực tiếp ở `ofdm/`, cấu hình OFDM ở `ofdm/configs/`. Tài liệu lưu trữ có thể còn ghi `src/ofdm/` hoặc `configs/` theo cấu trúc tại thời điểm viết; khi thực thi, dùng đường dẫn trong README hiện hành.
