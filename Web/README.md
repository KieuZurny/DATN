# OFDM & CNN Lab — Web

Web dùng FastAPI và React, gọi mã Python trong `ofdm/` và `Cnn/`. Dataset ở `data/`; kết quả CNN ở `outputs/cnn/`; database và artifact Web ở `outputs/web/`.

## Chuẩn bị lần đầu

Làm theo [cài đặt tại README gốc](../README.md#cài-đặt-lần-đầu). Các lệnh dưới đây chạy trong **thư mục gốc `Code/`**, không phải `Web/` hoặc `ofdm/`.

## Chạy hằng ngày — cổng 8000

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Web\scripts\start-backend.ps1
```

Mở **http://127.0.0.1:8000/**. Giữ terminal chạy; nhấn `Ctrl+C` để dừng. Script tự chọn `.venv/Scripts/python.exe` nếu môi trường tồn tại, không yêu cầu kích hoạt thủ công.

Nếu cổng 8000 đã có server của dự án, dùng server đó; không mở thêm một bản cùng cổng.

## Khi sửa giao diện

| Địa chỉ | Cách cập nhật |
|---|---|
| `http://127.0.0.1:8000/` | Phục vụ bản đã build; sửa frontend xong phải build lại |
| `http://127.0.0.1:5173/` | Vite tự cập nhật khi lưu file; backend 8000 vẫn cần chạy |

Để build lại, mở **terminal thứ hai** ở gốc `Code/`:

```powershell
npm.cmd --prefix .\Web\frontend run build
```

Đợi build thành công rồi tải lại trình duyệt bằng **Ctrl+Shift+R**. Nếu backend được khởi động trước khi có `frontend/dist`, khởi động lại backend sau lần build đầu tiên.

Để dùng chế độ phát triển, giữ backend chạy và mở thêm terminal:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Web\scripts\start-frontend.ps1
```

Sau đó dùng cổng **5173**. Vite chuyển tiếp các yêu cầu `/api` tới backend 8000.

## Không thấy .venv hoặc PowerShell chặn script

Workspace ẩn `.venv`, `node_modules` và cache để Explorer gọn hơn; file vẫn ở trên đĩa. Terminal không hiện `(.venv)` chưa có nghĩa là mất môi trường. Các lệnh gọi trực tiếp `.venv/Scripts/python.exe` và script khởi động vẫn dùng được môi trường đó.

Nếu muốn kích hoạt thủ công, chạy trong **chính terminal đang dùng**:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
.\.venv\Scripts\Activate.ps1
```

Quyền chạy script này chỉ áp dụng cho phiên PowerShell hiện tại. Nếu `.venv/Scripts/python.exe` thực sự không tồn tại, tạo lại theo [hướng dẫn cài đặt](../README.md#cài-đặt-lần-đầu).

## Dùng các module

Xem [hướng dẫn sáu module](../docs/usage/HUONG_DAN_SU_DUNG.md), [danh mục dataset](../data/README.md) và [huấn luyện/đánh giá CNN](../Cnn/README.md).

Trước khi dùng kết quả nghiên cứu, đọc đúng dataset, nhánh, seed và split. Checkpoint được chọn bằng validation; bộ không có test không dùng báo test accuracy. Các lượt smoke chỉ kiểm tra quy trình.

Khi xem hoặc đối chiếu CNN, chọn đúng lượt chạy, seed checkpoint và nhánh. Bộ train Web hiện dùng **Adam** và lưu checkpoint theo **validation loss thấp nhất**; cấu hình khác bị từ chối thay vì âm thầm bỏ qua.

Đối chiếu khung mô phỏng tính BER từ tín hiệu C trước chuẩn hóa và bit phát của chính khung đó. Dataset NPZ không lưu bit phát nên BER sau CNN hiển thị N/A; BER tham chiếu, nếu có, lấy từ metadata. Thiếu checkpoint của nhánh được chọn sẽ báo lỗi, không tạo dự đoán thay thế. Với các điều chế cho chuỗi bit khác độ dài, BER cũng hiển thị N/A.

Tab **Nhận dạng CNN → Trực quan CNN** cho xem đầu vào A/B/C, các lớp CNN và xác suất theo checkpoint thật. Chế độ kiến trúc không cần checkpoint; chế độ suy luận cần lượt train và seed. Có phát/tạm dừng/từng bước, xem kích hoạt, lịch sử học và toàn màn hình. Đây là phát lại forward đã tính; không train trực tiếp và không tính BER. Hướng dẫn thao tác nằm trong [hướng dẫn sáu module](../docs/usage/HUONG_DAN_SU_DUNG.md#tab-trực-quan-cnn).

API `POST /api/cnn/activation-trace` nhận chế độ, nguồn, khung, lượt train, seed, nhánh. Kích hoạt trả về có giới hạn để hiển thị; phép suy luận vẫn chạy trên toàn bộ đầu vào. Xem schema tại `/docs`.

## Kiểm thử và API

Chạy toàn bộ OFDM, CNN và Web backend trong vùng dữ liệu kiểm thử riêng:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Web\scripts\run-tests.ps1
```

Schema API hiện hành: **http://127.0.0.1:8000/docs**. Kiểm tra kết nối bằng `/api/capabilities`. Các nhóm chính là `/api/config`, `/api/jobs`, `/api/datasets`, `/api/runs`, `/api/cnn` và `/api/artifacts`.

`OFDM_WEB_RUNS_DIR` dùng runtime riêng cho kiểm thử; không đặt nó thành kho thực nghiệm khi chạy test. Xem [nơi lưu kết quả](../outputs/README.md) và [sao lưu/dọn file](../docs/usage/SAO_LUU_VA_DON_DEP.md) trước khi chuyển hoặc xóa dữ liệu.
