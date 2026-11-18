# OFDM & CNN Lab

Đồ án mô phỏng OFDM băng gốc và nhận dạng QPSK/16QAM/64QAM bằng CNN. CLI và Web dùng chung mã Python, dataset và kết quả thực nghiệm.

## Cấu trúc và tài liệu

| Vị trí | Vai trò |
|---|---|
| `ofdm/`, `ofdm/configs/` | Mã DSP và cấu hình OFDM |
| `Cnn/`, `Cnn/configs/` | Mã CNN, cấu hình học và kiểm thử |
| `Web/` | Backend, frontend và script chạy |
| `Test/` | Kiểm thử OFDM |
| [data/](data/README.md) | Dataset dùng chung; giữ NPZ cùng metadata |
| [outputs/](outputs/README.md) | Kết quả OFDM/CNN, database và artifact Web |
| [docs/](docs/README.md) | Hướng dẫn, đặc tả lưu trữ, review và báo cáo |
| [references/](references/README.md) | Bài báo, tiêu chuẩn và mã tham khảo |

## Xem cây thư mục trong VS Code

Chọn **File → Open Workspace from File…**, mở [OFDM_CNN_Lab.code-workspace](OFDM_CNN_Lab.code-workspace). Các nhóm được hiển thị theo thứ tự OFDM, CNN, Web, kiểm thử, Datasets, Results, Documentation và References. Giữ **09 - Project Root** thu gọn; mở nó khi cần README, requirements hoặc cấu hình gốc.

Ví dụ một nhóm trong workspace:

```json
{ "name": "01 - OFDM", "path": "ofdm" }
```

- `name` là nhãn Explorer. Đổi nhãn `01`–`08` hiện không cần sửa đường dẫn code.
- `path` là thư mục thật. Đổi tên hoặc chuyển thư mục thật cần sửa các đường dẫn/import liên quan.
- Nhãn `09 - Project Root` đang được `terminal.integrated.cwd` và `python.defaultInterpreterPath` tham chiếu bằng `${workspaceFolder:09 - Project Root}`. Nếu đổi nhãn này, cập nhật cả hai cấu hình.

Workspace ẩn thư viện/cache và tắt gộp thư mục. `.venv` vẫn ở trên đĩa. Mở bằng **Open Folder** sẽ hiển thị theo thứ tự tên thông thường. Mã OFDM nằm trực tiếp ở `ofdm/`, không có tầng `src/` hoặc `ofdm/ofdm/`.

## Cài đặt lần đầu

Dùng Python 3.12 và Node.js/npm, mở terminal ở gốc `Code/`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-all.txt
npm.cmd --prefix .\Web\frontend ci
npm.cmd --prefix .\Web\frontend run build
```

`requirements-all.txt` bao gồm OFDM, CNN và Web. Sau khi cài xong, không cần cài lại thư viện mỗi lần mở dự án.

## Chạy và kiểm thử

Mở Web đã build ở cổng **8000**:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Web\scripts\start-backend.ps1
```

Xem [Web README](Web/README.md) cho chế độ phát triển **5173**, build lại frontend và xử lý PowerShell chặn kích hoạt `.venv`. Thao tác trong ứng dụng: [hướng dẫn sáu module](docs/usage/HUONG_DAN_SU_DUNG.md).

Chạy kiểm thử OFDM, CNN và Web trong thư mục cô lập:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Web\scripts\run-tests.ps1
```

Xem [CNN README](Cnn/README.md) để inspect/train/evaluate và [giải thích baseline](ofdm/configs/ofdm_baseline.md) để đọc tham số. Bộ smoke dùng xác nhận quy trình, không phải kết quả chính thức. Accuracy CNN và BER của bộ thu là hai chỉ số khác nhau.

## Sao lưu và tài liệu lưu trữ

Giữ dataset cùng metadata, checkpoint, manifest, cấu hình và kết quả dùng trong báo cáo. Không xem `outputs/` như cache. Xem [hướng dẫn sao lưu/dọn file](docs/usage/SAO_LUU_VA_DON_DEP.md) và [lịch sử sắp xếp cấu trúc](docs/reviews/structure_migration_20261115.md).

Prompt/review trong `docs/specifications/` và `docs/reviews/` phản ánh thời điểm viết; không dùng nguyên prompt cũ để triển khai lại hệ thống hiện tại.
