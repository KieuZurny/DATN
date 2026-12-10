# AGENTS.md — Dự án OFDM & CNN Lab (ĐATN)

## 1. Cấu trúc & Phạm vi
- `ofdm/`: Lõi mô phỏng lớp vật lý (điều chế BPSK/QPSK/16QAM/64QAM, kênh AWGN/Rayleigh, ước lượng LS, cân bằng ZF, sinh dataset `.npz`).
- `Cnn/`: Mô hình PyTorch `CNN1D`, huấn luyện độc lập 3 nhánh A/B/C và đánh giá (`inspect-data`, `train`, `evaluate`).
- `Web/`: Backend FastAPI (`Web/backend/`) và Frontend React + Vite + Plotly (`Web/frontend/`).
- `Test/`, `Cnn/tests/`, `Web/backend/tests/`: Hệ thống kiểm thử tự động (`pytest.ini` đã cấu hình sẵn `pythonpath = .`).
- `docs/`: Tài liệu kỹ thuật, hướng dẫn sử dụng và báo cáo đồ án.

## 2. Nguyên tắc làm việc (Tiết kiệm token & An toàn)
- **Tập trung & tối giản:** Chỉ sửa đúng phạm vi yêu cầu; không tự ý viết lại phần không liên quan hay thêm trừu tượng thừa. Trả lời tiếng Việt ngắn gọn, đi thẳng vào kết quả.
- **Bảo toàn khoa học:** Không tự ý thay đổi công thức DSP (`ofdm/`), chuẩn hóa RMS, quy ước nhãn hoặc định dạng `.npz` nếu không được yêu cầu. Không tạo số liệu hoặc kết quả giả.
- **Xác minh sau sửa:** Luôn chạy kiểm thử thực tế trước khi báo hoàn thành.

## 3. Lệnh chạy chuẩn (tại thư mục gốc `Code/`)
- Kiểm thử Python: `.\.venv\Scripts\python.exe -m pytest` (hoặc chạy riêng `Test`, `Cnn/tests`, `Web/backend/tests`).
- Build Web Frontend: `Push-Location .\Web\frontend; npm.cmd run build; Pop-Location`.
- Khởi chạy Web: `powershell -NoProfile -ExecutionPolicy Bypass -File .\Web\scripts\start-backend.ps1`.

## 4. Gợi ý dùng Skill (từ kho dùng chung `Documents/Skill/Agent/`)
- **Code, sửa lỗi & tiết kiệm token:** ưu tiên **`kapathy`** và **`ponytail`**; trả lời cực ngắn dùng **`cavemen`**; tác vụ nhiều bước dùng **`planning`**, gỡ lỗi dùng **`debug`**, kiểm chứng trước khi chốt dùng **`verify`**.
- **Giao diện Web (`Web/frontend/`):** ưu tiên **`ui-impeccable`** (bố cục dashboard/app), tham khảo **`ui-pro-max`** hoặc **`ui-taste`** khi cần.
- **Tài liệu & báo cáo (`docs/thesis/`):** viết/chuốt câu chữ bằng **`humanizer`**; xử lý file Word/PDF/Slide bằng **`doc-docx`**, **`doc-pdf`**, **`doc-pptx`**.
