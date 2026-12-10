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

Khi xem hoặc đối chiếu CNN, chọn đúng lượt chạy, seed checkpoint và nhánh. Luồng huấn luyện **một dataset** dùng Adam và chọn checkpoint theo validation loss thấp nhất.

### CNN: sinh trực tiếp trên RAM/GPU

Huấn luyện RAM/GPU tự học nối tiếp: trọng số chuẩn nằm tại `outputs/cnn/ram_active/branch_A/`, `branch_B/`, `branch_C/`. `latest.pt` lưu trạng thái mới nhất, optimizer, lịch sử, bộ đếm epoch và khung; `best.pt` chỉ thay khi thứ hạng Validation `(Macro-F1 thấp nhất, Macro-F1 trung bình)` tăng. Mỗi lần bấm chỉ định số epoch học thêm. A/B/C dùng cùng `initial_weights.pt` lúc xuất phát nhưng chỉ nạp tiếp checkpoint của chính nhánh. Thay miền SNR/Payload/CP hoặc số khung không reset trọng số. Optimizer AdamW được khôi phục; learning rate và lịch cosine dùng cấu hình của đợt mới.

Val/Test Seed và ngân sách hai bộ được khóa suốt vòng đời trọng số. Nút xóa nhánh nằm trong phần nâng cao, cần xác nhận; chỉ khi xóa hết A/B/C mới có thể đổi bộ chuẩn. Xóa một nhánh không tác động hai nhánh còn lại hoặc kho NPZ cũ. Tệp trạng thái được ghi tạm, `fsync` rồi atomic replace; khóa tệp ngăn train/reset đồng thời giữa các tiến trình. Khi gián đoạn giữa epoch, lần sau dùng trạng thái epoch hoàn tất gần nhất và bỏ qua số epoch đã dành cho phần bị ngắt, để không phát lại dữ liệu. Checkpoint hỏng hoặc mất kèm lịch sử sẽ báo lỗi, không tự khởi tạo ngẫu nhiên.

Các lượt RAM mới lưu báo cáo và tham chiếu tới bộ trọng số hiện hành, không nhân bản tệp trọng số theo lượt. Checkpoint và báo cáo cũ trước cơ chế này giữ nguyên trong kho cũ. `best.pt` tốt nhất trên Validation cố định không bảo đảm độ chính xác ngoài mẫu luôn tăng.

Trang CNN có ba khu vực: **Huấn luyện RAM/GPU**, **Kiểm thử & Quan sát**, **Luồng tín hiệu CNN**. Không cần tạo NPZ hay chọn tỷ lệ chia dữ liệu. Checkpoint cũ được mở qua mục **Mở kho checkpoint cũ**, giữ nguyên báo cáo gốc. API train tĩnh vẫn hoạt động với `dataset_id`/`data_path` hoặc `training_mode="dataset"`.

Khu vực 1 mặc định chạy SE-ResNet 1D 534.427 tham số, AdamW, gradient clipping 1.0, cosine scheduling. Preset GPU sinh 24.576 khung/epoch, batch hiệu dụng 256 và micro-batch 48; preset CPU dùng 6.144/64. Khung train được giải phóng khi xử lý xong, không ghi xuống đĩa. Chỉ lưu checkpoint và metadata vào SQLite/thư mục lượt chạy. `peak_vram_mb` đo tensor được PyTorch cấp phát, không gồm CUDA context hoặc driver. Mức khoảng 30% là mục tiêu đo, không phải cam kết cho mọi cấu hình.

Ba seed phải khác nhau: **Train 2026**, **Validation 80001**, **Test 90001**. Namespace train/validation/test lần lượt là 10/20/30. Validation được sinh một lần và giữ trong RAM xuyên suốt lượt train; test được sinh độc lập khi chấm checkpoint, không dùng chọn `best.pt`. `seed_manifest.json` và `dynamic_stream_manifest.json` lưu cấu hình để tái tạo trên cùng thiết bị và phiên bản thư viện. Khi test lại, chương trình tái sinh đúng đề bằng Test Seed. Chỉ số `cumulative_train_frames` đếm khung đã xử lý mỗi nhánh; tổng toàn lượt cộng số lần xử lý của các nhánh, không đếm số khung vật lý khác nhau giữa các nhánh cùng seed.

Validation và test mặc định **5.760 khung mỗi bộ**, chia đều ba nhóm, ba lớp, hai loại kênh và 16 SNR từ −10 đến 20 dB. Có thể chỉnh ngân sách theo bội 288. G1: payload 2, L=128, CP=16, 8 tia; G2: payload 8, L=512, CP=16, 8 tia; G3: payload 4, L=256, CP=4, 10 tia, có ISI. Các nhóm giữ alias TH1/TH2/TH5 trong định dạng báo cáo cũ; đây là cấu hình mở rộng, không đồng nhất với TH2/TH5 cũ. Fingerprint bộ Validation bao gồm phiên bản bộ sinh, seed, ngân sách và cấu hình nhóm, dùng để so kỷ lục công bằng. Điều kiện chọn checkpoint là Macro-F1 thấp nhất trong ba nhóm, hòa thì xét trung bình.

Khu vực 2 có bảng test cố định, Accuracy–SNR, ma trận nhầm lẫn, Precision/Recall/F1, ba vùng SNR, bản đồ 3 × 3 và benchmark CPU. Các ma trận theo SNR được lưu dưới dạng số đếm tổng hợp; không lưu chuỗi sóng hoặc bảng dự đoán từng khung. Các lượt đã dùng NPZ trước đây vẫn đọc qua bộ nạp cũ.

**Bộ sinh Test trực quan** gọi `POST /api/cnn/live-test`: nhận checkpoint, seed, payload 1–32, CP 0–32, 1–16 tia, kênh AWGN/Rayleigh/trộn, PDP đều/mũ, SNR lẻ hoặc quét, 150–5.000 khung. Khung mẫu của mỗi lớp được lấy từ chính lô đã chấm; đổi lớp mẫu trên giao diện không đổi bộ test hay bảng điểm. Preview có chỉ số khung và hash bit phát để kiểm chứng nguồn. Dạng sóng A và chòm sao B/C dùng cùng chuẩn RMS của đầu vào CNN; chòm sao tham chiếu chuẩn hóa theo RMS của payload phát. Đồ thị giới hạn 512 điểm, suy luận và BER dùng toàn khung. API trả thời gian đo thực tế, không cam kết phản hồi dưới hai giây ở mọi cấu hình.

BER tham chiếu LS/ZF dùng điều chế phát đã biết. CNN tự nhận dạng rồi chọn bộ giải điều chế trên cùng tín hiệu C trước chuẩn hóa. Nếu dự đoán sai làm số bit khác nhau, BER hiển thị N/A; không cắt chuỗi bit để tạo số đo. Không diễn giải bộ tham chiếu biết nhãn như một bộ nhận dạng mù. API `/api/cnn/arbitrary-eval` cũ vẫn được giữ.

Khu vực 3 hỗ trợ payload/CP/số tia tùy chọn và trace thật bảy giai đoạn. Các độ dài L từ 64 đến 2048 đều qua pooling về 1024 chiều. Mô hình mới dùng moment lệch bậc ba có dấu; checkpoint SE cũ thiếu `moment_version` vẫn dùng moment tuyệt đối để giữ đúng hàm suy luận. Legacy và multiscale cũng nạp được. BatchNorm có xử lý singleton; kiến trúc không bảo đảm mô hình sẽ hết dự đoán một lớp. Hai epoch chạy mẫu chưa đủ chứng minh hội tụ hay tổng quát hóa.

SNR của bộ sinh PyTorch tham chiếu công suất sau kênh; các lượt NumPy cũ giữ quy ước công suất phát của chúng. Không gộp hai quy ước thành cùng một phép so sánh SNR.

## Kiểm thử và API

Chạy toàn bộ OFDM, CNN và Web backend trong vùng dữ liệu kiểm thử riêng:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Web\scripts\run-tests.ps1
```

Schema API hiện hành: **http://127.0.0.1:8000/docs**. Kiểm tra kết nối bằng `/api/capabilities`. Các nhóm chính là `/api/config`, `/api/jobs`, `/api/datasets`, `/api/runs`, `/api/cnn` và `/api/artifacts`.

`OFDM_WEB_RUNS_DIR` dùng runtime riêng cho kiểm thử; không đặt nó thành kho thực nghiệm khi chạy test. Xem [nơi lưu kết quả](../outputs/README.md) và [sao lưu/dọn file](../docs/usage/SAO_LUU_VA_DON_DEP.md) trước khi chuyển hoặc xóa dữ liệu.
