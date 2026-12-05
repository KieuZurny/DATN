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

### Thí nghiệm TH1, TH2 và TH5

1. Mở **Nhận dạng CNN**, chọn chế độ **Thí nghiệm TH1 · TH2 · TH5**. Ở **Khu vực 1: Dữ liệu & Split**, chọn từng kịch bản để chỉnh FFT, CP, payload, số tap, ISI, kênh, SNR, số khung và seed. Tạo từng dataset hoặc tạo cả ba theo thiết lập đã chỉnh. Bạn cũng có thể chọn lại các bộ có sẵn. Dùng seed sinh dữ liệu khác nhau cho các kịch bản để tránh lặp tín hiệu giữa các tập.
2. Sang **Khu vực 2: Huấn luyện & Đánh giá** và chọn nhánh. Mỗi epoch xen kẽ một batch của mỗi kịch bản. Khi tập nhỏ hết, chương trình xáo trộn và lấy tiếp từ tập train đó để ba kịch bản có cùng số lần cập nhật trong epoch. Mỗi batch giữ nguyên độ dài cửa sổ của nguồn.
3. Huấn luyện từng nhánh hoặc bấm **Huấn luyện cả 3 nhánh** để chạy lần lượt A → B → C với cùng bộ dữ liệu. Số epoch tối đa áp dụng riêng cho mỗi nhánh; tiến độ ghi rõ nhánh đang chạy và nút hủy dừng tác vụ trước khi chuyển tiếp. Mỗi nhánh dùng seed huấn luyện 2026 và lưu một checkpoint, chọn theo Macro-F1 thấp nhất trong ba tập validation. Nếu bằng nhau, ưu tiên Macro-F1 trung bình cao hơn. Bảng kỷ lục cập nhật riêng cho A, B và C khi tác vụ hoàn tất.
4. Khu vực 2 giữ phần chọn checkpoint và đường cong học. Trong **Khu vực 3: Đánh giá & So sánh**, chọn lượt của mỗi nhánh để xem kết quả test và xuất CSV. Các đồ thị gồm Accuracy–SNR của A/B/C, ma trận nhầm lẫn chuẩn hóa, Precision/Recall/F1 từng lớp, so sánh TH1/TH2/TH5 theo SNR, bản đồ 3 × 3 và tỷ lệ dự đoán từng lớp. Hai biểu đồ Accuracy–SNR có đường nét đứt lấy tỷ lệ cao nhất tại từng SNR; đây là đường bao từ các kết quả có sẵn, không phải mô hình ghép nhánh. Bộ lọc kịch bản và kênh áp dụng chung. Ô thiếu dữ liệu để trống.
5. Ở Khu vực 3, phần nhận dạng một khung tiếp tục dùng nhánh, kịch bản và checkpoint đã chọn. Sang **Trực quan CNN** để xem kích thước đầu vào, kích hoạt từng lớp và lịch sử Macro-F1 của cùng checkpoint.

Bảng **Kết quả cao nhất qua các lần train** giữ checkpoint có F1 validation thấp nhất trong ba kịch bản cao nhất cho từng nhánh; nếu bằng nhau thì xét F1 trung bình. Các lần train thấp hơn không thay thế kết quả này. Bảng ghi tên dataset, F1 từng kịch bản, F1 thấp nhất, F1 trung bình, Accuracy validation trung bình và epoch; nút CSV xuất bảng không kèm mã lượt hoặc ngày giờ để dùng trong báo cáo. **Dùng kết quả** chọn lại đúng checkpoint và ba dataset đi kèm.

Kỷ lục được lưu tại `outputs/cnn/best_runs.json` và cập nhật sau mỗi lần train thành công; các lượt cũ được bổ sung khi mở danh sách CNN. Checkpoint gốc vẫn ở thư mục từng lần train. Khi chưa chọn thủ công, giao diện ưu tiên kết quả tốt nhất trên bộ dataset đang chọn. Đường tím trên đồ thị là F1 thấp nhất tốt nhất đến từng epoch; đường ngang đánh dấu kỷ lục qua các lần train trên cùng bộ dữ liệu. Tên hiển thị dùng **Lần train 1, 2…**, không dùng mã lượt hay ngày giờ.

Ở Khu vực 3, chọn vùng SNR thấp (`SNR < 0 dB`), trung bình (`0 ≤ SNR < 10 dB`) hoặc cao (`SNR ≥ 10 dB`) để tính ma trận nhầm lẫn, Precision/Recall/F1, bản đồ 3 × 3 và phân bố dự đoán từ đúng các khung trong vùng đó. Hai đồ thị bổ sung đối chiếu Accuracy/Macro-F1 và tỷ lệ dự đoán giữa ba vùng. Đường Accuracy–SNR vẫn thể hiện toàn dải. Báo cáo cũ được bổ sung phân nhóm từ `predictions_test.csv`; nếu thiếu tệp dự đoán, hãy đánh giá lại, không cần train lại. Bảng Precision/Recall/F1 có số mẫu thật từng lớp và xuất CSV theo bộ lọc.

Nút **Đo độ trễ các checkpoint đang chọn** chạy benchmark CPU, batch 1, 10 lần làm nóng và 50 lần đo trên ba cấu hình đã ghi. Kết quả lưu ở `scenario_latency.json` và `scenario_latency.csv`, gồm thời gian CNN forward, chuỗi DSP+CNN đến quyết định phân loại, P50/P95 và bộ thu tham chiếu LS/ZF giải điều chế với nhãn đã biết. Biểu đồ Accuracy–độ trễ dùng điểm test theo bộ lọc; khung đo thời gian dùng điều chế đầu tiên trong cấu hình và SNR 10 dB. Bộ thu tham chiếu không có Accuracy nhận dạng mù. Các checkpoint cần đo trong cùng một tác vụ để xuất biểu đồ so sánh chung. Kết quả có thể xuất PNG/SVG và CSV.

Khi dùng CLI, truyền ba đường dẫn bằng `train --scenario-data "TH1=…npz" "TH2=…npz" "TH5=…npz" --branches A B C --output-dir outputs/cnn/thesis`. Sau đó chạy `evaluate --run-dir outputs/cnn/thesis` để đánh giá ba tập test đã ghi.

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
