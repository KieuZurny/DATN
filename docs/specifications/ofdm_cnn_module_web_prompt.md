> Tài liệu lưu trữ theo thời điểm viết. Không dùng nguyên nội dung này để triển khai lại bản hiện tại hoặc kết luận lỗi vẫn còn. Đường dẫn, lệnh chạy và phạm vi chức năng hiện hành xem [README dự án](../../README.md).

# Prompt Thiết kế & Triển khai Module CNN trên Giao diện Web (OFDM & CNN Lab)

Bạn là kỹ sư học máy và xử lý tín hiệu số. Hãy nâng cấp và tích hợp hoàn chỉnh **Module CNN** trên ứng dụng Web hiện có (`Web/backend/` và `Web/frontend/src/pages/CnnPage.tsx`), kết nối trực tiếp với phân hệ PyTorch CNN đã có trong thư mục `Cnn/` và bộ mô phỏng vật lý `src/ofdm/`.

Đây là yêu cầu triển khai thực tế: đọc mã hiện có, nối backend adapter, mở khóa tính năng trên frontend, hiển thị kết quả trực quan ngay tại Module CNN trên Web và chạy kiểm thử xác nhận. Không tạo số liệu giả, không viết lại hệ thống DSP hay tạo mô hình CNN trùng lặp.

---

## 1. Phạm vi và nguyên tắc tái sử dụng mã nguồn

1. **Đọc và đối chiếu các tệp hiện có trước khi sửa:**
   - Lõi CNN: `Cnn/config.py`, `Cnn/data.py`, `Cnn/model.py`, `Cnn/train.py`, `Cnn/evaluate.py`, `Cnn/plots.py`, `docs/specifications/cnn_build_prompt.md`.
   - Lõi OFDM: `src/ofdm/dataset.py`, `src/ofdm/receiver.py`, `src/ofdm/modulation.py`.
   - Web Backend: `Web/backend/adapters/cnn_contract.py`, `Web/backend/workers/job_manager.py`, `Web/backend/api/routes.py`, `Web/backend/api/schemas.py`, `Web/backend/repositories/db.py`.
   - Web Frontend: `Web/frontend/src/pages/CnnPage.tsx`, `Web/frontend/src/api/client.ts`, `Web/frontend/src/types/api.ts`, `docs/specifications/ofdm_cnn_ui_refinement_prompt.md`.
2. **Tái sử dụng 100% logic toán học đã kiểm chứng:**
   - Gọi trực tiếp `Cnn.train`, `Cnn.evaluate`, `Cnn.model`, `Cnn.data` từ backend Web. Không chép mã mô hình sang thư mục khác.
   - Giữ nguyên hợp đồng dữ liệu `.npz` (`A`, `B`, `C`, `labels`, `snrs`, `frame_ids`, `splits`) và quy ước `0 = train`, `1 = val`, `2 = test`.
   - Tuyệt đối không chuẩn hóa RMS lần thứ hai đối với tensor lấy từ `.npz` (vì dữ liệu trong `.npz` đã được chuẩn hóa RMS theo từng cửa sổ).

---

## 2. Thiết kế chức năng và bố cục Module CNN trên Web (`CnnPage.tsx`)

Tổ chức trang **Module CNN** thành **3 khu vực (sub-tabs hoặc luồng trực quan)** để người học hiểu rõ từ dữ liệu đầu vào, quá trình huấn luyện/đánh giá cho đến ứng dụng thực tế tại máy thu:

### Khu vực 1: Bộ dữ liệu `.npz` & Kiểm tra phân tách Train / Validation / Test
- **Chọn Dataset:** Chọn bộ dữ liệu `.npz` đã đăng ký từ thư mục `data/` (ví dụ: `cnn_smoke`, `demo_small`, hoặc dataset mới tạo từ tab *Dữ liệu*).
- **Bảng phân tách dữ liệu rõ ràng:**
  - Hiển thị tổng số khung và số lượng mẫu cụ thể trong từng tập dựa trên mảng `splits`:
    - **Tập Huấn luyện (`Train` - mã 0):** Dùng để tính gradient và cập nhật trọng số.
    - **Tập Kiểm định (`Validation` - mã 1):** Dùng sau mỗi epoch để chọn checkpoint tốt nhất (`best.pt`) và dừng sớm (Early Stopping).
    - **Tập Kiểm thử (`Test` - mã 2):** Giữ kín hoàn toàn trong lúc học; chỉ dùng để đánh giá độ chính xác cuối cùng.
  - Hiển thị phân bố mẫu theo từng lớp điều chế (`QPSK`, `16QAM`, `64QAM`), loại kênh (`AWGN`, `Rayleigh`) và mức `SNR`.
- **Kiểm tra điều kiện sẵn sàng:**
  - Báo rõ nếu dataset thiếu tập `Test` (ví dụ tập `demo_small` có 0 mẫu test) và hướng dẫn người dùng chọn tập có đủ 3 split (như `cnn_smoke`) trước khi chạy đánh giá chính thức.

---

### Khu vực 2: Huấn luyện & Đánh giá mạng CNN trên 3 nhánh A / B / C
- **Bảng thiết lập huấn luyện (Cột trái):**
  - **Chọn nhánh tín hiệu:** Cho phép chọn huấn luyện 1 nhánh (`A`, `B`, hoặc `C`) hoặc **Cả 3 nhánh (`A, B, C`)** trong cùng một lần chạy để so sánh công bằng (cùng trọng số khởi tạo ban đầu cho mỗi seed, huấn luyện độc lập từng nhánh).
    - *Nhánh A:* Miền thời gian sau bỏ CP, trước FFT `(2, L)`.
    - *Nhánh B:* Miền tần số sau FFT, trước cân bằng `(2, L)`.
    - *Nhánh C:* Miền tần số sau ước lượng LS và cân bằng ZF `(2, L)`.
  - **Tham số cơ bản:** `Epochs` (mặc định 10–30 hoặc 2 cho chạy thử nhanh), `Batch Size` (64), `Learning Rate` (0.001), `Early Stopping Patience` (8), `Thiết bị` (`auto`, `cpu`, `cuda`).
  - **Tùy chọn nâng cao (mặc định thu gọn):** `Training Seeds` (ví dụ `2026`), cấu hình các lớp `Conv1d(2->64, k=7)`, `Conv1d(64->128, k=5)`, `Linear(128->64)`, `Dropout(0.3)`.
  - **Nút hành động:** Mở khóa nút **"Bắt đầu huấn luyện"** và **"Đánh giá trên tập Test"** (kèm khả năng chọn lại một lượt huấn luyện `run_id` đã có từ trước mà không cần train lại).

- **Khu vực hiển thị kết quả trực tiếp tại Module CNN (Cột phải):**
  Khi đang chạy, hiển thị thanh tiến trình thực theo từng nhánh và từng epoch. Khi hoàn tất, hiển thị kết quả ngay tại trang CNN qua 3 tab con:
  1. **Tab Quá trình học (Training Curves):**
     - Biểu đồ Plotly hiển thị đường cong `Train Loss` vs `Validation Loss` và `Train Accuracy` vs `Validation Accuracy` theo epoch cho từng nhánh.
     - Đánh dấu rõ `Best Epoch` (nơi có `val_loss` thấp nhất được lưu vào `best.pt`).
  2. **Tab So sánh A / B / C & Độ chính xác theo SNR (Test Evaluation):**
     - **Thẻ chỉ số tổng hợp trên tập Test:** Hiển thị `Overall Test Accuracy (%)`, `Macro-F1`, thời gian suy luận trung bình (ms/khung) của từng nhánh A, B, C; đặt cạnh mốc tham chiếu đoán ngẫu nhiên ($1/K = 33.3\%$).
     - **Biểu đồ Accuracy vs SNR:** Vẽ đường cong độ chính xác nhận dạng điều chế theo từng mức SNR (dB) của 3 nhánh **A (xanh dương), B (cam), C (tím)** trên cùng hệ trục. Có bộ chọn xem: *Tổng hợp (Overall)*, *Riêng kênh AWGN*, và *Riêng kênh Rayleigh*.
  3. **Tab Ma trận nhầm lẫn (Confusion Matrix):**
     - Hiển thị trực quan ma trận nhầm lẫn trên tập Test (chuyển đổi được giữa *Số lượng mẫu* và *Tỷ lệ % theo hàng thực tế*) cho từng nhánh A, B, C và lọc theo loại kênh.

---

### Khu vực 3: Đối chiếu "Bộ thu KHÔNG CÓ CNN" vs "Bộ thu CÓ CNN phía thu" (Blind Receiver Demo)
Đây là màn hình trực quan hóa bài toán cốt lõi của đồ án — đặt hai kiến trúc máy thu cạnh nhau trên cùng một khung tín hiệu thu:

- **Nguồn chọn khung tín hiệu đầu vào:**
  - *Cách 1:* Chọn một khung bất kỳ từ tập `Test` của bộ dữ liệu `.npz`.
  - *Cách 2:* Sinh trực tiếp 1 khung mới (chọn kiểu điều chế phát thực tế $y \in \{\text{QPSK}, \text{16QAM}, \text{64QAM}\}$, kênh `AWGN`/`Rayleigh`, mức `SNR (dB)` và `seed`).
  - Chọn mô hình CNN đã huấn luyện (`best.pt` của nhánh A, B hoặc C).

- **Hiển thị song song 2 luồng xử lý phía thu:**

  | Thành phần | Luồng 1: Bộ thu OFDM truyền thống (KHÔNG CÓ CNN) | Luồng 2: Bộ thu thông minh tích hợp CNN (CÓ CNN PHÍA THU) |
  |---|---|---|
  | **Giả thiết tại máy thu** | **Phải biết trước kiểu điều chế** (nhờ bản tin báo hiệu điều khiển) hoặc người dùng phải chọn thủ công kiểu giải điều chế giả định. | **Máy thu mù (Blind Receiver):** Hoàn toàn không biết máy phát dùng QPSK, 16QAM hay 64QAM. |
  | **Bước 1: Xử lý tín hiệu & Nhận dạng** | Bỏ CP $\to$ FFT (Nhánh B) $\to$ Ước lượng kênh LS từ Preamble & Cân bằng ZF (Nhánh C). Không có khối nhận dạng tự động. | Đưa tensor `(2, 128)` (chỉ gồm I/Q, tuyệt đối không kèm nhãn hay thông tin kênh thật) vào **Mạng CNN 1D** $\to$ Xuất biểu đồ cột xác suất Softmax $P(\text{QPSK}), P(\text{16QAM}), P(\text{64QAM})$ và kết luận kiểu điều chế dự đoán $\hat{y}$. |
  | **Bước 2: Giải điều chế (Demapping)** | Giải điều chế nhánh C theo kiểu điều chế được cấu hình. Nếu cấu hình sai với máy phát $\to$ báo lỗi giải mã sai luồng bit. | Tự động kích hoạt bộ giải điều chế (`demodulate_symbols`) theo đúng nhãn $\hat{y}$ mà CNN vừa dự đoán để khôi phục chuỗi bit. |
  | **Đầu ra hiển thị (Output)** | - Biểu đồ chòm sao nhánh B & C.<br>- Chỉ số vật lý: **BER**, **EVM (%)**, **NMSE**. | - **Kết quả nhận dạng của CNN:** Nhãn dự đoán $\hat{y}$, độ tự tin (%), trạng thái **ĐÚNG / SAI** so với điều chế phát thật $y$ (cùng dự đoán đối chiếu của cả 3 nhánh A, B, C).<br>- **Kết quả khôi phục bit sau CNN:** Nếu $\hat{y} = y$, hiển thị BER khôi phục thành công khớp với bộ thu lý tưởng; nếu $\hat{y} \neq y$ (khi SNR quá thấp), hiển thị rõ cảnh báo nhận dạng nhầm dẫn đến giải điều chế sai khung. |

---

## 3. Yêu cầu kỹ thuật Backend & API (`Web/backend/`)

1. **Hiện thực hóa Adapter trong `Web/backend/adapters/cnn_contract.py` (hoặc `cnn_adapter.py`):**
   - Triển khai `PyTorchTrainerAdapter` và `PyTorchEvaluatorAdapter` nối với `Cnn/train.py` và `Cnn/evaluate.py`.
   - Khám phá (discover) cả các lượt chạy CNN đã có sẵn trong `outputs/cnn/` lẫn các lượt chạy mới khởi tạo từ Web để người dùng có thể xem ngay kết quả đã train trước đó.
2. **Mở khóa Job Worker trong `Web/backend/workers/job_manager.py`:**
   - Chuyển `cnn_train` và `cnn_evaluate` sang `SUPPORTED_JOB_TYPES`.
   - Cập nhật tiến độ thực theo từng nhánh/epoch thông qua callback, hỗ trợ dừng an toàn khi người dùng bấm hủy (`is_cancel_requested`).
   - Tự động chạy đánh giá tập `val` (và tập `test` nếu có mẫu test) ngay sau khi huấn luyện xong, lưu đầy đủ artifacts (`best.pt`, `history.json`, `metrics_test.json`, `summary_aggregate_test.json`, các biểu đồ PNG/dữ liệu JSON cho Plotly).
3. **Bổ sung/hoàn thiện các REST API trong `Web/backend/api/routes.py`:**
   - `GET /api/cnn/runs`: Danh sách các lượt huấn luyện/đánh giá CNN (từ DB và từ `outputs/cnn/`), kèm metrics tóm tắt.
   - `GET /api/cnn/runs/{run_id}`: Chi tiết đầy đủ của một lượt chạy CNN (lịch sử epoch của từng nhánh A/B/C, bảng metrics theo SNR/kênh, ma trận nhầm lẫn để vẽ Plotly, danh sách artifacts tải xuống).
   - `POST /api/cnn/receiver-compare`: API thực thi so sánh **"Không có CNN vs Có CNN phía thu"** trên một khung từ dataset hoặc một khung mô phỏng mới, trả về xác suất dự đoán của CNN (nhánh A, B, C), nhãn dự đoán $\hat{y}$, chòm sao B/C và các chỉ số BER/EVM/NMSE của cả hai luồng thu.

---

## 4. Quy tắc trình bày & Tiêu chí nghiệm thu

1. **Tuân thủ quy tắc giao diện tinh gọn (`docs/specifications/ofdm_cnn_ui_refinement_prompt.md`):**
   - Giao diện hoàn toàn bằng tiếng Việt rõ ràng, dễ hiểu.
   - Không hiển thị mặc định code Python, đường dẫn ổ cứng tuyệt đối, mã SHA-256 dài hay JSON thô trên màn hình chính (đặt trong mục *Thông tin kỹ thuật* thu gọn).
   - Giữ màu sắc nhất quán xuyên suốt ứng dụng: **Nhánh A (Xanh dương)**, **Nhánh B (Cam)**, **Nhánh C (Tím)**.
   - Phân biệt rõ ràng giữa **Độ chính xác nhận dạng điều chế của CNN (Accuracy %)** và **Tỷ lệ lỗi bit của bộ thu OFDM (BER)**; tuyệt đối không gộp chung hoặc dùng lẫn tên gọi.
2. **Kiểm thử và xác nhận:**
   - Chạy `pytest Test` và `pytest Cnn/tests` đảm bảo không làm hỏng bất kỳ bài kiểm thử nào sẵn có.
   - Thêm kiểm thử API cho luồng `cnn_train`, `cnn_evaluate` và `/api/cnn/receiver-compare`.
   - Chạy `npm run build` trong `Web/frontend` đảm bảo không có lỗi TypeScript hoặc đóng gói.
