# Mạng nơ-ron tích chập (CNN) nhận dạng điều chế tín hiệu OFDM

> Dataset dùng chung nằm dưới `data/`; mọi kết quả mới đặt dưới `outputs/cnn/`. Xem [danh mục dữ liệu](../data/README.md). Thư mục `Cnn/` giữ mã nguồn, cấu hình và kiểm thử.

Tài liệu này hướng dẫn chi tiết về cấu trúc, nguyên lý hoạt động, cách huấn luyện và đánh giá hệ thống mạng CNN 1D phục vụ bài toán nhận dạng điều chế tự động (Automatic Modulation Classification - AMC) từ tín hiệu OFDM băng gốc.

---

## 1. Bản chất dữ liệu và hành trình qua mạng nơ-ron

### 1.1. Từ tín hiệu I/Q đến tensor đầu vào `(2, L)`
Mỗi khung tín hiệu OFDM tại máy thu sau các bước xử lý ban đầu được trích xuất thành một chuỗi gồm $L$ mẫu phức:
$$z[l] = I[l] + j \cdot Q[l], \quad l = 0, 1, \dots, L-1$$
Để đưa vào mạng nơ-ron thực hiện tính toán số thực, mẫu phức được phân rã thành tensor 2 chiều kích thước `(2, L)` với kiểu dữ liệu `float32`:
- **Hàng 0 (Channel 0):** Thành phần đồng pha (In-phase, $I$)
- **Hàng 1 (Channel 1):** Thành phần vuông pha (Quadrature, $Q$)

Mỗi cửa sổ đã được chuẩn hóa năng lượng hiệu dụng (RMS) về mức đơn vị:
$$z_{norm}[l] = \frac{z[l]}{\sqrt{\frac{1}{L}\sum_{k=0}^{L-1}|z[k]|^2 + \epsilon_{norm}}}$$
Hệ số RMS tỉ lệ đều cho cả $I$ và $Q$, giữ nguyên vẹn cấu trúc chòm sao và góc pha. **Mạng CNN tiếp nhận tensor đã chuẩn hóa này và không thực hiện chuẩn hóa lại.**

### 1.2. Ba nhánh A/B/C từ cùng một khung
Cả ba nhánh được trích xuất từ **cùng một khung phát, cùng kênh truyền và cùng hiện thực nhiễu**:
1. **Nhánh A (Time-Domain):** Tín hiệu sau khi bỏ Cyclic Prefix (CP), trước biến đổi FFT. Trục $L$ mang ý nghĩa là thứ tự thời gian của các mẫu dạng sóng tổng hợp từ tất cả các sóng mang con.
2. **Nhánh B (Post-FFT, Pre-Equalization):** Tín hiệu sau FFT trực chuẩn nhưng chưa bù kênh. Trục $L$ mang ý nghĩa là các sóng mang con trong miền tần số. Chòm sao bị méo do đáp ứng kênh $Y[k] = H[k]X[k] + W[k]$.
3. **Nhánh C (Post-Equalization):** Tín hiệu sau khi được cân bằng Zero-Forcing dựa trên preamble đã biết. Tọa độ các điểm được kéo về gần các điểm chòm sao lý thuyết nhưng chịu ảnh hưởng của sai số ước lượng và khuếch đại nhiễu tại các sóng mang suy hao sâu.

> [!IMPORTANT]
> Ba mô hình mạng có cùng kiến trúc được khởi tạo trọng số ban đầu giống nhau nhưng được huấn luyện **hoàn toàn độc lập** cho ba nhánh A, B, C. Không dùng chung trọng số, không ghép 6 kênh, không khởi tạo mô hình nhánh này từ checkpoint của nhánh khác.

### 1.3. Hành trình dữ liệu qua các lớp mạng CNN 1D
Với kích thước mini-batch $N_b$ (ví dụ: $N_b = 64$) và chiều dài cửa sổ $L = 128$:

```
Input Tensor: (N_b, 2, 128)
  │  [2 channels: I và Q]
  ▼
Conv1d(in=2, out=64, kernel=7, stride=1, padding=3)
  │  [Bảo toàn chiều dài: L_out = floor((128 + 2*3 - 7)/1) + 1 = 128]
  ▼
ReLU()
  │  [Kích hoạt phi tuyến tính: max(0, x), kích thước (N_b, 64, 128)]
  ▼
Conv1d(in=64, out=128, kernel=5, stride=1, padding=2)
  │  [Trích xuất đặc trưng sâu hơn: kích thước (N_b, 128, 128)]
  ▼
ReLU()
  │  [Kích thước (N_b, 128, 128)]
  ▼
AdaptiveAvgPool1d(1)
  │  [Lấy trung bình toàn bộ chiều dài miền thời gian/tần số: (N_b, 128, 1)]
  │  [Cho phép mô hình hỗ trợ L tùy ý mà không phụ thuộc vào kích thước 128 cố định]
  ▼
Flatten(start_dim=1)
  │  [Trải phẳng tensor thành vector đặc trưng: (N_b, 128)]
  ▼
Linear(in_features=128, out_features=64)
  │  [Lớp kết nối đầy đủ đầu tiên: (N_b, 64)]
  ▼
ReLU()
  │  [Kích thước (N_b, 64)]
  ▼
Dropout(p=0.3)
  │  [Triệt tiêu ngẫu nhiên 30% nơ-ron trong quá trình train để chống overfitting]
  ▼
Linear(in_features=64, out_features=K)
  │  [K là số lớp điều chế, ví dụ K=3: QPSK, 16QAM, 64QAM]
  ▼
Output Logits: (N_b, K)
```

### 1.4. Tính hàm mất mát và cập nhật trọng số
- **Hàm mất mát (Loss):** Sử dụng `nn.CrossEntropyLoss()`, trực tiếp nhận vector **logits** chưa chuẩn hóa và chỉ số lớp đúng (target class index $\in \{0, \dots, K-1\}$). **Không đặt hàm Softmax trước CrossEntropyLoss.**
- **Cập nhật trọng số:** Dùng thuật toán tối ưu `Adam` với tốc độ học `lr = 1e-3`. Đạo hàm riêng $\frac{\partial \mathcal{L}}{\partial w}$ được tính thông qua lan truyền ngược (backpropagation).
- **Dự đoán:** Khi suy luận (inference), hàm Softmax được áp dụng lên logits để cho ra phân bố xác suất $P(y = k | x)$:
  $$\hat{y} = \arg\max_k P(y = k | x)$$

---

## 2. Vai trò của ba tập dữ liệu và các chỉ số đánh giá

### 2.1. Phân chia tập dữ liệu
1. **Tập huấn luyện (Train split, 70%):** Dùng duy nhất để tính gradient và cập nhật trọng số mô hình qua các epoch.
2. **Tập kiểm định (Validation split, 15%):** Đánh giá mô hình sau mỗi epoch trong chế độ `model.eval()`. Dùng để theo dõi hiện tượng overfitting, lưu checkpoint có `val_loss` thấp nhất (`best.pt`) và kích hoạt dừng sớm (Early Stopping) khi `val_loss` không cải thiện sau `patience` epoch liên tiếp.
3. **Tập kiểm thử (Test split, 15%):** Không dùng để cập nhật trọng số hoặc lựa chọn siêu tham số/epoch/seed. Đánh giá sau khi đã cố định mô hình và chính sách thực nghiệm. Có thể chạy lại phép đánh giá cùng checkpoint để kiểm tra tính tái lập; kết quả test không được dùng để điều chỉnh mô hình.

Các tỷ lệ trên là mục tiêu; số mẫu thực tế có thể khác do làm tròn trong từng điều kiện. Luôn kiểm tra số lượng từng split của dataset.

### 2.2. Phân biệt Phân loại Điều chế (Accuracy) và Tỷ lệ lỗi bit (BER)
- **Độ chính xác AMC (Accuracy):** Tỷ lệ khung tín hiệu mà mạng CNN đoán đúng tên kiểu điều chế tổng thể (ví dụ: khung này phát bằng QPSK hay 16QAM). Mốc đoán ngẫu nhiên đều là $1/K$ (với $K=3$ là $33.3\%$).
- **Tỷ lệ lỗi bit của bộ thu (BER - Bit Error Rate):** Tỷ lệ số bit thông tin bị giải mã sai sau bước giải ánh xạ khi bộ thu biết kiểu điều chế. Baseline hiện tại không có mã hóa/giải mã kênh. BER phụ thuộc vào SNR và thuật toán cân bằng, không thay thế cho độ chính xác AMC.

---

## 3. Cấu trúc thư mục mã nguồn và kết quả

```text
Cnn/
├── model.py                  # CNN1D và API suy luận
├── data.py                   # Đọc/kiểm định dữ liệu và DataLoader
├── train.py                  # Huấn luyện độc lập theo nhánh và seed
├── evaluate.py               # Nạp checkpoint và đánh giá
├── plots.py                  # Biểu đồ và bảng so sánh
├── config.py                 # Cấu hình học
├── __main__.py               # CLI inspect-data, train, evaluate
├── configs/                  # cnn_smoke.json, cnn_baseline.json
├── tests/
└── README.md

outputs/cnn/<experiment>/
├── effective_config.json
├── dataset_manifest.json
├── training_summary.json
├── branch_A/seed_2026/        # best.pt, history, metadata, metrics và dự đoán
├── branch_B/seed_2026/
├── branch_C/seed_2026/
└── ...                       # So sánh A/B/C, accuracy theo SNR/kênh
```

Dataset và metadata không được sao chép vào từng thư mục kết quả. Manifest ghi bộ dữ liệu đã dùng và fingerprint để đối chiếu. Các prompt thiết kế đã chuyển sang [docs/specifications](../docs/specifications/); nguồn nghiên cứu xem [references/cnn_sources.md](../references/cnn_sources.md).

---

## 4. Hướng dẫn thực thi lệnh CLI (PowerShell)

Tất cả các lệnh đều được chạy từ thư mục gốc của dự án (`Code/`) với môi trường `.venv`. Mã OFDM nằm trực tiếp trong `ofdm/`; không cần thêm thư mục `src` vào Python path. Các ví dụ đặt `PYTHONPATH="."` để dùng gốc dự án:

### Bước 1: Kiểm tra bộ dữ liệu (`inspect-data`)
Kiểm tra cấu trúc file, nhãn lớp, tính toàn vẹn split, phân bố công suất và cảnh báo nếu thiếu split test:
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -m Cnn inspect-data --data data/smoke/cnn_smoke_216_v1/ofdm_baseline_demo.npz
```

### Bước 2: Huấn luyện ba nhánh A, B, C (`train`)
Huấn luyện độc lập 3 nhánh với cấu hình smoke (2 epoch, seed 2026):
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -m Cnn train --config Cnn/configs/cnn_smoke.json --data data/smoke/cnn_smoke_216_v1/ofdm_baseline_demo.npz --branches A B C --output-dir outputs/cnn/smoke
```

Thư mục đầu ra cần chưa có kết quả huấn luyện. Nếu `outputs/cnn/smoke` đã được sử dụng, chọn một tên mới, ví dụ `outputs/cnn/smoke_02`. Chương trình từ chối ghi đè cấu hình và checkpoint của lượt cũ. Thêm `--device cpu` nếu muốn chạy thử trên CPU.

`best.pt` luôn chứa epoch có validation loss thấp nhất. `min_delta` chỉ quy định mức cải thiện đủ để đặt lại bộ đếm dừng sớm; một epoch tốt hơn dù cải thiện nhỏ vẫn được chọn làm checkpoint tốt nhất.

Khi gọi API Python, `progress_callback` trả `False` sẽ hủy huấn luyện sau khi epoch hiện tại kết thúc. Checkpoint tốt nhất tính cả epoch vừa hoàn tất, lịch sử và kết quả từng nhánh đã chạy vẫn được lưu. `train_single_branch` và `train_pipeline` trả `status="cancelled"`; trạng thái này cũng được ghi trong `run_metadata.json` và từng mục của `training_summary.json`. Pipeline dừng các nhánh/seed còn lại. Khi hủy qua giao diện Web, hệ thống bỏ qua đánh giá tự động và đánh dấu các artifact của job là chưa hoàn tất.

*Mẹo:* Nếu chỉ muốn chạy riêng nhánh A:
```powershell
.\.venv\Scripts\python.exe -m Cnn train --config Cnn/configs/cnn_smoke.json --data data/smoke/cnn_smoke_216_v1/ofdm_baseline_demo.npz --branches A --output-dir outputs/cnn/smoke_branch_A
```

### Bước 3: Đánh giá mô hình trên tập kiểm thử (`evaluate`)
Nạp checkpoint `best.pt` đã lưu, tính toán Accuracy, Macro-F1, ma trận nhầm lẫn và biểu đồ so sánh:
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -m Cnn evaluate --run-dir outputs/cnn/smoke --data data/smoke/cnn_smoke_216_v1/ofdm_baseline_demo.npz --split test
```

Đánh giá kiểm tra SHA256 của cả NPZ lẫn JSON, mapping lớp, chiều dài cửa sổ và quy tắc chuẩn hóa so với checkpoint. Hãy dùng đúng dataset đã huấn luyện, không sửa split hoặc thay metadata rồi đánh giá như cùng thực nghiệm. Checkpoint cũ có thể dùng thông tin SHA256 trong `run_metadata.json` đi kèm; checkpoint thiếu thông tin đối chiếu sẽ báo lỗi rõ ràng.

Macro-F1 được tính trên toàn bộ mapping K lớp với `zero_division=0`; hàng confusion matrix không có mẫu được đánh dấu N/A. Baseline majority chọn lớp phổ biến nhất từ train rồi đo trên split đánh giá. Biểu đồ nhiều seed dùng trung bình theo seed, kèm thống kê độ lệch chuẩn, thay vì lấy kết quả của seed cuối.

### Bước 4: Chạy toàn bộ kiểm thử tự động (pytest)
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -m pytest Cnn/tests -v
```

---

## 5. Sử dụng mô hình trong Python (Inference API)

```python
import torch
from Cnn.model import CNN1D, predict, normalize_raw_iq
from Cnn.evaluate import load_model_checkpoint

# 1. Nạp checkpoint
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, ckpt = load_model_checkpoint("outputs/cnn/smoke/branch_C/seed_2026/best.pt", device=device)
class_names = ckpt["class_mapping"]  # ['QPSK', '16QAM', '64QAM']

# 2. Ví dụ chuẩn hóa raw I/Q thành tensor kích thước (2, 128)
# Nếu lấy mẫu từ NPZ OFDM thì dữ liệu đã chuẩn hóa, dùng trực tiếp.
sample_tensor = normalize_raw_iq(torch.randn(2, 128))

# 3. Suy luận
result = predict(model, sample_tensor, class_names=class_names, device=device)
print(f"Dự đoán: {result['predicted_class']}")
print(f"Xác suất: {result['probabilities']}")
```

---

## 6. Mở rộng cho các thực nghiệm lớn tiếp theo

Khi chuyển từ chạy thử (smoke run) sang huấn luyện thực nghiệm chính thức:
1. **Sinh bộ dữ liệu đầy đủ:** Sinh tập dữ liệu với dải SNR mở rộng `[-10, 20] dB` và số khung lớn hơn (ví dụ 100 khung/điều kiện) qua lệnh:
   ```powershell
   $env:PYTHONPATH="."
   .\.venv\Scripts\python.exe -m ofdm generate --config ofdm/configs/ofdm_baseline.json --num-frames 100 --snr-mode full --output-dir data/research/full_experiment
   ```
2. **Sử dụng cấu hình baseline:** Dùng file `Cnn/configs/cnn_baseline.json` với 50 epochs tối đa, patience=8 và chạy trên 3 seed ngẫu nhiên độc lập `[2026, 2027, 2028]`:
   ```powershell
   .\.venv\Scripts\python.exe -m Cnn train --config Cnn/configs/cnn_baseline.json --data data/research/full_experiment/ofdm_baseline_full.npz --branches A B C --output-dir outputs/cnn/full_baseline
   ```
