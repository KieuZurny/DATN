> Tài liệu lưu trữ theo thời điểm viết. Không dùng nguyên nội dung này để triển khai lại bản hiện tại hoặc kết luận lỗi vẫn còn. Đường dẫn, lệnh chạy và phạm vi chức năng hiện hành xem [README dự án](../../README.md).

# Tài liệu Kỹ thuật: Hợp đồng Tích hợp Giai đoạn 2 (CNN Nhận dạng Điều chế)

Tài liệu này quy định chi tiết 5 hợp đồng dữ liệu và giao diện lập trình (`Web/backend/adapters/cnn_contract.py`) dùng để kết nối bộ tạo dữ liệu vật lý OFDM (`src/ofdm`) với bộ huấn luyện và đánh giá mạng nơ-ron tích chập (CNN) ở Giai đoạn 2.

---

## 1. Hợp đồng Bộ dữ liệu (`DatasetManifest`)

Mô tả một bộ dữ liệu OFDM đa nhánh đã vượt qua kiểm định toàn vẹn (`validate_dataset_bundle`):

| Trường dữ liệu | Kiểu | Ý nghĩa kỹ thuật |
|---|---|---|
| `dataset_id` | `str` | Mã định danh duy nhất của bộ dữ liệu trong hệ thống |
| `fingerprint` | `str` | Mã băm SHA-256 của tệp `.npz` đảm bảo truy vết bất biến |
| `schema_version` | `str` | Phiên bản cấu trúc dữ liệu (mặc định `"1.0.0"`) |
| `modulations` | `List[str]` | Danh sách các lớp điều chế (`["QPSK", "16QAM", "64QAM"]`) |
| `label_mapping` | `Dict[str, int]` | Ánh xạ nhãn số (`{"QPSK": 0, "16QAM": 1, "64QAM": 2}`) |
| `input_shape` | `Tuple[int, int]` | Kích thước mỗi mẫu đầu vào CNN: `(2, 128)` tương ứng 2 kênh `(I, Q)` × `128` điểm |
| `dtype` | `str` | Kiểu số thực dấu phẩy động `"float32"` |
| `normalization` | `str` | Chuẩn hóa công suất RMS đơn vị trên từng cửa sổ: `z / sqrt(mean(|z|^2) + norm_epsilon)` |
| `split_counts` | `Dict[str, int]` | Số lượng mẫu trong các tập `train`, `val`, `test` (cô lập theo `frame_id`) |

---

## 2. Hợp đồng Cấu hình Huấn luyện (`TrainConfig`)

Cấu hình huấn luyện CNN được giữ độc lập với `OFDMConfig`:

| Trường dữ liệu | Kiểu | Mặc định | Ràng buộc hợp lệ |
|---|---|---|---|
| `architecture` | `str` | `"custom_1d_cnn_baseline"` | Tên kiến trúc mô hình |
| `branch` | `str` | `"C"` | `"A"`, `"B"`, `"C"` hoặc `"ABC_fusion"` |
| `dataset_id` | `str` | `""` | Mã bộ dữ liệu hợp lệ đã đăng ký |
| `optimizer` | `str` | `"adam"` | `"adam"`, `"adamw"`, `"sgd"` |
| `learning_rate` | `float` | `0.001` | Số thực dương trong khoảng `(0, 1.0]` |
| `weight_decay` | `float` | `0.0001` | Số thực không âm |
| `batch_size` | `int` | `64` | Số nguyên dương |
| `epochs` | `int` | `30` | Số nguyên dương |
| `seed` | `int` | `2026` | Hạt giống tái lập quá trình khởi tạo trọng số và chia batch |
| `device` | `str` | `"auto"` | `"auto"`, `"cpu"`, `"cuda"` |
| `checkpoint_metric` | `str` | `"val_macro_f1"` | Chỉ được chọn trên tập validation (`"val_loss"`, `"val_accuracy"`, `"val_macro_f1"`), tuyệt đối không chọn trên tập `test` |

---

## 3. Giao diện Bộ Huấn luyện (`TrainerAdapter`)

```python
class TrainerAdapter(ABC):
    @abstractmethod
    def is_available(self) -> Tuple[bool, str]:
        """Trả về trạng thái sẵn sàng (True/False) kèm lý do."""

    @abstractmethod
    def train(
        self,
        dataset_manifest: DatasetManifest,
        train_config: TrainConfig,
        epoch_callback: Optional[Callable[[int, Dict[str, float]], bool]] = None,
    ) -> ModelManifest:
        """Huấn luyện trên split='train', đánh giá chọn trọng số trên split='val' và lưu ModelManifest."""
```

---

## 4. Hợp đồng Trọng số Mô hình (`ModelManifest`)

Lưu trữ thông tin truy vết của một checkpoint CNN sau khi huấn luyện:

- `model_id`, `train_run_id`, `dataset_id`, `dataset_fingerprint`
- `architecture`, `architecture_version`, `num_parameters`
- `branch` (`A`, `B`, hoặc `C`), `input_shape` (`[2, 128]`), `label_mapping`
- `checkpoint_path`, `checkpoint_sha256`, `best_epoch`, `selection_metric`, `selection_metric_value`

---

## 5. Giao diện Bộ Đánh giá (`EvaluatorAdapter`)

```python
class EvaluatorAdapter(ABC):
    @abstractmethod
    def is_available(self) -> Tuple[bool, str]:
        """Trả về trạng thái sẵn sàng (True/False) kèm lý do."""

    @abstractmethod
    def evaluate(
        self,
        model_manifest: ModelManifest,
        dataset_manifest: DatasetManifest,
        target_split: str = "test",
    ) -> Dict[str, Any]:
        """Đánh giá mô hình trên tập chỉ định (không rò rỉ H_true hay nhãn phát);
        trả về accuracy tổng thể, macro-F1, ma trận nhầm lẫn C_ij và đường cong accuracy theo SNR."""
```
