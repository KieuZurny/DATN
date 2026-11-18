> Tài liệu lưu trữ theo thời điểm viết. Không dùng nguyên nội dung này để triển khai lại bản hiện tại hoặc kết luận lỗi vẫn còn. Đường dẫn, lệnh chạy và phạm vi chức năng hiện hành xem [README dự án](../../README.md).

# Kiểm tra và sửa logic CNN

Ngày hoàn thành: 11/11/2026. Phạm vi: mã nguồn, CLI, tài liệu và kiểm thử trong `Cnn/`. Mã nguồn OFDM, dữ liệu và các lượt chạy đã có được giữ nguyên.

## Những lỗi đã sửa

| Phần | Lỗi trước khi sửa | Hành vi sau khi sửa |
| --- | --- | --- |
| `train.py` | Dùng `min_delta` đồng thời chọn checkpoint, có thể bỏ qua epoch có validation loss thấp hơn. | `best.pt` luôn lấy minimum validation loss; `min_delta` chỉ điều khiển bộ đếm dừng sớm. |
| `train.py`, `config.py` | Có thể ghi đè cấu hình/checkpoint khi dùng lại thư mục, branch hoặc seed trùng nhau. | Từ chối lượt chạy trùng và kết quả đã có; kiểm tra cấu hình trước khi ghi. |
| `train.py` | API huấn luyện trực tiếp chưa kiểm tra validation đúng nhánh hoặc trùng frame ID. | Kiểm tra nhánh, mapping lớp, chiều dài và tính rời nhau của train/validation. |
| `train.py`, `evaluate.py` | Có lưu checksum trong metadata nhưng không thực sự kiểm tra khi đánh giá. | Checkpoint mới lưu SHA256 NPZ/JSON, cấu hình và epsilon chuẩn hóa; đánh giá đối chiếu cả checksum, mapping lớp, L và chuẩn hóa. |
| `evaluate.py` | Macro-F1 thay đổi tập lớp theo dữ liệu quan sát; model API trực tiếp có thể còn bật dropout; SNR bị làm tròn khiến mất nhóm. | Dùng đủ K lớp với `zero_division=0`, eval mode và kiểm tra logits hữu hạn; nhóm theo SNR thực tế. |
| `evaluate.py` | Majority baseline chọn lớp phổ biến nhất trên test. | Chọn lớp majority từ train rồi đo trên split đánh giá. |
| `evaluate.py`, `plots.py` | Đường cong nhiều seed bị ghi đè bởi seed cuối; mốc ngẫu nhiên viết cứng 3 lớp. | Tổng hợp mean/std thực tế, K lấy từ metadata; kiểm tra cùng mapping, kiến trúc, frame/nhãn và tập seed khi so sánh. Std dùng `ddof=0`, ghi trong kết quả. |
| `data.py` | Ép nhãn số thực sang số nguyên, nhận nhãn 2D hoặc tensor phức và có thể mất phần ảo. | Từ chối đầu vào sai; kiểm tra tên lớp, SNR trong metadata và nhóm nguồn không vượt split; giữ L đúng cho split rỗng. |
| `plots.py` | Hàng confusion matrix không có mẫu được trình bày như giá trị đo bằng 0. | Hiển thị N/A; đường cong có dải std và khoảng trống khi thiếu nhóm. |
| `model.py` | Predict có thể bỏ phần ảo, trả xác suất NaN hoặc không khớp tên lớp; shape trace/benchmark luôn dùng float32 và benchmark làm đổi mode. | Kiểm tra đầu vào, mapping và logits; dùng dtype/device của model, khôi phục mode/device sau predict/benchmark, kể cả khi lỗi. |
| `model.py`, `config.py` | Kernel chẵn không giữ chiều dài như mô tả; chuẩn hóa int16 có thể tràn khi bình phương. | Baseline chỉ nhận kernel lẻ; nâng dtype trước tính công suất, kiểm tra epsilon; chặn số vòng benchmark bằng 0. |
| `__main__.py` | Một số lỗi cấu hình/đầu vào chỉ kết thúc bằng traceback. | In thông báo lỗi rõ và mã thoát khác 0. |

Checkpoint cũ được hỗ trợ khi có `run_metadata.json` hợp lệ chứa checksum và thông tin chuẩn hóa có thể đối chiếu. Checkpoint thiếu bằng chứng về dataset không được âm thầm đánh giá như cùng thực nghiệm. Việc nạp model độc lập vẫn tách khỏi kiểm tra dataset của bước evaluate.

## Kiểm chứng

Lệnh chạy tại thư mục gốc `Code`, trong môi trường `.venv`:

```powershell
$env:PYTHONPATH="src"
$env:OMP_NUM_THREADS="2"
$env:MKL_NUM_THREADS="2"
.\.venv\Scripts\python.exe -m pytest Cnn/tests Test -q -p no:cacheprovider
```

Kết quả: **132 passed**. Đã bổ sung kiểm thử hồi quy cho các lỗi checkpoint/min_delta, ghi đè run, seed/config sai, nhãn và metadata sai, split rỗng/rò rỉ, fingerprint/L/chuẩn hóa không khớp, nhóm SNR lẻ, baseline majority, tổng hợp nhiều seed, dtype và trạng thái suy luận. Các kiểm thử dữ liệu/đánh giá CNN sử dụng fixture tạm tự sinh.

Đã chạy thêm pipeline thực tế trên CPU, 2 epoch, seed 2026, ba model A/B/C độc lập, dùng `data/smoke/cnn_smoke_216_v1/ofdm_baseline_demo.npz`. Tập này có 216 khung: 144 train, 36 validation, 36 test.

```powershell
.\.venv\Scripts\python.exe -m Cnn train --config Cnn/configs/cnn_smoke.json --data data/smoke/cnn_smoke_216_v1/ofdm_baseline_demo.npz --branches A B C --device cpu --max-epochs 2 --output-dir outputs/cnn/logic_review_20261111_364790ba
.\.venv\Scripts\python.exe -m Cnn evaluate --run-dir outputs/cnn/logic_review_20261111_364790ba --data data/smoke/cnn_smoke_216_v1/ofdm_baseline_demo.npz --split test --device cpu
```

| Nhánh | Best epoch theo validation loss | Accuracy trên 36 mẫu test | Macro-F1 |
| --- | ---: | ---: | ---: |
| A | 2 | 27,78% | 0,2002 |
| B | 2 | 30,56% | 0,1560 |
| C | 2 | 33,33% | 0,1667 |

Đây là smoke test để xác nhận luồng học, lưu/nạp checkpoint và xuất kết quả; chưa phải đánh giá hiệu năng chính thức hoặc căn cứ chọn nhánh tốt nhất. Chưa chạy huấn luyện dài, nhiều seed trên tập lớn hoặc kiểm chứng thực thi CUDA.

## Xem kết quả

- [Tổng hợp từng model](../../outputs/cnn/logic_review_20261111_364790ba/summary_comparison_test.csv).
- [Thống kê theo seed và nhóm](../../outputs/cnn/logic_review_20261111_364790ba/summary_aggregate_test.json).
- [Accuracy theo SNR](../../outputs/cnn/logic_review_20261111_364790ba/accuracy_vs_snr_overall_test.png).
- [Kết quả AWGN](../../outputs/cnn/logic_review_20261111_364790ba/accuracy_vs_snr_awgn_test.png) và [Rayleigh](../../outputs/cnn/logic_review_20261111_364790ba/accuracy_vs_snr_rayleigh_test.png).

Trong mỗi `branch_A/seed_2026`, `branch_B/seed_2026`, `branch_C/seed_2026` có `best.pt`, `history.csv`, `run_metadata.json`, dự đoán từng khung, metrics, confusion matrices toàn test/theo kênh và hình diễn biến huấn luyện.

Hướng dẫn chạy được cập nhật trong [README.md](../../Cnn/README.md). Khi chạy lại huấn luyện, chọn thư mục output mới để bảo toàn lượt chạy cũ.
