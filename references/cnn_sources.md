# Chỉ dẫn nguồn cho CNN nhận dạng điều chế OFDM

Nguồn được đối chiếu ngày 10/11/2026; đường dẫn cập nhật ngày 15/11/2026. File này nằm trong `references/`; mã CNN nằm trong `Cnn/` ở gốc dự án. Các liên kết tài liệu tính từ file này; đường dẫn mã nguồn ghi theo thư mục gốc `Code`. Mã nguồn, cấu hình, kiểm thử và kết quả CNN lần lượt đặt tại `Cnn/`, `Cnn/configs/`, `Cnn/tests/` và `outputs/cnn/`.

## Tài liệu trong dự án

| Nguồn | Phần đã đọc trong bản Markdown | Cách sử dụng |
| --- | --- | --- |
| [Convolutional Radio Modulation Recognition Networks](<papers/text/Convolutional Radio Modulation Recognition Networks.md>) | Mục 2.2, trang PDF 3; mục 4.2, trang PDF 7–8; mục 4.3, trang PDF 8; mục 5–6, trang PDF 9–11 | Biểu diễn hai hàng I/Q, ý tưởng CNN học đặc trưng, huấn luyện bằng cross entropy/Adam, chọn mô hình theo validation, đánh giá theo SNR/confusion matrix và chi phí. |
| [Radio Machine Learning Dataset Generation with GNU Radio](<papers/text/Radio Machine Learning Dataset Generation with GNU Radio.md>) | Mục 2.2–2.3, trang PDF 3; mục 2.4–2.5 và 3.1, trang PDF 4 | Tổ chức cửa sổ I/Q, nhãn điều chế/SNR và phân biệt cấu hình RadioML với dữ liệu OFDM. |
| Bản trích hệ thống OFDM và I/Q `1_1.md` (nguồn lịch sử, hiện không còn trong kho) | Mục 1.2.4 | Ba CNN độc lập cho A/B/C; cùng khung, kênh, nhiễu, split, kiến trúc ban đầu và ngân sách huấn luyện. |

Các số trang là mốc `Trang PDF N` của bản trích, có thể khác số in trên tài liệu. Đã đọc bản Markdown, chưa đối chiếu hình kiến trúc trong PDF ở lượt tạo prompt này. Hình/công thức chưa trích đầy đủ không được dùng để suy đoán kernel, stride hoặc padding nguyên bản.

CNN 1D đề xuất trong [cnn_build_prompt.md](../docs/specifications/cnn_build_prompt.md) dùng I/Q làm hai channel. Đây là baseline điều chỉnh cho đồ án; bài Convolutional dùng CNN 2D hẹp. Chưa có căn cứ gọi kiến trúc đề xuất là tái lập chính xác VT-CNN2. Các kết quả RadioML 11 lớp trong bài không phải ngưỡng nghiệm thu hoặc kết quả có thể so trực tiếp với ba lớp OFDM hiện tại.

## Tài liệu triển khai chính thức

Đã tra cứu các trang PyTorch 2.11, tương ứng phiên bản thư viện được phát hiện trong `.venv` tại lúc tạo prompt:

- [Conv1d](https://docs.pytorch.org/docs/2.11/generated/torch.nn.Conv1d.html): giao diện đầu vào theo batch, channel và chiều dài; phù hợp cho tensor hai kênh I/Q `(N,2,L)`.
- [CrossEntropyLoss](https://docs.pytorch.org/docs/2.11/generated/torch.nn.CrossEntropyLoss.html): nhận logits chưa chuẩn hóa và có thể dùng target là chỉ số lớp. Baseline không đặt Softmax trước loss này.
- [Reproducibility](https://docs.pytorch.org/docs/2.11/notes/randomness.html): kiểm soát seed, nguồn ngẫu nhiên và giới hạn tái lập giữa phiên bản, nền tảng, CPU/GPU.

Các tài liệu này xác nhận cách dùng API; kiến trúc 64/128 filters, learning rate, dropout, số epoch và seed trong prompt là đề xuất thực nghiệm, chưa được tối ưu hoặc chứng minh hiệu quả.

## Mã và dữ liệu cần đối chiếu

- [ofdm/dataset.py](../ofdm/dataset.py): `load_dataset`, `validate_dataset_bundle`, `generate_dataset`, `simulate_single_frame` và `normalize_window_rms`. Đọc API hiện tại, không dựa vào mô tả cũ nếu code đã thay đổi.
- [ofdm/receiver.py](../ofdm/receiver.py): vị trí lấy A/B/C và cách tạo nhánh C từ preamble; không đưa kênh thật/nhãn payload vào đầu vào CNN.
- [ofdm/configs/ofdm_baseline.json](../ofdm/configs/ofdm_baseline.json): cấu hình OFDM đề xuất, gồm thứ tự điều chế và quy ước FFT.
- `data/demo/demo_90_v1/ofdm_baseline_demo.npz` và JSON đi kèm: lúc kiểm tra có 90 mẫu, gồm 72 train, 18 validation và 0 test. Chỉ dùng như ví dụ dữ liệu; cần kiểm tra lại trước mỗi lần sử dụng. Không dùng validation thay test.
- [ofdm_implementation_review.md](../docs/reviews/ofdm_implementation_review.md): bản rà soát lịch sử. Một số phần đã được thay đổi trong code; cần kiểm chứng trạng thái hiện tại trước khi kết luận lỗi còn tồn tại.

## Quy tắc so sánh

- Giữ nguyên mapping lớp và split từ dataset; kiểm tra tính độc lập ở cấp khung/nhóm nguồn. Metadata SNR/kênh/ID chỉ dùng kiểm tra và phân tích kết quả.
- Ba nhánh dùng cùng kiến trúc và cùng chính sách huấn luyện, mỗi nhánh có model/optimizer riêng. Chọn checkpoint bằng validation; không chọn theo test.
- Báo accuracy/macro-F1, confusion matrix, số mẫu và kết quả theo SNR/kênh; tách kết quả chạy thử khỏi thực nghiệm chính thức.
- Không mặc định nhánh C tốt nhất hoặc A mất thông tin điều chế. Chi phí suy luận CNN phải được phân biệt với chi phí toàn bộ xử lý thu.
