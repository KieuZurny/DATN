# Kho dữ liệu OFDM/CNN

Đây là nơi lưu **dataset dùng chung cho CLI và Web**. Checkpoint, biểu đồ, lịch sử học và database nằm ở [`../outputs/`](../outputs/README.md).

## Các nhóm dữ liệu

- `smoke/`: bộ nhỏ để kiểm tra chương trình chạy đúng quy trình.
- `demo/`: bộ minh họa, thực hành và kiểm tra giao diện.
- `research/`: bộ phục vụ thử nghiệm nghiên cứu. Có mặt ở đây **không đồng nghĩa** đã đủ lớn hoặc đã được chọn làm kết quả báo cáo.
- `imported/`: dữ liệu nhập vào bằng Web, chưa được xác nhận mục đích nghiên cứu.

Mỗi dataset giữ nguyên một cặp `<tên>.npz` và `<tên>_meta.json` cạnh nhau. Báo cáo `<tên>_quality_report.json` là tài liệu đi kèm nếu có. Không đổi tên riêng một file trong cặp. Không chỉnh metadata của một thí nghiệm đã huấn luyện vì việc này làm thay đổi hash kiểm tra nguồn gốc.

## Danh mục sau khi sắp xếp ngày 15/11/2026

| Thư mục | Dataset ID trên Web | Khung | Train / Val / Test | SNR (dB) | Mục đích / hạn chế |
|---|---|---:|---|---|---|
| [`demo/demo_90_v1/`](demo/demo_90_v1/) | `ds_672e95d6d1` | 90 | 72 / 18 / 0 | 0, 10, 20 | Demo cũ; không có tập test, không dùng đánh giá CNN trên test |
| [`smoke/cnn_smoke_216_v1/`](smoke/cnn_smoke_216_v1/) | `ds_2c5647f307` | 216 | 144 / 36 / 36 | 0, 10, 20 | Kiểm tra quy trình huấn luyện/đánh giá |
| [`demo/ds_10160a675d/`](demo/ds_10160a675d/) | `ds_10160a675d` | 180 | 126 / 36 / 18 | 0, 10, 20 | Demo tạo bằng Web |
| [`research/ds_bb6fca60ef/`](research/ds_bb6fca60ef/) | `ds_bb6fca60ef` | 960 | 672 / 192 / 96 | −10 đến 20, bước 2 | Thử nghiệm đủ dải SNR; chỉ 10 khung mỗi tổ hợp lớp × kênh × SNR |

Các bộ trên đều có QPSK/16QAM/64QAM, hai kênh AWGN/Rayleigh và A/B/C dạng float32 `(N,2,128)`. A/B/C là các nhánh của cùng khung, không phải ba bộ độc lập. Nhãn và split đã nằm trong NPZ; không cần nhân bản thành thư mục train/val/test.

`ds_ff1d3bb247` trước đây là mục đăng ký trùng của bộ smoke 216. ID này vẫn được Web nhận và chuyển về `ds_2c5647f307`; không có dataset bị xóa.

## Cách sử dụng

```powershell
$env:PYTHONPATH = '.'
.\.venv\Scripts\python.exe -m Cnn inspect-data --data data/smoke/cnn_smoke_216_v1/ofdm_baseline_demo.npz
.\.venv\Scripts\python.exe -m ofdm generate --num-frames 20 --snr-mode demo
```

Lệnh sinh dữ liệu không chỉ định `--output-dir` sẽ tạo thư mục riêng cho mỗi lần chạy dưới `demo/` hoặc `research/`. Khi tự chọn đường dẫn, dùng tên mới cho từng thí nghiệm; CLI từ chối ghi đè cặp dataset đã có.

Trên Web, chọn rõ dataset trước khi chạy CNN. Danh mục kỹ thuật và liên kết run được quản lý trong database; bảng này là hướng dẫn cho người đọc, không phải một registry thứ hai để chương trình ghi đè.

Khi bổ sung bộ chính thức, ghi lại dataset ID, mục đích, cấu hình, seed, số mẫu/split và thí nghiệm sử dụng nó. Giữ nguyên các bộ cũ đã được dẫn trong báo cáo.
