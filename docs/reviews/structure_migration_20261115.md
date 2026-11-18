# Sắp xếp cấu trúc đề tài — 15/11/2026

> Cập nhật tiếp theo theo yêu cầu quản lý thư mục: mã `src/ofdm/` đã được đưa ra thẳng `ofdm/`, cấu hình `configs/` chuyển vào `ofdm/configs/`. Không tạo tầng lồng `ofdm/ofdm`. Import và lệnh `python -m ofdm` giữ nguyên. Các phần bên dưới ghi lại giai đoạn sắp xếp dữ liệu trước đó; README gốc là sơ đồ hiện hành.

Workspace `OFDM_CNN_Lab.code-workspace` ở gốc dự án cung cấp 9 nhóm Explorer có thứ tự; `.vscode/settings.json` tắt Compact Folders và ẩn cache/thư viện cài lại được. Đây là nhãn hiển thị, không phải các bản sao thư mục. Các mục dữ liệu và kết quả vẫn hiện đầy đủ. Bản sao lưu mã/cấu hình trước lần đổi package ở `.tmp/ofdm-package-move-20261115/`.

Xác minh sau lần đổi package: **190 bài kiểm thử đạt**, lệnh `python -m ofdm validate` đạt đủ 6 nhóm kiểm chứng vật lý, 119 kiểm tra HTTP vẫn thành công. Nội dung JSON baseline giữ nguyên SHA-256. Backend tải cấu hình từ vị trí mới kể cả khi working directory ở ngoài dự án. Các alias `src/ofdm/` và `configs/` vẫn được bộ phân giải đường dẫn nhận khi đọc tham chiếu cũ. Thư mục `tools/` không còn trong lần cập nhật này; không tự khôi phục phần công cụ ngoài yêu cầu.

## Kết quả

Mã OFDM vẫn ở `src/ofdm/`, mã CNN ở `Cnn/`, mã Web ở `Web/`; giữ nguyên import và thuật toán. Dataset được gom vào `data/`, kết quả vào `outputs/`, tài liệu vào `docs/`, nguồn tham khảo vào `references/`. Không xóa dataset, checkpoint, kết quả hoặc tài liệu nguồn.

| Vị trí cũ | Vị trí mới |
|---|---|
| `data/demo_small/` | `data/demo/demo_90_v1/` |
| `data/cnn_smoke/` | `data/smoke/cnn_smoke_216_v1/` |
| `Web/runs/datasets/ds_10160a675d/` | `data/demo/ds_10160a675d/` |
| `Web/runs/datasets/ds_bb6fca60ef/` | `data/research/ds_bb6fca60ef/` |
| `Cnn/runs/`, `Web/runs/cnn/` | `outputs/cnn/` |
| `Web/runs/` (database, artifacts, preset, tmp) | `outputs/web/` |
| `demo_output/` | `outputs/ofdm/demo/` |
| `Web/HUONG_DAN_SU_DUNG.md` | `docs/usage/HUONG_DAN_SU_DUNG.md` |
| Prompt và hợp đồng OFDM/CNN/Web | `docs/specifications/` |
| Các review lịch sử | `docs/reviews/` |
| Bản thảo, bản Word đã chỉnh | `docs/thesis/` |
| Các gói tài liệu ZIP hỗn hợp | `docs/archive/` |
| Bài báo PDF và văn bản trích xuất | `references/papers/` |
| `Ofdm/CommPy/`, `Ofdm/radioml-dataset/` | `references/CommPy/`, `references/radioml-dataset/` |
| Công cụ chuyển PDF/Word | `tools/document-conversion/` |
| `tools/obs-*` | `tools/auxiliary/obs-*` |

`Ofdm/` cũ được bỏ sau khi chuyển hết nội dung. Thư mục `Test/`, `configs/`, `Cnn/configs/` và cấu trúc `branch_*/seed_*` được giữ để tránh thay đổi không cần thiết trong luồng thực thi.

## Quản lý dataset và tương thích lịch sử

- Giữ nguyên 4 bộ dữ liệu và mọi file NPZ, metadata, quality report.
- Gộp mục đăng ký `ds_ff1d3bb247` vào `ds_2c5647f307`; ID cũ được phân giải qua `dataset_aliases`. Các liên kết run/artifact được cập nhật.
- Tên hiển thị mới: `demo_90_v1`, `cnn_smoke_216_v1`, `ofdm_demo_180_v1`, `ofdm_fullsnr_960_v1`. Không sửa tên hoặc nội dung trong metadata khoa học cũ.
- Giữ 19 lượt chạy và 82 mục artifact; các file được tải lại thành công qua API.
- Database/manifest mới lưu đường dẫn trong dự án theo dạng tương đối. API phân giải về đường dẫn thực khi dùng. File ngoài dự án vẫn dùng đường dẫn tuyệt đối.
- `src/ofdm/project_paths.py` giữ alias các vị trí cũ; các ID `fs_cnn_*` vẫn truy xuất được mô hình đã chuyển.
- Web quét lại giữ ID, ngày tạo và run nguồn. Upload lại cùng cặp NPZ/metadata được dùng lại, không tạo thêm một bản lưu.
- Khi có nhiều bộ dữ liệu/checkpoint, backend yêu cầu lựa chọn cụ thể thay vì tự lấy file đầu tiên. Chi tiết lượt CNN trả tên dataset từ manifest/fingerprint và giao diện hiển thị đúng nguồn.

## Đầu ra mới

- OFDM CLI không chỉ định đầu ra dataset sẽ tạo thư mục riêng dưới `data/demo/` hoặc `data/research/` theo SNR mode; từ chối ghi đè một bundle đã có.
- CNN CLI mặc định `outputs/cnn/smoke`; nên truyền tên mới cho mỗi thí nghiệm. Huấn luyện vẫn từ chối ghi đè lượt cũ.
- Web và CLI cùng dùng `outputs/cnn/` trong chế độ bình thường.
- `OFDM_WEB_RUNS_DIR` vẫn cô lập runtime/dataset/CNN cho kiểm thử; `OFDM_DATA_DIR` và `OFDM_CNN_RUNS_DIR` cho phép chọn kho riêng của backend.

## Xác minh

- Bộ kiểm thử OFDM + CNN + Web backend: **188 bài đạt**.
- Build TypeScript/Vite thành công.
- SHA-256 của **192 file dataset, checkpoint, history/metrics và artifact** khớp với bản trước khi chuyển; không thiếu file theo registry; SQLite integrity check `ok`.
- Tài liệu và nguồn tham khảo: **185 file cần giữ nguyên** có checksum không đổi; 211 file được tổ chức lại.
- **119 kiểm tra HTTP** thành công: trang/asset, 4 dataset và khung mẫu, ID cũ, 2 lượt CNN đã lưu, suy luận bằng checkpoint cũ, 19 lượt chạy và 82 mục tải artifact.
- Chrome ở kích thước 1440×1000: cả 6 màn hình mở được, không có exception JavaScript chưa xử lý và không có tràn ngang.

Các kiểm tra này xác nhận các luồng đã thực hiện, không thay thế đánh giá chất lượng học của CNN hoặc thử mọi cấu hình tùy ý. Vite còn cảnh báo kích thước chunk Plotly khoảng 4,7 MB; đây là thư viện biểu đồ, build vẫn thành công.

Hai liên kết tới bản Word gốc `1_1.docx`, `1_2.docx` đã thiếu từ trước trong văn bản trích lịch sử. Giữ nguyên trích dẫn và ghi chú trong `references/README.md`, không tự gán chúng cho tài liệu khác.

## Sao lưu và đề xuất xóa

Xem [hướng dẫn sao lưu và dọn dẹp](../usage/SAO_LUU_VA_DON_DEP.md). Các ứng viên gồm cache, môi trường cài lại được, file pytest tạm và gói ZIP cần đối chiếu. Chưa tự xóa các bản Word, ZIP, ảnh kết quả hoặc dataset cũ.

Bản trước migration: `.tmp/structure-migration-20261115/before.zip` — 541 file, khoảng 86,5 MiB dữ liệu chưa nén; ZIP đã kiểm tra tính toàn vẹn. `before-manifest.json`, `migration-report.json`, `integrity-report.json`, `http-results.json`, `browser-results.json` cùng thư mục lưu bằng chứng. Mapping tài liệu và hash ở `.tmp/docs-layout-plan.json`.

Công cụ `tools/project/migrate_layout.py` lưu sơ đồ chuyển và có thể xem bằng cách chạy không có `--apply`. Không dùng nó để di chuyển những thí nghiệm mới tùy ý. Bản sao `before.zip` cần giữ tới khi đã sao lưu độc lập và xác nhận hệ thống mới hoạt động.
