# Sao lưu và đề xuất dọn file

## Nên mang theo khi sao lưu

Giữ `ofdm/` (bao gồm `ofdm/configs/`), `Cnn/`, `Web/` (trừ thư viện cài lại được), `Test/`, `data/`, `outputs/`, `docs/`, `references/`, README và các file requirements/lockfile. Nếu bổ sung công cụ ngoài đề tài, nên sao lưu riêng để không lẫn với code và dữ liệu nghiên cứu.

Trước khi sao lưu database, dừng Web và chờ tác vụ CNN kết thúc. Sau khi tải lên Drive, thử tải lại và kiểm tra các cặp dataset, checkpoint và database.

## Các phần có thể bỏ khỏi bản sao hoặc dọn sau

| Vị trí | Có thể bỏ khi nào? | Hệ quả |
|---|---|---|
| Các `__pycache__/`, `.pytest_cache/` | Sau khi dừng tác vụ | Python/pytest tự tạo lại |
| `Web/frontend/node_modules/` | Có `package-lock.json` và có thể cài lại | Chạy `npm.cmd ci` trước khi build |
| `.venv/` | Có requirements và có thể cài lại Python/thư viện | Phải tạo lại môi trường trước khi chạy; không cần xóa khỏi máy đang dùng |
| `Web/frontend/dist/` | Không cần mở Web ngay, có thể build lại | Chạy `npm.cmd run build` trước khi mở cổng 8000 |
| `.tmp/` | Đã xem xét ảnh/log, test và bản sao lưu bên trong | Không xem toàn bộ là vô giá trị: chứa backup trước migration |
| `outputs/web/tmp/` | Web đã dừng, không còn tác vụ và không cần chẩn đoán cũ | Cache và file pytest tạm có thể tạo lại |

Không dọn bằng cách xóa hàng loạt mọi file `.npz`, `.json`, `.png`, `.csv` hoặc `.pt`: các phần mở rộng này cũng chứa dataset, cấu hình và kết quả nghiên cứu cần giữ.

## Những phần chỉ đề xuất xem xét, chưa xóa

- `data/demo/demo_90_v1/`: demo cũ không có tập test. Có thể bỏ khỏi bộ thí nghiệm mới, nhưng trước đó phải kiểm tra có được dẫn trong tài liệu hoặc lịch sử run không.
- ZIP/bản Word theo phiên bản trong `docs/thesis/` và gói tài liệu trong `references/`: chỉ bỏ sau khi so nội dung, xác nhận đã có bản giải nén đầy đủ và không cần lịch sử chỉnh sửa.

## Bản sao lưu trước khi sắp xếp

`.tmp/structure-migration-20261115/before.zip` lưu mã nguồn, dataset, checkpoint, database và tài liệu trước khi đổi cấu trúc; các thư viện và cache được loại khỏi ZIP. `before-manifest.json` chứa SHA-256 từng file. `migration-report.json` ghi các bước chuyển và ID dataset đã gộp.

Giữ bản sao này đến khi đã kiểm tra Web/CLI và có một bản sao độc lập trên Drive/ổ ngoài. Đây là bản trước migration, không phải bản cập nhật cuối cùng của dự án.

## Khôi phục môi trường trên máy khác

Tại thư mục `Code/`, dùng Python 3.12 và Node.js/npm:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-all.txt
Push-Location Web/frontend
npm.cmd ci
npm.cmd run build
Pop-Location
powershell -NoProfile -ExecutionPolicy Bypass -File Web/scripts/start-backend.ps1
```

Mở `http://127.0.0.1:8000`. Không phục hồi `.venv` của máy cũ để thay cho bước cài lại.
