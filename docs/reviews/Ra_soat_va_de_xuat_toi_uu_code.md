> Tài liệu lưu trữ theo thời điểm viết. Không dùng nguyên nội dung này để triển khai lại bản hiện tại hoặc kết luận lỗi vẫn còn. Đường dẫn, lệnh chạy và phạm vi chức năng hiện hành xem [README dự án](../../README.md).

# Rà soát mã nguồn và đề xuất tối ưu đề tài OFDM/CNN

> Cập nhật 12/11/2026: Các tối ưu đã được triển khai và bộ kiểm thử chung đạt 174/174. Xem [kết quả tối ưu và kiểm thử](Toi_uu_code_va_kiem_thu_20261112.md). Nội dung và CSV của báo cáo rà soát này mô tả hiện trạng trước khi sửa ngày 11/11/2026.

Ngày: 11/11/2026. Phạm vi: `src/ofdm`, `Cnn`, `Web`, các kiểm thử, cấu hình và thư mục đầu ra trong dự án. Không xóa, di chuyển hoặc chỉnh sửa mã nguồn sản phẩm trong lượt rà soát này. Chỉ tạo bản phân tích và báo cáo.

## Kết luận chính

Luồng đang sử dụng là **mô phỏng OFDM → dữ liệu A/B/C → CNN → giao diện Web**. Chưa có đủ căn cứ để xóa nguyên một file Python/TSX sản xuất trong luồng này. Mã dư thấy rõ nằm ở import, lớp placeholder cũ và file sinh ra trong quá trình chạy. Tối ưu đáng ưu tiên là giảm việc nạp lại dữ liệu và hoàn thiện tính tái lập của bộ chạy.

Đã đọc cú pháp 48 file Python và phân tích 17 file TypeScript/TSX. Tổng cộng có 69 file mã tự viết, tính cả kiểm thử, CSS và script PowerShell, khoảng 0,83 MiB. Mã tham khảo CommPy/RadioML được xem riêng, không tính vào số này.

## 1. Những phần có thể dọn hoặc tách khỏi bản chạy

| File / phần mã | Bằng chứng | Đề xuất |
| --- | --- | --- |
| `.tmp/ofdm-web-review-20261110/chrome-profile/` | Chứa cache Chromium, mô hình trình duyệt và file tải dở `.crdownload`; không phải mô hình CNN của đề tài | Dọn sau khi đóng trình duyệt dùng profile này. Không cần mang vào bản nộp mã nguồn |
| `.pytest_cache/`, `outputs/web/tmp/pytest_*`, `__pycache__/`, `Web/frontend/tsconfig.tsbuildinfo` | File cache và kết quả tạm do công cụ tạo | Có thể tái tạo. Đóng tiến trình đang dùng trước khi dọn |
| `references/CommPy/`, `references/radioml-dataset/` | Không thấy import vào mã thực thi OFDM/CNN/Web; chỉ có tham chiếu tài liệu và chú thích | Tách vào gói nguồn tham khảo khi chuẩn bị bản chạy. Giữ nguyên nguồn gốc và license; không xóa bản tham khảo duy nhất |
| `tools/document-conversion/convert_pdf.py`, `convert_docx.py` | Công cụ chuyển tài liệu, không thuộc luồng mô phỏng/huấn luyện/API | Giữ làm công cụ tài liệu, không đưa vào danh sách phụ thuộc runtime. Nếu đổi vị trí phải sửa cách xác định thư mục `DOCS` theo `__file__` |
| `UnimplementedTrainerAdapter`, `UnimplementedEvaluatorAdapter` trong `Web/backend/adapters/cnn_contract.py:179,199` | Chỉ thấy định nghĩa, không thấy nơi sử dụng trong mã hoặc kiểm thử; readiness đang dùng `PyTorchTrainerAdapter` và `PyTorchEvaluatorAdapter` | Ứng viên bỏ hai lớp placeholder. Giữ các dataclass, abstract adapter và hàm readiness còn đang dùng trong cùng file |
| Nhánh kiểm tra `PHASE2_UNIMPLEMENTED_JOB_TYPES` | Hằng này hiện là tập rỗng tại `Web/backend/workers/job_manager.py:59`; hai nhánh báo “chưa có CNN” không thể chạy trong cấu hình hiện tại | Có thể bỏ nhánh lỗi cũ. Nếu giữ trường API `phase2_jobs_locked`, tiếp tục trả danh sách rỗng để bảo toàn giao tiếp |
| Import Python và khai báo TypeScript chưa dùng | 47 ứng viên import Python; 5 chẩn đoán chính thức của TypeScript | Dọn từng khai báo, không xóa cả file đang chứa chúng. Danh sách ở CSV đi kèm |

**Không có file mã nguồn tự viết trùng nội dung hoàn toàn** trong phạm vi đã quét. So sánh SHA256 các NPZ ứng viên cùng kích thước, tối đa 64 MiB, cũng không phát hiện dataset trùng hoàn toàn. Không dùng tên gần giống nhau làm lý do xóa dữ liệu.

## 2. Những phần cần giữ

- `src/ofdm/*.py`, `configs/ofdm_baseline.json`: lõi tín hiệu và hợp đồng dữ liệu.
- `Cnn/{config,data,model,train,evaluate,plots,__main__,__init__}.py`: cấu hình, huấn luyện, đánh giá và API đang được Web/CLI sử dụng.
- Các component/page giao diện hiện có: đồ thị import từ `main.tsx` không phát hiện file TS/TSX thực thi bị bỏ rơi. File `.d.ts` còn phục vụ kiểm tra kiểu toàn cục.
- `Test/`, `Cnn/tests/`, `Web/backend/tests/`: kiểm thử các tầng khác nhau. Hai file cùng tên như `test_cnn_cancellation.py` không có nội dung trùng hoàn toàn.
- `outputs/cnn/*/best.pt`, metadata, manifest và kết quả thực nghiệm được chọn: bằng chứng tái lập mô hình. Các run smoke có thể lưu riêng, nhưng cần kiểm tra Web còn sử dụng checkpoint nào trước khi dọn.
- Dataset `.npz` và `_meta.json` đi kèm, cùng `outputs/web/ofdm_cnn_lab.db`: dữ liệu và lịch sử thực nghiệm, không phải cache. Không dọn riêng file DB rồi để lại artifact mất liên kết.
- `package-lock.json`, các file requirements và cấu hình: phục vụ cài đặt/tái lập. `dist/` được backend dùng khi chạy giao diện theo chế độ một cổng; chỉ bỏ khỏi bản phân phối nếu đã có bước build lại.
- `complex_to_iq_tensor` tại `src/ofdm/dataset.py:87`: chưa thấy lời gọi nội bộ, nhưng được export qua `ofdm.__init__`. Đây là API công khai; nên xem xét gộp logic chuyển I/Q, không kết luận có thể xóa ngay.

## 3. Dung lượng và cách đóng gói

| Nhóm | Dung lượng tại thời điểm kiểm tra | Hướng xử lý |
| --- | ---: | --- |
| `.venv/` | 5,01 GiB | Giữ để chạy trên máy; bản nộp mã nên cung cấp hướng dẫn cài phụ thuộc thay vì sao chép môi trường |
| `Web/frontend/node_modules/` | 83,67 MiB | Có thể cài lại từ package-lock; loại khỏi gói mã nguồn nộp |
| `.tmp/` | 65,48 MiB | Ưu tiên cache trình duyệt và file tải dở. Lưu riêng script tài liệu cần tái sử dụng trước khi dọn toàn bộ |
| `outputs/web/tmp/` | 0,31 MiB | Có thể dọn sau khi tác vụ hoàn tất |
| `Ofdm/Docs/` | 30,30 MiB | Tài liệu, Word và tài liệu tham khảo; lưu theo gói báo cáo |
| `Web/frontend/dist/` | 4,79 MiB | Kết quả build, được chế độ chạy một cổng sử dụng |
| `outputs/cnn/` | 4,64 MiB | Chọn các run phục vụ báo cáo; không xóa tự động |
| `references/CommPy/` + `radioml-dataset/` | khoảng 0,74 MiB | Tách nguồn tham khảo để rõ phạm vi, lợi ích dung lượng nhỏ |

Ba nhóm `.tmp`, `.pytest_cache` và `outputs/web/tmp` cộng lại khoảng 65,81 MiB. Giảm dung lượng bản nộp chủ yếu đến từ môi trường và thư viện cài sẵn; việc này không tự làm tăng tốc huấn luyện.

## 4. Các tối ưu thực thi đáng ưu tiên

### 4.1. Nạp bộ dữ liệu một lần cho cả thí nghiệm CNN

`Cnn/train.py:413` nạp bundle để kiểm tra, sau đó tại dòng 502 lại gọi `get_cnn_datasets` trong từng cặp seed/nhánh. `Cnn/data.py:206` tiếp tục nạp toàn bộ NPZ và JSON cho mỗi lần gọi. Với cấu hình baseline ba seed × ba nhánh, luồng hoàn tất bình thường thực hiện **10 lần nạp bundle**.

Đề xuất: tạo bundle đã xác thực một lần, tính các chỉ số train/val/test một lần, rồi dựng Dataset cho từng nhánh từ bundle đó. Dataloader, RNG và mô hình vẫn phải được khởi tạo riêng theo seed như hiện tại. Không bỏ kiểm tra hash, đổi split hoặc dùng chung trọng số đã học để tiết kiệm thời gian.

`Web/backend/adapters/cnn_adapter.py:139` có mẫu nạp lặp tương tự khi chạy nhiều nhánh. `Cnn/evaluate.py:238` cũng nạp dữ liệu qua `get_single_split_dataset`, sau đó lại `load_cnn_bundle` để đối chiếu và tính majority baseline. Có thể truyền bundle/manifest đã xác thực xuyên suốt một job.

Ví dụ dải đầy đủ với 1.000 khung mỗi tổ hợp tạo 96.000 mẫu; riêng A/B/C float32, L=128 chiếm khoảng **281,25 MiB**, chưa tính metadata, bản sao chia tập hoặc PyTorch. Đây là lý do giảm I/O và cấp phát lặp sẽ đáng chú ý khi tăng quy mô.

### 4.2. Tránh giải nén cả dataset mỗi lần xem một khung trên Web

`Web/backend/services/dataset_service.py:419` gọi `load_dataset(validate=True)` cho mỗi lượt xem một frame. Bộ nạp tại `src/ofdm/dataset.py:660` đọc mọi mảng NPZ. Vì vậy yêu cầu chỉ một frame vẫn giải nén và kiểm tra toàn bộ dữ liệu.

Đề xuất: cache có giới hạn theo dataset/fingerprint, dùng lại bundle đã xác thực và chỉ chuyển frame được chọn sang JSON. Đặt giới hạn RAM và quy tắc vô hiệu hóa cache khi dữ liệu đổi; không cache mọi dataset vô hạn.

### 4.3. Giảm lần tải checkpoint khi so sánh bộ thu lặp lại

`Web/backend/services/cnn_service.py:434` nạp checkpoint khi xử lý phép so sánh có CNN. Nếu người dùng liên tục đổi SNR/khung trong cùng mô hình, có thể dùng cache mô hình có giới hạn, gắn với checkpoint và phiên bản file. Đây là tối ưu sau khi đã đo độ trễ, không thay đổi quyết định mô hình.

### 4.4. Tải giao diện và Plotly khi cần

`Web/frontend/src/App.tsx:16` import tĩnh toàn bộ các page; `components/PlotView.tsx:11` import toàn bộ Plotly. File JS build hiện tại có kích thước **5.012.270 byte, khoảng 4,78 MiB chưa nén**.

Đề xuất: tách tải các page nặng bằng `React.lazy`/`Suspense`, sau đó đo lại bundle và thời gian mở trang. React hỗ trợ trì hoãn nạp mã component đến lần render đầu tiên. [Tài liệu React](https://react.dev/reference/react/lazy). Chưa có số đo sau tối ưu nên không đưa ra phần trăm cải thiện.

`OfdmLabPage.tsx` có 1.928 dòng, `CnnPage.tsx` có 1.865 dòng. Nên tách form cấu hình, biểu đồ và kết quả thành component/hook riêng để dễ kiểm thử, nhưng vẫn giữ đủ chức năng đang dùng.

### 4.5. Khôi phục đúng run mới nhất và giảm request thừa

Trong `App.tsx:105`, effect khởi tạo lặp qua `recent_runs`, nhưng các điều kiện `!latestSingleFrameRun`, `!latestSnrSweepRun`, `!latestTestRun` đều đọc state ban đầu trong cùng closure. Backend trả danh sách mới nhất trước tại `repositories/db.py:373`. Nếu có nhiều run cùng loại, frontend có thể tải lặp rồi gán một run cũ hơn cuối vòng lặp.

Đề xuất: chọn phần tử đầu tiên hợp lệ cho mỗi loại bằng biến/Map cục bộ, rồi tải tối đa ba run cần thiết, có thể song song. Không dùng việc gọi setState làm điều kiện dừng trong cùng effect.

## 5. Tái lập đề tài và thống nhất báo cáo

1. **CNN thực tế khác bản đề xuất Word trước đó.** Đã khởi tạo mô hình hiện tại trên CPU, xác nhận **50.499 tham số học**, hai Conv1D 64/128 kênh, Dropout 0,3. `TrainConfig` baseline dùng batch 64, tối đa 50 epoch và seed 2026/2027/2028; `train.py` dùng Adam. Bản Word Chương 2 trước đó giữ CNN 44.387 tham số, AdamW và các siêu tham số dưới dạng đề xuất do lúc đó chưa đọc được Cnn. Trước thực nghiệm chính thức cần chọn baseline và đồng bộ báo cáo với mã/thực nghiệm được chọn; không coi hai kiến trúc là cùng một mô hình.
2. **Script kiểm thử chưa bao phủ CNN.** `Web/scripts/run-tests.ps1` chỉ chạy `Test` và `Web/backend/tests`, trong khi `pytest.ini` đã liệt kê cả `Cnn/tests`. Nên bổ sung nhóm CNN hoặc có một lệnh kiểm thử toàn dự án thống nhất.
3. **Hướng dẫn cài đặt Web chưa bao gồm phụ thuộc CNN.** Lệnh cài trong `Web/README.md` chỉ đọc requirements OFDM và Web. Khi dùng tính năng CNN cần thêm `Cnn/requirements.txt` (Torch, scikit-learn...). Có thể tạo một file requirements tổng hợp dẫn tới ba file hiện có. Không cần xóa cấu hình theo từng phân hệ.
4. **Tài liệu cũ cần ghi trạng thái.** `configs/ofdm_baseline.md` còn nói generate chỉ dùng demo, trong khi CLI đã có `--snr-mode full`. README Web và các prompt/review lịch sử vẫn chứa nội dung Giai đoạn 1 chưa có CNN. Giữ bản đặc tả/review để tra cứu, nhưng đánh dấu lịch sử và cập nhật README hiện hành.

## 6. Kiểm tra đã thực hiện và giới hạn

- Quét cú pháp 48 file Python: không có lỗi parse.
- So sánh import/cách sử dụng tĩnh: 47 ứng viên import Python chưa dùng, gồm 36 ở mã sản xuất và 11 trong test. Đây là danh sách cần rà soát, chưa phải bằng chứng rằng có thể tự động xóa tất cả; import có thể phục vụ API hoặc hiệu ứng đăng ký.
- TypeScript 5.6.3 hiện có, `noEmit`, bật thêm kiểm tra unused: 5 chẩn đoán unused, không có chẩn đoán loại khác. Không thay đổi tsconfig hoặc build lại frontend.
- Đồ thị import giao diện: không có file TS/TSX thực thi bị bỏ rơi từ `main.tsx`; khai báo `.d.ts` được xem riêng.
- Khởi tạo CNN trên CPU để đếm tham số; không huấn luyện lại, không ghi checkpoint.
- Không chạy lại toàn bộ pytest, không khởi động backend trên SQLite thực nghiệm, không đo mức cải thiện tốc độ sau refactor vì lượt này chỉ đề xuất.
- Không dùng Git, không tải dự án lên mạng, không xóa file.

## Thứ tự thực hiện đề xuất

1. Thống nhất baseline, tài liệu cài đặt và lệnh chạy đủ kiểm thử.
2. Dọn import/khai báo unused, bỏ placeholder không còn gọi; chạy kiểm thử hồi quy tương ứng.
3. Tối ưu nạp bundle CNN và cache đọc frame; đối chiếu nhãn, frame_id, split và dự đoán trước/sau.
4. Tách tải giao diện nặng và đo lại bundle/thời gian hiển thị.
5. Chuẩn bị gói nộp gọn: mã nguồn + cấu hình + tài liệu + kết quả được chọn; tách môi trường, cache và nguồn tham khảo.

Danh sách chi tiết: [Danh_sach_ma_du_can_ra_soat.csv](Danh_sach_ma_du_can_ra_soat.csv). Các kết quả máy đọc được nằm trong `.tmp/code-audit-20261111/`.
