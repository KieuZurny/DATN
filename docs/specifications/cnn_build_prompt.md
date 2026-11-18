> Tài liệu lưu trữ theo thời điểm viết. Không dùng nguyên nội dung này để triển khai lại bản hiện tại hoặc kết luận lỗi vẫn còn. Đường dẫn, lệnh chạy và phạm vi chức năng hiện hành xem [README dự án](../../README.md).

# Prompt xây dựng mạng CNN nhận dạng điều chế OFDM

Prompt này yêu cầu triển khai code CNN. Cấu hình mạng bên dưới là **baseline đề xuất để có bản chạy và so sánh được**, chưa phải kiến trúc đã tối ưu hoặc kết quả thực nghiệm của đồ án.

Để dùng trong phiên làm việc có quyền đọc dự án, gửi:

> Hãy đọc `docs/specifications/cnn_build_prompt.md` và triển khai theo phần yêu cầu bên dưới. Đặt mã nguồn, cấu hình và kiểm thử CNN trong thư mục `Cnn/` ở gốc dự án. Hoàn thành code, kiểm thử và lượt chạy thử nhỏ cho A/B/C; chưa chạy huấn luyện thực nghiệm dài.

Nếu dùng công cụ không đọc được file trong workspace, sao chép phần trong khối `text` dưới đây và cung cấp các file dữ liệu/mã nguồn mà công cụ cần đọc.

```text
Bạn là kỹ sư học máy và xử lý tín hiệu. Hãy TRIỂN KHAI, KIỂM THỬ và CHẠY THỬ một hệ thống CNN nhận dạng điều chế từ dữ liệu OFDM có sẵn trong dự án. Mục tiêu là ba mô hình cùng kiến trúc, huấn luyện độc lập cho ba vị trí thu A/B/C và so sánh trên cùng tập kiểm thử. Không chỉ trả về kế hoạch hoặc đoạn mã minh họa.

1. Đọc dự án và xác định phạm vi

- Làm việc tại thư mục gốc Code; đọc AGENTS.md áp dụng nếu có. Kiểm tra code CNN hiện có trước khi thêm file để tránh tạo hai hệ thống trùng chức năng.
- Đọc README.md, configs/ofdm_baseline.json, src/ofdm/dataset.py, receiver.py, config.py và __main__.py. Kiểm tra API load_dataset/validate_dataset_bundle thực tế trước khi sử dụng.
- Đọc references/cnn_sources.md, docs/thesis/text/1_1.md mục 1.2.4, và các mục CNN được chỉ dẫn trong cnn_sources.md. Ghi rõ bản trích Markdown hay PDF nào đã thực sự đọc.
- docs/reviews/ofdm_implementation_review.md là bản rà soát lịch sử: đối chiếu với code hiện tại, không mặc định mọi lỗi cũ vẫn còn. Nếu phát hiện lỗi dữ liệu làm mất tính hợp lệ của kết quả, báo cụ thể và tiếp tục các phần triển khai độc lập; không tự mở rộng thành viết lại hệ thống OFDM.
- Giữ nguyên mã tham khảo CommPy/RadioML, cấu hình OFDM và dữ liệu đã có. Tái sử dụng bộ nạp dữ liệu OFDM; bổ sung kiểm tra ở lớp tích hợp CNN nếu cần. Toàn bộ mã nguồn CNN đặt trực tiếp trong thư mục Cnn/ hiện có ở gốc dự án; cấu hình trong Cnn/configs, kiểm thử trong Cnn/tests và kết quả trong outputs/cnn. Giữ hai file docs/specifications/cnn_build_prompt.md và references/cnn_sources.md tại vị trí hiện có.
- Lượt này chỉ xây baseline CNN, CLI, kiểm thử và chạy thử nhỏ. Chưa xây giao diện web, chưa triển khai MCS, chưa tự chạy sinh tập lớn hoặc huấn luyện nhiều giờ.

2. Bài toán và hợp đồng dữ liệu

- Đây là phân loại phương thức điều chế của payload. Các lớp hiện có là QPSK, 16QAM, 64QAM, nhưng K và thứ tự tên lớp phải đọc từ metadata['modulations']; không gán lại nhãn theo thứ tự alphabet hoặc danh sách viết cứng.
- A: các mẫu phức sau bỏ CP, trước FFT, trục L là thứ tự mẫu thời gian.
- B: các giá trị phức sau FFT, trước cân bằng, trục L là thứ tự bin theo từng ký hiệu OFDM.
- C: các giá trị phức sau cân bằng dựa trên preamble; cùng vị trí và thứ tự với B.
- Ba nhánh đã được sinh từ cùng khung, kênh và nhiễu. Mỗi tensor có shape (N,2,L), float32; hàng 0 là I, hàng 1 là Q. Baseline OFDM hiện có L=128; đọc L thực tế từ dữ liệu, không cắt/đệm/đổi thứ tự ngầm.
- File NPZ hiện có các khóa A, B, C, labels, snrs, frame_ids, splits. JSON đi kèm có tên <stem>_meta.json, chứa modulations, config, frame_records và các trường mô tả khác. Dùng allow_pickle=False.
- Quy ước split: 0=train, 1=validation, 2=test. Dùng đúng split đã lưu cho cả A/B/C. Không random_split hoặc train_test_split lại trong code CNN, không chia riêng từng nhánh.
- Channel type nằm trong frame_records, không có mảng channel_type riêng trong NPZ hiện tại. Ghép metadata bằng frame_id sau khi kiểm tra quan hệ 1-1; xác nhận nhãn, SNR và split khớp. Không suy đoán channel type từ vị trí hàng.
- Nếu có parent_frame_id/realization_id hoặc các bản tăng cường cùng nguồn, kiểm tra nhóm không đi qua nhiều split. ID chỉ có ý nghĩa trong phạm vi dataset; không ghép các file cùng seed chỉ dựa trên việc tên ID khác nhau.
- Đầu vào model CHỈ là tensor I/Q của nhánh đã chọn. Nhãn chỉ là target của loss; SNR, loại kênh, ID và các chỉ số BER/EVM/NMSE chỉ dùng kiểm tra/đánh giá. Không đưa metadata chẩn đoán, H_true, bit phát hay tên file mã hóa nhãn vào đặc trưng CNN.
- Tensors OFDM đã được chuẩn hóa RMS từng cửa sổ. Không chuẩn hóa riêng I/Q hoặc chuẩn hóa thêm toàn dataset. Nếu bổ sung tiền xử lý có tham số học từ dữ liệu, chỉ fit trên train và lưu trạng thái để dùng lại cho validation/test/inference.

3. Kiểm tra dataset và xử lý tập hiện có thiếu test

- Cung cấp lệnh inspect-data: kiểm tra file/schema, shape/dtype, dữ liệu hữu hạn, mapping lớp, tính hợp lệ của split và ID/nhóm; in số lượng theo lớp × split × SNR × kênh và phân bố công suất của tensor.
- Ở lần kiểm tra ngày 10/11/2026, data/demo/demo_90_v1/ofdm_baseline_demo.npz có 90 mẫu, 72 train, 18 validation, KHÔNG có test. Hãy kiểm tra lại file thực tế khi triển khai; đây là ảnh chụp trạng thái, không phải điều kiện viết cứng.
- Không lấy validation làm test, không âm thầm sửa split của file này. Lệnh đánh giá test phải báo rõ khi không có mẫu test.
- Để chứng minh luồng chạy, có thể tạo một dataset thử MỚI tại data/smoke/cnn_smoke_216_v1, dùng bộ sinh OFDM hiện tại, tỷ lệ 70/15/15, seed cố định và 12 khung mỗi tổ hợp lớp/kênh/SNR. Cấu hình mặc định 3 lớp × 2 kênh × 3 SNR demo sẽ có 216 mẫu; luôn kiểm tra số lượng thực tế và cả ba split đều có dữ liệu, đủ lớp.
- Tham khảo lệnh hiện có, kiểm tra --help trước khi chạy:
  .venv/Scripts/python.exe -m ofdm generate --config configs/ofdm_baseline.json --num-frames 12 --snr-mode demo --output-dir data/smoke/cnn_smoke_216_v1
- Nếu data/smoke/cnn_smoke_216_v1 đã có dữ liệu, dùng thư mục mới hoặc tái sử dụng sau khi xác thực, không ghi đè âm thầm. Tập nhỏ chỉ phục vụ kiểm tra hoạt động, không dùng để kết luận hiệu quả của CNN.
- Lệnh train cần train/validation không rỗng và mapping lớp hợp lệ. Lệnh đánh giá chính thức cần test không rỗng. In rõ lớp nào thiếu trong từng split; trước thực nghiệm chính thức phải có đủ các lớp trong train/validation/test. Nhóm SNR/kênh không có mẫu phải ghi thiếu dữ liệu, không gán accuracy=0.

4. Kiến trúc baseline đề xuất

Dùng PyTorch trong môi trường hiện tại. Lúc khảo sát có torch 2.11.0+cu128, scikit-learn, NumPy và Matplotlib; kiểm tra import và khả năng CUDA thực tế. Ưu tiên tái sử dụng môi trường, không nâng cấp hàng loạt hoặc cài đồng thời TensorFlow. CPU phải chạy được lượt thử.

Đề xuất mô hình CNN 1D nhỏ như sau, cấu hình hóa các tham số:

Input: (batch_size,2,L)
-> Conv1d(2,64,kernel_size=7,padding=3,stride=1)
-> ReLU
-> Conv1d(64,128,kernel_size=5,padding=2,stride=1)
-> ReLU
-> AdaptiveAvgPool1d(1)
-> Flatten
-> Linear(128,64)
-> ReLU
-> Dropout(p=0.3)
-> Linear(64,K)
Output: logits có shape (batch_size,K)

- I và Q là hai input channel. Giải thích shape qua từng lớp và in tổng số tham số thực tế.
- Không dùng tên biến B đồng thời để chỉ batch size và nhánh B trong tài liệu giải thích.
- K và L lấy từ dataset/config; kiến trúc hỗ trợ L thay đổi mà không cần viết lại lớp Linear theo 128 mẫu.
- Dùng cùng một class model và cùng số tham số cho A/B/C, tạo ba instance riêng; mỗi instance chỉ học nhánh tương ứng. Không ghép A/B/C thành sáu kênh, không dùng chung trọng số đang huấn luyện, không nạp checkpoint nhánh trước để khởi tạo nhánh sau.
- CNN 1D này là lựa chọn baseline điều chỉnh cho đồ án. Bài Convolutional Radio Modulation Recognition Networks dùng cách tổ chức CNN 2D hẹp; không gọi mạng đề xuất là tái lập nguyên bản VT-CNN2 hoặc lấy accuracy bài báo làm điều kiện nghiệm thu.
- A và B/C có trục mang ý nghĩa khác nhau. Giữ thứ tự dữ liệu của bộ sinh và công bố việc trải phẳng nhiều ký hiệu; chưa thêm cách sắp xếp bin mới, biến đổi ảnh chòm sao hoặc đặc trưng thủ công trong baseline.

5. Huấn luyện công bằng và tái lập

- Loss: CrossEntropyLoss với target class index kiểu long. Trả logits trực tiếp cho loss, không đặt Softmax trước CrossEntropyLoss. Chỉ tính Softmax khi cần xuất xác suất dự đoán.
- Optimizer đề xuất: Adam, learning_rate=1e-3, weight_decay=0.0; batch_size=64; tối đa 50 epoch; early stopping theo validation loss, patience=8, min_delta=1e-4. Chưa thêm scheduler hoặc augmentation trong baseline đầu tiên.
- Với mỗi training seed, A/B/C dùng cùng trạng thái trọng số khởi tạo ban đầu, nhưng là ba bản model độc lập. Reset seed/RNG và trạng thái optimizer trước từng nhánh; dùng cùng thứ tự chỉ số minibatch theo epoch. Lưu seed cho khởi tạo, shuffle và dropout.
- Cùng kiến trúc, batch size, optimizer, tiêu chí chọn checkpoint, số epoch tối đa và chính sách dừng sớm. Số epoch thực chạy có thể khác do early stopping; báo số epoch và thời gian thực tế từng nhánh.
- Chỉ train được dùng cập nhật trọng số. Validation dùng chọn checkpoint tốt nhất và dừng sớm. Test chỉ dùng đánh giá sau khi cố định lựa chọn mô hình; không xem test mỗi epoch hoặc chọn seed/hyperparameter theo test.
- Tổng hợp epoch loss và accuracy theo tổng số mẫu, không lấy trung bình không trọng số của các batch kích thước khác nhau. Không drop_last với validation/test; tránh bỏ mẫu ở cuối train khi không cần thiết.
- Dùng model.train() khi học, model.eval() cùng no_grad hoặc inference_mode khi validation/test. Validation/test không shuffle; giữ frame_id để đối chiếu dự đoán của A/B/C.
- Seed cho Python, NumPy, PyTorch và generator của DataLoader. num_workers=0 mặc định để lượt thử chạy đơn giản trên Windows. Giải thích giới hạn tái lập giữa CPU/GPU/phiên bản thư viện, không hứa kết quả luôn giống từng bit trên mọi máy.
- Dataset/split giữ nguyên giữa các lần train; tách training seed khỏi seed sinh dataset. Thực nghiệm đầy đủ đề xuất training seeds [2026,2027,2028], báo từng seed và mean/std khi có đủ lượt chạy; không chọn riêng seed có test accuracy cao nhất.
- Lượt thử mặc định chỉ chạy 2 epoch, một seed, CPU, cả ba nhánh; vẫn lưu checkpoint theo validation. Không tự chạy cấu hình 50 epoch × 3 seeds khi hoàn thành tác vụ này.
- device=auto chọn CUDA nếu dùng được, nếu không dùng CPU và ghi rõ. Nếu người dùng chỉ định cuda nhưng không dùng được, báo lỗi cụ thể. Kiểm tra loss/gradient không NaN/Inf và dừng với thông tin hữu ích nếu gặp lỗi.

6. Cấu trúc mã và CLI

Đề xuất cấu trúc sau; điều chỉnh gọn nếu workspace đã có cấu trúc phù hợp:

Cnn/
  cnn_build_prompt.md  # yêu cầu triển khai hiện có
  cnn_sources.md       # chỉ dẫn nguồn hiện có
  README.md            # hướng dẫn CNN bằng tiếng Việt
  requirements.txt     # phụ thuộc của phần CNN
  __init__.py
  config.py       # kiểm tra cấu hình huấn luyện
  data.py         # nạp NPZ/JSON, Dataset/DataLoader và kiểm tra split
  model.py        # một kiến trúc CNN dùng cho cả A/B/C
  train.py        # huấn luyện một nhánh/một seed, chọn checkpoint
  evaluate.py     # đánh giá, dự đoán, thống kê theo SNR/kênh
  plots.py        # vẽ từ số liệu đã lưu
  __main__.py     # inspect-data/train/evaluate
  configs/
    cnn_smoke.json
    cnn_baseline.json
  tests/
    test_cnn_*.py
  runs/
    smoke/         # kết quả chạy thử, tạo khi chạy

- Tách xử lý dữ liệu, model, huấn luyện và đánh giá. Có thể import model mà không tự train, tự sinh dataset hoặc mở cửa sổ đồ họa.
- Tên thư mục package hiện có là Cnn; dùng import Cnn và lệnh python -m Cnn đúng cách viết này để chạy nhất quán trên hệ thống phân biệt chữ hoa/chữ thường. Dùng import tuyệt đối từ Cnn hoặc import tương đối trong package. Với phần OFDM, dùng from ofdm... sau khi cấu hình PYTHONPATH=src; không sao chép code OFDM vào Cnn.
- Có cấu hình smoke và baseline riêng, ưu tiên tham số CLI ghi đè có kiểm tra. Lưu cấu hình CÓ HIỆU LỰC sau ghi đè. Sai đường dẫn hoặc tham số không hợp lệ phải báo rõ, không âm thầm dùng cấu hình khác.
- Dataset path là tham số, không chép cứng đường dẫn tuyệt đối máy cá nhân. Có --branches A B C để train ba nhánh và --branches A để chạy một nhánh.
- --help mô tả đơn vị, mặc định, các seed, đường dẫn dữ liệu và đầu ra. Dùng backend vẽ không cần GUI khi lưu hình.
- Chạy các lệnh từ thư mục gốc Code, để Python tìm thấy package Cnn và các đường dẫn tương đối trỏ đúng dữ liệu. Trên PowerShell đặt $env:PYTHONPATH="src" để tái sử dụng package ofdm. Dùng Python trong .venv hiện có. Các lệnh cần cung cấp và kiểm tra thực tế:
  .venv/Scripts/python.exe -m Cnn inspect-data --data data/smoke/cnn_smoke_216_v1/ofdm_baseline_demo.npz
  .venv/Scripts/python.exe -m Cnn train --config Cnn/configs/cnn_smoke.json --data data/smoke/cnn_smoke_216_v1/ofdm_baseline_demo.npz --branches A B C --output-dir outputs/cnn/smoke
  .venv/Scripts/python.exe -m Cnn evaluate --run-dir outputs/cnn/smoke --data data/smoke/cnn_smoke_216_v1/ofdm_baseline_demo.npz --split test
  .venv/Scripts/python.exe -m pytest Cnn/tests -v
- Lệnh evaluate nạp checkpoint tốt nhất đã lưu; không huấn luyện lại. Xử lý rõ nhiều branch/seed trong cùng run-dir. Không ghi đè kết quả cũ mà không có tùy chọn rõ ràng.

7. Đánh giá và tệp kết quả

- Tính accuracy tổng thể, macro-F1 và số lượng mẫu. Báo accuracy theo từng SNR, từng channel_type và tổ hợp SNR × channel_type; giữ cùng tập frame_id khi đối chiếu A/B/C.
- Vẽ train/validation loss và accuracy; accuracy theo SNR cho ba nhánh, có biểu đồ riêng AWGN/Rayleigh; confusion matrix toàn test và theo kênh, dùng đúng tên lớp từ metadata.
- Confusion matrix lưu cả số đếm và bản chuẩn hóa theo hàng có chú thích. Ghi cách xử lý lớp/nhóm vắng mẫu; không biến giá trị không xác định thành kết quả đo bằng 0. Metric phân loại phải nêu rõ tập lớp dùng tính macro-F1 và quy tắc chia cho 0.
- Dữ liệu không có một SNR/kênh thì không vẽ điểm giả, không nội suy rồi coi là số đo. Accuracy tổng thể tính theo mẫu; không nhầm với trung bình không trọng số của các nhóm khác kích thước.
- Mốc 1/K chỉ là kỳ vọng đoán ngẫu nhiên đồng đều; với 3 lớp là khoảng 33.3%, không phải mục tiêu đảm bảo của mô hình. Có thể thêm majority baseline xác định từ nhãn train. Không dùng BER của bộ thu thay cho accuracy nhận dạng điều chế.
- Không khẳng định C luôn tốt nhất, không kết luận A mất thông tin chỉ vì ở trước FFT, không so trực tiếp accuracy trên ba lớp OFDM với accuracy RadioML 11 lớp.
- Xuất lịch sử epoch CSV/JSON, metrics tổng thể/theo nhóm CSV/JSON, confusion matrices, hình PNG và dự đoán từng mẫu gồm branch, seed, frame_id, y_true, y_pred, SNR, channel_type, xác suất từng lớp.
- Theo mỗi branch/seed, lưu best.pt bằng state_dict cùng model config, class mapping, L, training seed, epoch tốt nhất, validation loss, thông tin chuẩn hóa và phiên bản thư viện. Dùng các cấu trúc dữ liệu đơn giản để nạp lại, không pickle nguyên model Python.
- Lưu checksum SHA256 của NPZ và JSON, cấu hình huấn luyện hiệu lực, chỉ số/frame_id từng split, thiết bị và thời gian chạy. Khi đánh giá lại test của dataset cũ, xác minh dataset và mapping khớp checkpoint; không âm thầm đánh giá nhầm file hoặc đảo nhãn.
- Có API suy luận từ tensor (2,L) hoặc batch (N,2,L), trả xác suất/nhãn và mapping lớp. Mặc định đầu vào phải đã chuẩn hóa RMS theo đúng quy tắc của dataset; ghi rõ trong hợp đồng API. Nếu hỗ trợ raw I/Q, phải có lựa chọn tiền xử lý tường minh và tái sử dụng cùng công thức chuẩn hóa, tránh chuẩn hóa hai lần. Không cần nhãn đúng, SNR, loại kênh hay chẩn đoán OFDM để dự đoán.
- Báo số tham số và thời gian suy luận CNN với cùng thiết bị/batch size, có warm-up và đồng bộ CUDA nếu dùng. Thời gian này chưa gồm bỏ CP, FFT, ước lượng/cân bằng và chuẩn hóa; nếu chưa đo các khối đó, ghi rõ, không gọi là tổng độ trễ máy thu.
- Tất cả bảng/hình từ lượt thử phải ghi rõ smoke test và số mẫu, không trình bày như kết quả đồ án chính thức.

8. Kiểm thử có ý nghĩa

- Forward cho batch size 1 và nhiều mẫu, L=128 và một độ dài khác: logits đúng (batch_size,K), hữu hạn; không vô tình tráo trục I/Q hoặc mẫu.
- Một bước backward/optimizer trên minibatch không suy biến: loss và gradient hữu hạn, ít nhất một trọng số học được thay đổi. Không chỉ kiểm tra optimizer gọi không lỗi.
- Bộ nạp bảo toàn thứ tự lớp, nhãn, frame_id và split; A/B/C trả cùng tập ID/nhãn. Từ chối shape sai, NaN/Inf, nhãn vượt K, metadata không khớp, rò rỉ nhóm hoặc split bắt buộc rỗng.
- Kiểm tra thiếu test được báo đúng, không thay bằng validation. Kiểm tra checkpoint không khớp class mapping/dataset được phát hiện khi đánh giá lại cùng thực nghiệm.
- Metrics với ví dụ nhỏ có kết quả biết trước; tổng số dự đoán bằng số mẫu test, confusion matrix đếm đúng, nhóm rỗng không được báo thành accuracy=0.
- Save/load state_dict cho cùng logits/dự đoán trong eval mode trên cùng môi trường, với dung sai số học thích hợp.
- Kiểm tra luồng train/validation thực sự dùng đúng các split. Test labels không được dùng chọn best epoch; huấn luyện ba nhánh không tái sử dụng trọng số đã học từ nhau.
- Chạy lượt thử nhỏ 2 epoch cho cả A/B/C, nạp lại checkpoint và evaluate test thành công; tạo đủ tệp kết quả. Không bắt mạng đạt 90% hoặc một ngưỡng accuracy tùy ý trên tập nhỏ.
- Chạy bộ test CNN và kiểm tra OFDM phù hợp nếu sửa phần tích hợp. Nếu thiếu phụ thuộc, nêu đúng lỗi và phần chưa chạy; không báo test/train đã đạt khi chưa chạy.

9. Hướng dẫn cho người mới và cách hoàn thành

- Viết Cnn/README.md bằng tiếng Việt, giải thích từ dữ liệu một mẫu (2,L) đến batch, Conv1d, ReLU, pooling, logits, loss, cập nhật trọng số và dự đoán tên điều chế; giải thích baseline là cấu hình khởi đầu để làm mốc so sánh, không phải mô hình tốt nhất.
- Giải thích train để học trọng số, validation để chọn mô hình, test để đo khả năng dự đoán trên khung chưa dùng khi chọn mô hình. Phân biệt accuracy phân loại với BER khôi phục bit.
- Tài liệu có danh sách file theo thứ tự đọc, lệnh PowerShell thực tế, vị trí checkpoint/hình/bảng, cách chạy một nhánh, cả ba nhánh và cách dùng dataset lớn hơn sau này.
- Thứ tự thực hiện: kiểm tra dataset/môi trường -> loader và kiểm tra split -> model -> một bước học -> train/validation/checkpoint -> evaluate -> so sánh A/B/C -> kiểm thử và lượt chạy thử hoàn chỉnh.
- Kết thúc bằng file đã tạo/sửa, lệnh đã chạy, số mẫu từng split, cấu hình mạng, kết quả kiểm thử, vị trí artifacts và các quyết định còn cần chốt trước thực nghiệm dài. Phân biệt rõ việc đã kiểm chứng với lựa chọn đề xuất và phần chưa chạy.
```

Nguồn và giới hạn tham khảo: [cnn_sources.md](../../references/cnn_sources.md).
