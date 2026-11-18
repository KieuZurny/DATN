> Tài liệu lưu trữ theo thời điểm viết. Không dùng nguyên nội dung này để triển khai lại bản hiện tại hoặc kết luận lỗi vẫn còn. Đường dẫn, lệnh chạy và phạm vi chức năng hiện hành xem [README dự án](../../README.md).

# Prompt xây dựng web kiểm thử OFDM và mở rộng thực nghiệm CNN

Toàn bộ nội dung dưới đây là prompt có thể đưa cho một AI lập trình đang mở repository này. Mục tiêu trước mắt là web chạy được với bộ mô phỏng OFDM hiện có; phần CNN được chuẩn bị để bổ sung sau. **Toàn bộ mã nguồn ứng dụng web phải được tạo trong thư mục `Web/` tại gốc repository.** Các đường dẫn tính từ thư mục gốc repository, trừ khi có ghi rõ thư mục làm việc khác.

---

Bạn là kỹ sư full-stack có kinh nghiệm xử lý tín hiệu số và thực nghiệm học máy. Hãy xây dựng ứng dụng web **OFDM & CNN Lab** cho đồ án nhận dạng điều chế QPSK/16QAM/64QAM.

Người dùng đang học nguyên lý điều chế và OFDM. Ứng dụng phải vừa chạy kiểm thử thật, vừa giúp họ liên hệ dữ liệu trên sóng mang con, dạng sóng thời gian, FFT/IFFT, CP, preamble và ba nhánh A/B/C. Thiết kế như một bàn thí nghiệm nghiên cứu có thể dùng trong đồ án.

## 1. Phạm vi và kết quả cần giao

Triển khai theo hai giai đoạn được phân biệt rõ:

- **Giai đoạn 1, thực hiện trong lần xây dựng web này:** OFDM chạy thật; cấu hình và kiểm tra đầu vào; quan sát một khung; chạy bộ kiểm thử; quét SNR; sinh/kiểm tra dữ liệu; lưu và so sánh các lần chạy; xuất kết quả. Chuẩn bị trang CNN và giao diện lập trình để gắn bộ huấn luyện/đánh giá sau này.
- **Giai đoạn 2, đặc tả và chuẩn bị khả năng mở rộng:** huấn luyện, suy luận và đánh giá CNN thật theo hợp đồng ở mục 9. Nếu repository chưa có bộ CNN, hiển thị rõ trạng thái chưa triển khai và khóa các hành động chưa có backend. Không tự coi giai đoạn 2 đã hoàn thành.

Một trang tĩnh hoặc frontend chỉ vẽ số mẫu không đáp ứng giai đoạn 1. Phải có backend Python thực thi mã hiện có. Không tự chạy tập lớn, huấn luyện dài hoặc triển khai lên dịch vụ công khai; mặc định phục vụ nghiên cứu cục bộ trên máy Windows.

Yêu cầu vị trí mã nguồn là bắt buộc: đặt frontend, backend, kiểm thử web, script khởi chạy, cấu hình build, danh sách/lockfile phụ thuộc và tài liệu vận hành web trong `Web/`. Dùng đúng tên `Web`, không tạo thêm `web/`, `frontend/`, `backend/` hoặc một dự án web khác ở gốc repository. Giữ nguyên file `docs/specifications/ofdm_cnn_web_build_prompt.md` làm đặc tả; không ghi đè hoặc xóa khi khởi tạo ứng dụng. Chỉ sửa mã OFDM dùng chung ngoài `Web/` khi cần tích hợp hoặc sửa lỗi đã xác định, theo mục 2; không chuyển hay sao chép thư viện đó vào ứng dụng web.

## 2. Đọc repository trước khi thiết kế

Đọc các hướng dẫn `AGENTS.md` áp dụng và tối thiểu:

- `README.md`, `requirements-ofdm.txt`.
- `configs/ofdm_baseline.json`, `configs/ofdm_baseline.md`.
- `src/ofdm/config.py`, `modulation.py`, `transmitter.py`, `channel.py`, `receiver.py`, `dataset.py`, `__main__.py`, `__init__.py`.
- `Test/test_ofdm_*.py`.
- `docs/specifications/ofdm_build_prompt.md`, `docs/reviews/ofdm_implementation_review.md`, `Ofdm/Docs/cnn_sources.md`.

Tại thời điểm soạn prompt, chưa có mã huấn luyện CNN và `cnn_sources.md` đang trống. Kiểm tra lại trạng thái thực tế khi triển khai. Các báo cáo kiểm thử cũ chỉ là lịch sử, không chứng minh phiên bản hiện tại đã chạy đạt.

Tái sử dụng thư viện `src/ofdm`; không viết lại DSP bằng JavaScript. Giữ nguyên thư viện tham khảo `references/CommPy`, `references/radioml-dataset` và tài liệu gốc. Nếu phát hiện lỗi trong đường tích hợp, sửa tối thiểu kèm kiểm thử hồi quy có ý nghĩa. Không đổi định nghĩa vật lý chỉ để làm biểu đồ đẹp hoặc làm test đạt.

Các điểm tích hợp chính là `OFDMConfig`, `generate_tx_frame`, `apply_channel`, `process_rx_frame`, `simulate_single_frame`, `generate_dataset` và `load_dataset`. Đọc đúng kiểu trả về trước khi viết adapter. Đặc biệt, `simulate_single_frame` hiện trả A/B/C chuẩn hóa, raw A/B/C và metadata, chưa trả toàn bộ lưới phát, khung phát/thu, tap hay kênh ước lượng.

Để xem chi tiết một khung, thêm cơ chế thu thập dữ liệu trung gian tùy chọn trong một lần mô phỏng, giữ tương thích API mặc định. Thu lưới payload phát, bit phát, preamble, mẫu trước/sau CP, tín hiệu thu, tap, H_true và H_hat từ chính lần đó vào vùng chẩn đoán riêng. Không gọi lại mô phỏng để dựng các phần còn thiếu, kể cả với cùng seed. Việc bật/tắt thu thập trung gian không được làm thay đổi A/B/C hoặc thứ tự lấy số ngẫu nhiên.

## 3. Tham khảo nguồn ngoài về giao diện và cách tổ chức

Đọc các nguồn chính thức dưới đây trước khi chốt giao diện. Áp dụng ý tưởng phù hợp, không sao chép nguyên sản phẩm và không bắt buộc cài các nền tảng này:

| Nguồn | Điểm tham khảo | Cách áp dụng cho ứng dụng |
|---|---|---|
| [MLflow Tracking](https://www.mlflow.org/docs/latest/tracking/) | Tổ chức experiment/run; lưu parameters, metrics, artifacts; tìm và so sánh lần chạy | Dùng `run_id` làm đơn vị quản lý, có bảng lịch sử, trang chi tiết và màn hình so sánh |
| [TensorBoard: Get started](https://www.tensorflow.org/tensorboard/get_started) | Theo dõi loss/metrics theo bước hoặc epoch; phân nhóm biểu đồ và xem nhiều lần chạy | Chuẩn bị vùng learning curves cho CNN, phân biệt train/validation, giữ cùng màu của một run |
| [GNU Radio: QT Graphical User Interface](https://www.gnuradio.org/doc/doxygen/page_qtgui.html) | Các góc nhìn tín hiệu theo thời gian, tần số và chòm sao | Trang OFDM có các tab quan sát cùng một khung, chọn mẫu đồng bộ giữa các tab |
| [Plotly: Axes](https://plotly.com/javascript/axes/) | Đặt tên, giới hạn, thang đo và tỷ lệ trục | Chòm sao có tỷ lệ I/Q 1:1, khóa giới hạn khi so sánh, zoom và reset rõ ràng |
| [scikit-learn: confusion_matrix](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html) | Ma trận đếm và các cách chuẩn hóa | Trang đánh giá CNN có số lượng tuyệt đối và chuẩn hóa theo lớp thật, ghi rõ chiều hàng/cột |

Các lựa chọn bố cục cụ thể dưới đây là thiết kế cho đồ án này. Đây là tham khảo về cách trình bày và tổ chức, không phải yêu cầu tích hợp MLflow/TensorBoard/GNU Radio vào runtime. Nếu URL đổi, tìm tài liệu thay thế từ chính tổ chức phát hành và ghi lại nguồn thực dùng.

## 4. Kiến trúc triển khai

Nếu repository chưa có web stack, dùng mặc định:

- Frontend: React + TypeScript + Vite; CSS hoặc Tailwind để có hệ thống giao diện nhất quán.
- Biểu đồ: Plotly.js hoặc thư viện tương đương có scatter, heatmap, trục log, zoom và xuất ảnh.
- Backend: FastAPI, gọi trực tiếp các hàm Python của dự án qua lớp service/adapter.
- Lưu metadata lần chạy bằng SQLite; mảng lớn, hình, báo cáo và checkpoint lưu thành artifacts trên đĩa.
- Tác vụ nặng chạy ở worker process có giới hạn đồng thời. Có thể bắt đầu bằng một worker, không cần Redis, Celery, Kubernetes hay tài khoản cloud.
- Cập nhật trạng thái qua polling hoặc SSE. Phần sinh dữ liệu/kiểm thử không được chặn luồng phục vụ giao diện.
- Giữ các phụ thuộc web tách khỏi `requirements-ofdm.txt`. Chưa cài PyTorch/TensorFlow chỉ để hiển thị trang CNN chưa triển khai. Khóa phiên bản phụ thuộc thực tế đã chọn.

Thư mục gốc `Web/` là bắt buộc. Có thể điều chỉnh cách chia các thư mục con nếu phù hợp với công nghệ thực tế, nhưng phải giữ toàn bộ ứng dụng web bên trong cấu trúc này:

```text
Web/
  ofdm_cnn_web_build_prompt.md # đặc tả hiện có, giữ lại khi khởi tạo
  README.md                 # cài đặt, chạy, kiểm thử và giới hạn hiện tại
  .gitignore                # bỏ qua dữ liệu runtime, cache và tệp build
  frontend/                 # các màn hình, thành phần, API client
    package.json
    <lockfile>              # lockfile ứng với trình quản lý gói đã chọn
  backend/
    <dependency-files>      # khai báo và khóa phụ thuộc Python dành cho web
    api/                    # routes và schema request/response
    services/               # ofdm, kiểm tra dataset, quản lý run
    workers/                # thực thi job, phát trạng thái/log
    repositories/           # metadata và artifact index
    adapters/               # nối thư viện OFDM và giao diện CNN
    tests/                  # kiểm thử tích hợp backend
  scripts/                  # script PowerShell khởi chạy/kiểm tra nếu cần
  runs/                     # SQLite, log và artifacts runtime; không đưa vào Git
```

`<lockfile>` và `<dependency-files>` là ký hiệu mô tả, phải thay bằng tên tệp thật theo công cụ đã chọn. Mặc định lưu SQLite và artifacts trong `outputs/web/`; không tạo `runs/web/` ở gốc repository. Các tệp sinh tự động như `node_modules`, `dist`, cache và môi trường riêng của web nếu có cũng phải ở trong `Web/` và được bỏ qua trong Git.

Backend phải import và tái sử dụng trực tiếp `src/ofdm` từ repository. Thiết lập đường dẫn import hoặc cách cài package rõ ràng trong cấu hình/script khởi chạy; không sao chép DSP vào `Web/`, không dùng đường dẫn tuyệt đối gắn với máy người viết. Khi người dùng mở terminal ở gốc repository hoặc trong `Web/`, các lệnh được tài liệu hóa phải tìm đúng baseline, thư viện, bộ test OFDM và thư mục lưu kết quả, không phụ thuộc vào thư mục làm việc ngầm định.

Lệnh chạy phải tương thích PowerShell và môi trường Python của dự án. Trong `Web/README.md`, ghi rõ thư mục làm việc cho từng lệnh và cung cấp luồng khởi chạy từ gốc repository. Xử lý được đường dẫn có khoảng trắng. Khi gọi subprocess, dùng interpreter xác định và danh sách đối số; không ghép chuỗi lệnh từ dữ liệu form, không dùng `shell=True`. Không cung cấp ô cho người dùng nhập lệnh shell tùy ý.

Nếu sau này đưa frontend lên hosting tĩnh, phải khai báo backend Python riêng; không giả định hosting tĩnh hoặc một Worker JavaScript có thể trực tiếp chạy NumPy/CNN của repository.

## 5. Quy tắc vật lý và hợp đồng dữ liệu bắt buộc

- Baseline: SISO, QPSK/16QAM/64QAM, `nfft=64`, `cp_length=16`, `num_payload_symbols=2`, `fft_norm='ortho'`.
- Trong một khoảng OFDM, mỗi sóng mang con mang một ký hiệu điều chế. Qua nhiều khoảng OFDM, mỗi sóng mang truyền một chuỗi ký hiệu. Không đồng nhất ký hiệu điều chế, ký hiệu OFDM và mẫu thời gian.
- Mảng payload nội bộ có shape `(num_payload_symbols,nfft)` với phần tử `X[m,k]`; FFT/IFFT chạy theo trục k cuối cùng, riêng cho từng m. Giao diện hiển thị chuyển vị thành hàng k/cột m, nên trên màn hình IFFT tương ứng với từng cột. Sau IFFT, mỗi mẫu thời gian chứa đóng góp từ nhiều sóng mang con; không ánh xạ một bin thành riêng một mẫu thời gian.
- Payload dùng cả 64 bin, kể cả DC; chưa có guard/pilot trong payload. Không tự vẽ thêm pilot hoặc gọi baseline là hệ thống tuân thủ đầy đủ một chuẩn vô tuyến thực tế.
- Một preamble OFDM BPSK cố định có CP được thêm đầu khung. `preamble_type` và `preamble_seed` khai báo cách tạo; số lượng một preamble đang cố định trong mã. `num_payload_symbols` không đếm preamble.
- Mặc định một khung phát có `(1+2)×(64+16)=240` mẫu. Cửa sổ phân loại chỉ có `64×2=128` giá trị phức ở từng nhánh, bỏ CP và preamble.
- Kênh Rayleigh là FIR tám tap trễ từ 0 đến 7 mẫu, giữ nguyên trong khung, lấy độc lập giữa các khung; PDP đồng đều về kỳ vọng. Không ép từng hiện thực kênh có cùng tổng công suất.
- SNR dùng công suất phát tham chiếu chia cho tổng công suất nhiễu phức; không đặt lại mức nhiễu theo suy hao từng khung. Lưu SNR danh định và SNR đo được; không gọi SNR này là Eb/N0.
- AWGN có nhiễu ở cả I và Q; phương sai mỗi thành phần bằng một nửa phương sai nhiễu phức.
- Giữ `norm='ortho'` trong chế độ baseline. Đáp ứng vật lý `H_true` được tính bằng FFT không chuẩn hóa của các tap, để hệ thức `Y=H_true×X` đúng khi không nhiễu và CP đủ dài.
- A: payload miền thời gian sau bỏ CP, trước FFT. B: payload sau FFT, trước cân bằng. C: sau ước lượng LS từ preamble thu và cân bằng ZF có điều hòa. Đây không phải bộ cân bằng MMSE.
- A/B/C phải được lấy từ đúng cùng một khung, cùng dữ liệu, cùng kênh và nhiễu. Không mô phỏng lại riêng cho từng biểu đồ hoặc từng nhánh.
- Đầu vào CNN chuẩn hóa từng cửa sổ bằng `z/sqrt(mean(abs(z)^2)+norm_epsilon)`. Chia I/Q cho cùng hệ số; không suy ra công suất thu tuyệt đối hoặc SNR từ tensor đã chuẩn hóa.
- Kênh thật, bit phát và nhãn thật chỉ dùng ở vùng chẩn đoán được ghi rõ. Không dùng chúng để tạo C hoặc đặc trưng đầu vào CNN. Chòm sao tham chiếu ứng với nhãn chỉ là lớp phủ kiểm chứng.

Hợp đồng dữ liệu hiện tại:

| Nội dung | Dạng dữ liệu |
|---|---|
| NPZ `A`, `B`, `C` | `(N,2,L)`, `float32`, I trước Q; baseline `L=128` |
| NPZ `labels`, `snrs`, `frame_ids`, `splits` | Vector dài N; split 0/1/2 tương ứng train/validation/test |
| Nhãn số | Theo thứ tự `config.modulations`; mặc định QPSK=0, 16QAM=1, 64QAM=2 |
| JSON `frame_records` | Kênh, SNR, frame ID và các chỉ số chẩn đoán từng khung |
| Định danh trên web | `(dataset_id, frame_id)` vì frame ID có thể lặp giữa hai dataset |

Không giả định `channel_types` hoặc chẩn đoán có sẵn dưới dạng vector trong NPZ. Ghép metadata bằng ID và kiểm tra quan hệ một-một. Chỉ chuyển dữ liệu cần xem sang JSON; không gửi toàn bộ dataset cho trình duyệt. Mảng phức phải được mã hóa rõ thành I/Q; giá trị không hữu hạn phải có cách biểu diễn và lý do, không trả JSON chứa NaN/Infinity không chuẩn.

Dataset NPZ hiện chỉ lưu A/B/C đã chuẩn hóa; các mảng raw và trace chi tiết phải là artifacts riêng nếu có thu thập. Khi mở dataset nhập từ ngoài mà không có artifacts đó, các góc nhìn raw/lưới phát/tap tương ứng phải ghi “Không có dữ liệu chẩn đoán”. Không dựng lại dữ liệu ngẫu nhiên hoặc coi tensor chuẩn hóa là bản raw gốc.

## 6. Giao diện và tổ chức màn hình

Giao diện tiếng Việt, giữ thuật ngữ phổ biến như FFT, IFFT, SNR, checkpoint và epoch kèm giải thích ngắn khi cần. Dùng sidebar gọn, vùng nội dung rộng cho biểu đồ; mặc định nền sáng, chữ rõ, tương phản đủ. Ưu tiên 1440px và dùng được ở 1024px; màn hình nhỏ xếp biểu đồ thành một cột.

Màu A/B/C cố định, ví dụ A xanh dương, B cam, C tím; trạng thái có cả chữ và biểu tượng. Chỉ dùng xanh lá cho kết quả đã chạy đạt. Không dùng màu là tín hiệu nhận biết duy nhất. Không cần ảnh stock, hero marketing, hiệu ứng nền hoặc bảng KPI trang trí.

Sidebar gồm:

1. Tổng quan.
2. Phòng thí nghiệm OFDM.
3. Bộ kiểm thử.
4. Dữ liệu.
5. CNN.
6. Lịch sử & so sánh.

Giải thích thuật ngữ có thể đặt trong drawer hoặc phần mở rộng tại đúng chỗ dùng; không cần thêm một trang hướng dẫn dài vào luồng thao tác chính.

### 6.1. Tổng quan

Hiển thị tình trạng backend, khả năng hiện có, cấu hình đang chọn và các lần chạy gần nhất. Cho ba hành động chính: xem một khung, chạy kiểm thử, tạo tập nhỏ.

Tóm tắt các giá trị có ích: FFT, CP, số payload, một preamble, độ dài khung, L, mức SNR đang chọn và seed. Các số dẫn xuất phải tính từ cấu hình thực tế. Chưa chạy kiểm thử thì ghi “Chưa chạy”; không dùng số đạt từ README làm trạng thái hiện tại.

### 6.2. Phòng thí nghiệm OFDM

Bố cục: panel cấu hình bên trái; sơ đồ chuỗi xử lý ở trên; biểu đồ lớn ở giữa; thông số khung và chẩn đoán ở dưới hoặc drawer bên phải.

Các nhóm cấu hình:

- Điều chế và OFDM: modulation, FFT, CP, số payload.
- Preamble: loại cố định, seed, số lượng một ký hiệu được hiển thị là thông số dẫn xuất/chỉ đọc.
- Kênh và nhiễu: AWGN/Rayleigh, tap/PDP nếu phù hợp, SNR.
- Tái lập: seed chung; phần nâng cao cho epsilon.

Cho tải baseline, nhập/xuất JSON và lưu bản sao cấu hình. Không ghi đè baseline khi người dùng chỉ đổi form. Đổi form chưa chạy lại thì giữ kết quả cũ kèm nhãn cấu hình đã thay đổi; không gán kết quả cũ cho cấu hình mới.

Các tab quan sát cùng một khung:

- **Lưới sóng mang:** hàng là chỉ số sóng mang k, cột là chỉ số ký hiệu payload m; mỗi ô hiển thị ký hiệu điều chế, I/Q và nhóm bit khi bật chẩn đoán. Với baseline, lưới là 64 hàng × 2 cột; IFFT chạy trên từng cột theo bố cục hiển thị này.
- **IFFT và khung thời gian:** chọn một cột OFDM, xem 64 mẫu đầu ra IFFT; đánh dấu 16 mẫu cuối được sao chép thành CP. Hiển thị khung gồm preamble/payload/CP đúng thứ tự. I/Q cùng trục thời gian, có chọn đoạn và tooltip chỉ số.
- **A/B/C:** chọn một hoặc hai nhánh để xem cạnh nhau; cùng `frame_id`, ký hiệu payload và lựa chọn raw/normalized. B/C có chòm sao tham chiếu khi bật lớp phủ chẩn đoán. Scatter I/Q của A chỉ được gọi là phân bố mẫu thời gian, không mô tả là chòm sao QAM trực tiếp.
- **Kênh:** tap theo trễ, biên độ/pha đáp ứng tần số và kênh ước lượng. Đường H_true được ghi là thông tin kiểm chứng trong mô phỏng.
- **Quét SNR:** BER, EVM và NMSE từ các lần mô phỏng thật; công bố số khung, số bit và cách tổng hợp. BER tổng là tổng bit sai/tổng bit được so sánh. Đây là các chỉ số bộ thu vật lý, không phải accuracy CNN.

Vùng giải thích tại chỗ cần có ví dụ ngắn cho: ký hiệu điều chế so với mẫu; FFT/IFFT; CP; preamble; công suất/RMS; hai epsilon; seed. Không đánh đồng CP với các ký hiệu QPSK sao chép trên sóng mang.

Nếu thiếu sample rate, trục thời gian dùng chỉ số mẫu và trục phổ dùng bin hoặc tần số chuẩn hóa; không tự ghi giây/Hz. Giữ riêng phổ dạng sóng và dữ liệu trên các bin sau FFT, ghi đúng phép tính và đơn vị.

Chòm sao phải có tỷ lệ trục I/Q 1:1, số trên trục và tùy chọn khóa cùng giới hạn B/C. Khi đổi raw/normalized, hiển thị thang đo và chòm sao tham chiếu ở cùng hệ tọa độ. Không tự co giãn mỗi biểu đồ rồi kết luận năng lượng hoặc chất lượng tốt hơn chỉ từ kích thước hình.

### 6.3. Bộ kiểm thử

Phân nhóm: điều chế, FFT/IFFT và khung, CP, kênh/nhiễu, LS/ZF, dữ liệu/tái lập. Cho chạy toàn bộ hoặc nhóm được hỗ trợ; lựa chọn này phải ánh xạ tới tập test định trước.

Mỗi trường hợp có tên dễ hiểu, điều kiện kiểm tra, dung sai, giá trị đo nếu có, trạng thái và chi tiết lỗi. Trạng thái gồm chưa chạy, đang chạy, đạt, không đạt, lỗi thực thi và bỏ qua. Phân biệt test suite dùng fixture riêng với phép chẩn đoán của cấu hình form hiện tại.

Backend gọi pytest thật, xuất JUnit XML và lưu stdout/stderr, exit code, thời gian, phiên bản môi trường/mã và cấu hình liên quan. Parse báo cáo có cấu trúc để biết số test; không cứng hóa số lượng 54 hay suy ra “đạt” từ một dòng log có chữ PASS.

### 6.4. Dữ liệu

Tạo dataset với lựa chọn SNR **demo / đầy đủ / tùy chỉnh**, cùng số khung cho mỗi tổ hợp điều chế × kênh × SNR. Gọi API Python với `snr_list` được chỉ định rõ.

Trước khi chạy, hiển thị tổng số khung và ước lượng dung lượng tối thiểu của A/B/C: `N×3×2×L×4 byte`; ghi rõ chưa tính metadata và bộ nhớ tạm. Không tự đặt số lượng lớn khi người dùng chỉ chọn demo.

Danh sách dataset có cấu hình, seed, thời điểm, kích thước, phân bố lớp/kênh/SNR/split và kết quả kiểm tra. Cho xem một khung theo ID, tải NPZ/JSON và đọc báo cáo chất lượng. Nạp lại dataset phải kiểm tra schema, shape, dtype, độ dài, finite values, class mapping, split, tính duy nhất của ID và khớp metadata.

Các nhánh/cửa sổ của cùng khung phải cùng split. Nếu sau này tái sử dụng payload/kênh hoặc tạo nhiều mức nhiễu từ cùng khung gốc, lưu `parent_frame_id` và chia theo nhóm phụ thuộc đó. Không coi đổi tên ID là đủ ngăn rò rỉ dữ liệu.

### 6.5. CNN

Hiển thị mức sẵn sàng: dataset đã kiểm tra, đủ các tập cần thiết, backend CNN có/chưa có, checkpoint tương thích có/chưa có.

Chuẩn bị các tab **Cấu hình / Huấn luyện / Đánh giá** theo mục 9. Khi chưa có backend, tab giải thích điều kiện cần và các thao tác chưa hỗ trợ bị khóa với lý do. Không hiện đồ thị giả, checkpoint giả hoặc accuracy mẫu như kết quả thật.

### 6.6. Lịch sử & so sánh

Bảng lần chạy có tìm kiếm, lọc loại job/trạng thái/dataset/nhánh/kênh và chọn 2–4 run để so sánh. Trang chi tiết chứa cấu hình có hiệu lực, log, metrics, artifacts, thời gian và nguồn dữ liệu.

So sánh biểu đồ theo cùng trục, có bảng khác biệt cấu hình. Khi dataset/split/quy trình đánh giá khác nhau, nêu rõ trước khi người dùng diễn giải chênh lệch. Kết quả OFDM và CNN có kiểu metric riêng, không đặt BER và accuracy trong một cột chung tên “độ chính xác”.

## 7. Tác vụ, API và khả năng tái lập

Các endpoint dưới đây là hợp đồng gợi ý; có thể đổi tên nhưng phải giữ hành vi:

| Endpoint | Chức năng |
|---|---|
| `GET /api/capabilities` | Các tác vụ backend thực sự hỗ trợ, gồm trạng thái CNN |
| `POST /api/config/validate` | Kiểm tra và trả cấu hình có hiệu lực cùng thông số dẫn xuất |
| `POST /api/jobs` | Tạo job có loại được cho phép và request đã xác thực |
| `GET /api/jobs/{id}` | Trạng thái, bước hiện tại, tiến độ có căn cứ, lỗi |
| `POST /api/jobs/{id}/cancel` | Yêu cầu dừng tác vụ được hỗ trợ |
| `GET /api/runs` và `GET /api/runs/{id}` | Lịch sử và chi tiết kết quả |
| `GET /api/datasets` và endpoint xem frame | Metadata, thống kê và một phần dữ liệu cần quan sát |
| Endpoint artifact theo ID | Tải tệp đã đăng ký trong kết quả, không cho đọc đường dẫn tùy ý |

Loại job tối thiểu: kiểm thử OFDM, mô phỏng khung, quét SNR, sinh/kiểm tra dataset. Chuẩn bị hợp đồng `cnn_train`, `cnn_evaluate`; khi chưa hỗ trợ phải trả lỗi rõ và UI không cho khởi chạy.

Trạng thái job: queued → running → succeeded/failed/cancelled; có thể có cancelling/interrupted. Chỉ ghi succeeded sau khi artifacts và metadata hoàn tất. Khi backend khởi động lại, job mất worker phải được đánh dấu interrupted, không tự coi hoàn thành hoặc tự khởi chạy huấn luyện lại.

Các hàm hiện tại chưa có callback tiến độ/hủy. Nếu chưa thêm được tiến độ theo từng khung, dùng trạng thái đang xử lý không có phần trăm; không chạy thanh tiến độ theo đồng hồ giả. Nếu cần callback, bổ sung tối thiểu và giữ kết quả số học không đổi. Hủy phải dừng worker hoặc dừng tại ranh giới an toàn; artifacts dở dang được đánh dấu chưa hoàn chỉnh.

Mỗi run lưu tối thiểu:

- `run_id`, loại tác vụ, trạng thái, thời điểm bắt đầu/kết thúc, thời lượng.
- Snapshot cấu hình có hiệu lực, danh sách SNR thực dùng, seed và quy tắc chia tập.
- Phiên bản mã nếu truy xuất được; nếu không có Git, ghi rõ và dùng fingerprint mã/cấu hình phù hợp.
- Phiên bản Python/phụ thuộc, CPU/GPU nếu liên quan, dataset ID và fingerprint.
- Metrics, số lượng mẫu/khung/bit thực đo, log, danh mục artifacts và quan hệ tới run/dataset cha.

Reload trang vẫn xem lại được job và kết quả. Giới hạn số job nặng đồng thời; phân trang và giảm số điểm khi vẽ, ghi rõ số điểm hiển thị. Tính metrics trên dữ liệu đầy đủ, không tính trên tập điểm đã giảm để vẽ.

## 8. Các vấn đề hiện có cần xử lý khi tích hợp

Đối chiếu lại với mã mới nhất, không chỉ dựa vào mô tả trong README:

- `snr_db_range` chưa được CLI `generate` sử dụng; API mặc định lấy `demo_snr_db`. Web phải truyền danh sách SNR thực chọn và ghi vào metadata.
- CLI demo dùng cứng một số lớp/kênh/mức SNR. Không gọi nguyên demo rồi gán nhãn theo form nếu dữ liệu thực khác cấu hình. Ưu tiên API thư viện.
- Cấu hình hiện cho phép FFT norm khác `ortho` nhưng mức nhiễu vẫn lấy công suất tham chiếu 1. Khóa `ortho` ở web baseline cho đến khi sửa và kiểm chứng quy ước công suất.
- CP lớn hơn Nfft đang có nguy cơ tạo sai chiều dài. Từ chối `cp_length > nfft`; kiểm tra số nguyên, không âm, cùng điều kiện CP đủ dài khi không cho phép ISI.
- Kiểm tra tỷ lệ split hữu hạn trong [0,1], tổng bằng 1, số khung nguyên dương. Phân bổ phải có tổng đúng N, không âm; công bố cách làm tròn. Không cho bắt đầu huấn luyện nếu thiếu các tập cần thiết hoặc thiếu lớp cần học.
- Khóa lạ có thể đang bị bỏ qua, đường dẫn JSON sai có thể làm CLI âm thầm dùng mặc định. Web phải báo lỗi cụ thể, không âm thầm thay thế cấu hình.
- `load_dataset` chưa xác thực đầy đủ dữ liệu nhập; cần lớp kiểm tra trước khi đưa vào CNN. Nếu có nhập bit thủ công, từ chối giá trị ngoài 0/1.
- CLI `validate` hiện in tên kiểm tra trực tiếp `Y=H×X` nhưng chưa thực hiện đúng phép so sánh đó; một số phép “không nhiễu” dùng SNR rất cao. Để báo cáo kiểm thử thật, dùng phép kiểm xác định trong pytest hoặc sửa validate kèm kiểm thử. Không coi nhiễu rất nhỏ là không nhiễu tuyệt đối.

Các ràng buộc này phải được thực hiện ở backend. Form kiểm tra trước để giúp người dùng, nhưng không thay thế xác thực backend. Khi có lỗi, trả tên trường, lý do và cách sửa.

## 9. Hợp đồng mở rộng CNN cho giai đoạn sau

Thiết kế các phần sau độc lập với DSP và UI, để sau này bổ sung runner không phải viết lại ứng dụng:

1. `DatasetManifest`: dataset ID/fingerprint, sơ đồ nhãn, shape/dtype, thứ tự I/Q, thứ tự bin/ký hiệu, chuẩn hóa, tập frame ID cho từng split.
2. `TrainConfig`: kiến trúc và phiên bản, nhánh A/B/C, optimizer, learning rate, batch size, epochs, seed, device, tiêu chí chọn checkpoint và early stopping. Không nhét các trường này vào JSON vật lý OFDM nếu chưa có schema riêng.
3. `TrainerAdapter`: kiểm tra khả năng hỗ trợ, chạy/hủy, phát metrics theo epoch, lưu checkpoint và lịch sử. Mô hình nhận tensor `(batch,2,L)`; chuyển trục nếu có phải được ghi rõ và kiểm thử.
4. `ModelManifest`: kiến trúc, trọng số/checkpoint, input shape, nhãn số, preprocessing, dataset/train run nguồn và fingerprint.
5. `EvaluatorAdapter`: nạp checkpoint tương thích và đánh giá tập được chỉ định; không nhận thông tin oracle làm feature.

Khi triển khai CNN thật, yêu cầu:

- Bắt đầu với một kiến trúc CNN nhỏ được mô tả rõ, có sơ đồ lớp và số tham số; ghi rõ nếu là kiến trúc tự thiết kế. Không gọi là tái lập VT-CNN2/ResNet từ bài báo nếu chưa đối chiếu kiến trúc và quy trình.
- Train chỉ cập nhật trọng số bằng tập train; validation dùng chọn checkpoint/siêu tham số; test dùng đánh giá sau khi đã chốt lựa chọn. Không dùng test để chọn epoch tốt nhất hoặc fit preprocessing.
- Chạy các mô hình A/B/C riêng với cùng dataset, frame split và quy trình huấn luyện tương đương. Nêu số tham số, seed và điều kiện để so sánh. Mô hình kết hợp ba nhánh là một thí nghiệm riêng, không gộp ngầm vào kết quả một nhánh.
- Learning curves có train/validation loss và accuracy theo epoch. Test metrics nằm ở lần đánh giá riêng, không đưa test vào vòng chọn mô hình.
- Báo cáo accuracy, macro-F1 và precision/recall/F1 theo lớp, support; chia theo SNR, kênh và nhánh khi đủ dữ liệu.
- Confusion matrix có số đếm và chế độ chuẩn hóa theo lớp thật; hàng là nhãn thật, cột là nhãn dự đoán. Nhóm không có mẫu hiển thị thiếu dữ liệu, không tự gán accuracy 0 hoặc 100%.
- Đường accuracy–SNR có số mẫu mỗi điểm và phương pháp gộp. Nếu có nhiều seed, báo độ biến thiên và số lần lặp; không tự tạo dải tin cậy khi chưa tính.
- Lưu kết quả từng dự đoán gồm dataset/frame ID, nhãn thật, nhãn dự đoán và score nếu có. Không diễn giải score softmax là xác suất đã hiệu chuẩn.
- Đo thời gian suy luận phải nêu thiết bị, batch size, warm-up và cách đồng bộ GPU nếu dùng. Không so sánh tốc độ trên các điều kiện khác nhau mà không công bố.
- Lưu checkpoint tốt nhất, cấu hình, class mapping, preprocessing, lịch sử, môi trường và kết quả đánh giá. Nạp lại phải cho kết quả phù hợp trong dung sai công bố.
- Hỗ trợ CPU cho smoke test; nếu chọn GPU mà máy không có, báo rõ hoặc dùng fallback được người dùng nhìn thấy. Không hứa tái lập tuyệt đối giữa mọi GPU/nền tảng.

Khi bổ sung runner ở giai đoạn 2, có smoke test CPU với tập nhỏ: chạy ít nhất một epoch, ghi loss thật, lưu/nạp checkpoint rồi đánh giá trên split được chỉ định. Test này kiểm tra đường chạy và tính nhất quán, không chứng minh khả năng tổng quát hóa hoặc mức accuracy nghiên cứu.

Ở giai đoạn 1, định nghĩa và kiểm thử hợp đồng/khả năng sẵn sàng; chưa tuyên bố đã kiểm chứng thuật toán huấn luyện. Dữ liệu fixture chỉ dùng trong kiểm thử phần mềm, không đưa vào dashboard như số đo nghiên cứu.

## 10. Kiểm thử và tiêu chí nghiệm thu

Phân biệt ba loại kết quả: **kiểm thử phần mềm web**, **kiểm chứng vật lý OFDM** và **đánh giá hiệu năng phân loại CNN**. Một loại đạt không tự chứng minh hai loại còn lại.

| Phạm vi | Điều kiện nghiệm thu |
|---|---|
| Vị trí ứng dụng | Frontend/backend, phụ thuộc, kiểm thử web, script và tài liệu ở trong `Web/`; runtime ở `outputs/web/`; giữ file prompt; dùng trực tiếp `src/ofdm` và không tạo thêm dự án web ở gốc |
| Điều chế | Ánh xạ/giải ánh xạ đúng các điểm; năng lượng trung bình lý thuyết chòm sao bằng 1 |
| FFT/IFFT và CP | Khép vòng thật sự không nhiễu khôi phục dữ liệu; CP=0 không nhân đôi khối; đủ ký hiệu cuối; chiều dài khung đúng |
| FIR và LS/ZF | Với CP đủ dài, phép kiểm trực tiếp không nhiễu thỏa Y=H×X trong dung sai; LS dùng preamble; kênh thật chỉ dùng kiểm chứng |
| Nhiễu/kênh | complex64/complex128 có nhiễu I/Q đúng; phương sai/SNR/PDP kiểm tra trên đủ mẫu với seed và dung sai thống kê |
| A/B/C | Đúng khung/kênh/nhiễu, thứ tự và shape; không NaN/Inf; C không dùng nhãn hoặc H_true |
| Cấu hình | Từ chối trường sai, khóa lạ, CP quá dài/ngắn không được phép, split âm, số khung sai; không fallback âm thầm |
| Dataset | Roundtrip dữ liệu đúng; file thiếu/sai schema bị từ chối; split đúng tổng N, không rò rỉ nhóm; tái lập cùng seed/cách chạy |
| Backend/job | Thực thi và lưu kết quả thật; trạng thái lỗi/hủy/restart đúng; không gán artifact của run khác; tải artifact theo ID hợp lệ |
| Giao diện | Đồng bộ frame và cấu hình giữa các biểu đồ; phân biệt raw/normalized; lỗi có thông tin; không hiện số giả khi API lỗi |
| CNN giai đoạn 1 | Trang sẵn sàng phản ánh capabilities thật; hợp đồng dataset/model được kiểm tra; không chạy huấn luyện khi thiếu backend |
| CNN giai đoạn 2 | Forward đúng shape; loss/metrics trên fixture có đáp án đúng; tập test không tham gia chọn mô hình; checkpoint save/load và preprocessing/class mapping nhất quán |

Không đặt tiêu chí C luôn tốt hơn B trong từng khung, BER luôn bằng 0 khi có nhiễu, hoặc đường Monte Carlo luôn đơn điệu. Không hứa accuracy CNN cụ thể trước khi có thí nghiệm.

Chạy bộ pytest OFDM hiện có, bổ sung kiểm thử hồi quy cho thay đổi thực tế và kiểm thử tích hợp web có ý nghĩa. Không thêm nhiều test chỉ để kiểm tra lại hằng số hoặc cấu trúc component.

Kịch bản end-to-end tối thiểu của giai đoạn 1:

1. Mở web, tải baseline, thấy 64 sóng mang, CP 16, hai payload, một preamble, 240 mẫu/khung và L=128.
2. Chạy một khung 16QAM/Rayleigh tại SNR chọn trước; lưới, waveform, kênh và A/B/C thuộc cùng run/frame. Chuyển raw/normalized không mô phỏng lại.
3. Chạy bộ kiểm thử; số lượng/trạng thái lấy từ kết quả thật, có tải báo cáo và đọc lỗi.
4. Sinh tập nhỏ với số khung/SNR được chọn; tổng N đúng; xem phân bố, kiểm tra split, tải và nạp lại NPZ/JSON thành công.
5. Nhập cấu hình hoặc dataset sai; thấy lỗi hữu ích, không có kết quả giả thay thế.
6. Reload khi có job hoặc sau khi hoàn tất; trạng thái/lịch sử vẫn đúng. Thử hủy và lỗi worker bằng bài kiểm thử tích hợp phù hợp.
7. Mở trang CNN khi chưa có runner; nhìn thấy điều kiện còn thiếu, không có accuracy hay nút huấn luyện hoạt động giả.
8. Chọn hai run; thấy khác biệt cấu hình và biểu đồ từ đúng artifacts; xuất được báo cáo.

Xuất tối thiểu cấu hình/metrics JSON, bảng CSV và hình PNG; biểu đồ khoa học nên có thêm SVG hoặc định dạng vector khi thư viện hỗ trợ. Báo cáo ghi run/dataset ID, cấu hình, số mẫu, định nghĩa metric và giả định đồng bộ.

## 11. Thứ tự thực hiện và bàn giao

1. Kiểm tra repository, ghi nhận API/khả năng thật và các lỗi liên quan. Chốt kiến trúc ngắn gọn rồi triển khai trong `Web/`, giữ lại file prompt hiện có, không dừng ở bản kế hoạch.
2. Làm một luồng hoàn chỉnh: tải baseline → mô phỏng Python → xem một khung trên web → lưu run.
3. Hoàn thiện kiểm thử, quét SNR, tạo/kiểm tra dataset và lịch sử/so sánh.
4. Hoàn thiện kiến trúc mở rộng CNN, trang sẵn sàng và hợp đồng dữ liệu/checkpoint; giữ ranh giới giai đoạn rõ ràng.
5. Chạy kiểm thử backend, kiểm thử OFDM và frontend production build. Kiểm tra trình duyệt cho các luồng chính nếu có công cụ; công bố đúng phần chưa thể kiểm chứng.

Bàn giao mã chạy được trong `Web/`, hướng dẫn PowerShell tại `Web/README.md` với luồng chạy từ thư mục gốc, phụ thuộc đã khóa, ví dụ chạy nhỏ, tài liệu cấu trúc dữ liệu/API, các lệnh kiểm tra và kết quả thực đã chạy. Liệt kê những tệp ngoài `Web/` đã sửa nếu có, cùng lý do tích hợp hoặc lỗi OFDM tương ứng. Nêu rõ phần OFDM đã hoạt động, phần CNN đã chuẩn bị và công việc còn lại để huấn luyện/đánh giá CNN thật.

Tự kiểm tra trước khi kết thúc: người dùng có thể giải thích được một cột ký hiệu điều chế đi qua IFFT thành các mẫu thời gian ra sao, tìm preamble ở đâu, kiểm tra bằng số đo thật, và tiếp tục sang CNN mà không làm mất nguồn gốc dữ liệu hoặc phải viết lại giao diện hay không?
