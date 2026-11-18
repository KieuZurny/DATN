> Tài liệu lưu trữ theo thời điểm viết. Không dùng nguyên nội dung này để triển khai lại bản hiện tại hoặc kết luận lỗi vẫn còn. Đường dẫn, lệnh chạy và phạm vi chức năng hiện hành xem [README dự án](../../README.md).

# Prompt xây dựng phần mô phỏng OFDM

Sao chép toàn bộ phần trong khối dưới đây vào phiên làm việc với AI lập trình tại thư mục gốc `Code`.

```text
Bạn là kỹ sư xử lý tín hiệu số, có nhiệm vụ TRIỂN KHAI và KIỂM THỬ phần mô phỏng OFDM băng gốc cho đồ án nhận dạng điều chế bằng CNN. Hãy đọc mã và tài liệu trong workspace trước khi sửa, sau đó thực hiện công việc đến khi có bản chạy được. Không chỉ trả về thiết kế hoặc mã minh họa.

1. Phạm vi và nguồn

- Đọc AGENTS.md nếu có, references/README.md, docs/reviews/ofdm_code_review.md và hai bản thảo docs/thesis/text/1_1.md, 1_2.md.
- Đọc trực tiếp các hàm liên quan trong references/CommPy/commpy/modulation.py, channels.py và references/radioml-dataset/generate_RML2016.10a.py, transmitters.py.
- Chỉ dùng các thư mục CommPy và radioml-dataset làm nguồn tham khảo. Viết mã đồ án trong src; đặt kiểm thử trong Test. Giữ nguyên mã nguồn và tài liệu tham khảo.
- Ghi rõ nguồn ở cấp file/hàm hoặc mục/trang đã thực sự đọc. Nếu sử dụng lại mã, giữ thông tin bản quyền và kiểm tra giấy phép.
- Các file DOCX được nhắc trong sources.md hiện không có trong originals; dùng bản Markdown hiện có và ghi giới hạn đối chiếu. Nếu đọc được Đe_cuong_DATN_N25.pdf, đối chiếu phạm vi trước khi triển khai; không tuyên bố đã đọc khi công cụ không đọc được.
- QPSK/16QAM/64QAM, FFT/CP và mô hình kênh trong bản thảo đều chưa chốt. Các giá trị mặc định dưới đây là cấu hình đề xuất để có baseline chạy được, phải có thể thay đổi qua cấu hình.
- Mục tiêu lượt này là OFDM phát–kênh–thu, kiểm tra tính đúng và xuất dữ liệu A/B/C. Chưa huấn luyện CNN, triển khai MCS, mã hóa kênh hay tuyên bố tuân thủ đầy đủ 5G NR.

2. Tổ chức và giao diện

Đề xuất cấu trúc gọn, có thể điều chỉnh theo workspace:

src/ofdm/
  __init__.py
  config.py          # cấu hình và kiểm tra hợp lệ
  modulation.py      # ánh xạ, chòm sao, giải ánh xạ để đo BER
  transmitter.py     # lưới tần số, IFFT, CP, preamble, payload
  channel.py         # AWGN và FIR Rayleigh theo khối
  receiver.py        # bỏ CP, FFT, LS từ preamble, cân bằng
  dataset.py         # ghép A/B/C, chia tập, chuẩn hóa, lưu metadata
  __main__.py        # lệnh demo/generate/validate
Test/test_ofdm_*.py
configs/ofdm_baseline.json

Cung cấp README hướng dẫn chạy từ thư mục gốc và danh sách phụ thuộc riêng cho mã đồ án. Ưu tiên Python/NumPy trong .venv hiện có, không buộc cài GNU Radio hoặc chạy RadioML Python 2. Không nâng cấp môi trường hàng loạt. Không thêm framework học sâu khi chưa cần.

Mỗi hàm DSP phải nêu shape, dtype, thứ tự trục và quy ước FFT. Dùng số nguyên cho kích thước/chỉ số; giữ tín hiệu phức xuyên suốt. Kiểm tra tham số, xử lý cp_length=0 riêng, không âm thầm bỏ phần khung dư.

3. Cấu hình baseline đề xuất

- SISO, QPSK/16QAM/64QAM, cùng xác suất ký hiệu; chuẩn hóa chòm sao theo năng lượng TRUNG BÌNH LÝ THUYẾT E[|s|²]=1. Ghi rõ quy tắc gán bit và pha QPSK; không mặc định ánh xạ CommPy giống ánh xạ ETSI.
- Nfft=64, CP=16, hai ký hiệu payload mỗi khung. Baseline mô phỏng giản lược sử dụng cả 64 bin làm dữ liệu, kể cả DC; không có guard/pilot trong payload. Do đó L=128 cho cả A/B/C mà không phải cắt hoặc đệm. Đây là lựa chọn nghiên cứu, không phải cấu hình OFDM chuẩn thực tế.
- Một ký hiệu preamble OFDM có CP đặt trước payload; các giá trị BPSK đã biết, khác 0 trên toàn bộ 64 bin, cố định độc lập với nhãn điều chế. Preamble không được đưa vào cửa sổ phân loại.
- Dùng cùng quy ước FFT/IFFT trực chuẩn, ví dụ norm='ortho'. Khi tính đáp ứng kênh vật lý H[k] từ các tap h, dùng FFT không chuẩn hóa của h có đệm tới Nfft để quan hệ Y=H*X đúng; kiểm thử riêng điểm này.
- Đồng bộ thời gian lý tưởng, CFO=0 và không có lệch tần số lấy mẫu trong baseline. Công bố đây là giả định mô phỏng. Các sai lệch thực tế là phần mở rộng tùy chọn.
- Kênh AWGN hoặc Rayleigh FIR với 8 tap liên tiếp, PDP đồng đều làm mặc định đề xuất; tổng công suất tap kỳ vọng bằng 1. Không ép chuẩn hóa từng hiện thực kênh về cùng năng lượng. Giữ các tap không đổi trong toàn bộ preamble và payload của một khung, lấy độc lập giữa các khung.
- Điều kiện CP >= max_delay_samples; đối với 8 tap liên tiếp là CP >= 7. Dùng tích chập tuyến tính trên toàn khung nối tiếp; xử lý rõ độ dài đầu ra, phần đuôi và căn chỉnh cửa sổ thu.
- SNR đề xuất -10 đến 20 dB, bước 2 dB; demo chỉ cần 0/10/20 dB và ít khung. Chưa tự chạy sinh tập lớn.
- Định nghĩa SNR là công suất mẫu phức hữu ích phía phát chia cho tổng phương sai nhiễu phức tại máy thu. Với kênh đa đường, giữ mốc công suất phát này; không đặt lại mức nhiễu theo độ suy hao tức thời từng khung. Lưu cả SNR danh định và SNR đo tại thu trong metadata kiểm tra.
- Sinh w=sqrt(sigma²/2)*(u+j*v), u/v Gaussian chuẩn độc lập. Không dùng isinstance(x[0], complex) để nhận diện dtype phức. Không trộn SNR mẫu, Es/N0 và Eb/N0.
- seed gốc đề xuất 2026; tách RNG/seed cho bit, kênh, nhiễu và chia tập. Seed không được quyết định theo nhãn theo cách tạo dấu hiệu riêng cho lớp.

Nếu bổ sung chế độ có guard/DC rỗng và pilot, cấu hình phải khai báo rõ chỉ số data/pilot/null theo cùng một quy ước FFT; kiểm tra không chồng lấn. Chế độ này có thể làm số mẫu A và B/C khác nhau. Phải công bố cách chọn cửa sổ và phần thông tin được giữ/bỏ; không cắt, đệm hoặc dùng L=128 một cách ngầm định để tuyên bố so sánh công bằng.

4. Ba nhánh nhận dạng lấy từ CÙNG một lần mô phỏng khung

A: mẫu thời gian của hai ký hiệu payload sau bỏ CP, trước FFT.
B: ký hiệu phức sau FFT, trước cân bằng; giữ thứ tự ký hiệu rồi thứ tự bin đã công bố.
C: ký hiệu phức sau cân bằng, cùng vị trí payload và thứ tự với B.

- Ước lượng H_hat[k]=Y_preamble[k]/X_preamble[k] bằng LS trên preamble thu có nhiễu. Không dùng H_true, bit payload, nhãn điều chế hoặc chòm sao ứng với nhãn để xử lý đầu vào C.
- Với baseline kênh không đổi theo khung, dùng H_hat này cho hai ký hiệu payload. Cân bằng ZF có ngưỡng bảo vệ hoặc dạng liên hợp chia cho |H_hat|²+epsilon; nêu rõ epsilon và tránh gọi đây là MMSE nếu chưa mô hình hóa đúng công suất/nhiễu.
- H_true và bit phát chỉ được đi vào nhánh kiểm chứng, đo BER/EVM/NMSE và kết quả oracle được đánh dấu riêng; không thuộc tensor đầu vào CNN hoặc bộ chuẩn hóa.
- Mỗi mẫu xuất ba tensor A/B/C dạng (2,L), float32; tập dữ liệu dạng (N,2,L), với hàng I rồi Q. Baseline L=128. Lưu nhãn điều chế, SNR, channel_type, frame_id, realization_id, split và thông số cần tái lập ở metadata riêng.
- A/B/C phải dùng cùng khung, cùng hiện thực kênh, cùng nhiễu, cùng nhãn và split; không gọi lại bộ sinh nhiễu để tạo từng nhánh.
- Cung cấp dữ liệu raw để kiểm tra vật lý. Dữ liệu CNN dùng cùng công thức chuẩn hóa RMS cho từng cửa sổ từng nhánh: z/sqrt(mean(|z|²)+eps), xử lý an toàn cửa sổ công suất bằng 0. Ghi rõ phép chuẩn hóa loại bỏ độ lớn tuyệt đối, không ước lượng SNR từ tensor đã chuẩn hóa. Không chuẩn hóa riêng I và Q.
- Chia train/validation/test theo nhóm khung độc lập, mặc định đề xuất 70/15/15, cân bằng theo lớp/SNR/kênh khi đủ mẫu. Tất cả cửa sổ, nhánh, phiên bản SNR hoặc bản tăng cường từ cùng khung gốc phải ở cùng một split. Chia nhóm trước khi cắt cửa sổ.
- Nếu tái sử dụng payload hoặc kênh để tạo nhiều phiên bản, lưu ID cha và đưa toàn bộ nhóm phụ thuộc vào cùng split. Không chỉ kiểm tra rằng tên frame_id khác nhau.
- Lưu .npz và cấu hình JSON kèm schema/version; tách metadata chẩn đoán khỏi các mảng mà bộ nạp CNN sẽ dùng. Không dùng pickle làm định dạng mặc định.

5. Những lỗi mã tham khảo phải tránh

- ofdm_tx ép nfft/nsc/cp_length thành float; ofdm_rx dùng phép / trong slice. Không sao chép nguyên trạng.
- Lát [-0:] lấy cả mảng; CP bằng 0 phải thêm đúng 0 mẫu.
- Chòm sao QAM của CommPy không tự có Es=1. Phải chuẩn hóa trước khi so sánh các lớp và tính nhiễu.
- awgn của bản CommPy hiện có nhận diện sai np.complex64, có thể chỉ thêm nhiễu phần thực.
- SISOFlatChannel là phép nhân hệ số biến thiên từng mẫu; không dùng thay thế cho FIR đa đường giữ cố định theo khung.
- RadioML hiện dùng Python 2/GNU Radio/mapper, không phải pipeline OFDM. Biểu thức sum(abs(x)) trong script là chuẩn hóa L1, khác chuẩn hóa năng lượng hoặc RMS; không sao chép theo chú thích.

6. Kiểm thử và điều kiện nghiệm thu

Viết các kiểm thử có ý nghĩa, chạy với lệnh tái lập được:

a. Ánh xạ/giải ánh xạ đúng mọi điểm của mỗi chòm sao; năng lượng lý thuyết bằng 1. Không dùng trung bình một lô ngẫu nhiên nhỏ làm bằng chứng duy nhất.
b. Chuỗi phát–thu không kênh/nhiễu khôi phục payload với sai số số học nhỏ và BER=0 cho mọi lớp, nhiều ký hiệu, CP=0 và CP>0.
c. Tần số/bin và CP đúng: dữ liệu/pilot/null hợp lệ, ký hiệu cuối không bị mất, tham số sai bị từ chối rõ.
d. FIR xác định có CP đủ dài khớp Y=H*X ở payload khi không nhiễu; LS từ preamble và cân bằng khôi phục dữ liệu, BER=0. Test oracle chỉ dùng để kiểm tra và tách riêng.
e. Nếu CP quá ngắn, cấu hình baseline phải báo lỗi; nếu cho phép nghiên cứu ISI thì đánh dấu chế độ riêng và không áp tiêu chí khôi phục lý tưởng.
f. AWGN với cả complex64/complex128 có nhiễu trên I lẫn Q, phương sai gần nhau; SNR đo trên số mẫu đủ lớn gần SNR cấu hình, nêu dung sai và seed.
g. Kiểm tra Rayleigh có PDP trung bình đúng, tap giữ nguyên trong khung và thay đổi giữa các khung. Không áp yêu cầu BER=0 khi có nhiễu hoặc suy hao sâu.
h. H_hat được tạo từ preamble; API bộ thu không cần nhãn payload/H_true. Dữ liệu A/B/C cùng ID và tensor đúng shape/dtype, không NaN/Inf. Các tập ID cha giữa train/val/test rời nhau.
i. Cùng cấu hình và seed cho kết quả tái lập trên cùng môi trường; đổi seed làm thay đổi dữ liệu. Lưu/nạp không làm mất nhãn, thứ tự và cấu hình.

Tạo demo nhỏ lưu hình dạng sóng A, chòm sao B/C, BER hoặc EVM theo SNR và NMSE ước lượng kênh nếu phù hợp. Dùng hình để giải thích pipeline; không suy ra accuracy CNN hay khẳng định C luôn tốt hơn A/B. Với AWGN, C có thể bị ảnh hưởng bởi sai số ước lượng preamble.

7. Cách hoàn thành

- Triển khai theo thứ tự: cấu hình/ánh xạ -> phát–thu lý tưởng -> AWGN -> FIR/ước lượng/cân bằng -> A/B/C -> xuất dữ liệu.
- Chạy kiểm thử và demo nhỏ; sửa các lỗi trong phạm vi mã mới. Không sửa thư viện tham khảo để làm test vượt qua.
- Không bịa kết quả nếu thiếu môi trường; nêu chính xác lệnh đã chạy, kết quả thực tế và phần chưa kiểm chứng.
- Kết thúc bằng danh sách file đã tạo, cách chạy, kết quả kiểm thử, các mặc định đề xuất và quyết định còn cần người dùng chốt trước thực nghiệm chính thức.
```
