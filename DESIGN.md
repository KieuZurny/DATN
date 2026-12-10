# OFDM & CNN Lab — giao diện bàn thí nghiệm

Phạm vi: sáu trang React hiện có. Chế độ sử dụng: **Operate** — ưu tiên đọc thông số, thao tác mô phỏng và đối chiếu số liệu.

- Desktop từ 1200 px: điều hướng trái 228 px, nền xanh đậm; vùng làm việc nền sáng, biểu đồ trắng.
- Tablet và điện thoại: điều hướng trên cùng; điện thoại dùng hai cột nút và một cột nội dung. Bảng rộng cuộn trong vùng riêng.
- Màu thao tác chính `#244fbc`; văn bản `#192b42`; nền trang `#f3f5f8`. Các giá trị dùng token trong `workbench.css`.
- Giữ nguyên màu nhánh khoa học: A `#2563eb`, B `#ea580c`, C `#7c3aed`. Không thay màu trạng thái bằng màu nhánh.
- Dùng font sans hiện có, không phụ thuộc tải font qua mạng. Font mono dành cho mã và số đo; số liệu bảng dùng tabular numerals.
- Nội dung 15 px, dòng 1.6; tiêu đề trang 23–30 px; nhóm thông số có khoảng cách 18–24 px. Biểu tượng SVG cùng nét 1.6.
- Trạng thái đang chọn có nền và viền; có focus bàn phím, skip link, trạng thái disabled và hỗ trợ reduced motion.
- Không thay giá trị, nhãn điều chế, tính toán DSP, giới hạn trục hay dữ liệu đồ thị để phục vụ trang trí.

Kiểm tra bản dựng ở 390, 768 và 1440 px; kiểm tra đủ sáu trang và luồng demo CNN thật trước khi bàn giao.
