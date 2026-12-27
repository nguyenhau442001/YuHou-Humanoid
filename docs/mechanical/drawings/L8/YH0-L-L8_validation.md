# YH0-L-L8 · kiểm tra bản vẽ tự động

Sinh bởi `hardware/mechanical/drawings_parts.py L8`. Lỗi: **0**.

| Kiểm tra | Kết quả | Chi tiết |
| --- | --- | --- |
| tờ 1 [front] 44 = giá trị trên CAD | đạt | 44.000 |
| tờ 1 [front] 4.8 = giá trị trên CAD | đạt | 4.800 |
| tờ 1 [left] 42 = giá trị trên CAD | đạt | 42.000 |
| tờ 1 [top] 22 = giá trị trên CAD | đạt | 22.000 |
| tờ 1 [top] 21 = giá trị trên CAD | đạt | 21.000 |
| tờ 1 [top] 36 = giá trị trên CAD | đạt | 36.000 |
| tờ 1 [top] 4 = giá trị trên CAD | đạt | 4.000 |
| tờ 1 [top] 8 = giá trị trên CAD | đạt | 8.000 |
| kích thước bao = hộp bao chính xác của khối đặc | đạt | CAD [42.  44.   4.8], ghi [4.8, 42.0, 44.0] |
| mỗi đặc tính trong bảng là một lỗ có thật trên khối đặc | đạt | 3 đặc tính |
| mã đặc tính không trùng | đạt | A1, B1, B2 |
| bảng = mọi lỗ của chi tiết trong CAD | đạt | 3 |
| thẳng hàng đứng/bằng (cùng X giấy cho cùng điểm) | đạt | 0.0e+00 |
| thẳng hàng đứng/cạnh (cùng Y giấy cho cùng điểm) | đạt | 0.0e+00 |
| góc thứ nhất: hình bằng nằm dưới, hình cạnh nằm phải hình đứng, không chạm nhau | đạt | bằng y1 208 < đứng y0 250; cạnh x0 156 > đứng x1 104 |
| tờ 1 hình front: trong khung, không chạm khung tên | đạt | [60, 250, 104, 255] |
| tờ 1 hình top: trong khung, không chạm khung tên | đạt | [60, 166, 104, 208] |
| tờ 1 hình left: trong khung, không chạm khung tên | đạt | [156, 250, 198, 255] |
| tờ 1 hình iso: trong khung, không chạm khung tên | đạt | [327, 72, 376, 103] |
| tỉ lệ tờ 1 hình front là tỉ lệ ISO 5455 | đạt | 1:1 |
| tỉ lệ tờ 1 hình top là tỉ lệ ISO 5455 | đạt | 1:1 |
| tỉ lệ tờ 1 hình left là tỉ lệ ISO 5455 | đạt | 1:1 |
| tờ 1: chữ nằm trong khung | đạt | ok |
| tờ 1: chữ không chồng nhau | đạt | ok |
| tờ 2 hình A: trong khung, không chạm khung tên | đạt | [55, 254, 99, 259] |
| tờ 2 hình B: trong khung, không chạm khung tên | đạt | [149, 254, 191, 259] |
| tỉ lệ tờ 2 hình A là tỉ lệ ISO 5455 | đạt | 1:1 |
| tỉ lệ tờ 2 hình B là tỉ lệ ISO 5455 | đạt | 1:1 |
| tờ 2: chữ nằm trong khung | đạt | ok |
| tờ 2: chữ không chồng nhau | đạt | ok |
| khung tên đủ trường | đạt | đủ |
| đánh số tờ liên tục | đạt |  |
