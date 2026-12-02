# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603201
Link fork GitHub: https://github.com/qhuyyy/K5-L2-DAY18-BuiQuangHuy-2A202603201-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU T4

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 110 | 24 | 115 | 10 | 9 | 18 |
| real_train (30 ảnh) | 136 | 15 | 138 | 7 | 6 | 32 |

Em rà lần lượt từng ảnh của cả hai tập. Lỗi gặp nhiều nhất ở tập test là YOLO26x gán người đang đi xe đạp hoặc xe máy thành `person`, ví dụ ở r011, r012 và r033. Theo quy tắc, những box này phải xóa. Ở tập train, phần lớn trong 32 box bị xóa là box `car` rất rộng (khoảng 266×31 px) nằm ở đáy ảnh. Đây thực ra là mui của chiếc xe ghi hình, xuất hiện ở hầu hết ảnh như r045, r047, r050 và r061. Nếu giữ các box này, model sẽ học nhầm mui xe thành ô tô. Model gán sẵn cũng bỏ sót nhiều xe nhỏ ở xa, nên em thêm box ở r021, r027 và r034.

Trường hợp khó quyết định nhất là các vật nằm gần ngưỡng 12×12 px. Ở r020, r021 và r031 có những hàng xe đỗ rất xa, chỉ rộng vài pixel. Em đã giữ một số xe còn nhận ra được hình dạng dù nhỏ hơn ngưỡng (ví dụ xe 7×4 px ở r031). Lựa chọn này có thể làm AP50 trên tập test thấp hơn, vì model gần như không thể phát hiện vật nhỏ như vậy ở `imgsz` 480.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 62.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 41.5 | 61.0 | 21.9 | 84.2 |
| synth_only | 38.0 | 49.8 | 26.3 | 100.0 |

Model `synth_only` đạt AP50 100.0 trên ảnh mô phỏng nhưng chỉ 38.0 trên ảnh thật, tức domain gap là 62.0 điểm. Recall trên ảnh thật chỉ 34.3%, trong khi precision là 83.6%: model hiếm khi đoán sai, nhưng bỏ sót rất nhiều vật. Ví dụ rõ nhất là ảnh r020 trong `results/synth_only_misses.jpg`. Model chỉ tìm được vài xe ở gần, còn cả hàng xe nhỏ ở cuối đường và bên lề đường đều bị bỏ sót (khung đỏ).

Lý do là ảnh thật khác ảnh CARLA ở ba điểm. Thứ nhất, ảnh thật có nhiều vật nhỏ, ở xa và đứng sát nhau, còn ảnh CARLA thường có ít vật, to và rõ. Thứ hai, ảnh CARLA có bề mặt trơn, ít nhiễu, còn ảnh thật nhiều chi tiết, nhiễu và mờ. Thứ ba, ánh sáng ở ảnh thật có nắng ngược, bóng cây và mui xe trong khung hình, khác với màu sắc sạch và đều của simulator. Ngược lại, `synth_only` vẫn có AP50 person (26.3) cao hơn `real_only` (21.9). Nguyên nhân là tập train thật chỉ có 15 person, còn ảnh mô phỏng có nhiều người đi bộ. Điều này gợi ý rằng trộn synthetic có thể giúp lớp person.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Các lượt đều dùng 30 ảnh thật (`real: 1`), 400 iterations, `imgsz` 480, `freeze` 10 và seed 0. Em không lọc synthetic theo điều kiện (night, rain, fog), mà lấy ngẫu nhiên 100 hoặc 200 ảnh từ 448 ảnh theo seed. Em không sửa `scripts/augment.py`. Mỗi lượt chỉ đổi một yếu tố so với lượt trước. Ở lần chạy đầu, em quên cập nhật `note` của thu2, thu3 và thu4 (vẫn để note của thu1). Em đã sửa note và chạy lại cả ba lượt với cùng cấu hình và seed. Kết quả trùng khớp hoàn toàn với lần đầu.

- **thu1 (30 thật + 200 synth).** Giả thuyết: thêm ảnh mô phỏng sẽ bổ sung ví dụ person mà tập thật đang thiếu. Kết quả AP50 tăng từ 41.5 lên 53.5, trong đó person tăng từ 21.9 lên 41.2. Giả thuyết đúng. Quyết định tiếp: thử giảm lượng synthetic.
- **thu2 (30 thật + 100 synth).** Giả thuyết: 100 ảnh có thể đủ, đồng thời giữ tỉ lệ ảnh thật cao hơn. Kết quả AP50 giảm còn 49.2, chủ yếu do person giảm xuống 32.5. Vậy nhiều synthetic hơn giúp ích hơn. Quyết định tiếp: giữ 100 synth để đo riêng tác động của augmentation đơn giản.
- **thu3 (thu2 + `fliplr` 0.5).** Giả thuyết: lật ngang tạo thêm biến thể vị trí cho xe và người mà không làm sai nhãn. Trong `results/thu3_batch.jpg`, ảnh bị lật nhưng box cũng lật theo và vẫn ôm đúng xe và người, cảnh đường vẫn hợp lý. AP50 tăng từ 49.2 lên 53.6 (+4.4), ngang thu1 dù chỉ dùng một nửa số synthetic. Quyết định tiếp: giữ fliplr và thử một augmentation nâng cao.
- **thu4 (thu3 + offline FDA cho synth, `copies` 1).** Giả thuyết: đổi phổ màu ảnh synthetic theo ảnh train thật sẽ thu hẹp khác biệt về màu sắc. Kết quả AP50 giảm xuống 51.0. car tăng nhẹ (66.7), nhưng person giảm mạnh từ 42.8 xuống 35.3. Trong `results/thu4_augmented.jpg`, ảnh sau FDA xuất hiện các mảng màu tím, xanh loang lổ và vùng lóa sáng bất thường, không giống ảnh thật. Người nhỏ bị chìm vào nền, khó nhìn hơn ảnh gốc. Box vẫn đúng vị trí vì FDA không dịch chuyển vật. Quyết định tiếp: bỏ FDA và kết hợp hai thay đổi đã có ích.
- **thu5 (30 thật + 200 synth + `fliplr` 0.5).** Giả thuyết: kết hợp lượng synthetic của thu1 với lật ngang của thu3 sẽ cộng dồn được lợi ích. Kết quả AP50 đạt 57.5, cao nhất trong các lượt. Cả car (68.8) và person (46.2) đều tăng, precision tăng lên 77.6. Giả thuyết đúng, nên em chọn thu5 làm cấu hình cuối.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 41.5 | 61.0 | 21.9 | 51.5 | 69.0 | 84.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 38.0 | 49.8 | 26.3 | 34.3 | 83.6 | 100.0 |
| thu5 | 30+200+0 | 400 | 480 | 10 | 57.5 | 68.8 | 46.2 | 56.7 | 77.6 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 53.6 | 64.4 | 42.8 | 58.2 | 72.2 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 53.5 | 65.7 | 41.2 | 56.0 | 74.3 | 100.0 |
| thu4 | 30+100+100 | 400 | 480 | 10 | 51.0 | 66.7 | 35.3 | 53.7 | 72.7 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 49.2 | 65.9 | 32.5 | 56.0 | 72.8 | 98.1 |

Cấu hình được chọn: **thu5**, gồm 30 ảnh thật, 200 ảnh mô phỏng và `fliplr` 0.5. AP50 trên 24 ảnh thật đạt 57.5, cao hơn `real_only` 16.0 điểm. Phần tăng lớn nhất nằm ở lớp person (21.9 lên 46.2), cho thấy ảnh mô phỏng bù được việc tập thật chỉ có 15 người. Lật ngang là augmentation đơn giản nhưng có ích rõ (+4.4 điểm khi đo riêng ở thu3). Ngược lại, FDA làm ảnh mô phỏng xấu đi và giảm AP50 của person. Domain gap vẫn còn lớn: mọi model có synthetic đều đạt gần 100 trên ảnh mô phỏng nhưng chỉ khoảng 50–57 trên ảnh thật.

Bằng chứng này có giới hạn. Tập so sánh chỉ có 24 ảnh với 24 person, mỗi cấu hình chỉ chạy một seed, và em chọn cấu hình tốt nhất trên chính tập đã dùng để so. Vì vậy con số 57.5 nhiều khả năng đang đánh giá cao hơn thực tế trên dữ liệu mới. Chênh lệch nhỏ như thu3 và thu1 (0.1 điểm) chắc chắn nằm trong mức nhiễu, còn mức 4–8 điểm giữa các lượt cũng chưa chắc ổn định. Nếu có thêm thời gian, em sẽ chạy lại thu1, thu3 và thu5 với seed 1 và 2 để xem chênh lệch có lặp lại không. Em cũng sẽ thử `paste_car`/`paste_person` để tạo thêm vật nhỏ ở xa giống ảnh thật, và thử `style: "hist"` thay cho FDA để đổi màu nhẹ hơn.
