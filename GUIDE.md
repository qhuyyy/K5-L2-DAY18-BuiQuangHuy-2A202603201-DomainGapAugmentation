# Hướng dẫn thực hành

Chạy lệnh ở gốc repo. Xem [checkpoint](CHECKPOINTS.md) để tự kiểm đầu ra từng phần.

| Giờ (02/12) | Phần |
|---|---|
| 13:30–13:50 | 0. Fork, tải repo, mở Colab hoặc Kaggle |
| 13:50–14:45 | 1. Rà nhãn hai tập ảnh thật |
| 14:45–15:05 | 2. Baseline và đo gap |
| 15:05–15:15 | Nghỉ |
| 15:15–16:35 | 3. Augmentation và trộn synthetic |
| 16:35–17:15 | 4. Đánh giá và viết report |
| 17:15–17:30 | Kiểm repo và push |

Xem [hạn và cách nộp bài](SUBMISSION.md).

## 1. Rà nhãn

Mở bằng Chrome hoặc Edge, từ thư mục repo đã tải về:

- `offline/label_test.html` mở 24 ảnh thật để so cấu hình (`test_real`).
- `offline/label_train.html` mở 30 ảnh thật để train.

Nhãn do YOLO26x gán sẵn. **Xem từng ảnh một.** Model hay bỏ sót vật nhỏ hoặc bị che, gán thừa, và gán người đang đi xe thành `person`.

Quy tắc nhãn:

- `car`: ô tô con, SUV, bán tải, van, xe tải.
- `person`: người đi bộ hoặc đứng.
- Bỏ: xe buýt, người đang đi xe đạp hoặc xe máy, vật nhỏ hơn khoảng 12×12 pixel.
- Box sát **phần nhìn thấy**.

Thao tác: kéo chuột vùng trống để vẽ, bấm vào box để chọn, kéo góc vàng để sửa, `Delete` để xóa, phím `C` / `P` đổi lớp, lăn chuột để phóng to. Trang lưu nháp trong trình duyệt.

Bấm **Tải XML** trên từng trang. Chép hai tệp vào `results/test_labels.xml` và `results/train_labels.xml`.

- **Máy cá nhân**. Chạy `python scripts/lab.py labels` ở gốc repo.
- **Colab hoặc Kaggle**. Commit và push hai XML lên fork. Mở notebook, chạy setup rồi chạy ô rà nhãn.

Xem `results/test_labels.jpg` và `results/train_labels.jpg`. Lệnh in số box giữ, chỉnh, thêm và xóa, rồi xuất ảnh và nhãn YOLO vào `datasets/test_real/` và `datasets/real_train/`. Nếu sửa XML sau khi train, chạy lại `labels` và tất cả các lượt train.

## 2. Baseline và gap

Chạy lần lượt hai baseline rồi mở bảng so sánh.

```sh
python scripts/lab.py train real_only
python scripts/lab.py train synth_only
python scripts/lab.py compare
```

**AP50** đo chất lượng phát hiện trên thang 0–100. Một dự đoán đúng khi cùng lớp và độ chồng khung (IoU) đạt ít nhất 0,5. AP50 chung là trung bình của hai lớp. Recall và precision trong bảng dùng ngưỡng tin cậy 0,25. Lab tính AP bằng diện tích dưới toàn bộ đường precision–recall (kiểu Pascal VOC), còn `model.val()` của Ultralytics nội suy 101 điểm kiểu COCO, nên hai con số có thể lệch nhau đôi chút.

Ở hàng `synth_only`, lấy **AP50 synth − AP50 thật**, làm tròn đến một chữ số thập phân rồi điền vào dòng `Domain gap (điểm AP50)` trong mục 2 của báo cáo. Mở `results/synth_only_misses.jpg` và giải thích một lần bỏ sót. Khung đỏ là vật bị bỏ sót, xanh là vật tìm được và vàng là dự đoán.

## 3. Augmentation và trộn synthetic

Lưu ví dụ dưới đây thành `experiments/thu1.json`. So với `real_only`, lượt này thêm 200 ảnh mô phỏng.

```json
{
  "note": "Thêm 200 ảnh mô phỏng để xem AP50 trên ảnh thật có tăng không.",
  "real": 1,
  "synth": {"count": 200},
  "augment": {},
  "offline": {},
  "iterations": 400,
  "imgsz": 480,
  "freeze": 10
}
```

Chạy từ gốc repo. Tên sau `train` là tên tệp bỏ đuôi `.json`.

```sh
python scripts/lab.py train thu1
python scripts/lab.py compare
```

Lưu bản sao thành `thu2.json`, đổi `synth.count` từ `200` xuống `100` và cập nhật `note`. Chạy `python scripts/lab.py train thu2`. Từ `thu2`, tạo một lượt mới với `augment.fliplr` để đo riêng tác động của lật ngang.

### Chọn và trộn dữ liệu

| Mục | Ý nghĩa |
|---|---|
| `real` | Số lần lặp 30 ảnh thật (0–10). `3` = 90 lượt ảnh thật |
| `synth.count` | Số ảnh mô phỏng lấy vào. Tối đa 448 và không vượt số còn lại sau khi lọc. |
| `synth.night`, `rain`, `fog` | `1` chọn ảnh có điều kiện đó, `0` chọn ảnh không có. Bỏ khóa để lấy cả hai. |
| `synth.min_car`, `min_person` | Chỉ lấy ảnh có ít nhất từng ấy vật |
| `synth.exclude` | File danh sách ảnh bỏ đi, ví dụ `"experiments/synth_exclude.txt"` |

Mở `offline/synth.html`, chọn ảnh muốn loại rồi bấm **Tải synth_exclude.txt**. Chép tệp vào `experiments/` và đặt `synth.exclude` thành `"experiments/synth_exclude.txt"`.

Nếu train trên Colab hoặc Kaggle, commit và push tệp này từ bản clone trên máy. Sau ô setup, chạy `!git pull --ff-only` trong notebook để lấy tệp trước khi train.

### Augmentation

| Mức | Mục trong file | Làm gì |
|---|---|---|
| Đơn giản, lúc train | `augment` | `hsv_h`, `hsv_s`, `hsv_v`, `fliplr`, `flipud`, `degrees`, `translate`, `scale`, `shear`, `perspective` |
| Đơn giản, tạo thêm ảnh | `offline` | `copies` (1–2), `brightness`, `contrast`, `saturation`, `grayscale`, `gamma`, `blur`, `noise`, `jpeg` |
| Nâng cao, ghép ảnh | `augment` | `mosaic`, `mixup`, `cutmix` |
| Nâng cao, dán vật thể | `offline` | `paste_car`, `paste_person`: cắt vật từ simulator, dán cỡ nhỏ vào ảnh |
| Nâng cao, đổi phong cách | `offline` | `style`: `"hist"` hoặc `"fda"`, mượn màu từ ảnh train thật |

Ở vài epoch cuối (`close_mosaic`), Ultralytics tắt `mosaic` và cũng tắt luôn `mixup` và `cutmix`; các phép lật, HSV và hình học vẫn chạy. Lượt có ít epoch (ví dụ nhiều ảnh synthetic) vì vậy dùng ghép ảnh ít hơn bạn đặt.

`offline` cần `copies` ≥ 1. `offline.apply_to` chọn ảnh được biến đổi: `"all"`, `"real"` hoặc `"synth"`.

Cấu hình train: `iterations` (100–1600), `imgsz` (480 hoặc 640), `freeze` (0–22: số tầng đầu của model giữ nguyên). Backbone YOLO26 gồm tầng 0–10, nên `freeze: 10` giữ tầng 0–9 và vẫn train tầng 10 (C2PSA) cùng phần head. Lab đặt warmup bằng 3% số `iterations`. Đây là mục tiêu: Ultralytics luôn để epoch cuối chạy không warmup, nên nếu `iterations` không vượt quá số batch của một epoch (lượt chỉ chạy một epoch), lượt đó không có warmup và lab sẽ in cảnh báo.

Sau mỗi lần train, mở:

- `results/<tên>_batch.jpg`: ảnh **thật sự** đưa vào model. Vật thể còn nhận ra không, box còn đúng không?
- `results/<tên>_augmented.jpg`: trái là gốc, phải là bản biến đổi. Tệp này có khi thử nghiệm tạo bản sao qua `offline.copies`.
- `results/<tên>_misses.jpg`: còn bỏ sót gì?

### Cần có

Ngoài hai baseline, ít nhất **4 thử nghiệm**, trong đó:

- ít nhất hai cấu hình trộn ảnh thật với **hai số lượng synthetic khác nhau**;
- một thử nghiệm chỉ dùng augmentation **đơn giản**;
- một thử nghiệm dùng augmentation **nâng cao**.

Viết một câu giả thuyết vào `note` (ít nhất 20 ký tự). Mỗi lượt đổi một yếu tố so với lượt trước, rồi mới kết hợp các thay đổi có ích.

Dùng 24 ảnh thật để so cấu hình. Chênh vài điểm có thể do cách lấy mẫu hoặc huấn luyện. Seed mặc định là `0`. Đổi seed có thể đổi cả nhóm ảnh mô phỏng được chọn. Ghi số liệu trước khi chạy lại vì kết quả cùng tên sẽ bị ghi đè.

```sh
python scripts/lab.py train thu1 --seed 1
```

## 4. Viết báo cáo và kiểm bài

Điền đủ bốn mục trong [REPORT.md](REPORT.md) ở gốc repo. Nếu train trên Colab hoặc Kaggle, [tải và giải nén kết quả](SUBMISSION.md#1-đưa-kết-quả-về-bản-clone) trước khi chạy lệnh kiểm.

```sh
python scripts/lab.py check
```

## Khi gặp lỗi

| Dấu hiệu | Cách xử lý |
|---|---|
| `Chưa cài ultralytics` | `pip install -r requirements.txt` |
| Train rất chậm, thiết bị `cpu` | Colab: *Runtime → Change runtime type → T4 GPU*. Kaggle: *Settings → Accelerator → GPU T4 x2* |
| Kaggle không `git clone` hoặc `pip install` được | *Settings* → bật *Internet* |
| Kaggle báo lỗi CUDA `no kernel image` | Đổi *Accelerator* sang *GPU T4 x2* thay vì P100. PyTorch build với CUDA ≥ 12.8 không còn hỗ trợ P100 (sm_60) |
| Hết bộ nhớ GPU | Đóng notebook khác, hoặc dùng `imgsz` 480 |
| Trang rà nhãn không hiện ảnh | Mở file trong thư mục repo đã tải đủ, không mở trên web GitHub |
| Muốn làm lại nhãn đã tải | Mở trang, bấm **Mở XML đã lưu** |
