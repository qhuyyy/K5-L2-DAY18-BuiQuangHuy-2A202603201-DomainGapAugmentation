"""Augmentation tạo thêm ảnh: đổi màu, ánh sáng, nhiễu, đổi phong cách, dán vật thể.

Học viên được phép đọc và thêm phép biến đổi mới. Nếu phép mới làm đổi vị trí vật thể thì phải sửa
cả box. Lật, xoay, thu phóng, mosaic, mixup, cutmix dùng mục "augment" trong file cấu hình.
"""
import io
import math
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# Tên: (nhỏ nhất, lớn nhất)
OFFLINE = {
    "copies": (0, 2),         # số bản biến đổi thêm cho mỗi ảnh gốc
    "brightness": (0, 0.8),   # đổi độ sáng ± tỉ lệ này
    "contrast": (0, 0.8),
    "saturation": (0, 1),
    "grayscale": (0, 1),      # xác suất chuyển ảnh xám
    "gamma": (0, 1),          # gamma trong khoảng 1 ± giá trị này
    "blur": (0, 3),           # bán kính Gaussian lớn nhất (pixel)
    "noise": (0, 40),         # độ lệch chuẩn nhiễu lớn nhất (thang 0–255)
    "jpeg": (0, 90),          # giảm chất lượng JPEG tối đa từ 95
    "paste_car": (0, 8),      # dán thêm 1..N ô tô cắt từ simulator vào mỗi bản sao
    "paste_person": (0, 4),   # dán thêm 0..N người
}
STYLES = ("hist", "fda")


def histogram_match(source, target):
    """Đổi phân bố màu từng kênh của source cho giống target."""
    result = np.empty_like(source)
    for channel in range(3):
        values, inverse, counts = np.unique(source[..., channel], return_inverse=True, return_counts=True)
        target_values, target_counts = np.unique(target[..., channel], return_counts=True)
        mapped = np.interp(np.cumsum(counts) / source[..., channel].size,
                           np.cumsum(target_counts) / target[..., channel].size, target_values)
        result[..., channel] = mapped[inverse].reshape(source.shape[:2])
    return result


def fda(source, target, beta=0.01):
    """Fourier Domain Adaptation: thay biên độ tần số thấp của source bằng của target."""
    source_freq = np.fft.fft2(source.astype(np.float32), axes=(0, 1))
    target_freq = np.fft.fft2(target.astype(np.float32), axes=(0, 1))
    amplitude = np.fft.fftshift(np.abs(source_freq), axes=(0, 1))
    target_amplitude = np.fft.fftshift(np.abs(target_freq), axes=(0, 1))
    height, width = source.shape[:2]
    size = max(1, int(min(height, width) * beta))
    center_y, center_x = height // 2, width // 2
    window = (slice(center_y - size, center_y + size + 1), slice(center_x - size, center_x + size + 1))
    amplitude[window] = target_amplitude[window]
    mixed = np.fft.ifftshift(amplitude, axes=(0, 1)) * np.exp(1j * np.angle(source_freq))
    return np.clip(np.real(np.fft.ifft2(mixed, axes=(0, 1))), 0, 255).astype(np.uint8)


def transform(image, options, rng):
    jitter = lambda key: 1 + rng.uniform(-options.get(key, 0), options.get(key, 0))
    image = ImageEnhance.Brightness(image).enhance(jitter("brightness"))
    image = ImageEnhance.Contrast(image).enhance(jitter("contrast"))
    image = ImageEnhance.Color(image).enhance(jitter("saturation"))
    if rng.random() < options.get("grayscale", 0):
        image = image.convert("L").convert("RGB")
    if options.get("gamma"):
        gamma = max(0.2, jitter("gamma"))
        image = image.point([round(255 * (v / 255) ** gamma) for v in range(256)] * 3)
    if options.get("blur"):
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0, options["blur"])))
    if options.get("noise"):
        noise = np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(0, options["noise"]),
                                                                  (image.height, image.width, 3))
        image = Image.fromarray(np.clip(np.asarray(image) + noise, 0, 255).astype(np.uint8))
    if options.get("jpeg"):
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=round(95 - rng.uniform(0, options["jpeg"])))
        image = Image.open(buffer).convert("RGB")
    return image


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def paste_objects(image, boxes, bank, options, rng):
    """Dán vật thể đã cắt sẵn (data/objects) ở cỡ nhỏ đến vừa, đặt theo phối cảnh đường.

    Chân trời giả định ở y = 148 trên ảnh 480×300: vật càng cao (càng gần) thì đáy càng thấp.
    """
    new = []
    plan = (("car", 1, rng.randint(1, max(1, int(options.get("paste_car", 0)))) if options.get("paste_car") else 0, 13, 60, 0.9),
            ("person", 0, rng.randint(0, int(options.get("paste_person", 0))), 24, 80, 0.55))
    for name, label, amount, low, high, drop in plan:
        for _ in range(amount):
            patch = Image.open(rng.choice(bank[name])).convert("RGBA")
            height = math.exp(rng.uniform(math.log(low), math.log(high)))
            width = min(200, max(4, height * patch.width / patch.height))
            left = rng.uniform(0, image.width - width)
            bottom = min(image.height - 1, 148 + drop * height + rng.uniform(-4, 10))
            box = [round(left), round(bottom - height), round(left + width), round(bottom)]
            size = (box[2] - box[0], box[3] - box[1])
            if size[0] < 6 or size[0] * size[1] < 144:
                continue
            # không che quá 30% vật thể đã có; vật bị che ít hơn vẫn giữ box cũ, cùng quy tắc với CopyPaste của Ultralytics
            if any(overlap(box, b) > 0.3 * (b[2] - b[0]) * (b[3] - b[1]) for _, b in boxes + new):
                continue
            if rng.random() < 0.5:
                patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            new.append((label, box))
            patch = patch.resize(size, Image.Resampling.LANCZOS)
            image.paste(patch, box[:2], patch.getchannel("A").filter(ImageFilter.GaussianBlur(0.6)))
    return image, boxes + new


def read_boxes(path, size):
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            label, cx, cy, w, h = map(float, line.split())
            boxes.append((int(label), [(cx - w / 2) * size[0], (cy - h / 2) * size[1],
                                       (cx + w / 2) * size[0], (cy + h / 2) * size[1]]))
    return boxes


def label_path(image_path):
    """data/images/<tập>/x.jpg → data/labels/<tập>/x.txt; datasets/<tên>/images/x.jpg → datasets/<tên>/labels/x.txt."""
    if image_path.parent.name == "images":
        return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
    return image_path.parents[2] / "labels" / image_path.parent.name / f"{image_path.stem}.txt"


def build_copies(files, root, output, options, seed):
    """Ghi bản sao vào output/images và output/labels. Trả về đường dẫn ảnh, theo từng lượt copies."""
    (output / "images").mkdir(parents=True, exist_ok=True)
    (output / "labels").mkdir(exist_ok=True)
    # Đổi phong cách mượn màu từ ảnh train thật. Không bao giờ lấy từ tập test.
    references = sorted((root / "data/images/real_train").glob("*.jpg"))
    bank = {name: sorted((root / "data/objects" / name).glob("*.png")) for name in ("car", "person")}
    style = options.get("style")
    paths = []
    for copy in range(int(options.get("copies", 0))):
        for path in files:
            rng = random.Random(f"{seed}:{copy}:{path.stem}")
            image = Image.open(path).convert("RGB")
            boxes = read_boxes(label_path(path), image.size)
            if style:
                reference = Image.open(rng.choice(references)).convert("RGB").resize(image.size)
                method = histogram_match if style == "hist" else fda
                image = Image.fromarray(method(np.asarray(image), np.asarray(reference)))
            if options.get("paste_car") or options.get("paste_person"):
                image, boxes = paste_objects(image, boxes, bank, options, rng)
            image = transform(image, options, rng)
            stem = f"{path.stem}_c{copy + 1}"
            image.save(output / "images" / f"{stem}.jpg", quality=88)
            width, height = image.size
            (output / "labels" / f"{stem}.txt").write_text("".join(
                f"{label} {(b[0] + b[2]) / 2 / width:.6f} {(b[1] + b[3]) / 2 / height:.6f} "
                f"{(b[2] - b[0]) / width:.6f} {(b[3] - b[1]) / height:.6f}\n" for label, b in boxes), encoding="utf-8")
            paths.append(output / "images" / f"{stem}.jpg")
    return paths
