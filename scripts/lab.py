"""Công cụ thực hành Day 18: rà nhãn ảnh thật, augmentation, trộn synthetic, train YOLO26n và đánh giá."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

from augment import OFFLINE, STYLES, build_copies, label_path
from cvat_io import parse_xml

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("person", "car")
SIZE = (480, 300)
SPLITS = {"synth": 448, "real_train": 30, "test_real": 24, "test_synth": 24}
SIM_SPLITS = ("synth", "test_synth")  # có sẵn nhãn
REAL = {"test_real": ("results/test_labels.xml", "data/prelabel/test.xml", "offline/label_test.html"),
        "real_train": ("results/train_labels.xml", "data/prelabel/train.xml", "offline/label_train.html")}
BATCH, CONF, IOU, MIN_AREA = 8, 0.25, 0.5, 144
MIN_ITERATIONS, MAX_ITERATIONS, MIN_EXPERIMENTS = 100, 1600, 4
# Ultralytics warmup tính theo epoch (warmup_epochs × số batch mỗi epoch), nên cùng số bước mà tập lớn
# sẽ warmup lâu hơn nhiều. Lab đặt mục tiêu warmup bằng 3% số `iterations` của cấu hình (giữ nguyên warmup
# của real_only cũ). Ultralytics luôn chừa epoch cuối không warmup, nên cấu hình chỉ chạy một epoch sẽ
# không có warmup.
WARMUP_FRACTION = 0.03
# Phiên bản quy trình train, lưu trong từng results/*.json. Tăng số này khi đổi cách train làm kết quả khác đi,
# để checker không cho trộn kết quả cũ với lượt train mới. Bản 2: warmup theo bước, val một batch.
TRAIN_PROTOCOL = 2
BASELINES = ("real_only", "synth_only")
SYNTH_PREDICTIONS_DIR = Path("results/test_synth")
GAP_FIELD = "Domain gap (điểm AP50)"
GAP_LINE = re.compile(rf"^[ \t]*{re.escape(GAP_FIELD)}[ \t]*:(.*)$", re.MULTILINE | re.IGNORECASE)
# Augmentation của Ultralytics: mặc định tắt hết, học viên bật từng mục trong file cấu hình. Số là giá trị lớn nhất.
ONLINE = {"hsv_h": 0.5, "hsv_s": 1, "hsv_v": 1, "degrees": 45, "translate": 0.5, "scale": 0.9, "shear": 20,
          "perspective": 0.001, "fliplr": 1, "flipud": 1, "mosaic": 1, "mixup": 1, "cutmix": 1}
ADVANCED_ONLINE = ("mosaic", "mixup", "cutmix")
OFF = dict({key: 0 for key in ONLINE}, bgr=0, copy_paste=0, erasing=0, auto_augment=None, augmentations=[])
CONFIG_DEFAULTS = {"note": "", "real": 1, "synth": {"count": 0}, "augment": {}, "offline": {},
                   "iterations": 400, "imgsz": 480, "freeze": 10}
SYNTH_KEYS = {"count", "night", "rain", "fog", "min_car", "min_person", "exclude"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def images(split):
    return sorted((ROOT / "data/images" / split).glob("*.jpg"))


def doctor():
    for split, count in SPLITS.items():
        require(len(images(split)) == count, f"data/images/{split} cần {count} ảnh. Lấy lại dữ liệu từ repo lớp.")
        if split in SIM_SPLITS:
            for path in images(split):
                require((ROOT / "data/labels" / split / f"{path.stem}.txt").is_file(), f"Thiếu nhãn của {path.name}.")
    print("Dữ liệu đủ.")
    try:
        import torch
        import ultralytics
        print(f"ultralytics {ultralytics.__version__} · thiết bị train: {device(torch)}")
    except ImportError:
        print("Chưa cài ultralytics: chưa train được. Xem README.md.")


# ---------------------------------------------------------------- Nhãn ảnh thật đã rà

def read_xml(path, split):
    found = parse_xml(path, {p.name: SIZE for p in images(split)})
    return {Path(name).stem: [(b["label"], tuple(b["bounds"])) for b in boxes
                              if area(b["bounds"]) >= MIN_AREA] for name, boxes in found.items()}


def real_labels(split):
    """Nhãn học viên đã rà. Trả về {stem: [(class, (x1, y1, x2, y2))]}."""
    xml, _, page = REAL[split]
    require((ROOT / xml).is_file(), f"Chưa có {xml}. Mở {page}, rà nhãn, bấm Tải XML.")
    labels = read_xml(ROOT / xml, split)
    count = {c: sum(label == c for boxes in labels.values() for label, _ in boxes) for c in CLASSES}
    require(all(count.values()), f"{xml}: cần có cả person và car (đang có {count}).")
    return labels


def edits(split, labels):
    """So nhãn đã rà với nhãn gán sẵn: giữ nguyên, chỉnh (box hoặc lớp), thêm, xóa."""
    before = read_xml(ROOT / REAL[split][1], split)
    count = {"giữ nguyên": 0, "chỉnh": 0, "thêm": 0, "xóa": 0}
    for stem, boxes in labels.items():
        left = list(before[stem])
        rest = []
        for item in boxes:
            same = next((o for o in left if o[0] == item[0]
                         and all(abs(a - b) <= 1 for a, b in zip(o[1], item[1]))), None)
            if same:
                left.remove(same)
                count["giữ nguyên"] += 1
            else:
                rest.append(item)
        for label, box in rest:
            best = max(left, key=lambda o: iou(o[1], box), default=None)
            if best and iou(best[1], box) >= IOU:
                left.remove(best)
                count["chỉnh"] += 1
            else:
                count["thêm"] += 1
        count["xóa"] += len(left)
    return count


def labels_hash():
    data = {split: real_labels(split) for split in REAL}
    text = json.dumps([[split, stem, sorted((c, [round(v) for v in box]) for c, box in data[split][stem])]
                       for split in sorted(data) for stem in sorted(data[split])])
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def draw(path, boxes):
    image = Image.open(path).convert("RGB")
    pen = ImageDraw.Draw(image)
    for label, box in boxes:
        pen.rectangle(box, outline=(40, 220, 90) if label == "car" else (255, 200, 0), width=2)
    pen.text((6, 6), path.stem, fill=(255, 255, 255))
    return image


def sheet(tiles, columns, path):
    page = Image.new("RGB", (SIZE[0] * columns, SIZE[1] * math.ceil(len(tiles) / columns)))
    for index, tile in enumerate(tiles):
        page.paste(tile, (SIZE[0] * (index % columns), SIZE[1] * (index // columns)))
    page.save(path, quality=85)


def export_real(split):
    """Ghi tập ảnh thật đã rà ra datasets/<tên>/ ở định dạng YOLO."""
    labels = real_labels(split)
    folder = ROOT / "datasets" / split
    (folder / "images").mkdir(parents=True, exist_ok=True)
    (folder / "labels").mkdir(exist_ok=True)
    files = []
    for path in images(split):
        shutil.copy(path, folder / "images" / path.name)
        write_yolo(folder / "labels" / f"{path.stem}.txt", labels[path.stem])
        files.append(folder / "images" / path.name)
    return files


def check_labels():
    (ROOT / "results").mkdir(exist_ok=True)
    for split, name in (("test_real", "test"), ("real_train", "train")):
        labels = real_labels(split)
        export_real(split)
        sheet([draw(p, labels[p.stem]) for p in images(split)], 4, ROOT / f"results/{name}_labels.jpg")
        count = {c: sum(label == c for boxes in labels.values() for label, _ in boxes) for c in CLASSES}
        change = ", ".join(f"{k} {v}" for k, v in edits(split, labels).items())
        print(f"{name}: {count['car']} car, {count['person']} person · so với gán sẵn: {change}")
    print("Mở results/test_labels.jpg và train_labels.jpg để soát (xanh = car, vàng = person).")


# ---------------------------------------------------------------- Cấu hình thử nghiệm

def number(value, low, high, name):
    require(isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high,
            f"{name} cần là số từ {low} đến {high}.")
    return value


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path.relative_to(ROOT).as_posix()}: JSON không đọc được ({error}).") from error


def load_config(name):
    require(name.replace("_", "").replace("-", "").isalnum() and name.isascii(),
            "Tên thử nghiệm chỉ gồm chữ không dấu, số, gạch ngang, gạch dưới.")
    require(name not in ("real_train", "test_real"), "Tên này dành cho tập dữ liệu. Chọn tên khác.")
    path = ROOT / f"experiments/{name}.json"
    require(path.is_file(), f"Chưa có experiments/{name}.json.")
    given = read_json(path)
    require(isinstance(given, dict) and not set(given) - set(CONFIG_DEFAULTS),
            f"Chỉ dùng các mục: {', '.join(CONFIG_DEFAULTS)}.")
    config = {**CONFIG_DEFAULTS, **given}
    require(isinstance(config["note"], str) and len(config["note"].strip()) >= 20,
            "Mục note: viết một câu nêu bạn thử gì và vì sao (ít nhất 20 ký tự).")
    config["real"] = int(number(config["real"], 0, 10, "real"))
    synth = config["synth"]
    require(isinstance(synth, dict) and not set(synth) - SYNTH_KEYS, f"synth chỉ nhận: {', '.join(sorted(SYNTH_KEYS))}.")
    for key, maximum in (("count", SPLITS["synth"]), ("night", 1), ("rain", 1), ("fog", 1),
                         ("min_car", float("inf")), ("min_person", float("inf"))):
        if key in synth:
            value = synth[key]
            require(type(value) is int and 0 <= value <= maximum, f"synth.{key}: cần số nguyên hợp lệ.")
    if "exclude" in synth:
        exclude = synth["exclude"]
        require(isinstance(exclude, str) and bool(exclude.strip()), "synth.exclude cần đường dẫn tệp.")
        require(not Path(exclude).is_absolute() and (ROOT / exclude).resolve().is_relative_to(ROOT.resolve()),
                "synth.exclude cần đường dẫn tương đối trong repo.")
    require(isinstance(config["augment"], dict), "augment cần là một đối tượng JSON.")
    for key, value in config["augment"].items():
        require(key in ONLINE, f"augment không có mục {key}. Dùng: {', '.join(ONLINE)}.")
        number(value, 0, ONLINE[key], key)
    offline = config["offline"]
    require(isinstance(offline, dict), "offline cần là một đối tượng JSON.")
    for key, value in offline.items():
        if key == "style":
            require(value in (None, *STYLES), f"style là {' hoặc '.join(STYLES)}.")
        elif key == "apply_to":
            require(value in ("all", "real", "synth"), "apply_to là all, real hoặc synth.")
        else:
            require(key in OFFLINE, f"offline không có mục {key}. Dùng: style, apply_to, {', '.join(OFFLINE)}.")
            number(value, *OFFLINE[key], key)
    require(not offline or offline.get("copies", 0) >= 1, "Muốn dùng offline thì đặt offline.copies ít nhất 1.")
    config["iterations"] = int(number(config["iterations"], MIN_ITERATIONS, MAX_ITERATIONS, "iterations"))
    require(config["imgsz"] in (480, 640), "imgsz là 480 hoặc 640.")
    config["freeze"] = int(number(config["freeze"], 0, 22, "freeze"))
    require(config["real"] or synth.get("count", 0), "Cần có ảnh train: real hoặc synth.count lớn hơn 0.")
    return config


def pick_synth(options, seed):
    """Lọc ảnh synthetic theo điều kiện rồi lấy `count` ảnh, cố định theo seed."""
    count = int(options.get("count", 0))
    if not count:
        return []
    excluded = set()
    if options.get("exclude"):
        path = ROOT / options["exclude"]
        require(path.is_file(), f"Không thấy file loại ảnh {options['exclude']}.")
        excluded = set(path.read_text(encoding="utf-8-sig").split())
    with open(ROOT / "data/synth.csv", encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["id"] not in excluded
                and all(options.get(k) is None or int(r[k]) == int(options[k]) for k in ("night", "rain", "fog"))
                and int(r["n_car"]) >= options.get("min_car", 0) and int(r["n_person"]) >= options.get("min_person", 0)]
    require(count <= len(rows), f"Sau khi lọc chỉ còn {len(rows)} ảnh synthetic, cần {count}.")
    rows.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest())
    return [ROOT / "data/images/synth" / f"{r['id']}.jpg" for r in rows[:count]]


# ---------------------------------------------------------------- Train và đo

def device(torch):
    if torch.cuda.is_available():
        return "0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def yolo_text(boxes):
    return "".join(
        f"{CLASSES.index(label)} {(b[0] + b[2]) / 2 / SIZE[0]:.6f} {(b[1] + b[3]) / 2 / SIZE[1]:.6f} "
        f"{(b[2] - b[0]) / SIZE[0]:.6f} {(b[3] - b[1]) / SIZE[1]:.6f}\n" for label, b in boxes)


def write_yolo(path, boxes):
    path.write_text(yolo_text(boxes), encoding="utf-8")


def truth(stem):
    boxes = []
    for line in (ROOT / f"data/labels/test_synth/{stem}.txt").read_text().splitlines():
        if line.strip():
            label, cx, cy, w, h = map(float, line.split())
            boxes.append((CLASSES[int(label)], ((cx - w / 2) * SIZE[0], (cy - h / 2) * SIZE[1],
                                               (cx + w / 2) * SIZE[0], (cy + h / 2) * SIZE[1])))
    return boxes


def synth_truth():
    return {path.stem: truth(path.stem) for path in images("test_synth")}


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def iou(a, b):
    inter = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    return inter / (area(a) + area(b) - inter) if inter else 0.0


def score(predictions, truths):
    """predictions: {stem: [(conf, class, box)]}. truths: {stem: [(class, box)]}.

    AP50: diện tích dưới đường precision–recall. Recall và precision tính ở ngưỡng tin cậy CONF.
    Mỗi box chuẩn được ghép tối đa một lần. Dự đoán thừa nhỏ hơn MIN_AREA không bị tính.
    """
    result = {}
    for label in CLASSES:
        support = sum(c == label for boxes in truths.values() for c, _ in boxes)
        ranked = sorted(((conf, stem, box) for stem, items in predictions.items()
                         for conf, c, box in items if c == label), reverse=True)
        used, outcomes = set(), []
        for conf, stem, box in ranked:
            best, index = max(((iou(box, other), i) for i, (c, other) in enumerate(truths[stem])
                               if c == label and (stem, i) not in used), default=(0, None))
            if best >= IOU:
                used.add((stem, index))
                outcomes.append((conf, 1))
            elif area(box) >= MIN_AREA:
                outcomes.append((conf, 0))
        curve, tp = [], 0
        for rank, (_, hit) in enumerate(outcomes, 1):
            tp += hit
            curve.append((tp / support if support else 0, tp / rank))
        ap, previous = 0.0, 0.0
        for i, (recall, _) in enumerate(curve):
            if recall > previous:
                ap += (recall - previous) * max(p for _, p in curve[i:])
                previous = recall
        kept = [hit for conf, hit in outcomes if conf >= CONF]
        result[label] = {"support": support, "tp": sum(kept), "fp": len(kept) - sum(kept),
                         "ap50": round(100 * ap, 1),
                         "recall": round(100 * sum(kept) / support, 1) if support else 0,
                         "precision": round(100 * sum(kept) / len(kept), 1) if kept else None}
    tp, support, fp = (sum(result[c][k] for c in CLASSES) for k in ("tp", "support", "fp"))
    result["all"] = {"support": support, "tp": tp, "fp": fp,
                     "ap50": round(sum(result[c]["ap50"] for c in CLASSES) / len(CLASSES), 1),
                     "recall": round(100 * tp / support, 1) if support else 0,
                     "precision": round(100 * tp / (tp + fp), 1) if tp + fp else None}
    return result


def predict(model, split, run_device, imgsz):
    found = {}
    for path in images(split):
        output = model.predict(str(path), imgsz=imgsz, conf=0.01, max_det=100, verbose=False, device=run_device)[0]
        predictions = []
        for conf, cls, xyxy in zip(output.boxes.conf.tolist(), output.boxes.cls.tolist(),
                                  output.boxes.xyxy.tolist()):
            label = model.names[int(cls)]
            if label not in CLASSES or not 0 <= conf <= 1:
                continue
            box = [round(value, 1) for value in xyxy]
            x1, y1, x2, y2 = box
            # Filter after rounding too: a tiny box can collapse on export.
            if 0 <= x1 < x2 <= SIZE[0] and 0 <= y1 < y2 <= SIZE[1]:
                predictions.append((round(conf, 4), label, box))
        found[path.stem] = predictions
    return found


def misses_sheet(predictions, truths, path):
    """6 ảnh thật bị bỏ sót nhiều nhất: xanh = tìm được, đỏ = bỏ sót, vàng = dự đoán."""
    rows = []
    for image_path in images("test_real"):
        shown = [(c, box) for conf, c, box in predictions[image_path.stem] if conf >= CONF]
        missed = [b for b in truths[image_path.stem]
                  if not any(c == b[0] and iou(box, b[1]) >= IOU for c, box in shown)]
        rows.append((len(missed), image_path, shown, missed))
    tiles = []
    for _, image_path, shown, missed in sorted(rows, key=lambda r: (-r[0], r[1]))[:6]:
        image = Image.open(image_path).convert("RGB")
        pen = ImageDraw.Draw(image)
        for _, box in shown:
            pen.rectangle(box, outline=(255, 215, 0), width=1)
        for item in truths[image_path.stem]:
            pen.rectangle(item[1], outline=(255, 50, 50) if item in missed else (40, 220, 90), width=2)
        pen.text((6, 6), image_path.stem, fill=(255, 255, 255))
        tiles.append(image)
    sheet(tiles, 2, path)


def offline_sources(real, synth, options):
    target = options.get("apply_to", "all")
    return (real if target != "synth" else []) + (synth if target != "real" else [])


def schedule(iterations, image_count):
    """Số epoch và warmup_epochs truyền cho Ultralytics để warmup đạt 3% số iterations."""
    batches = math.ceil(image_count / BATCH)
    return math.ceil(iterations / batches), WARMUP_FRACTION * iterations / batches


def train(name, seed):
    config = load_config(name)
    truths = real_labels("test_real")  # rà nhãn xong mới được train, để không bị dự đoán của model dẫn dắt
    real_labels("real_train")
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as error:
        raise ValueError("Chưa cài ultralytics. Chạy `pip install -r requirements.txt`.") from error
    work, results, dataset = ROOT / "work", ROOT / "results", ROOT / "datasets" / name
    work.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    export_real("test_real")
    real = export_real("real_train")
    synth = pick_synth(config["synth"], seed)
    if dataset.exists():
        shutil.rmtree(dataset)
    dataset.mkdir(parents=True)
    files = real * config["real"] + synth
    copies = []
    offline = config["offline"]
    (results / f"{name}_augmented.jpg").unlink(missing_ok=True)
    if offline.get("copies"):
        sources = offline_sources(real, synth, offline)
        require(sources, "apply_to không chọn được ảnh nào.")
        copies = build_copies(sources, ROOT, dataset, offline, seed)
        step = max(1, len(sources) // 3)
        sheet([Image.open(p).convert("RGB") for i in (0, step, 2 * step) if i < len(sources)
               for p in (sources[i], copies[i])], 2, results / f"{name}_augmented.jpg")
        files = files + copies
    listing = dataset / "train.txt"
    # đường dẫn tương đối để repo public vẫn đọc được trên máy khác
    listing.write_text("".join(f"./{os.path.relpath(p, dataset)}\n" for p in files).replace(os.sep, "/"), encoding="utf-8")
    full = work / f"{name}.txt"
    full.write_text("".join(f"{p}\n" for p in files), encoding="utf-8")
    data = work / f"{name}.yaml"
    # Ultralytics bắt buộc có mục val và vẫn validate ở epoch cuối (cả khi val=False), rồi validate thêm best.pt.
    # Lab không chọn model theo val (luôn lấy trọng số cuối), nên chỉ đưa một batch ảnh để khỏi tốn thời gian.
    val = work / f"{name}_val.txt"
    val.write_text("".join(f"{p}\n" for p in files[:BATCH]), encoding="utf-8")
    data.write_text(json.dumps({"path": str(ROOT), "train": str(full), "val": str(val), "names": list(CLASSES)}),
                    encoding="utf-8")
    run_device = device(torch)
    epochs, warmup_epochs = schedule(config["iterations"], len(files))
    mix = {"real": len(real) * config["real"], "synth": len(synth), "augmented": len(copies)}
    print(f"Train {name}: {mix} = {len(files)} ảnh, {epochs} epoch, seed {seed}, thiết bị {run_device}.")
    if epochs == 1:
        print("Chỉ một epoch nên Ultralytics bỏ warmup. Tăng iterations nếu muốn có warmup.")
    os.chdir(work)  # trọng số tải về nằm trong work/, không bị commit
    model = YOLO(str(work / "yolo26n.pt"))
    started = time.time()
    model.train(data=str(data), epochs=epochs, imgsz=config["imgsz"], batch=BATCH, seed=seed, deterministic=True,
                device=run_device, workers=2, project=str(work / "runs"), name=name, exist_ok=True,
                val=False, plots=True, freeze=config["freeze"] or None, close_mosaic=min(5, epochs // 4),
                warmup_epochs=warmup_epochs,
                **{**OFF, **config["augment"]})
    seconds = round(time.time() - started)
    output = Path(model.trainer.save_dir)
    if (output / "train_batch0.jpg").is_file():  # ảnh thật sự đưa vào model, sau augmentation
        shutil.copy(output / "train_batch0.jpg", results / f"{name}_batch.jpg")
    trained = YOLO(str(output / "weights/last.pt"))
    found = predict(trained, "test_real", run_device, config["imgsz"])
    synth_found = predict(trained, "test_synth", run_device, config["imgsz"])
    record = {"name": name, "protocol": TRAIN_PROTOCOL, "seed": seed, "config": config, "train_images": mix, "device": run_device,
              "train_seconds": seconds, "labels": labels_hash(),
              "metrics": {"test_real": score(found, truths),
                          "test_synth": score(synth_found, synth_truth())}}
    synth_prediction = ROOT / SYNTH_PREDICTIONS_DIR / f"{name}_pred.json"
    synth_prediction.parent.mkdir(parents=True, exist_ok=True)
    synth_prediction.write_text(json.dumps(synth_found) + "\n", encoding="utf-8")
    (results / f"{name}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (results / f"{name}_pred.json").write_text(json.dumps(found) + "\n")
    misses_sheet(found, truths, results / f"{name}_misses.jpg")
    show([record])
    print(f"Đã lưu results/{name}.json, {name}_misses.jpg, {name}_batch.jpg và datasets/{name}/.")
    print(f"Dự đoán: results/{name}_pred.json và {synth_prediction.relative_to(ROOT).as_posix()}.")


def records():
    found = []
    for path in sorted((ROOT / "results").glob("*.json")):
        if path.stem.endswith("_pred"):
            continue
        row = read_json(path)
        location = path.relative_to(ROOT).as_posix()
        require(isinstance(row, dict) and row.get("name") == path.stem
                and type(row.get("seed")) is int and isinstance(row.get("labels"), str)
                and type(row.get("protocol", 1)) is int
                and isinstance(row.get("config"), dict)
                and {"iterations", "imgsz", "freeze"} <= row["config"].keys(),
                f"{location}: thiếu hoặc sai name, protocol, seed, labels hay config.")
        counts = row.get("train_images")
        require(isinstance(counts, dict) and all(type(counts.get(key)) is int and counts[key] >= 0
                                                for key in ("real", "synth", "augmented")),
                f"{location}: train_images cần đủ số lượng hợp lệ.")
        metrics = row.get("metrics")
        require(isinstance(metrics, dict), f"{location}: thiếu metrics.")
        for split in ("test_real", "test_synth"):
            split_metrics = metrics.get(split)
            require(isinstance(split_metrics, dict), f"{location}: thiếu metrics.{split}.")
            for label in (*CLASSES, "all"):
                entry = split_metrics.get(label)
                require(isinstance(entry, dict), f"{location}: thiếu metrics.{split}.{label}.")
                keys = ("ap50", "recall", "precision") if label == "all" else ("ap50",)
                for key in keys:
                    value = entry.get(key)
                    if key == "precision" and key in entry and value is None:
                        continue
                    number(value, 0, 100, f"{location}: metrics.{split}.{label}.{key}")
        found.append(row)
    return sorted(found, key=lambda r: (r["name"] not in BASELINES, -r["metrics"]["test_real"]["all"]["ap50"]))


def show(rows):
    print("\n| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        real, synth, c, n = (row["metrics"]["test_real"], row["metrics"]["test_synth"], row["config"], row["train_images"])
        precision = "–" if real["all"]["precision"] is None else real["all"]["precision"]
        print(f"| {row['name']} | {n['real']}+{n['synth']}+{n['augmented']} | {c['iterations']} | {c['imgsz']} | {c['freeze']} "
              f"| {real['all']['ap50']} | {real['car']['ap50']} | {real['person']['ap50']} | {real['all']['recall']} "
              f"| {precision} | {synth['all']['ap50']} |")


def compare():
    rows = records()
    require(rows, "Chưa có kết quả. Chạy `python scripts/lab.py train real_only` trước.")
    protocol_errors = check_protocols(rows)
    require(not protocol_errors, "\n".join(protocol_errors))
    show(rows)


# ---------------------------------------------------------------- Kiểm repo trước khi nộp

def checked_predictions(path, test_truth, split="test_real"):
    predictions = read_json(path)
    display = path.relative_to(ROOT).as_posix()
    require(isinstance(predictions, dict) and predictions.keys() == test_truth.keys(),
            f"{display}: cần đúng danh sách ảnh của tập {split}.")
    for stem, items in predictions.items():
        require(isinstance(items, list), f"{display}: dự đoán của {stem} cần là danh sách.")
        for item in items:
            require(isinstance(item, list) and len(item) == 3, f"{display}: dự đoán sai định dạng ở {stem}.")
            confidence, label, box = item
            number(confidence, 0, 1, f"{display}: confidence của {stem}")
            require(label in CLASSES and isinstance(box, list) and len(box) == 4,
                    f"{display}: lớp hoặc box không hợp lệ ở {stem}.")
            for value, limit in zip(box, (*SIZE, *SIZE)):
                number(value, 0, limit, f"{display}: tọa độ box của {stem}")
            require(box[0] <= box[2] and box[1] <= box[3], f"{display}: box ngược tọa độ ở {stem}.")
    return predictions


def check_jpeg(path):
    location = path.relative_to(ROOT).as_posix()
    try:
        with Image.open(path) as photo:
            require(photo.format == "JPEG", f"{location}: cần ảnh JPEG.")
            photo.load()
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError(f"{location}: ảnh JPEG rỗng hoặc không đọc được.") from error


def check_offline_label(path):
    location = path.relative_to(ROOT).as_posix()
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeError as error:
        raise ValueError(f"{location}: nhãn YOLO cần là văn bản UTF-8.") from error
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            label, x, y, width, height = map(float, line.split())
        except ValueError as error:
            raise ValueError(f"{location}:{line_no}: cần 5 giá trị số theo định dạng YOLO.") from error
        # Exporters round normalized coordinates to six decimal places.
        tolerance = 2e-6
        require(0 <= label < len(CLASSES) and label.is_integer()
                and 0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1
                and -tolerance <= x - width / 2 and x + width / 2 <= 1 + tolerance
                and -tolerance <= y - height / 2 and y + height / 2 <= 1 + tolerance,
                f"{location}:{line_no}: mã lớp hoặc tọa độ box YOLO không hợp lệ.")


def check_run(row, config, test_truth):
    name = row["name"]
    require(row["config"] == config, f"{name}: cấu hình đã đổi. Chạy lại thử nghiệm.")
    dataset = ROOT / "datasets" / name
    real = [ROOT / "datasets/real_train/images" / path.name for path in images("real_train")]
    synth = pick_synth(config["synth"], row["seed"])
    offline = config["offline"]
    sources = offline_sources(real, synth, offline)
    copies = [dataset / "images" / f"{path.stem}_c{i + 1}.jpg"
              for i in range(int(offline.get("copies", 0))) for path in sources]
    mix = {"real": len(real) * config["real"], "synth": len(synth), "augmented": len(copies)}
    require(row["train_images"] == mix, f"results/{name}.json: số ảnh không khớp cấu hình.")
    expected = real * config["real"] + synth + copies
    required = ["pred.json", "misses.jpg", "batch.jpg"]
    if offline:
        required.append("augmented.jpg")
    for suffix in required:
        path = ROOT / f"results/{name}_{suffix}"
        require(path.is_file(), f"Thiếu results/{name}_{suffix}.")
        if path.suffix == ".jpg":
            check_jpeg(path)
    manifest = dataset / "train.txt"
    location = f"datasets/{name}/train.txt"
    require(manifest.is_file(), f"Thiếu {location}.")
    listed = manifest.read_text(encoding="utf-8-sig").splitlines()
    relative = ["./" + os.path.relpath(path, dataset).replace(os.sep, "/") for path in expected]
    require(listed == relative, f"{location}: danh sách ảnh không khớp cấu hình và seed.")
    for path in dict.fromkeys(expected):
        label = label_path(path)
        for item in (path, label):
            require(item.is_file(), f"Thiếu {item.relative_to(ROOT).as_posix()} (liệt kê trong {location}).")
    for path in copies:
        check_offline_label(label_path(path))
    predictions = checked_predictions(ROOT / f"results/{name}_pred.json", test_truth)
    require(score(predictions, test_truth) == row["metrics"]["test_real"],
            f"results/{name}.json: số đo ảnh thật không khớp dự đoán và nhãn.")
    synth_prediction = ROOT / SYNTH_PREDICTIONS_DIR / f"{name}_pred.json"
    require(synth_prediction.is_file(),
            f"Thiếu {synth_prediction.relative_to(ROOT).as_posix()}. "
            f"Chạy lại `python scripts/lab.py train {name} --seed {row['seed']}` với bản lab đã cập nhật.")
    synth_labels = synth_truth()
    predictions = checked_predictions(synth_prediction, synth_labels, "test_synth")
    require(score(predictions, synth_labels) == row["metrics"]["test_synth"],
            f"results/{name}.json: số đo ảnh synth không khớp dự đoán và nhãn.")


def check_protocols(rows):
    # Kết quả train trước khi lab ghi protocol không có trường này, coi là bản 1.
    return [f"{row['name']}: train bằng quy trình phiên bản {row.get('protocol', 1)}, code hiện tại là bản "
            f"{TRAIN_PROTOCOL}. Train lại để mọi thử nghiệm được so sánh trên cùng một quy trình."
            for row in rows if row.get("protocol", 1) != TRAIN_PROTOCOL]


def check_report_gap(body, expected):
    fields = GAP_LINE.findall(body)
    hint = f"REPORT.md mục 2: cần một dòng `{GAP_FIELD}: <số>`."
    require(len(fields) == 1, hint)
    value = fields[0].strip()
    require(re.fullmatch(r"[+-]?[0-9]+(?:[.,][0-9]+)?", value), hint)
    require(float(value.replace(",", ".")) == expected,
            f"REPORT.md mục 2: domain gap phải là {expected:.1f} điểm AP50 "
            "(AP50 synth trừ AP50 thật của synth_only).")


def problems():
    found = []
    verified_gap = None
    try:
        current = labels_hash()
        test_truth = real_labels("test_real")
        for split in REAL:
            labels = real_labels(split)
            change = edits(split, labels)
            if not change["chỉnh"] + change["thêm"] + change["xóa"]:
                found.append(f"{REAL[split][0]} giống hệt nhãn gán sẵn. Rà từng ảnh: có người đi xe, box thiếu, box thừa.")
            for path in images(split):
                image = ROOT / "datasets" / split / "images" / path.name
                label = label_path(image)
                if not image.is_file() or not label.is_file():
                    found.append(f"Thiếu ảnh hoặc nhãn trong datasets/{split} cho {path.name}. Chạy lại labels.")
                    break
                if label.read_text(encoding="utf-8-sig") != yolo_text(labels[path.stem]):
                    found.append(f"{label.relative_to(ROOT)} không khớp XML đã rà. Chạy lại labels.")
                    break
        runs = {row["name"]: row for row in records()}
    except (ValueError, OSError) as error:
        return [*found, str(error)]
    found.extend(check_protocols(runs.values()))
    for name in BASELINES:
        if name not in runs:
            found.append(f"Thiếu results/{name}.json. Chạy `python scripts/lab.py train {name}`.")
    others = [row for name, row in runs.items() if name not in BASELINES]
    if len(others) < MIN_EXPERIMENTS:
        found.append(f"Cần ít nhất {MIN_EXPERIMENTS} thử nghiệm của bạn ngoài hai baseline (đang có {len(others)}).")
    configs = []
    for name, row in runs.items():
        if row["labels"] != current:
            found.append(f"{name}: train hoặc đo bằng bộ nhãn cũ. Train lại vì bạn đã sửa nhãn.")
        try:
            config = load_config(name)
            if name not in BASELINES:
                configs.append(config)
            check_run(row, config, test_truth)
            if name == "synth_only":
                metrics = row["metrics"]
                verified_gap = round(metrics["test_synth"]["all"]["ap50"] - metrics["test_real"]["all"]["ap50"], 1)
        except (ValueError, OSError) as error:
            found.append(f"{name}: {error}")
    if others:
        mixed_counts = {c["synth"]["count"] for c in configs if c["real"] and c["synth"].get("count")}
        if not mixed_counts:
            found.append("Chưa có thử nghiệm trộn ảnh thật với synthetic.")
        if len(mixed_counts) < 2:
            found.append("Cần thử ít nhất hai số lượng ảnh synthetic khác nhau khi trộn với ảnh thật.")
        advanced = lambda c: (any(c["augment"].get(k) for k in ADVANCED_ONLINE)
                              or any(c["offline"].get(k) for k in ("paste_car", "paste_person", "style")))
        simple = lambda c: (any(c["augment"].values())
                            or any(c["offline"].get(key) for key in OFFLINE if key != "copies"))
        if not any(advanced(c) for c in configs):
            found.append("Chưa thử augmentation nâng cao (mosaic, mixup, cutmix, dán vật thể hoặc đổi phong cách).")
        if not any(simple(c) and not advanced(c) for c in configs):
            found.append("Chưa thử augmentation đơn giản riêng (màu, lật, dịch, thu phóng, mờ, nhiễu).")
    report = ROOT / "REPORT.md"
    text = report.read_text(encoding="utf-8-sig") if report.is_file() else ""
    sections = text.split("\n## ")[1:]
    if len(sections) != 4:
        found.append("REPORT.md cần đúng 4 mục bắt đầu bằng ##.")
    elif verified_gap is not None:
        try:
            check_report_gap(sections[1].partition("\n")[2], verified_gap)
        except ValueError as error:
            found.append(str(error))
    for section in sections:
        title, _, body = section.partition("\n")
        written = "".join(line for line in body.splitlines()
                           if line.strip() and not line.lstrip().startswith((">", "|", "#"))
                           and not GAP_LINE.match(line))
        if "…" in body or len(written.strip()) < 80:
            found.append(f"REPORT.md mục “{title.strip()}” chưa điền xong.")
    large = [p for p in ROOT.rglob("*") if p.suffix in (".pt", ".onnx", ".zip")
             and not {"work", ".venv", ".git"} & set(p.relative_to(ROOT).parts)]
    if large:
        found.append("Bỏ file trọng số hoặc nén khỏi repo: " + ", ".join(str(p.relative_to(ROOT)) for p in large))
    return found


def check():
    found = problems()
    for line in found:
        print("-", line)
    require(not found, f"Còn {len(found)} việc cần sửa trước khi nộp.")
    print("Đạt kiểm tra. Commit, push, đặt repo ở chế độ public rồi dán link lên LMS.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Kiểm dữ liệu và môi trường")
    commands.add_parser("labels", help="Kiểm nhãn bạn đã rà và ghi datasets/")
    training = commands.add_parser("train", help="Train theo experiments/<tên>.json rồi đo")
    training.add_argument("name")
    training.add_argument("--seed", type=int, default=0)
    commands.add_parser("compare", help="In bảng so các thử nghiệm")
    commands.add_parser("check", help="Kiểm repo trước khi push")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        if args.command == "train":
            train(args.name, args.seed)
        else:
            {"doctor": doctor, "labels": check_labels, "compare": compare, "check": check}[args.command]()
    except (ValueError, OSError) as error:
        print(f"Lỗi: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
