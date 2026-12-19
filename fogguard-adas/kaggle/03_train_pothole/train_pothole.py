import os
import random
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics", "albumentations"])

import albumentations as A
import cv2
import torch
import yaml
from ultralytics import YOLO

INPUT_ROOT = Path("/kaggle/input")
WORK_DATASET = Path("/kaggle/working/pothole_yolo")
TARGET_SIZE = 640


def inspect_tree(root: Path, max_depth: int = 4):
    print(f"=== Directory Tree under {root} ===")
    for current, dirs, files in os.walk(root):
        rel = Path(current).relative_to(root)
        depth = len(rel.parts)
        if depth > max_depth:
            dirs[:] = []
            continue
        indent = "  " * depth
        print(f"{indent}{Path(current).name}/ ({len(files)} files, {len(dirs)} dirs)")
        for f in sorted(files)[:3]:
            print(f"{indent}  - {f}")


def parse_voc_xml(xml_path: Path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    w = float(size.findtext("width", "0"))
    h = float(size.findtext("height", "0"))
    boxes = []
    for obj in root.findall("object"):
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = float(bnd.findtext("xmin", "0"))
        ymin = float(bnd.findtext("ymin", "0"))
        xmax = float(bnd.findtext("xmax", "0"))
        ymax = float(bnd.findtext("ymax", "0"))
        if w > 0 and h > 0 and xmax > xmin and ymax > ymin:
            cx = min(max(((xmin + xmax) / 2.0) / w, 0.0), 1.0)
            cy = min(max(((ymin + ymax) / 2.0) / h, 0.0), 1.0)
            bw = min(max((xmax - xmin) / w, 0.0), 1.0)
            bh = min(max((ymax - ymin) / h, 0.0), 1.0)
            if bw > 0.002 and bh > 0.002:
                boxes.append([cx, cy, bw, bh])
    return boxes


def parse_yolo_txt(txt_path: Path):
    boxes = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            cx = min(max(cx, 0.0), 1.0)
            cy = min(max(cy, 0.0), 1.0)
            bw = min(max(bw, 0.0), 1.0)
            bh = min(max(bh, 0.0), 1.0)
            if bw > 0.002 and bh > 0.002:
                boxes.append([cx, cy, bw, bh])
    return boxes


def collect_samples(root: Path):
    img_exts = {".jpg", ".jpeg", ".png"}
    xml_map = {p.stem: p for p in root.rglob("*.xml")}
    txt_map = {
        p.stem: p
        for p in root.rglob("*.txt")
        if p.name.lower() not in {"classes.txt", "readme.txt"}
    }

    samples = []
    for img_path in sorted(root.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in img_exts:
            continue
        stem = img_path.stem
        boxes = []
        if stem in xml_map:
            boxes = parse_voc_xml(xml_map[stem])
        elif stem in txt_map:
            boxes = parse_yolo_txt(txt_map[stem])
        if boxes:
            samples.append((img_path, boxes))
    return samples


def build_augmenter():
    return A.Compose(
        [
            A.RandomFog(fog_coef_range=(0.25, 0.65), alpha_coef=0.12, p=0.6),
            A.RandomRain(
                slant_range=(-10, 10),
                drop_length=16,
                drop_width=1,
                drop_color=(200, 200, 200),
                blur_value=3,
                brightness_coefficient=0.85,
                p=0.45,
            ),
            A.RandomBrightnessContrast(brightness_limit=(-0.25, 0.15), contrast_limit=(-0.25, 0.15), p=0.7),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=0.3),
    )


def save_yolo_sample(img_bgr, boxes, img_out: Path, lbl_out: Path):
    cv2.imwrite(str(img_out), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    with open(lbl_out, "w", encoding="utf-8") as f:
        for cx, cy, bw, bh in boxes:
            f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")


def main():
    print(f"CUDA available: {torch.cuda.is_available()}, device_count: {torch.cuda.device_count()}")
    inspect_tree(INPUT_ROOT)

    samples = collect_samples(INPUT_ROOT)
    print(f"Collected {len(samples)} labeled pothole images.")
    if not samples:
        raise RuntimeError("No labeled pothole samples found under /kaggle/input")

    rng = random.Random(42)
    rng.shuffle(samples)
    val_count = max(1, int(0.15 * len(samples)))
    val_samples = samples[:val_count]
    train_samples = samples[val_count:]

    for split in ("train", "val"):
        (WORK_DATASET / split / "images").mkdir(parents=True, exist_ok=True)
        (WORK_DATASET / split / "labels").mkdir(parents=True, exist_ok=True)

    augmenter = build_augmenter()

    for idx, (img_path, boxes) in enumerate(train_samples):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_resized = cv2.resize(img, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
        stem = f"train_{idx:05d}"
        save_yolo_sample(
            img_resized,
            boxes,
            WORK_DATASET / "train" / "images" / f"{stem}.jpg",
            WORK_DATASET / "train" / "labels" / f"{stem}.txt",
        )
        # Generate 1 synthetic fog/rain augmented copy per training image
        try:
            aug = augmenter(
                image=cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB),
                bboxes=boxes,
                class_labels=[0] * len(boxes),
            )
            if aug["bboxes"]:
                aug_bgr = cv2.cvtColor(aug["image"], cv2.COLOR_RGB2BGR)
                save_yolo_sample(
                    aug_bgr,
                    aug["bboxes"],
                    WORK_DATASET / "train" / "images" / f"{stem}_fog.jpg",
                    WORK_DATASET / "train" / "labels" / f"{stem}_fog.txt",
                )
        except Exception as exc:
            print(f"Augmentation skipped for {img_path.name}: {exc}")

    for idx, (img_path, boxes) in enumerate(val_samples):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_resized = cv2.resize(img, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
        stem = f"val_{idx:05d}"
        save_yolo_sample(
            img_resized,
            boxes,
            WORK_DATASET / "val" / "images" / f"{stem}.jpg",
            WORK_DATASET / "val" / "labels" / f"{stem}.txt",
        )

    yaml_path = WORK_DATASET / "pothole.yaml"
    yaml_cfg = {
        "path": str(WORK_DATASET),
        "train": "train/images",
        "val": "val/images",
        "nc": 1,
        "names": {0: "pothole"},
    }
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_cfg, f, sort_keys=False)

    print(
        f"Dataset ready: train={len(list((WORK_DATASET / 'train' / 'images').glob('*.jpg')))}, "
        f"val={len(list((WORK_DATASET / 'val' / 'images').glob('*.jpg')))}"
    )

    device = [0, 1] if torch.cuda.device_count() >= 2 else 0
    model = YOLO("yolo26n.pt")
    model.train(
        data=str(yaml_path),
        imgsz=TARGET_SIZE,
        epochs=80,
        batch=32,
        device=device,
        amp=True,
        patience=15,
        workers=4,
        project="/kaggle/working/runs",
        name="pothole",
    )

    run_dir = Path("/kaggle/working/runs/pothole")
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Expected trained weights at {best_pt}")

    export_dir = Path("/kaggle/working/export")
    export_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, export_dir / "pothole_best.pt")

    results_csv = run_dir / "results.csv"
    if results_csv.exists():
        shutil.copy2(results_csv, export_dir / "pothole_results.csv")

    best_model = YOLO(str(best_pt))
    onnx_path = best_model.export(format="onnx", simplify=True, imgsz=TARGET_SIZE)
    shutil.copy2(onnx_path, export_dir / "pothole_best.onnx")

    print("Exported artifacts:")
    for p in sorted(export_dir.iterdir()):
        print(f"  - {p} ({p.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
