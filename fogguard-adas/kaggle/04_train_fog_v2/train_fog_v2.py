import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics", "albumentations"])

import albumentations as A
import cv2
import torch
import yaml
from ultralytics import YOLO

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working/fog_v2_yolo")
TARGET_SIZE = 640

# Unified 5-class hazard schema
NAMES = {
    0: "person",
    1: "two_wheeler",
    2: "four_wheeler_heavy",
    3: "animal",
    4: "roadside_obstacle",
}

# DAWN: ['car', 'person', 'motorcycle', 'bus', 'truck', 'bicycle', 'train']
DAWN_TO_V2 = {
    0: 2,  # car -> four_wheeler_heavy
    1: 0,  # person -> person
    2: 1,  # motorcycle -> two_wheeler
    3: 2,  # bus -> four_wheeler_heavy
    4: 2,  # truck -> four_wheeler_heavy
    5: 1,  # bicycle -> two_wheeler
    6: 2,  # train -> four_wheeler_heavy
}

# IDD-AW seg classes: {0: drivable_road, 1: person, 2: animal, 3: two_wheeler, 4: four_wheeler_heavy, 5: roadside_obstacle}
IDDAW_TO_V2 = {
    1: 0,  # person
    2: 3,  # animal
    3: 1,  # two_wheeler
    4: 2,  # four_wheeler_heavy
    5: 4,  # roadside_obstacle
}


def find_dataset_yamls():
    dawn_root = None
    iddaw_root = None
    for y in INPUT_ROOT.rglob("*.yaml"):
        if y.name == "data.yaml" and "dawn" in str(y).lower():
            dawn_root = y.parent
        elif y.name == "iddaw.yaml":
            iddaw_root = y.parent
    return dawn_root, iddaw_root


def poly_line_to_bbox(parts: list[str]):
    cls_old = int(parts[0])
    cls_new = IDDAW_TO_V2.get(cls_old)
    if cls_new is None or len(parts) < 7:
        return None
    coords = [float(v) for v in parts[1:]]
    xs = coords[0::2]
    ys = coords[1::2]
    x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
    y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
    bw, bh = x2 - x1, y2 - y1
    if bw < 0.008 or bh < 0.008:
        return None
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return (cls_new, cx, cy, bw, bh)


def build_fog_augmenter():
    return A.Compose(
        [
            A.RandomFog(fog_coef_range=(0.35, 0.72), alpha_coef=0.14, p=0.9),
            A.RandomBrightnessContrast(brightness_limit=(-0.2, 0.15), contrast_limit=(-0.3, 0.05), p=0.7),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=0.3),
    )


def save_sample(img_bgr, boxes, img_out: Path, lbl_out: Path):
    cv2.imwrite(str(img_out), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    with open(lbl_out, "w", encoding="utf-8") as f:
        for cls_id, cx, cy, bw, bh in boxes:
            f.write(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")


def main():
    print(f"CUDA available: {torch.cuda.is_available()}, device_count: {torch.cuda.device_count()}")
    dawn_root, iddaw_root = find_dataset_yamls()
    print(f"DAWN root: {dawn_root} | IDD-AW root: {iddaw_root}")
    if dawn_root is None or iddaw_root is None:
        raise RuntimeError("Could not locate both DAWN data.yaml and IDD-AW iddaw.yaml under /kaggle/input")

    for split in ("train", "val"):
        (WORK_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (WORK_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

    counts = Counter()
    cls_counts = Counter()

    # 1. Ingest DAWN (real fog/haze/rain/snow driving) — 2x oversample train for fog emphasis
    for split_src, split_dst in (("train", "train"), ("val", "val")):
        img_dir = dawn_root / "images" / split_src
        lbl_dir = dawn_root / "labels" / split_src
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            boxes = []
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    p = line.strip().split()
                    if len(p) < 5:
                        continue
                    c_new = DAWN_TO_V2.get(int(p[0]))
                    if c_new is None:
                        continue
                    cx, cy, bw, bh = [min(max(float(v), 0.0), 1.0) for v in p[1:5]]
                    if bw > 0.005 and bh > 0.005:
                        boxes.append((c_new, cx, cy, bw, bh))
            if not boxes:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            resized = cv2.resize(img, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
            stem = f"dawn_{split_src}_{img_path.stem}"
            save_sample(
                resized,
                boxes,
                WORK_DIR / split_dst / "images" / f"{stem}.jpg",
                WORK_DIR / split_dst / "labels" / f"{stem}.txt",
            )
            counts[f"dawn_{split_dst}"] += 1
            for b in boxes:
                cls_counts[b[0]] += 1

    # 2. Ingest IDD-AW (convert polygons to boxes, cap roadside_obstacle to 6 largest, add dense fog aug)
    fog_aug = build_fog_augmenter()
    rng = random.Random(42)

    for split in ("train", "val"):
        img_dir = iddaw_root / split / "images"
        lbl_dir = iddaw_root / split / "labels"
        img_files = sorted(img_dir.glob("*.jpg"))
        for idx, img_path in enumerate(img_files):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            dynamic_boxes = []
            obstacle_boxes = []
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    b = poly_line_to_bbox(line.strip().split())
                    if b is None:
                        continue
                    if b[0] == 4:
                        obstacle_boxes.append(b)
                    else:
                        dynamic_boxes.append(b)

            # Cap roadside_obstacle to 6 largest per image so vehicles/people stay dominant
            obstacle_boxes.sort(key=lambda x: x[3] * x[4], reverse=True)
            boxes = dynamic_boxes + obstacle_boxes[:6]
            if not boxes:
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                continue

            stem = f"iddaw_{split}_{img_path.stem}"
            save_sample(
                img,
                boxes,
                WORK_DIR / split / "images" / f"{stem}.jpg",
                WORK_DIR / split / "labels" / f"{stem}.txt",
            )
            counts[f"iddaw_{split}"] += 1
            for b in boxes:
                cls_counts[b[0]] += 1

            # Add synthetic dense fog copy for 50% of IDD-AW train images
            if split == "train" and rng.random() < 0.50:
                try:
                    aug = fog_aug(
                        image=cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                        bboxes=[b[1:] for b in boxes],
                        class_labels=[b[0] for b in boxes],
                    )
                    if aug["bboxes"]:
                        aug_boxes = [(int(c), *bb) for c, bb in zip(aug["class_labels"], aug["bboxes"])]
                        aug_bgr = cv2.cvtColor(aug["image"], cv2.COLOR_RGB2BGR)
                        save_sample(
                            aug_bgr,
                            aug_boxes,
                            WORK_DIR / "train" / "images" / f"{stem}_fog.jpg",
                            WORK_DIR / "train" / "labels" / f"{stem}_fog.txt",
                        )
                        counts["iddaw_train_fog"] += 1
                except Exception:
                    pass

    yaml_path = WORK_DIR / "fog_v2.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "path": str(WORK_DIR),
                "train": "train/images",
                "val": "val/images",
                "nc": len(NAMES),
                "names": NAMES,
            },
            f,
            sort_keys=False,
        )

    print("Dataset counts:", dict(counts))
    print("Class instance counts:", {NAMES[k]: v for k, v in sorted(cls_counts.items())})

    device = [0, 1] if torch.cuda.device_count() >= 2 else 0
    model = YOLO("yolo26s.pt")
    model.train(
        data=str(yaml_path),
        imgsz=TARGET_SIZE,
        epochs=50,
        batch=32,
        device=device,
        amp=True,
        cos_lr=True,
        patience=12,
        workers=4,
        project="/kaggle/working/runs",
        name="fog_v2",
    )

    run_dir = Path("/kaggle/working/runs/fog_v2")
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Expected trained weights at {best_pt}")

    export_dir = Path("/kaggle/working/export")
    export_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, export_dir / "fog_det_v2_best.pt")

    results_csv = run_dir / "results.csv"
    if results_csv.exists():
        shutil.copy2(results_csv, export_dir / "fog_det_v2_results.csv")

    best_model = YOLO(str(best_pt))
    onnx_path = best_model.export(format="onnx", simplify=True, imgsz=TARGET_SIZE)
    shutil.copy2(onnx_path, export_dir / "fog_det_v2_best.onnx")

    print("Exported v2 artifacts:")
    for p in sorted(export_dir.iterdir()):
        print(f"  - {p} ({p.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
