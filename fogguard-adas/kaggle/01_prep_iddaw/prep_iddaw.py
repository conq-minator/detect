import json
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import yaml

INPUT_ROOT = Path("/kaggle/input")
OUTPUT_ROOT = Path("/kaggle/working/iddaw_yolo")
TARGET_SIZE = (640, 640)
JPEG_QUALITY = 90
MIN_CONTOUR_AREA = 100.0

CLASS_NAMES = [
    "drivable_road",
    "person",
    "animal",
    "two_wheeler",
    "four_wheeler_heavy",
    "roadside_obstacle",
]

# Mapping from IDD / Cityscapes string label names to our 6 safety classes
LABEL_NAME_TO_ID = {
    # 0: drivable_road
    "road": 0,
    "drivable fallback": 0,
    "drivable_fallback": 0,
    # 1: person
    "person": 1,
    "rider": 1,
    # 2: animal
    "animal": 2,
    # 3: two_wheeler
    "motorcycle": 3,
    "bicycle": 3,
    # 4: four_wheeler_heavy
    "car": 4,
    "autorickshaw": 4,
    "truck": 4,
    "bus": 4,
    "caravan": 4,
    "trailer": 4,
    "vehicle fallback": 4,
    "vehicle_fallback": 4,
    "train": 4,
    # 5: roadside_obstacle
    "curb": 5,
    "wall": 5,
    "fence": 5,
    "guard rail": 5,
    "guard_rail": 5,
    "pole": 5,
    "polegroup": 5,
    "traffic sign": 5,
    "traffic_sign": 5,
    "billboard": 5,
    "traffic light": 5,
    "traffic_light": 5,
    "obs-str-bar-fallback": 5,
}

# Fallback mapping for standard IDD level-3 / Cityscapes trainIds (0..25)
# (Used only if polygon JSONs are absent and only indexed PNG masks exist)
TRAINID_TO_CLASS = {
    0: 0,   # road
    2: 0,   # drivable fallback
    9: 1,   # person
    10: 1,  # rider
    11: 3,  # motorcycle
    12: 3,  # bicycle
    13: 4,  # autorickshaw
    14: 4,  # car
    15: 4,  # truck
    16: 4,  # bus
    17: 4,  # caravan/trailer/vehicle fallback
    18: 5,  # curb
    19: 5,  # wall
    20: 5,  # fence
    21: 5,  # guard rail
    22: 5,  # billboard
    23: 5,  # traffic sign
    24: 5,  # traffic light
    25: 5,  # pole
}

# Standard Cityscapes / IDD full labelIds (0..33+)
LABELID_TO_CLASS = {
    7: 0,   # road
    24: 1,  # person
    25: 1,  # rider
    32: 3,  # motorcycle
    33: 3,  # bicycle
    26: 4,  # car
    27: 4,  # truck
    28: 4,  # bus
    29: 4,  # caravan
    30: 4,  # trailer
    31: 4,  # train
    12: 5,  # wall
    13: 5,  # fence
    14: 5,  # guard rail
    17: 5,  # pole
    18: 5,  # polegroup
    19: 5,  # traffic light
    20: 5,  # traffic sign
}


def inspect_tree(root: Path, max_depth: int = 8, max_entries: int = 120):
    print(f"=== Directory Tree under {root} ===")
    count = 0
    for current, dirs, files in os.walk(root):
        dirs.sort()
        rel = Path(current).relative_to(root)
        depth = len(rel.parts)
        if depth > max_depth:
            dirs[:] = []
            continue
        indent = "  " * depth
        print(f"{indent}{Path(current).name}/ ({len(files)} files, {len(dirs)} dirs)")
        for f in sorted(files)[:3]:
            print(f"{indent}  - {f}")
        count += 1
        if count >= max_entries:
            print("... (tree output truncated)")
            break


def is_rgb_image(path: Path) -> bool:
    name = path.name.lower()
    parts = [p.lower() for p in path.parts]
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        return False
    # Exclude NIR, masks, labelIds, color visualizations
    exclude_tokens = ("nir", "label", "mask", "gtfine", "gtseg", "color", "instance", "depth")
    if any(tok in name for tok in exclude_tokens):
        return False
    if any(tok in parts for tok in ("nir", "gtfine", "gtseg", "labels", "masks", "labelids", "gt")):
        return False
    return True


def _norm_base_stem(stem: str) -> str:
    base = stem
    for suffix in (
        "_leftImg8bit",
        "_gtFine_polygons",
        "_gtFine_labellevel3Ids",
        "_gtFine_labelIds",
        "_gtFine_labelTrainIds",
        "_polygons",
        "_labellevel3Ids",
        "_labelIds",
        "_labelTrainIds",
        "_rgb",
        "_img",
        "_image",
        "_mask",
        "_gt",
        "_label",
    ):
        if base.lower().endswith(suffix.lower()):
            base = base[: -len(suffix)]
            break
    return base


def _context_key(path: Path) -> tuple[str, str]:
    """Build (split/weather/sequence_dir, base_stem) to avoid collisions across sequence folders."""
    parts = [p.lower() for p in path.parts]
    weathers = [w for w in ("fog", "rain", "lowlight", "snow", "train", "val", "test") if w in parts]
    seq_dir = path.parent.name.lower()
    ctx = "/".join(weathers + [seq_dir])
    return (ctx, _norm_base_stem(path.stem))


def find_matching_annotation(rgb_path: Path, json_index: dict, mask_index: dict):
    ctx_key = _context_key(rgb_path)
    if ctx_key in json_index:
        return ("json", json_index[ctx_key])
    if ctx_key in mask_index:
        return ("mask", mask_index[ctx_key])
    return (None, None)


def index_annotations(root: Path):
    json_index = {}
    mask_index = {}
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        name = p.name.lower()
        full_str = str(p).lower()
        if p.suffix.lower() == ".json":
            if name in {"classes.json", "meta.json", "dataset_info.json"}:
                continue
            key = _context_key(p)
            json_index[key] = p
        elif p.suffix.lower() == ".png":
            if "color" in name:
                continue
            is_mask_path = any(
                tok in full_str
                for tok in ("labelids", "labeltrainids", "mask", "gtfine", "gtseg", "/gt/", "\\gt\\", "/labels/", "\\labels\\")
            )
            if not is_mask_path:
                continue
            key = _context_key(p)
            if key not in mask_index or "trainid" in name:
                mask_index[key] = p
    return json_index, mask_index


def polygons_from_json(json_path: Path, img_w: int, img_h: int):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    w = float(data.get("imgWidth", img_w))
    h = float(data.get("imgHeight", img_h))
    lines = []
    discovered_labels = Counter()
    for obj in data.get("objects", []):
        label = str(obj.get("label", "")).strip().lower()
        discovered_labels[label] += 1
        cls_id = LABEL_NAME_TO_ID.get(label)
        if cls_id is None:
            continue
        poly = obj.get("polygon", [])
        if len(poly) < 3:
            continue
        pts = np.array(poly, dtype=np.float32)
        area = cv2.contourArea(pts)
        if area < MIN_CONTOUR_AREA:
            continue
        # Simplify slightly to keep label files compact
        eps = 0.002 * cv2.arcLength(pts, True)
        approx = cv2.approxPolyDP(pts, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            approx = pts
        coords = []
        for x, y in approx:
            nx = min(max(float(x) / w, 0.0), 1.0)
            ny = min(max(float(y) / h, 0.0), 1.0)
            coords.append(f"{nx:.6f} {ny:.6f}")
        lines.append(f"{cls_id} " + " ".join(coords))
    return lines, discovered_labels


def polygons_from_mask(mask_path: Path, id_map: dict):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        return [], Counter()
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    h, w = mask.shape[:2]
    unique_ids = np.unique(mask)
    discovered = Counter({int(uid): 1 for uid in unique_ids})
    lines = []
    for uid in unique_ids:
        cls_id = id_map.get(int(uid))
        if cls_id is None:
            continue
        binary = (mask == uid).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < MIN_CONTOUR_AREA:
                continue
            eps = 0.002 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
            if len(approx) < 3:
                continue
            coords = []
            for x, y in approx:
                nx = min(max(float(x) / w, 0.0), 1.0)
                ny = min(max(float(y) / h, 0.0), 1.0)
                coords.append(f"{nx:.6f} {ny:.6f}")
            lines.append(f"{cls_id} " + " ".join(coords))
    return lines, discovered


def detect_mask_id_map(sample_masks: list):
    all_vals = set()
    for mp in sample_masks[:30]:
        m = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
        if m is not None:
            if m.ndim == 3:
                m = m[:, :, 0]
            all_vals.update(int(v) for v in np.unique(m))
    print(f"Sample mask unique pixel IDs: {sorted(all_vals)}")
    # If values > 26 (like 32, 33) appear without 255, likely Cityscapes labelIds; otherwise trainIds
    if any(v in (31, 32, 33) for v in all_vals) and 0 not in all_vals:
        print("Using LABELID_TO_CLASS mapping")
        return LABELID_TO_CLASS
    print("Using TRAINID_TO_CLASS mapping")
    return TRAINID_TO_CLASS


def infer_split(rgb_path: Path) -> str:
    parts = [p.lower() for p in rgb_path.parts]
    if "val" in parts or "valid" in parts or "validation" in parts:
        return "val"
    if "train" in parts:
        return "train"
    return "unknown"


def process_one(item, mask_id_map):
    rgb_path, ann_type, ann_path, split, out_name = item
    img = cv2.imread(str(rgb_path))
    if img is None:
        return None
    h, w = img.shape[:2]

    if ann_type == "json":
        lines, discovered = polygons_from_json(ann_path, w, h)
    else:
        lines, discovered = polygons_from_mask(ann_path, mask_id_map)

    if not lines:
        return ("empty", split, discovered, Counter())

    resized = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    img_out = OUTPUT_ROOT / split / "images" / f"{out_name}.jpg"
    lbl_out = OUTPUT_ROOT / split / "labels" / f"{out_name}.txt"

    cv2.imwrite(str(img_out), resized, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    with open(lbl_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    cls_counts = Counter(int(line.split()[0]) for line in lines)
    return ("ok", split, discovered, cls_counts)


def main():
    inspect_tree(INPUT_ROOT)

    print("\nScanning for RGB images and annotations...")
    json_index, mask_index = index_annotations(INPUT_ROOT)
    print(f"Found {len(json_index)} polygon JSONs and {len(mask_index)} label masks.")

    rgb_files = sorted(p for p in INPUT_ROOT.rglob("*") if p.is_file() and is_rgb_image(p))
    print(f"Found {len(rgb_files)} candidate RGB images.")

    paired = []
    for idx, rgb_path in enumerate(rgb_files):
        ann_type, ann_path = find_matching_annotation(rgb_path, json_index, mask_index)
        if ann_path is None:
            continue
        split = infer_split(rgb_path)
        # Include parent weather/sequence folder in output filename to avoid collisions
        rel_parts = rgb_path.relative_to(INPUT_ROOT).parts
        prefix = "_".join(rel_parts[-3:-1]) if len(rel_parts) >= 3 else "img"
        out_name = f"{prefix}_{rgb_path.stem}_{idx}".replace(" ", "_")
        paired.append([rgb_path, ann_type, ann_path, split, out_name])

    print(f"Matched {len(paired)} RGB-annotation pairs.")
    if not paired:
        raise RuntimeError("No matched RGB-annotation pairs found! Check dataset layout above.")

    # Assign 85/15 split for any 'unknown' splits
    rng = random.Random(42)
    unknown_indices = [i for i, item in enumerate(paired) if item[3] == "unknown"]
    if unknown_indices:
        rng.shuffle(unknown_indices)
        val_cutoff = max(1, int(0.15 * len(unknown_indices)))
        val_set = set(unknown_indices[:val_cutoff])
        for i in unknown_indices:
            paired[i][3] = "val" if i in val_set else "train"

    for split in ("train", "val"):
        (OUTPUT_ROOT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUTPUT_ROOT / split / "labels").mkdir(parents=True, exist_ok=True)

    mask_paths = [item[2] for item in paired if item[1] == "mask"]
    mask_id_map = detect_mask_id_map(mask_paths) if mask_paths else TRAINID_TO_CLASS

    total_discovered = Counter()
    total_classes = Counter()
    split_counts = Counter()
    empty_count = 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(process_one, item, mask_id_map) for item in paired]
        for done_idx, fut in enumerate(as_completed(futures), start=1):
            res = fut.result()
            if res is None:
                continue
            status, split, discovered, cls_counts = res
            total_discovered.update(discovered)
            if status == "empty":
                empty_count += 1
            else:
                split_counts[split] += 1
                total_classes.update(cls_counts)
            if done_idx % 500 == 0 or done_idx == len(paired):
                print(f"Processed {done_idx}/{len(paired)} | train={split_counts['train']} val={split_counts['val']} empty={empty_count}")

    yaml_cfg = {
        "path": str(OUTPUT_ROOT),
        "train": "train/images",
        "val": "val/images",
        "nc": len(CLASS_NAMES),
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }
    yaml_path = OUTPUT_ROOT / "iddaw.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_cfg, f, sort_keys=False)

    print("\n=== Prep Summary ===")
    print(f"Discovered raw labels/IDs (top 30): {total_discovered.most_common(30)}")
    print(f"Saved images: train={split_counts['train']}, val={split_counts['val']}, skipped_empty={empty_count}")
    print("Mapped class instance counts:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {i} ({name}): {total_classes[i]}")
    print(f"YAML written to: {yaml_path}")


if __name__ == "__main__":
    main()
