import shutil
import subprocess
import sys
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics"])

import torch
import yaml
from ultralytics import YOLO


def find_iddaw_root() -> Path:
    input_root = Path("/kaggle/input")
    for yaml_path in input_root.rglob("iddaw.yaml"):
        return yaml_path.parent
    raise FileNotFoundError(f"Could not find iddaw.yaml under {input_root}")


def prepare_writable_dataset_view(dataset_dir: Path) -> Path:
    """Create symlinks in /tmp so Ultralytics can write labels.cache without touching read-only /kaggle/input."""
    tmp_root = Path("/tmp/iddaw_yolo")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    for split in ("train", "val"):
        (tmp_root / split).mkdir(parents=True, exist_ok=True)
        for sub in ("images", "labels"):
            src = dataset_dir / split / sub
            dst = tmp_root / split / sub
            if not src.exists():
                raise FileNotFoundError(f"Missing expected dataset directory: {src}")
            dst.symlink_to(src, target_is_directory=True)
    return tmp_root


def main():
    print(f"CUDA available: {torch.cuda.is_available()}, device_count: {torch.cuda.device_count()}")
    dataset_dir = find_iddaw_root()
    print(f"Found IDD-AW YOLO dataset at: {dataset_dir}")

    writable_dir = prepare_writable_dataset_view(dataset_dir)
    train_imgs = len(list((writable_dir / "train" / "images").glob("*.jpg")))
    val_imgs = len(list((writable_dir / "val" / "images").glob("*.jpg")))
    print(f"Verified dataset counts: train={train_imgs}, val={val_imgs}")

    with open(dataset_dir / "iddaw.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["path"] = str(writable_dir)
    local_yaml = Path("/kaggle/working/iddaw.yaml")
    with open(local_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    device = [0, 1] if torch.cuda.device_count() >= 2 else 0
    model = YOLO("yolo26s-seg.pt")
    model.train(
        data=str(local_yaml),
        imgsz=640,
        epochs=60,
        batch=32,
        device=device,
        amp=True,
        patience=15,
        workers=4,
        project="/kaggle/working/runs",
        name="iddaw_seg",
    )

    run_dir = Path("/kaggle/working/runs/iddaw_seg")
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Expected trained weights at {best_pt}")

    export_dir = Path("/kaggle/working/export")
    export_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, export_dir / "iddaw_seg_best.pt")

    results_csv = run_dir / "results.csv"
    if results_csv.exists():
        shutil.copy2(results_csv, export_dir / "iddaw_seg_results.csv")

    best_model = YOLO(str(best_pt))
    onnx_path = best_model.export(format="onnx", simplify=True, imgsz=640)
    shutil.copy2(onnx_path, export_dir / "iddaw_seg_best.onnx")

    print("Exported artifacts:")
    for p in sorted(export_dir.iterdir()):
        print(f"  - {p} ({p.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
