# Architecture — FogGuard ADAS

## 1. Training Pipeline (Kaggle Headless)
All dataset preprocessing and model training execute on Kaggle via the official Kaggle CLI (`kaggle kernels push/status/logs/output`):
1. **Kernel 1 (`kaggle/01_prep_iddaw`) — CPU**:
   - Inspects IDD-AW directory layout and label mappings.
   - Resizes RGB images to `640x640` `.jpg` (quality 90).
   - Collapses IDD-AW classes into 6 safety classes and extracts normalized YOLO-seg polygons (`cv2.findContours` + `cv2.approxPolyDP`).
   - Outputs `/kaggle/working/iddaw_yolo/` (`train/`, `val/`, `iddaw.yaml`).
2. **Kernel 2 (`kaggle/02_train_iddaw_seg`) — GPU T4 x2**:
   - Attaches Kernel 1 output via `kernel_sources`.
   - Fine-tunes `yolo26s-seg.pt` (`imgsz=640`, `epochs=60`, `batch=32`, `device=[0,1]`, `amp=True`).
   - Exports `best.pt` and simplified `best.onnx` to `/kaggle/working/export/`.
3. **Kernel 3 (`kaggle/03_train_pothole`) — GPU T4 x2**:
   - Attaches `vidishbijalwan/rdd2022-india-pothole-d40`.
   - Converts annotations to single-class YOLO format (`0: pothole`) with 85/15 split and applies `Albumentations` fog/rain/brightness augmentations to the training split.
   - Fine-tunes `yolo26n.pt` (`imgsz=640`, `epochs=80`, `batch=32`, `device=[0,1]`, `amp=True`).
   - Exports `best.pt` and `best.onnx` to `/kaggle/working/export/`.

## 2. Local Inference Pipeline (`app/`)
```text
Frame (Video / Webcam / RTSP)
  │
  ▼
[preprocess.py] LAB-space CLAHE (L-channel, clipLimit=2.5, tileGridSize=8x8) [~2 ms]
  │
  ├──► [Model 1: yolo26s-seg + ByteTrack] ──► drivable_road mask + tracked obstacles
  │
  └──► [Model 2: yolo26n]                 ──► pothole bounding boxes
          │
          ▼
[ttc_engine.py] Ego-lane fallback + mask overlap + box-height growth TTC + pothole Y-zone
          │
          ▼
[alerts.py] Semi-transparent road mask + boxes/TTC + RED/YELLOW HUD + 1.5s-cooldown audio beep
```
