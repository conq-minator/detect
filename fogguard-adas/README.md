# FogGuard ADAS

Real-time foggy and rainy driving hazard warning system for Indian roads.

## Overview
Instead of heavy neural dehazing, FogGuard ADAS combines:
1. **Fast OpenCV LAB-space CLAHE** contrast enhancement (~2 ms/frame).
2. **Dual Ultralytics YOLO26 Models**:
   - `yolo26s-seg`: Road + obstacle segmentation trained on **IDD-AW** (`nguyenit67/idd-aw-adverse-weather-drive-scenes-segmentation`) across 6 safety classes.
   - `yolo26n`: Pothole detection trained on **RDD2022 India Pothole** (`vidishbijalwan/rdd2022-india-pothole-d40`) with synthetic fog/rain augmentation (`Albumentations`).
3. **ByteTrack + TTC + Ego-Lane Logic**: Per-ID bounding-box growth Time-to-Collision (TTC), drivable-road mask overlap, and non-blocking visual HUD + audio alerts.

## Project Structure
```text
fogguard-adas/
├── README.md
├── PRD.md
├── ARCHITECTURE.md
├── MEMORY.md
├── requirements.txt
├── models/                       # Downloaded Kaggle weights (.pt / .onnx)
├── kaggle/
│   ├── 01_prep_iddaw/            # Phase 2: CPU data prep
│   ├── 02_train_iddaw_seg/       # Phase 3: GPU T4 x2 road/obstacle segmentation
│   └── 03_train_pothole/         # Phase 4: GPU T4 x2 fog pothole detection
└── app/
    ├── preprocess.py             # LAB-space CLAHE fog contrast boost
    ├── ttc_engine.py             # ByteTrack ID history, TTC, road-mask overlap
    ├── alerts.py                 # Cooldown-guarded audio alarm + HUD overlay
    └── main.py                   # CLI app (--source, --export-format, --save-output)
```

## Setup
1. Install local dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. Configure Kaggle CLI credentials (`~/.kaggle/kaggle.json` or `KAGGLE_API_TOKEN`) and verify phone on Kaggle for GPU/internet kernels.
3. Run inference locally once trained weights are downloaded into `models/`:
   ```powershell
   python app/main.py --source 0
   ```
