# FogGuard ADAS — Project Memory

## Status
- **Current Phase:** All Phases (1–6) Complete
- **Kaggle Username:** `soumikbhuniya`

## Completed
- **Phase 1:** Scaffolded `fogguard-adas/` repository, created `.venv/`, installed dependencies (`kaggle 2.2.5`, `ultralytics 8.4.249`, `torch 2.16.0`, `opencv-python 5.1.0.95`, `albumentations 2.0.8`, `onnxruntime 1.32.0`, `onnx 1.24.0`, `lap 0.5.14`, `six 1.17.0`), and configured Kaggle CLI auth (`~/.kaggle/access_token`).
- **Phase 2:** `soumikbhuniya/fogguard-01-prep-iddaw` v3 (CPU, ~11.5 min) — matched `3905/3905` IDD-AW RGB-to-JSON pairs 1-to-1 (`train=3430`, `val=475`, `skipped_empty=0`).
- **Phase 3:** `soumikbhuniya/fogguard-02-train-iddaw-seg` (GPU T4 x2, 60 epochs, ~101 min) — exported `models/iddaw_seg_best.pt` (22.27 MB), `models/iddaw_seg_best.onnx` (39.85 MB), `models/iddaw_seg_results.csv`.
  - Validation (`475` imgs, `18,631` instances): Box mAP50 `0.476` (P `0.674`, R `0.431`), Mask mAP50 `0.359` (P `0.579`, R `0.351`).
  - Best classes: `drivable_road` (Box mAP50 `0.778`, Mask mAP50 `0.523`), `four_wheeler_heavy` (Box mAP50 `0.653`, Mask mAP50 `0.568`), `two_wheeler` (Box mAP50 `0.545`), `person` (Box mAP50 `0.481`). Weakest: `animal` (Box mAP50 `0.0346`, only `24` val images / `553` train instances).
- **Phase 4:** `soumikbhuniya/fogguard-03-train-pothole` (GPU T4 x2, 80 epochs, ~35 min) — exported `models/pothole_best.pt` (5.46 MB), `models/pothole_best.onnx` (9.85 MB), `models/pothole_results.csv`.
  - Validation (`229` imgs, `690` instances): Box P `0.514`, R `0.510`, mAP50 `0.496`, mAP50-95 `0.190`.
- **Phase 5 & 6:** Built `app/` (`preprocess.py`, `ttc_engine.py`, `alerts.py`, `main.py`) and validated locally:
  - 60-frame `1920×1080` foggy dashcam benchmark (CPU): `.pt + CLAHE` = `3.16 FPS` (CLAHE `29.42 ms` on 1080p), `.pt + --no-clahe` = `2.93 FPS`, `.onnx + CLAHE` = `1.32 FPS`.
  - Tested on external Wikimedia Commons pothole & foggy road images; updated `ttc_engine.py` to resize inputs to `640×640` to match training aspect ratio.
