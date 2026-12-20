# Architecture — FogVision ADAS

## 1. Kaggle Training Pipeline (`kaggle/`)
All preprocessing and training run headlessly on Kaggle via the Kaggle CLI:
1. **`01_prep_iddaw/` (CPU):** Parses IDD-AW JSON polygons (`3,905` matched pairs: `3,430` train / `475` val), resizes to `640×640`, maps to 6 safety classes.
2. **`02_train_iddaw_seg/` (GPU T4 x2, 60 epochs):** Trains `yolo26s-seg.pt` on IDD-AW → exports `iddaw_seg_best.pt` (`22.27 MB`) & `.onnx` (`39.85 MB`).
3. **`03_train_pothole/` (GPU T4 x2, 80 epochs):** Converts RDD2022 India annotations + `Albumentations` fog/rain, trains `yolo26n.pt` → exports `pothole_best.pt` (`5.20 MB`) & `.onnx` (`9.40 MB`).
4. **`04_train_fog_v2/` (GPU T4 x2, 50 epochs):** Combines **DAWN** + **IDD-AW** (capped `roadside_obstacle` + 50% `RandomFog`), trains `yolo26s.pt` with `cos_lr=True` → exports `fog_det_v2_best.pt` (`19.38 MB`) & `.onnx` (`36.39 MB`).

## 2. Inference Pipeline (Local FastAPI & Browser WASM)
- **Backend (`app/api.py` + `app/onnx_infer.py`):**
  - Pure `onnxruntime` + `opencv-python-headless` (no PyTorch dependency; **`352.6 MB` peak RSS**).
  - Merges v1 (`drivable_road` mask, `two_wheeler`, `roadside_obstacle`, `person`, `animal`) + v2 (`four_wheeler_heavy` + merged hazards) + `pothole_best` via class-aware NMS.
  - `TrajectoryTracker` computes `dh/dt` (TTC), `dcx/dt` (pass-by vs. collision), and `safety_score` (`0–100`).
  - Exposes `Mangum(app)` handler (`app.api.handler`) for AWS Lambda / **AWS SAM CLI** (`template.yaml`).
- **Frontend (`frontend/`):**
  - Connects to FastAPI when available; automatically falls back to **`browser_infer.js` (`onnxruntime-web` WASM)** on static hosting (Hugging Face Static Space).
  - Includes `robots.txt`, `llms.txt`, JSON-LD (`SoftwareApplication`), and `#about` section for human and AI-agent readability.
