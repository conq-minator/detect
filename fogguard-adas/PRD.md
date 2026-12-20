# Product Requirements Document (PRD) — FogVision ADAS

## 1. Problem Statement
Low-visibility driving in winter fog, mist, and heavy rain on Indian highways causes tens of thousands of crashes annually (MoRTH: `37,513` fog/mist accidents and `17,015` deaths in 2025; `33,955` accidents and `15,115` deaths in 2024). Heavy neural dehazing models add unacceptable latency on edge/laptop hardware.

## 2. Solution
**FogVision ADAS** combines fast LAB-space CLAHE (~2 ms at 640×640) with a lightweight 3-model YOLO26 ONNX ensemble, multi-frame trajectory tracking, closing-speed TTC, and Green/Yellow/Red crash-risk alerts.

## 3. Models & Datasets
1. **v1 Road & Obstacle Segmentation (`iddaw_seg_best` — `yolo26s-seg`, `10.37M` params):**
   - Dataset: **IDD-AW** (`nguyenit67/idd-aw-adverse-weather-drive-scenes-segmentation`)
   - Role: `drivable_road` segmentation mask + Indian `two_wheeler` / `roadside_obstacle` / `person` / `animal`.
2. **v2 Dense-Fog Hazard Detector (`fog_det_v2_best` — `yolo26s`, `9.95M` params):**
   - Datasets: **DAWN** (`cornelioac/dawn-machinelearning`) + **IDD-AW** (capped obstacles + 50% `RandomFog`).
   - Role: High-recall vehicle (`four_wheeler_heavy`), `person`, `two_wheeler`, and `animal` detection in dense fog.
3. **Fog Pothole Detector (`pothole_best` — `yolo26n`, `2.39M` params):**
   - Dataset: **RDD2022 India Pothole** (`vidishbijalwan/rdd2022-india-pothole-d40`) + `RandomFog`/`RandomRain`.
   - Role: `pothole` detection.

## 4. Risk Scoring & Alerting Requirements
- **GREEN (`SAFE` / `PASSING`):** Off-lane, distant, or laterally diverging objects that will pass by without entering the ego lane.
- **YELLOW (`CAUTION`):** Mid-range hazards in the ego path (`TTC < 4.5s` or mid-frame proximity).
- **RED (`BRAKE` / `HIT RISK`):** Close or fast-approaching hazards inside the center ego lane (`TTC < 2.2s` or close-range `y2_norm` + `bh_norm` threshold).
- **Safety Score (`0–100`):** Combines visibility penalty with weighted Red/Yellow threats.
- **Interfaces:** Web dashboard (Image, Live Video, URL/S3, Live Camera) + CLI (`--source`, `--save-output`, `--no-clahe`, `--export-format`) + `llms.txt` / `robots.txt` / JSON-LD for AI agents.
