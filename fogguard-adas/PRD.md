# Product Requirements Document (PRD) — FogGuard ADAS

## 1. Problem Statement
Low-visibility driving in fog, mist, and heavy rain on Indian roads creates severe collision and road-hazard risks (unlit vehicles, pedestrians, animals, roadside obstacles, and water-filled or obscured potholes). Heavy neural dehazing models add unacceptable latency on edge/laptop hardware.

## 2. Solution
**FogGuard ADAS** is a lightweight, real-time Advanced Driver Assistance System that enhances contrast in ~2 ms/frame using LAB-space CLAHE and runs two specialized YOLO26 models in parallel with ByteTrack tracking, Time-to-Collision (TTC) estimation, and drivable-road overlap logic to issue immediate visual and audio warnings.

## 3. Target Classes & Models
### Model 1: Road & Obstacle Segmentation (`yolo26s-seg`)
- Dataset: IDD-AW (`nguyenit67/idd-aw-adverse-weather-drive-scenes-segmentation`)
- 6 Safety-Critical Classes:
  - `0: drivable_road`
  - `1: person`
  - `2: animal`
  - `3: two_wheeler`
  - `4: four_wheeler_heavy`
  - `5: roadside_obstacle`

### Model 2: Fog-Robust Pothole Detector (`yolo26n`)
- Dataset: RDD2022 India Pothole (`vidishbijalwan/rdd2022-india-pothole-d40`)
- Augmentations: `Albumentations` `RandomFog`, `RandomRain`, `RandomBrightnessContrast`
- 1 Class: `0: pothole`

## 4. Alerting Requirements
- **RED (`BRAKE NOW`)**: Hazard overlaps `drivable_road` (or calibrated ego-lane trapezoid fallback) AND (`TTC < 2.5s` OR pothole in lower 35% of frame).
- **YELLOW (`CAUTION`)**: Hazard overlaps `drivable_road` / ego-lane AND (`2.5s <= TTC < 5.0s` OR pothole in middle zone).
- **Audio**: Non-blocking beep with 1.5s cooldown to prevent alert fatigue.
- **CLI**: Support video files, live webcam (`--source 0`), RTSP streams, `--no-clahe` benchmark toggle, `--export-format` (`pt`/`onnx`/`openvino`), and `--save-output`.
