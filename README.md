<div align="center">

# FogVision ADAS (FogGuard ADAS)

### See Through Winter Fog. Act in Milliseconds.

A real-time foggy and adverse-weather driving hazard warning system for Indian roads that pairs ~2 ms OpenCV LAB-space CLAHE contrast enhancement with a 3-model YOLO26 ONNX ensemble (`352.6 MB` peak RSS) to segment drivable roads (`77.8%` reliable), detect vehicles, two-wheelers, pedestrians, and potholes, and trigger closing-speed Green / Yellow / Red collision alerts.

### 🔗 **Live demo →** https://conq-minator.github.io/detect/

🎥 **Video demo →** https://youtu.be/O4SYTcAtMqY?si=uOkeqy_ht62YzJzN  
🤗 **Hugging Face (ONNX Host) →** https://huggingface.co/spaces/antimony-sb/fogvision-adas · [Direct Mirror](https://antimony-sb-fogvision-adas.static.hf.space)

![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-352.6_MB_RSS-005CED?style=flat&logo=onnx&logoColor=white)
![YOLO26](https://img.shields.io/badge/YOLO26-Seg_+_Fog_+_Pothole-111827?style=flat&logo=ultralytics&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-LAB--CLAHE_~2ms-5C3EE8?style=flat&logo=opencv&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Python-009688?style=flat&logo=fastapi&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-GPU_T4_x2-20BEFF?style=flat&logo=kaggle&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-SAM_CLI_+_Amplify-FF9900?style=flat&logo=amazonaws&logoColor=white)
![GitHub Pages](https://img.shields.io/badge/GitHub_Pages-Live_Frontend-181717?style=flat&logo=github&logoColor=white)

</div>

> **Quick test (10 seconds):** open [**conq-minator.github.io/detect**](https://conq-minator.github.io/detect/), drag & drop a foggy road image (or click **Start Live Camera**), and click **Run FogVision Detection** to see drivable-road segmentation, TTC hazard alerts, and your 0–100 Safety Score.

---

## 1. The Problem: India's Winter Fog Road Safety Crisis

Every winter across Northern India—especially along high-speed corridors in Uttar Pradesh, Haryana, Punjab, Delhi-NCR, and Bihar—dense fog and smog drop visibility to near zero, turning unlit vehicles, two-wheelers, pedestrians, and potholes into invisible hazards.

### Official Road Accident Statistics (MoRTH — *Road Accidents in India*)
- **2025:** **37,513** road accidents occurred under foggy/misty weather conditions, causing **17,015 fatalities** — reported via [The Indian Express](https://indianexpress.com/article/explained/21-deaths-every-hour-why-india-deaths-happen-on-clear-roads-11004803/).
- **2024:** **33,955** accidents under foggy/misty conditions, resulting in **15,115 deaths** and **29,827 injuries** *(MoRTH / Medanta Road Safety)*.
- **2023:** Crashes in foggy/misty weather claimed **14,617 lives** nationwide (~8.5% of all road fatalities in India).

### Recent Real-World Incidents in Indian News
- **December 16, 2025 — Yamuna Expressway Pile-Up (Mathura, Uttar Pradesh):** Near-zero visibility in dense winter fog triggered a chain-reaction collision involving **15–19 vehicles** (including ~8 passenger buses and multiple cars) near Milestone 127, killing **13–17 people** and injuring **60–100+** — reported by [The Hindu](https://www.thehindu.com/news/national/uttar-pradesh/mathura-accident-bus-fire-yamuna-expressway-up-deaths/article70401560.ece) and [The Indian Express](https://indianexpress.com/article/cities/lucknow/four-killed-25-injured-in-massive-pile-up-on-yamuna-expressway-due-to-dense-fog-10422833/).

---

## 2. Our Solution

Heavy neural dehazing networks are too slow for affordable dashcams and edge laptops. **FogVision ADAS** solves low-visibility driving with a lightweight, real-time pipeline:

1. **Fast LAB-Space CLAHE Contrast Enhancement (~2 ms at 640×640):** Enhances L-channel local contrast in fog, mist, and rain without neural dehazing overhead.
2. **Three-Model Lightweight ONNX Ensemble:**
   - **v1 Road Segmentation (`iddaw_seg_best.onnx`):** Segments `drivable_road` and detects Indian `two_wheeler`, `person`, `animal`, and `roadside_obstacle`.
   - **v2 Dense-Fog Hazard Detector (`fog_det_v2_best.onnx`):** Fine-tuned on **DAWN + Foggy IDD-AW** for high-recall vehicle/person detection inside dense fog.
   - **Fog Pothole Detector (`pothole_best.onnx`):** Detects water-filled and obscured potholes in low visibility.
3. **Trajectory, Closing-Speed TTC & Green/Yellow/Red Safety Scoring:**
   - Tracks bounding-box height growth (`dh/dt`) for **Time-to-Collision (TTC)** and lateral velocity (`dcx/dt`) to distinguish **passing vehicles (`GREEN [PASSING]`)** from **imminent collision threats (`RED [BRAKE]` / `[HIT RISK]`)** and **mid-range hazards (`YELLOW [CAUTION]`)**.
   - Outputs a live **Safety Score (`0–100`)** and instant non-blocking audio/visual HUD warnings.
4. **Live Dashcam & Web Demo:** Attaches directly to a live webcam/dashcam feed, processes uploaded MP4/WebM clips frame-by-frame, or runs completely client-side in-browser via `onnxruntime-web` (WebAssembly).

---

## 3. Architecture

```mermaid
flowchart TD
    subgraph IN["1. Input & Hosting (GitHub Pages / FastAPI)"]
        SRC["Dashcam / Live Camera / MP4 / Image / URL"]
        CLAHE["LAB-Space CLAHE (~2 ms @ 640x640)\nL-channel contrast boost + Visibility %"]
        SRC --> CLAHE
    end

    subgraph ONNX["2. Triple-ONNX Ensemble (Hugging Face CDN / Local — 352.6 MB RSS)"]
        M1["v1: iddaw_seg_best.onnx\n(yolo26s-seg · 39.85 MB)\ndrivable_road mask (77.8%) + two_wheeler + obstacle"]
        M2["v2: fog_det_v2_best.onnx\n(yolo26s · 36.39 MB)\nDense-fog vehicles, persons, animals"]
        M3["Pothole: pothole_best.onnx\n(yolo26n · 9.40 MB)\nFog & rain-obscured potholes"]
    end

    subgraph TTC["3. Trajectory & Collision Risk Engine"]
        NMS["Class-Aware NMS + TrajectoryTracker"]
        DT["Closing Speed (dh/dt)\nTime-to-Collision (TTC)"]
        LAT["Lateral Velocity (dcx/dt)\nCollision Path vs. Passing By"]
        LANE["Road-Mask / Ego-Lane Overlap\nActive Driving Corridor Filter"]
        NMS --> DT
        NMS --> LAT
        NMS --> LANE
    end

    subgraph OUT["4. Real-Time Driver Alerts & HUD"]
        GREEN["GREEN [SAFE / PASSING]\nDistant or cross-lane traffic"]
        YELLOW["YELLOW [CAUTION]\nMid-range hazard in path"]
        RED["RED [BRAKE NOW]\nImminent crash risk + Audio Beep + Safety Score (0-100)"]
    end

    CLAHE --> M1
    CLAHE --> M2
    CLAHE --> M3
    M1 --> NMS
    M2 --> NMS
    M3 --> NMS
    DT --> OUT
    LAT --> OUT
    LANE --> OUT

    style GREEN fill:#dcfce7,stroke:#16a34a,color:#14532d
    style YELLOW fill:#fef9c3,stroke:#ca8a04,color:#713f12
    style RED fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    style CLAHE fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
```

---

## 4. Datasets, Kaggle Training & Model Weights

All models were trained headlessly on **Kaggle (`GPU T4 x2`, AMP enabled)** via the official Kaggle CLI (`fogguard-adas/kaggle/`):

| Model | Architecture | Params | Weight Size (`.pt` / `.onnx`) | Training Datasets | Key Val Metrics |
| --- | --- | --- | --- | --- | --- |
| **v1 Road Seg** (`iddaw_seg_best`) | `yolo26s-seg` | `10,367,662` (`34.3 GFLOPs`) | `22.27 MB` / `39.85 MB` | **IDD-AW** (`nguyenit67/idd-aw-adverse-weather-drive-scenes-segmentation`, `3,430` train / `475` val) | `drivable_road` Box mAP50 `0.778`, `two_wheeler` `0.545`, Overall Box mAP50 `0.476` |
| **v2 Fog Hazard** (`fog_det_v2_best`) | `yolo26s` | `9,951,734` | `19.38 MB` / `36.39 MB` | **DAWN** (`cornelioac/dawn-machinelearning`) + **IDD-AW** (capped obstacles + 50% `RandomFog`) | Box P `0.682`, R `0.438`, mAP50 `0.493`, mAP50-95 `0.285` |
| **Fog Pothole** (`pothole_best`) | `yolo26n` | `2,389,735` (`5.4 GFLOPs`) | `5.20 MB` / `9.40 MB` | **RDD2022 India** (`vidishbijalwan/rdd2022-india-pothole-d40`) + `RandomFog`/`RandomRain` (`2,602` train / `229` val) | Box P `0.514`, R `0.510`, mAP50 `0.496` |

### Drivable-Road Reliability & Ultra-Lightweight (<400 MB) Real-World Edge Footprint
- **Fast, Lightweight & Accurate for Real-World Use:** Heavy neural dehazers require expensive GPUs, whereas FogVision ADAS combines ~2 ms LAB-CLAHE enhancement with three compact ONNX models in **under 400 MB RAM (`352.6 MB` peak RSS)**—making it practical for everyday Indian dashcams, low-cost laptops, `512 MB` cloud containers, and direct in-browser execution (`onnxruntime-web`).
- **77.8% Drivable-Road Reliability:** `iddaw_seg_best` achieves **`77.8%` (`0.778` Box mAP@50)** reliability on `drivable_road`, enabling accurate ego-lane isolation even in degraded visibility while detecting vehicles, two-wheelers, pedestrians, obstacles, and potholes ahead.
- **No PyTorch Required in Production:** `fogguard-adas/app/api.py` + `onnx_infer.py` run purely on `onnxruntime` + `opencv-python-headless` + `FastAPI` (`27.0 MB` baseline → `192.5 MB` after model load → `352.6 MB` during inference).

---

## 5. Future Scope & Continuous Training

1. **Expanded Continuous Model Training:** Future releases will train on larger multi-city Indian winter fog, night-headlight glare, and monsoon dashcam datasets—especially boosting recall for pedestrians, two-wheelers, stray animals, and water-filled potholes.
2. **Embedded NPU & Dashcam Quantization:** INT8 quantization (TensorRT / ONNX Runtime) targeting >30 FPS on low-cost edge dashcam hardware (Jetson Nano, Raspberry Pi + AI HAT, and in-cabin Android units).
3. **V2X Highway Fog Corridor Alerts:** Sharing anonymized, verified fog-density and pothole GPS alerts across approaching vehicles on fog-prone expressways (Yamuna Expressway, Eastern Peripheral, Delhi–Meerut).
4. **Temporal Multi-Frame Fusion & Voice Alerts:** Cross-frame optical-flow stabilization and localized Hindi/English voice warnings for near-zero-visibility driving.

---

## 5. AWS Tooling & Deployment

- **AWS SAM CLI (`fogguard-adas/template.yaml`) + Mangum (`app.api.handler`):** Defines the serverless `FogVisionApiFunction` (`HttpApi`) for local AWS serverless execution (`sam local start-api`) with zero AWS account required, and ready for AWS Lambda container deployment.
- **AWS CodeBuild (`fogguard-adas/buildspec.yml`) & AWS Amplify (`amplify.yml`):** Automated container build and static frontend hosting specifications included in the repository.
- **GitHub Pages + Hugging Face Split Architecture (Free Tier):** Deployed on **GitHub Pages** (`https://conq-minator.github.io/detect/`) via GitHub Actions (`.github/workflows/deploy-pages.yml`) and connected directly to **Hugging Face Spaces** (`https://huggingface.co/spaces/antimony-sb/fogvision-adas`), which hosts the three `.onnx` models (`iddaw_seg_best.onnx`, `fog_det_v2_best.onnx`, `pothole_best.onnx`) over CORS. The GitHub Pages frontend automatically preloads the Hugging Face ONNX models on page load via `onnxruntime-web` (WebAssembly) so predictions run immediately on upload without any Hugging Face iframe wrapper, keeping the site readable by both humans and AI agents (`/robots.txt`, `/llms.txt`, and JSON-LD schema).

---

## 6. Quick Start (Local)

```powershell
cd fogguard-adas
pip install -r requirements.txt
uvicorn app.api:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** for the web dashboard + Live Camera, or run the CLI ADAS pipeline directly:
```powershell
python app/main.py --source 0
```

See [`fogguard-adas/PRD.md`](fogguard-adas/PRD.md) and [`fogguard-adas/ARCHITECTURE.md`](fogguard-adas/ARCHITECTURE.md) for full product and technical specifications.
