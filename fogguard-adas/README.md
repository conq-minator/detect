# FogVision ADAS (FogGuard ADAS)

Real-time foggy and rainy driving hazard warning system for Indian roads.

**Live Demo:** https://antimony-sb-fogvision-adas.static.hf.space  
**Root Documentation:** [`../README.md`](../README.md)

## Structure
```text
fogguard-adas/
├── PRD.md                   # Product requirements & alerting spec
├── ARCHITECTURE.md          # Kaggle training + ONNX inference + AWS SAM architecture
├── MEMORY.md                # Training & benchmark log
├── requirements.txt         # Full local dependencies (CLI + FastAPI + Ultralytics)
├── requirements-lambda.txt  # Lightweight PyTorch-free ONNX dependencies
├── template.yaml            # AWS SAM serverless template (sam local start-api)
├── Dockerfile               # Container build for FastAPI + ONNX + frontend
├── models/                  # v1 (iddaw_seg_best), v2 (fog_det_v2_best), pothole_best (.pt/.onnx)
├── kaggle/                  # Headless Kaggle CPU/GPU training scripts (01..04)
├── app/
│   ├── api.py               # FastAPI + Mangum AWS Lambda ASGI backend + TrajectoryTracker
│   ├── onnx_infer.py        # Pure-ONNX ensemble (v1 road seg + v2 fog det + pothole det)
│   ├── preprocess.py        # LAB-space CLAHE contrast boost
│   ├── ttc_engine.py        # CLI ByteTrack TTC + road-mask overlap
│   ├── alerts.py            # CLI HUD renderer + cooldown audio alerts
│   └── main.py              # CLI entrypoint + FastAPI re-export
└── frontend/
    ├── index.html           # Dashboard + About section + JSON-LD schema
    ├── app.js               # Upload, live video playback, URL fetch, Live Camera
    ├── browser_infer.js     # In-browser onnxruntime-web WASM inference + TrajectoryTracker
    ├── robots.txt           # Crawler & AI agent access policy
    └── llms.txt             # Machine-readable AI agent documentation
```

## Run Locally
```powershell
pip install -r requirements.txt
uvicorn app.api:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000`, or run the CLI app on a webcam/video:
```powershell
python app/main.py --source 0
```
