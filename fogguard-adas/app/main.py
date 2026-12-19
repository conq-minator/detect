import argparse
import base64
from collections import defaultdict
import os
from pathlib import Path
import sys
import tempfile
import time

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from pydantic import BaseModel
import requests
from ultralytics import YOLO

# Ensure project root is on sys.path when running `python app/main.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.alerts import AlertManager
from app.preprocess import FogPreprocessor
from app.ttc_engine import TTCEngine


def resolve_model_path(base_pt: Path, export_format: str) -> Path:
    if export_format == "pt":
        return base_pt
    if export_format == "onnx":
        onnx_path = base_pt.with_suffix(".onnx")
        if onnx_path.exists():
            return onnx_path
        model = YOLO(str(base_pt))
        return Path(model.export(format="onnx", simplify=True, imgsz=640))
    if export_format == "openvino":
        ov_dir = base_pt.with_name(f"{base_pt.stem}_openvino_model")
        if ov_dir.exists():
            return ov_dir
        model = YOLO(str(base_pt))
        return Path(model.export(format="openvino", imgsz=640))
    raise ValueError(f"Unsupported export format: {export_format}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="FogGuard ADAS — Real-Time Fog/Rain Hazard Warning"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Video file path, webcam index (0), or RTSP URL",
    )
    parser.add_argument(
        "--seg-model",
        type=str,
        default=str(PROJECT_ROOT / "models" / "iddaw_seg_best.pt"),
    )
    parser.add_argument(
        "--pothole-model",
        type=str,
        default=str(PROJECT_ROOT / "models" / "pothole_best.pt"),
    )
    parser.add_argument(
        "--export-format", choices=["pt", "onnx", "openvino"], default="pt"
    )
    parser.add_argument(
        "--no-clahe",
        action="store_true",
        help="Disable LAB-space CLAHE for benchmarking",
    )
    parser.add_argument(
        "--save-output", type=str, default=None, help="Optional output .mp4 path"
    )
    parser.add_argument(
        "--no-audio", action="store_true", help="Disable audio alerts"
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless without cv2.imshow",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames (0 = unlimited)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    seg_path = resolve_model_path(Path(args.seg_model), args.export_format)
    pot_path = resolve_model_path(Path(args.pothole_model), args.export_format)
    print(f"Loading segmentation model: {seg_path}")
    print(f"Loading pothole model:      {pot_path}")

    seg_model = YOLO(str(seg_path))
    pothole_model = YOLO(str(pot_path))

    preprocessor = FogPreprocessor(enabled=not args.no_clahe)
    engine = TTCEngine(seg_model=seg_model, pothole_model=pothole_model)
    alerts = AlertManager(enable_audio=not args.no_audio)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    writer = None
    if args.save_output:
        out_path = Path(args.save_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps_in, (w, h))

    frame_count = 0
    fps_ema = 0.0
    clahe_ms_total = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()

            enhanced, clahe_ms = preprocessor.process(frame)
            clahe_ms_total += clahe_ms
            assessment = engine.process_frame(enhanced, time.perf_counter())
            alerts.maybe_beep(assessment.overall_alert)

            dt = max(time.perf_counter() - t0, 1e-4)
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema == 0.0 else 0.9 * fps_ema + 0.1 * inst_fps

            hud = alerts.render_hud(
                enhanced,
                assessment,
                fps=fps_ema,
                clahe_ms=clahe_ms,
                clahe_enabled=preprocessor.enabled,
            )

            if writer is not None:
                writer.write(hud)

            if not args.no_display:
                cv2.imshow("FogGuard ADAS", hud)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_count += 1
            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    avg_clahe = clahe_ms_total / max(frame_count, 1)
    print(
        f"Processed {frame_count} frames | Avg FPS: {fps_ema:.2f} | Avg CLAHE:"
        f" {avg_clahe:.2f} ms"
    )


# =============================================================================
# FastAPI Web Backend (Real YOLOv8-Seg Inference)
# =============================================================================
app = FastAPI(title="FogVision ADAS API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Lock this down to your frontend domain after hackathon
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = PROJECT_ROOT / "models" / "iddaw_seg_best.pt"
_yolo_model = None


def get_yolo_model() -> YOLO:
    """Loads iddaw_seg_best.pt once and caches it in memory."""
    global _yolo_model
    if _yolo_model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
        _yolo_model = YOLO(str(MODEL_PATH))
    return _yolo_model


class UrlRequest(BaseModel):
    url: str
    preprocess_fog: bool = True
    enable_ttc: bool = True
    segment_road: bool = True


def encode_image_to_base64(frame_bgr: np.ndarray) -> str:
    """Encodes an OpenCV BGR frame as a base64 JPEG data URL for the frontend."""
    ok, buffer = cv2.imencode(
        ".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88]
    )
    if not ok:
        raise ValueError("Failed to encode output image")
    b64 = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def run_fogvision_inference(
    frame_bgr: np.ndarray,
    preprocess_fog: bool = True,
    enable_ttc: bool = True,
    segment_road: bool = True,
) -> dict:
    t0 = time.perf_counter()
    h, w = frame_bgr.shape[:2]

    # 1. Optional fog contrast enhancement (LAB-space CLAHE)
    processed = frame_bgr.copy()
    if preprocess_fog:
        lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        processed = cv2.cvtColor(
            cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR
        )

    # 2. Estimate relative visibility from frame contrast
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    contrast_score = float(np.std(gray))
    visibility_pct = int(np.clip((contrast_score / 75.0) * 100, 12, 95))
    severity_pct = 100 - visibility_pct

    if visibility_pct < 35:
        fog_severity = "Dense Fog"
        hazard_level = "High Risk — Reduced Stopping Distance"
    elif visibility_pct < 60:
        fog_severity = "Moderate Fog"
        hazard_level = "Elevated Risk — Drive Cautiously"
    elif visibility_pct < 80:
        fog_severity = "Light Fog"
        hazard_level = "Low Risk — Normal Awareness"
    else:
        fog_severity = "Clear"
        hazard_level = "Clear Visibility"

    # 3. Run REAL YOLO inference (slightly higher conf reduces clutter)
    model = get_yolo_model()
    result = model.predict(processed, conf=0.35, iou=0.5, verbose=False)[0]

    CLASS_COLORS = {
        "drivable_road": (248, 189, 56),        # Cyan/Blue (BGR)
        "four_wheeler_heavy": (252, 132, 192),  # Purple
        "person": (21, 204, 250),               # Yellow
        "roadside_obstacle": (113, 113, 248),   # Coral Red
        "two_wheeler": (60, 146, 251),          # Orange
        "animal": (184, 163, 148),              # Slate
    }

    annotated_frame = processed.copy()

    # Soft translucent segmentation mask for drivable_road (optional)
    if segment_road and result.masks is not None:
        mask_layer = annotated_frame.copy()
        for mask_xy, cls_t in zip(result.masks.xy, result.boxes.cls):
            if len(mask_xy) == 0:
                continue
            cls_name = result.names[int(cls_t)]
            if cls_name == "drivable_road":
                pts = np.int32([mask_xy])
                cv2.fillPoly(mask_layer, pts, (248, 189, 56))
        annotated_frame = cv2.addWeighted(mask_layer, 0.25, annotated_frame, 0.75, 0)

    # Clean thin bounding boxes + compact pill labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.38, min(0.55, w / 1600.0))
    thickness = 1

    if result.boxes is not None and len(result.boxes) > 0:
        for box, cls_t, conf_t in zip(
            result.boxes.xyxy, result.boxes.cls, result.boxes.conf
        ):
            cls_name = result.names[int(cls_t)]
            if cls_name == "drivable_road":
                continue  # Road is already shown as a clean mask
            conf_val = float(conf_t)
            x1, y1, x2, y2 = map(int, box.tolist())
            color = CLASS_COLORS.get(cls_name, (56, 189, 248))

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

            label = f"{cls_name.replace('_', ' ')} {int(conf_val * 100)}%"
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
            ly1 = max(y1 - th - 6, 0)
            cv2.rectangle(
                annotated_frame, (x1, ly1), (x1 + tw + 8, ly1 + th + 6), color, -1
            )
            cv2.putText(
                annotated_frame,
                label,
                (x1 + 4, ly1 + th + 2),
                font,
                font_scale,
                (11, 17, 32),
                thickness,
                cv2.LINE_AA,
            )

    # 4. Collect REAL object counts and average confidence per class
    scores_by_class = defaultdict(list)
    if result.boxes is not None and len(result.boxes) > 0:
        for cls_id_tensor, conf_tensor in zip(result.boxes.cls, result.boxes.conf):
            cls_name = result.names[int(cls_id_tensor)]
            scores_by_class[cls_name].append(float(conf_tensor))

    detections = [
        {
            "class": cls_name,
            "count": len(confs),
            "confidence": round(sum(confs) / len(confs), 2),
        }
        for cls_name, confs in scores_by_class.items()
    ]

    total_objects = sum(d["count"] for d in detections)
    inference_ms = int((time.perf_counter() - t0) * 1000)

    alert_triggered = (
        fog_severity in ("Dense Fog", "Moderate Fog")
        and enable_ttc
        and total_objects > 0
    )
    summary_classes = ", ".join(
        f"{d['count']} {d['class']}" for d in detections[:4]
    )

    return {
        "annotated_image": encode_image_to_base64(annotated_frame),
        "fog_severity": fog_severity,
        "severity_pct": severity_pct,
        "visibility_pct": visibility_pct,
        "visibility_range": (
            "Low visibility" if visibility_pct < 40 else "Moderate visibility"
        ),
        "hazard_level": hazard_level,
        "alert_triggered": alert_triggered,
        "alert_message": (
            f"COLLISION RISK ALERT: {total_objects} objects detected in {fog_severity}"
            if alert_triggered
            else ""
        ),
        "inference_ms": inference_ms,
        "resolution": f"{w} x {h}",
        "detections": detections,
        "analysis": (
            f"{fog_severity} detected ({visibility_pct}% relative visibility). "
            + (
                f"Found {summary_classes}."
                if detections
                else "No objects detected above 35% confidence."
            )
        ),
    }


@app.post("/predict/image")
async def predict_image(
    file: UploadFile = File(...),
    preprocess_fog: bool = Form(True),
    enable_ttc: bool = Form(True),
    segment_road: bool = Form(True),
):
    raw_bytes = await file.read()
    arr = np.frombuffer(raw_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    return run_fogvision_inference(
        frame, preprocess_fog, enable_ttc, segment_road
    )


@app.post("/predict/url")
def predict_url(payload: UrlRequest):
    try:
        resp = requests.get(payload.url, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(status_code=400, detail=f"Could not fetch URL: {exc}")

    arr = np.frombuffer(resp.content, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(
            status_code=400, detail="URL did not return a valid image"
        )

    return run_fogvision_inference(
        frame,
        preprocess_fog=payload.preprocess_fog,
        enable_ttc=payload.enable_ttc,
        segment_road=payload.segment_road,
    )


@app.post("/predict/video")
async def predict_video(
    file: UploadFile = File(...),
    preprocess_fog: bool = Form(True),
    enable_ttc: bool = Form(True),
    segment_road: bool = Form(True),
):
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    tmp_path = None
    cap = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise HTTPException(
                status_code=400, detail="Could not open uploaded video file"
            )

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        # Jump to a representative frame (25% into the video) for fast detection
        target_frame_idx = min(max(total_frames // 4, 0), total_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_idx)

        ok, frame = cap.read()
        if not ok or frame is None:
            # Fallback to the very first frame if seeking fails
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise HTTPException(
                status_code=400, detail="Could not read a frame from the video"
            )

        result = run_fogvision_inference(
            frame,
            preprocess_fog=preprocess_fog,
            enable_ttc=enable_ttc,
            segment_road=segment_road,
        )
        result["analysis"] = (
            f"[Video frame {target_frame_idx + 1}/{total_frames}] {result['analysis']}"
        )
        return result
    finally:
        if cap is not None:
            cap.release()
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.get("/health")
def health_check():
    return {"status": "ok", "model": MODEL_PATH.name}


if __name__ == "__main__":
    main()