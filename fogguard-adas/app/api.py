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
from fastapi.staticfiles import StaticFiles
from mangum import Mangum
import numpy as np
from pydantic import BaseModel
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.onnx_infer import DualOnnxEngine

SEG_ONNX_PATH = Path(os.getenv("SEG_MODEL_PATH", PROJECT_ROOT / "models" / "iddaw_seg_best.onnx"))
V2_DET_ONNX_PATH = Path(os.getenv("V2_DET_MODEL_PATH", PROJECT_ROOT / "models" / "fog_det_v2_best.onnx"))
POTHOLE_ONNX_PATH = Path(os.getenv("POTHOLE_MODEL_PATH", PROJECT_ROOT / "models" / "pothole_best.onnx"))

_engine: DualOnnxEngine | None = None

RISK_COLORS = {
    "GREEN": (80, 220, 100),   # Safe / distant / off-lane
    "YELLOW": (0, 215, 255),   # Caution / mid-range in path
    "RED": (60, 60, 255),      # Imminent collision / brake now
}
ROAD_MASK_COLOR = (248, 189, 56)


def build_ego_lane_mask(height: int, width: int) -> np.ndarray:
    """Calibrated center ego-lane trapezoid matching forward dashcam perspective."""
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = np.array(
        [
            [int(width * 0.24), height],
            [int(width * 0.76), height],
            [int(width * 0.57), int(height * 0.50)],
            [int(width * 0.43), int(height * 0.50)],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [pts], 1)
    return mask


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(1, a[2] - a[0]) * max(1, a[3] - a[1])
    area_b = max(1, b[2] - b[0]) * max(1, b[3] - b[1])
    return inter / max(float(area_a + area_b - inter), 1e-6)


class TrajectoryTracker:
    """Estimates closing speed (TTC), lateral pass-by vs collision trajectory, and safety score."""

    def __init__(self):
        self.prev_tracks: list[dict] = []
        self.last_ts: float = 0.0
        self.next_id: int = 1

    def update(self, detections: list, frame_w: int, frame_h: int, now_ts: float) -> dict[int, dict]:
        dt = now_ts - self.last_ts
        if dt <= 0.02 or dt > 2.5:
            self.prev_tracks = []
            dt = 0.0
        self.last_ts = now_ts

        used_prev: set[int] = set()
        new_tracks: list[dict] = []
        motion_by_idx: dict[int, dict] = {}

        for idx, det in enumerate(detections):
            if det.label == "drivable_road":
                continue
            x1, y1, x2, y2 = det.box_xyxy
            cx_norm = (x1 + x2) / (2.0 * max(float(frame_w), 1.0))
            bh_norm = (y2 - y1) / max(float(frame_h), 1.0)

            best_match = None
            best_iou = 0.25
            if dt > 0.0:
                for p_idx, pt in enumerate(self.prev_tracks):
                    if p_idx in used_prev or pt["label"] != det.label:
                        continue
                    iou = _box_iou(det.box_xyxy, pt["box"])
                    if iou > best_iou:
                        best_iou = iou
                        best_match = (p_idx, pt)

            if best_match is not None:
                p_idx, pt = best_match
                used_prev.add(p_idx)
                tid = pt["id"]
                dh_dt = (bh_norm - pt["bh_norm"]) / dt
                dcx_dt = (cx_norm - pt["cx_norm"]) / dt
                ema_dh = 0.55 * dh_dt + 0.45 * pt["ema_dh"]
                ema_dcx = 0.55 * dcx_dt + 0.45 * pt["ema_dcx"]
            else:
                tid = self.next_id
                self.next_id += 1
                ema_dh = 0.0
                ema_dcx = 0.0

            ttc = None
            if ema_dh > 0.015:
                ttc = min(max(bh_norm / ema_dh, 0.2), 15.0)

            horizon = min(ttc if ttc is not None else 1.2, 1.2)
            cx_pred = cx_norm + ema_dcx * horizon
            is_passing = (
                abs(cx_pred - 0.5) > abs(cx_norm - 0.5) + 0.04
                and abs(cx_pred - 0.5) > 0.24
            )

            track_rec = {
                "id": tid,
                "label": det.label,
                "box": det.box_xyxy,
                "cx_norm": cx_norm,
                "bh_norm": bh_norm,
                "ema_dh": ema_dh,
                "ema_dcx": ema_dcx,
            }
            new_tracks.append(track_rec)
            motion_by_idx[idx] = {
                "tid": tid,
                "ttc": ttc,
                "cx_pred": cx_pred,
                "is_passing": is_passing,
                "approaching": ema_dh > 0.015,
            }

        self.prev_tracks = new_tracks
        return motion_by_idx


_tracker = TrajectoryTracker()


def assess_object_risk(
    label: str,
    box_xyxy: tuple[int, int, int, int],
    road_mask: np.ndarray,
    ego_mask: np.ndarray,
    frame_h: int,
    frame_w: int,
    motion: dict | None = None,
) -> tuple[str, str]:
    """Return (risk_level: GREEN|YELLOW|RED, motion_tag: HIT_RISK|PASSING|CAUTION|SAFE)."""
    x1, y1, x2, y2 = box_xyxy
    cx = (x1 + x2) / 2.0
    cx_norm = cx / max(float(frame_w), 1.0)
    y2_norm = y2 / max(float(frame_h), 1.0)
    bh_norm = (y2 - y1) / max(float(frame_h), 1.0)

    foot_y1 = max(y1, int(y2 - 0.35 * (y2 - y1)))
    ego_roi = ego_mask[foot_y1:y2, x1:x2]
    road_roi = road_mask[foot_y1:y2, x1:x2]
    in_ego_lane = (ego_roi.size > 0 and float(ego_roi.mean()) >= 0.25)
    on_road = (road_roi.size > 0 and float(road_roi.mean()) >= 0.20)
    in_center = 0.26 <= cx_norm <= 0.74
    in_path = (in_ego_lane or on_road) and in_center

    ttc = motion.get("ttc") if motion else None
    is_passing = motion.get("is_passing", False) if motion else False
    cx_pred = motion.get("cx_pred", cx_norm) if motion else cx_norm
    pred_in_center = 0.28 <= cx_pred <= 0.72

    if is_passing and bh_norm < 0.36:
        return "GREEN", "PASSING"

    if label == "pothole":
        if in_path and y2_norm >= 0.78:
            return "RED", "BRAKE"
        if in_path and y2_norm >= 0.60:
            return "YELLOW", "CAUTION"
        return "GREEN", "SAFE"

    if label in ("person", "animal", "two_wheeler", "four_wheeler_heavy"):
        if pred_in_center and ttc is not None and ttc < 2.2 and bh_norm >= 0.12:
            return "RED", f"TTC {ttc:.1f}s"
        if in_path and ((y2_norm >= 0.80 and bh_norm >= 0.22) or bh_norm >= 0.34):
            return "RED", "BRAKE"
        if pred_in_center and ttc is not None and ttc < 4.5 and bh_norm >= 0.08:
            return "YELLOW", f"TTC {ttc:.1f}s"
        if in_path and ((y2_norm >= 0.70 and bh_norm >= 0.11) or bh_norm >= 0.18):
            return "YELLOW", "CAUTION"
        return "GREEN", "SAFE"

    # Roadside obstacles (poles, signs, barriers): threat only if directly in crash path
    strict_center = 0.34 <= cx_norm <= 0.66
    if in_ego_lane and strict_center and ((ttc is not None and ttc < 2.5) or (y2_norm >= 0.82 and bh_norm >= 0.32)):
        return "RED", "HIT RISK"
    if in_ego_lane and strict_center and y2_norm >= 0.72 and bh_norm >= 0.18:
        return "YELLOW", "CAUTION"
    return "GREEN", "SAFE"


def get_engine() -> DualOnnxEngine:
    global _engine
    if _engine is None:
        _engine = DualOnnxEngine(
            seg_onnx_path=SEG_ONNX_PATH,
            pothole_onnx_path=POTHOLE_ONNX_PATH if POTHOLE_ONNX_PATH.exists() else None,
            v2_det_onnx_path=V2_DET_ONNX_PATH if V2_DET_ONNX_PATH.exists() else None,
        )
    return _engine


app = FastAPI(title="FogVision ADAS API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class UrlRequest(BaseModel):
    url: str
    preprocess_fog: bool = True
    enable_ttc: bool = True
    segment_road: bool = True


def encode_image_to_base64(frame_bgr: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise ValueError("Failed to encode output image")
    b64 = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def run_fogvision_inference(
    frame_bgr: np.ndarray,
    preprocess_fog: bool = True,
    enable_ttc: bool = True,
    segment_road: bool = True,
    conf_thresh: float = 0.35,
    show_obstacles: bool = True,
    show_pedestrians: bool = True,
    show_potholes: bool = True,
) -> dict:
    t0 = time.perf_counter()
    h, w = frame_bgr.shape[:2]

    # 1. Fast LAB-space CLAHE fog contrast boost
    processed = frame_bgr.copy()
    if preprocess_fog:
        lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        processed = cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    # 2. Relative visibility from frame contrast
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

    # 3. Dual ONNX inference (road/obstacle segmentation + pothole detection)
    conf_val = float(max(0.15, min(0.85, conf_thresh)))
    engine = get_engine()
    res = engine.predict(
        processed,
        conf_seg=conf_val,
        conf_pothole=conf_val,
        iou_thresh=0.50,
        build_road_mask=segment_road,
    )

    annotated_frame = processed.copy()
    ego_mask = build_ego_lane_mask(h, w)
    effective_road = (
        res.road_mask
        if (res.road_mask is not None and float((res.road_mask > 0).mean()) >= 0.01)
        else ego_mask
    )

    if segment_road and res.road_mask is not None and np.any(res.road_mask > 0):
        mask_layer = annotated_frame.copy()
        mask_layer[res.road_mask > 0] = ROAD_MASK_COLOR
        annotated_frame = cv2.addWeighted(mask_layer, 0.22, annotated_frame, 0.78, 0)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.38, min(0.55, w / 1600.0))
    thickness = 1

    scores_by_class: dict[str, list[float]] = defaultdict(list)
    risk_counts = {"RED": 0, "YELLOW": 0, "GREEN": 0}
    red_labels: list[str] = []
    yellow_labels: list[str] = []
    hazard_items: list[dict] = []

    motion_map = _tracker.update(res.detections, w, h, time.monotonic()) if enable_ttc else {}

    for idx, det in enumerate(res.detections):
        if det.label == "drivable_road":
            scores_by_class[det.label].append(det.conf)
            continue
        if det.label == "person" and not show_pedestrians:
            continue
        if det.label == "pothole" and not show_potholes:
            continue
        if det.label in ("roadside_obstacle", "four_wheeler_heavy", "two_wheeler", "animal") and not show_obstacles:
            continue

        scores_by_class[det.label].append(det.conf)
        x1, y1, x2, y2 = det.box_xyxy
        motion = motion_map.get(idx)
        risk, risk_tag = assess_object_risk(
            det.label, det.box_xyxy, effective_road, ego_mask, h, w, motion
        )
        risk_counts[risk] += 1
        if risk == "RED":
            red_labels.append(det.label.replace("_", " "))
        elif risk == "YELLOW":
            yellow_labels.append(det.label.replace("_", " "))

        y2_norm = y2 / max(float(h), 1.0)
        est_dist_m = int(round(max(4.0, (1.05 - min(y2_norm, 0.98)) * 95.0)))
        hazard_items.append({
            "class": det.label,
            "confidence": round(det.conf, 2),
            "risk": risk,
            "tag": risk_tag,
            "ttc_sec": round(motion["ttc"], 1) if (motion and motion.get("ttc")) else None,
            "distance_m": est_dist_m,
        })

        color = RISK_COLORS[risk]
        box_thickness = 3 if risk == "RED" else (2 if risk == "YELLOW" else 1)
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, box_thickness)

        label = f"{det.label.replace('_', ' ')} [{risk_tag}] {int(det.conf * 100)}%"
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
        ly1 = max(y1 - th - 6, 0)
        cv2.rectangle(annotated_frame, (x1, ly1), (x1 + tw + 8, ly1 + th + 6), color, -1)
        text_color = (255, 255, 255) if risk == "RED" else (11, 17, 32)
        cv2.putText(
            annotated_frame,
            label,
            (x1 + 4, ly1 + th + 2),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )

    detections = [
        {
            "class": cls_name,
            "count": len(confs),
            "confidence": round(sum(confs) / len(confs), 2),
        }
        for cls_name, confs in scores_by_class.items()
    ]

    inference_ms = int((time.perf_counter() - t0) * 1000)

    if risk_counts["RED"] > 0:
        overall_risk = "RED"
        alert_triggered = enable_ttc
        alert_msg = f"BRAKE NOW: {', '.join(sorted(set(red_labels)))} in crash zone!"
        hazard_level = "CRITICAL — Imminent Collision Risk"
    elif risk_counts["YELLOW"] > 0:
        overall_risk = "YELLOW"
        alert_triggered = enable_ttc and fog_severity in ("Dense Fog", "Moderate Fog")
        alert_msg = f"CAUTION: {', '.join(sorted(set(yellow_labels)))} ahead in {fog_severity}"
        hazard_level = "Elevated Risk — Mid-Range Hazard in Path"
    else:
        overall_risk = "GREEN"
        alert_triggered = False
        alert_msg = ""
        if visibility_pct >= 60:
            hazard_level = "Safe — Clear Path"

    summary_classes = ", ".join(f"{d['count']} {d['class']}" for d in detections[:4])

    vis_penalty = 15 if fog_severity == "Dense Fog" else (8 if fog_severity == "Moderate Fog" else 0)
    safety_score = int(max(0, min(100, 100 - vis_penalty - risk_counts["RED"] * 35 - risk_counts["YELLOW"] * 15)))
    visibility_meters = int(round(18 + (visibility_pct / 100.0) * 182))
    risk_order = {"RED": 0, "YELLOW": 1, "GREEN": 2}
    hazard_items.sort(key=lambda item: (risk_order[item["risk"]], -item["confidence"]))

    return {
        "annotated_image": encode_image_to_base64(annotated_frame),
        "fog_severity": fog_severity,
        "severity_pct": severity_pct,
        "visibility_pct": visibility_pct,
        "visibility_meters": visibility_meters,
        "visibility_range": "Low visibility" if visibility_pct < 40 else "Moderate visibility",
        "hazard_level": hazard_level,
        "overall_risk": overall_risk,
        "safety_score": safety_score,
        "risk_counts": risk_counts,
        "hazard_items": hazard_items[:16],
        "alert_triggered": alert_triggered,
        "alert_message": alert_msg,
        "inference_ms": inference_ms,
        "resolution": f"{w} x {h}",
        "detections": detections,
        "analysis": (
            f"Safety Score: {safety_score}/100 | {fog_severity} ({visibility_pct}% / ~{visibility_meters}m visibility). "
            f"Risk: {risk_counts['RED']} Red, {risk_counts['YELLOW']} Yellow, {risk_counts['GREEN']} Green. "
            + (
                f"Detected {summary_classes}."
                if detections
                else f"No hazards detected above {int(conf_val * 100)}% confidence."
            )
        ),
    }


@app.post("/predict/image")
async def predict_image(
    file: UploadFile = File(...),
    preprocess_fog: bool = Form(True),
    enable_ttc: bool = Form(True),
    segment_road: bool = Form(True),
    conf: float = Form(0.35),
    show_obstacles: bool = Form(True),
    show_pedestrians: bool = Form(True),
    show_potholes: bool = Form(True),
):
    raw_bytes = await file.read()
    arr = np.frombuffer(raw_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
    return run_fogvision_inference(
        frame, preprocess_fog, enable_ttc, segment_road, conf, show_obstacles, show_pedestrians, show_potholes
    )


@app.post("/predict/video")
async def predict_video(
    file: UploadFile = File(...),
    preprocess_fog: bool = Form(True),
    enable_ttc: bool = Form(True),
    segment_road: bool = Form(True),
):
    """Samples key frames from an uploaded video and returns the highest-hazard annotated frame."""
    raw_bytes = await file.read()
    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    try:
        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open uploaded video")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_indices = (
            sorted({int(i * max(total_frames - 1, 0) / 4) for i in range(5)})
            if total_frames > 0
            else [0, 15, 30]
        )

        best_res = None
        best_score = -1
        for idx in sample_indices:
            if total_frames > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            res = run_fogvision_inference(frame, preprocess_fog, enable_ttc, segment_road)
            score = (100 if res["alert_triggered"] else 0) + sum(d["count"] for d in res["detections"])
            if score > best_score:
                best_score = score
                best_res = res
        cap.release()
    finally:
        tmp_path.unlink(missing_ok=True)

    if best_res is None:
        raise HTTPException(status_code=400, detail="No readable frames in uploaded video")
    best_res["analysis"] = f"[Video keyframe] {best_res['analysis']}"
    return best_res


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
        raise HTTPException(status_code=400, detail="URL did not return a valid image")

    return run_fogvision_inference(
        frame,
        preprocess_fog=payload.preprocess_fog,
        enable_ttc=payload.enable_ttc,
        segment_road=payload.segment_road,
    )


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "seg_model": SEG_ONNX_PATH.name,
        "pothole_model": POTHOLE_ONNX_PATH.name if POTHOLE_ONNX_PATH.exists() else None,
        "runtime": "onnxruntime",
    }


FRONTEND_DIR = PROJECT_ROOT / "frontend"
if FRONTEND_DIR.exists() and not os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

# AWS Lambda ASGI entrypoint
handler = Mangum(app, lifespan="off")
