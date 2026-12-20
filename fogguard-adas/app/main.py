import argparse
from pathlib import Path
import sys
import tempfile
import time

import cv2
from ultralytics import YOLO

# Ensure project root is on sys.path when running `python app/main.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.alerts import AlertManager
from app.api import app  # Re-export FastAPI ASGI app for `uvicorn app.main:app`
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


if __name__ == "__main__":
    main()
