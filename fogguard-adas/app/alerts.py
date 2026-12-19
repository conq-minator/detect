import sys
import threading
import time

import cv2
import numpy as np

from app.ttc_engine import FrameAssessment


class AlertManager:
    """Renders HUD overlays and triggers cooldown-guarded non-blocking audio alerts."""

    def __init__(self, cooldown_sec: float = 1.5, enable_audio: bool = True):
        self.cooldown_sec = cooldown_sec
        self.enable_audio = enable_audio
        self._last_beep_time = 0.0
        self._audio_lock = threading.Lock()

    def _play_beep_async(self, freq: int, duration_ms: int):
        def _worker():
            try:
                if sys.platform.startswith("win"):
                    import winsound
                    winsound.Beep(freq, duration_ms)
                else:
                    print("\a", end="", flush=True)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def maybe_beep(self, alert_level: str):
        if not self.enable_audio or alert_level not in ("RED", "YELLOW"):
            return
        now = time.monotonic()
        with self._audio_lock:
            if now - self._last_beep_time < self.cooldown_sec:
                return
            self._last_beep_time = now
        if alert_level == "RED":
            self._play_beep_async(1400, 220)
        else:
            self._play_beep_async(900, 140)

    @staticmethod
    def render_hud(
        frame_bgr: np.ndarray,
        assessment: FrameAssessment,
        fps: float,
        clahe_ms: float,
        clahe_enabled: bool,
    ) -> np.ndarray:
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        # Semi-transparent green drivable road overlay
        road_overlay = canvas.copy()
        road_color = (0, 180, 0) if not assessment.used_fallback_lane else (0, 140, 180)
        road_overlay[assessment.road_mask > 0] = road_color
        cv2.addWeighted(road_overlay, 0.25, canvas, 0.75, 0, canvas)

        # Draw hazard bounding boxes
        for hz in assessment.hazards:
            x1, y1, x2, y2 = hz.box_xyxy
            if hz.alert_level == "RED":
                color = (0, 0, 255)
            elif hz.alert_level == "YELLOW":
                color = (0, 215, 255)
            else:
                color = (200, 200, 200)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            parts = [hz.label]
            if hz.track_id is not None:
                parts.append(f"#{hz.track_id}")
            if hz.ttc_sec is not None:
                parts.append(f"TTC:{hz.ttc_sec:.1f}s")
            text = " ".join(parts)
            cv2.putText(
                canvas,
                text,
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

        # Top alert banner
        if assessment.overall_alert == "RED":
            cv2.rectangle(canvas, (0, 0), (w, 48), (0, 0, 210), -1)
            banner = f"BRAKE NOW!  {assessment.reason}"
        elif assessment.overall_alert == "YELLOW":
            cv2.rectangle(canvas, (0, 0), (w, 48), (0, 175, 235), -1)
            banner = f"CAUTION  {assessment.reason}"
        else:
            cv2.rectangle(canvas, (0, 0), (w, 38), (30, 30, 30), -1)
            banner = "FOGGUARD ADAS: CLEAR"

        cv2.putText(
            canvas,
            banner,
            (14, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Telemetry footer
        lane_mode = "EGO-FALLBACK" if assessment.used_fallback_lane else "ROAD-SEG"
        clahe_tag = f"CLAHE:{clahe_ms:.1f}ms" if clahe_enabled else "CLAHE:OFF"
        telemetry = f"FPS: {fps:.1f} | {clahe_tag} | {lane_mode}"
        cv2.putText(
            canvas,
            telemetry,
            (14, h - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
        return canvas
