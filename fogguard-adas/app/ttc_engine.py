from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


SEG_CLASS_NAMES = {
    0: "drivable_road",
    1: "person",
    2: "animal",
    3: "two_wheeler",
    4: "four_wheeler_heavy",
    5: "roadside_obstacle",
}

HAZARD_CLASSES = {1, 2, 3, 4, 5}


@dataclass
class DetectionHazard:
    label: str
    cls_id: int
    box_xyxy: tuple[int, int, int, int]
    conf: float
    track_id: Optional[int] = None
    ttc_sec: Optional[float] = None
    in_ego_lane: bool = False
    alert_level: str = "NONE"  # "NONE", "YELLOW", "RED"


@dataclass
class TrackState:
    ema_height: float
    last_time: float
    ema_ttc: Optional[float] = None


@dataclass
class FrameAssessment:
    road_mask: np.ndarray
    used_fallback_lane: bool
    hazards: list[DetectionHazard] = field(default_factory=list)
    overall_alert: str = "CLEAR"  # "CLEAR", "YELLOW", "RED"
    reason: str = ""


class TTCEngine:
    """Combines dual YOLO26 outputs, ByteTrack TTC, and drivable-road overlap logic."""

    def __init__(
        self,
        seg_model,
        pothole_model,
        conf_seg: float = 0.30,
        conf_pothole: float = 0.30,
        red_ttc_sec: float = 2.5,
        yellow_ttc_sec: float = 5.0,
    ):
        self.seg_model = seg_model
        self.pothole_model = pothole_model
        self.conf_seg = conf_seg
        self.conf_pothole = conf_pothole
        self.red_ttc_sec = red_ttc_sec
        self.yellow_ttc_sec = yellow_ttc_sec
        self.tracks: dict[int, TrackState] = {}

    @staticmethod
    def build_ego_lane_fallback(height: int, width: int) -> np.ndarray:
        mask = np.zeros((height, width), dtype=np.uint8)
        pts = np.array(
            [
                [int(width * 0.15), height],
                [int(width * 0.85), height],
                [int(width * 0.62), int(height * 0.45)],
                [int(width * 0.38), int(height * 0.45)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 1)
        return mask

    def _extract_road_mask(self, seg_result, height: int, width: int) -> tuple[np.ndarray, bool]:
        if seg_result.masks is not None and seg_result.boxes is not None and len(seg_result.boxes) > 0:
            classes = seg_result.boxes.cls.cpu().numpy().astype(int)
            road_indices = np.where(classes == 0)[0]
            if len(road_indices) > 0:
                combined = np.zeros((height, width), dtype=np.uint8)
                masks_data = seg_result.masks.data.cpu().numpy()
                for idx in road_indices:
                    m = cv2.resize(masks_data[idx], (width, height), interpolation=cv2.INTER_NEAREST)
                    combined = np.maximum(combined, (m > 0.5).astype(np.uint8))
                if combined.sum() >= 0.01 * height * width:
                    return combined, False

        return self.build_ego_lane_fallback(height, width), True

    @staticmethod
    def _overlaps_road(box_xyxy: tuple[int, int, int, int], road_mask: np.ndarray) -> bool:
        x1, y1, x2, y2 = box_xyxy
        h, w = road_mask.shape[:2]
        x1 = max(0, min(x1, w - 1))
        x2 = max(x1 + 1, min(x2, w))
        y1 = max(0, min(y1, h - 1))
        y2 = max(y1 + 1, min(y2, h))
        # Check bottom 35% of the bounding box (ground contact footprint)
        foot_y1 = max(y1, int(y2 - 0.35 * (y2 - y1)))
        roi = road_mask[foot_y1:y2, x1:x2]
        if roi.size == 0:
            return False
        return float(roi.mean()) >= 0.12

    def _update_ttc(self, track_id: int, box_h: float, now_sec: float) -> Optional[float]:
        if box_h <= 1.0:
            return None
        prev = self.tracks.get(track_id)
        if prev is None:
            self.tracks[track_id] = TrackState(ema_height=box_h, last_time=now_sec)
            return None

        dt = max(now_sec - prev.last_time, 1e-3)
        smoothed_h = 0.6 * box_h + 0.4 * prev.ema_height
        dh_dt = (smoothed_h - prev.ema_height) / dt
        prev.ema_height = smoothed_h
        prev.last_time = now_sec

        if dh_dt <= 1.5:  # Not approaching significantly
            prev.ema_ttc = None
            return None

        raw_ttc = smoothed_h / dh_dt
        if prev.ema_ttc is None:
            prev.ema_ttc = raw_ttc
        else:
            prev.ema_ttc = 0.5 * raw_ttc + 0.5 * prev.ema_ttc
        return min(max(prev.ema_ttc, 0.1), 30.0)

    def process_frame(self, frame_bgr: np.ndarray, timestamp_sec: float) -> FrameAssessment:
        h, w = frame_bgr.shape[:2]
        # Match 640x640 training aspect ratio (avoids letterbox gray-bar domain mismatch)
        frame_640 = cv2.resize(frame_bgr, (640, 640), interpolation=cv2.INTER_AREA)
        sx = w / 640.0
        sy = h / 640.0

        seg_results = self.seg_model.track(
            frame_640,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.conf_seg,
            imgsz=640,
            verbose=False,
        )
        seg_res = seg_results[0]
        road_mask, used_fallback = self._extract_road_mask(seg_res, h, w)

        hazards: list[DetectionHazard] = []
        overall = "CLEAR"
        reason = ""

        if seg_res.boxes is not None and len(seg_res.boxes) > 0:
            xyxy = seg_res.boxes.xyxy.cpu().numpy()
            confs = seg_res.boxes.conf.cpu().numpy()
            clss = seg_res.boxes.cls.cpu().numpy().astype(int)
            ids = (
                seg_res.boxes.id.cpu().numpy().astype(int)
                if seg_res.boxes.id is not None
                else [None] * len(clss)
            )

            for box, conf, cls_id, tid in zip(xyxy, confs, clss, ids):
                if cls_id not in HAZARD_CLASSES:
                    continue
                x1 = int(round(box[0] * sx))
                y1 = int(round(box[1] * sy))
                x2 = int(round(box[2] * sx))
                y2 = int(round(box[3] * sy))
                in_lane = self._overlaps_road((x1, y1, x2, y2), road_mask)
                ttc = self._update_ttc(int(tid), float(y2 - y1), timestamp_sec) if tid is not None else None

                level = "NONE"
                if in_lane and ttc is not None:
                    if ttc < self.red_ttc_sec:
                        level = "RED"
                    elif ttc < self.yellow_ttc_sec:
                        level = "YELLOW"

                label = SEG_CLASS_NAMES.get(cls_id, f"cls_{cls_id}")
                hazards.append(
                    DetectionHazard(
                        label=label,
                        cls_id=cls_id,
                        box_xyxy=(x1, y1, x2, y2),
                        conf=float(conf),
                        track_id=int(tid) if tid is not None else None,
                        ttc_sec=ttc,
                        in_ego_lane=in_lane,
                        alert_level=level,
                    )
                )
                if level == "RED":
                    overall = "RED"
                    reason = f"{label} TTC {ttc:.1f}s"
                elif level == "YELLOW" and overall != "RED":
                    overall = "YELLOW"
                    reason = f"{label} TTC {ttc:.1f}s"

        pot_results = self.pothole_model.predict(
            frame_640,
            conf=self.conf_pothole,
            imgsz=640,
            verbose=False,
        )
        pot_res = pot_results[0]
        if pot_res.boxes is not None and len(pot_res.boxes) > 0:
            xyxy = pot_res.boxes.xyxy.cpu().numpy()
            confs = pot_res.boxes.conf.cpu().numpy()
            for box, conf in zip(xyxy, confs):
                x1 = int(round(box[0] * sx))
                y1 = int(round(box[1] * sy))
                x2 = int(round(box[2] * sx))
                y2 = int(round(box[3] * sy))
                in_lane = self._overlaps_road((x1, y1, x2, y2), road_mask)
                y2_norm = y2 / max(float(h), 1.0)
                level = "NONE"
                if in_lane:
                    if y2_norm >= 0.65:
                        level = "RED"
                    elif y2_norm >= 0.40:
                        level = "YELLOW"

                hazards.append(
                    DetectionHazard(
                        label="pothole",
                        cls_id=99,
                        box_xyxy=(x1, y1, x2, y2),
                        conf=float(conf),
                        in_ego_lane=in_lane,
                        alert_level=level,
                    )
                )
                if level == "RED":
                    overall = "RED"
                    reason = "Pothole ahead!"
                elif level == "YELLOW" and overall != "RED":
                    overall = "YELLOW"
                    if not reason:
                        reason = "Pothole in path"

        return FrameAssessment(
            road_mask=road_mask,
            used_fallback_lane=used_fallback,
            hazards=hazards,
            overall_alert=overall,
            reason=reason,
        )
