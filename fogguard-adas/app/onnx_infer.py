from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

SEG_CLASS_NAMES = [
    "drivable_road",
    "person",
    "animal",
    "two_wheeler",
    "four_wheeler_heavy",
    "roadside_obstacle",
]


@dataclass
class OnnxDetection:
    cls_id: int
    label: str
    conf: float
    box_xyxy: tuple[int, int, int, int]


@dataclass
class SegInferResult:
    detections: list[OnnxDetection]
    road_mask: Optional[np.ndarray]  # uint8 (H, W) with 0/1 values


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _prep_tensor(frame_bgr: np.ndarray, size: int = 640) -> np.ndarray:
    resized = cv2.resize(frame_bgr, (size, size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...])


class DualOnnxEngine:
    """PyTorch-free ONNX Runtime engine for IDD-AW road/obstacle seg + RDD2022 pothole detection."""

    def __init__(self, seg_onnx_path: Path, pothole_onnx_path: Optional[Path] = None):
        if not seg_onnx_path.exists():
            raise FileNotFoundError(f"Segmentation ONNX model not found: {seg_onnx_path}")

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 2

        self.seg_sess = ort.InferenceSession(
            str(seg_onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.seg_input = self.seg_sess.get_inputs()[0].name

        self.pot_sess = None
        self.pot_input = None
        if pothole_onnx_path is not None and pothole_onnx_path.exists():
            self.pot_sess = ort.InferenceSession(
                str(pothole_onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self.pot_input = self.pot_sess.get_inputs()[0].name

    def predict(
        self,
        frame_bgr: np.ndarray,
        conf_seg: float = 0.35,
        conf_pothole: float = 0.35,
        iou_thresh: float = 0.50,
        build_road_mask: bool = True,
    ) -> SegInferResult:
        orig_h, orig_w = frame_bgr.shape[:2]
        sx = orig_w / 640.0
        sy = orig_h / 640.0
        inp = _prep_tensor(frame_bgr, 640)

        # --- 1. Road & Obstacle Segmentation ---
        out0, out1 = self.seg_sess.run(None, {self.seg_input: inp})
        preds = out0[0].T  # (8400, 42): 4 box + 6 cls + 32 mask coeffs
        boxes_xywh = preds[:, :4]
        cls_scores = preds[:, 4:10]
        mask_coeffs = preds[:, 10:42]

        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(preds)), cls_ids]
        valid = confs >= conf_seg

        detections: list[OnnxDetection] = []
        road_coeffs: list[tuple[np.ndarray, np.ndarray]] = []

        if np.any(valid):
            v_boxes = boxes_xywh[valid]
            v_cls = cls_ids[valid]
            v_confs = confs[valid]
            v_coeffs = mask_coeffs[valid]

            v_xyxy = np.column_stack(
                [
                    v_boxes[:, 0] - v_boxes[:, 2] / 2.0,
                    v_boxes[:, 1] - v_boxes[:, 3] / 2.0,
                    v_boxes[:, 0] + v_boxes[:, 2] / 2.0,
                    v_boxes[:, 1] + v_boxes[:, 3] / 2.0,
                ]
            )

            for cid in np.unique(v_cls):
                idxs = np.where(v_cls == cid)[0]
                ltwh = [
                    [float(v_xyxy[i, 0]), float(v_xyxy[i, 1]), float(v_boxes[i, 2]), float(v_boxes[i, 3])]
                    for i in idxs
                ]
                scores_c = [float(v_confs[i]) for i in idxs]
                keep = cv2.dnn.NMSBoxes(ltwh, scores_c, conf_seg, iou_thresh)
                if len(keep) == 0:
                    continue
                for k in np.array(keep).flatten():
                    src_i = idxs[k]
                    bx1, by1, bx2, by2 = v_xyxy[src_i]
                    x1 = max(0, min(orig_w - 1, int(round(bx1 * sx))))
                    y1 = max(0, min(orig_h - 1, int(round(by1 * sy))))
                    x2 = max(x1 + 1, min(orig_w, int(round(bx2 * sx))))
                    y2 = max(y1 + 1, min(orig_h, int(round(by2 * sy))))
                    detections.append(
                        OnnxDetection(
                            cls_id=int(cid),
                            label=SEG_CLASS_NAMES[int(cid)],
                            conf=float(v_confs[src_i]),
                            box_xyxy=(x1, y1, x2, y2),
                        )
                    )
                    if int(cid) == 0 and build_road_mask:
                        road_coeffs.append((v_coeffs[src_i], v_xyxy[src_i]))

        road_mask = None
        if build_road_mask and road_coeffs:
            protos = out1[0].reshape(32, -1)  # (32, 160*160)
            combined = np.zeros((orig_h, orig_w), dtype=np.uint8)
            for coeff, box640 in road_coeffs:
                raw_m = _sigmoid(coeff @ protos).reshape(160, 160)
                # Zero out outside the detected road bounding box in proto space (160x160)
                px1 = max(0, int(np.floor(box640[0] / 4.0)))
                py1 = max(0, int(np.floor(box640[1] / 4.0)))
                px2 = min(160, int(np.ceil(box640[2] / 4.0)))
                py2 = min(160, int(np.ceil(box640[3] / 4.0)))
                cropped = np.zeros_like(raw_m)
                if px2 > px1 and py2 > py1:
                    cropped[py1:py2, px1:px2] = raw_m[py1:py2, px1:px2]
                full_m = cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                combined = np.maximum(combined, (full_m > 0.5).astype(np.uint8))
            road_mask = combined

        # --- 2. Fog Pothole Detection ---
        if self.pot_sess is not None:
            pot_out = self.pot_sess.run(None, {self.pot_input: inp})[0]
            p_preds = pot_out[0].T  # (8400, 5)
            p_boxes = p_preds[:, :4]
            p_confs = p_preds[:, 4]
            p_valid = p_confs >= conf_pothole
            if np.any(p_valid):
                pb = p_boxes[p_valid]
                pc = p_confs[p_valid]
                p_xyxy = np.column_stack(
                    [
                        pb[:, 0] - pb[:, 2] / 2.0,
                        pb[:, 1] - pb[:, 3] / 2.0,
                        pb[:, 0] + pb[:, 2] / 2.0,
                        pb[:, 1] + pb[:, 3] / 2.0,
                    ]
                )
                ltwh = [[float(p_xyxy[i, 0]), float(p_xyxy[i, 1]), float(pb[i, 2]), float(pb[i, 3])] for i in range(len(pb))]
                keep = cv2.dnn.NMSBoxes(ltwh, [float(c) for c in pc], conf_pothole, iou_thresh)
                if len(keep) > 0:
                    for k in np.array(keep).flatten():
                        bx1, by1, bx2, by2 = p_xyxy[k]
                        x1 = max(0, min(orig_w - 1, int(round(bx1 * sx))))
                        y1 = max(0, min(orig_h - 1, int(round(by1 * sy))))
                        x2 = max(x1 + 1, min(orig_w, int(round(bx2 * sx))))
                        y2 = max(y1 + 1, min(orig_h, int(round(by2 * sy))))
                        detections.append(
                            OnnxDetection(
                                cls_id=99,
                                label="pothole",
                                conf=float(pc[k]),
                                box_xyxy=(x1, y1, x2, y2),
                            )
                        )

        return SegInferResult(detections=detections, road_mask=road_mask)
