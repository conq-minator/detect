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

V2_CLASS_NAMES = [
    "person",
    "two_wheeler",
    "four_wheeler_heavy",
    "animal",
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
    """PyTorch-free ONNX Runtime engine combining v1 road seg + v2 fog hazard det + pothole det."""

    def __init__(
        self,
        seg_onnx_path: Path,
        pothole_onnx_path: Optional[Path] = None,
        v2_det_onnx_path: Optional[Path] = None,
    ):
        if not seg_onnx_path.exists():
            raise FileNotFoundError(f"Segmentation ONNX model not found: {seg_onnx_path}")

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 2

        self.seg_sess = ort.InferenceSession(
            str(seg_onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.seg_input = self.seg_sess.get_inputs()[0].name

        self.v2_sess = None
        self.v2_input = None
        if v2_det_onnx_path is not None and v2_det_onnx_path.exists():
            self.v2_sess = ort.InferenceSession(
                str(v2_det_onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self.v2_input = self.v2_sess.get_inputs()[0].name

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

        detections: list[OnnxDetection] = []
        road_coeffs: list[tuple[np.ndarray, np.ndarray]] = []

        # --- 1. v1 Road Segmentation + Indian Two-Wheeler / Obstacle / Fallback ---
        out0, out1 = self.seg_sess.run(None, {self.seg_input: inp})
        preds = out0[0].T  # (8400, 42)
        boxes_xywh = preds[:, :4]
        cls_scores = preds[:, 4:10]
        mask_coeffs = preds[:, 10:42]

        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(preds)), cls_ids]
        valid = confs >= conf_seg

        by_label_boxes: dict[str, list[list[float]]] = {}
        by_label_scores: dict[str, list[float]] = {}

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
                lbl = SEG_CLASS_NAMES[int(cid)]
                # When v2 is active, rely on v2 for four_wheeler_heavy (much stronger in dense fog),
                # while keeping v1 for drivable_road, two_wheeler, roadside_obstacle, person, animal.
                if self.v2_sess is not None and int(cid) == 4:
                    continue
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
                    if int(cid) == 0:
                        x1 = max(0, min(orig_w - 1, int(round(bx1 * sx))))
                        y1 = max(0, min(orig_h - 1, int(round(by1 * sy))))
                        x2 = max(x1 + 1, min(orig_w, int(round(bx2 * sx))))
                        y2 = max(y1 + 1, min(orig_h, int(round(by2 * sy))))
                        detections.append(
                            OnnxDetection(
                                cls_id=0,
                                label="drivable_road",
                                conf=float(v_confs[src_i]),
                                box_xyxy=(x1, y1, x2, y2),
                            )
                        )
                        if build_road_mask:
                            road_coeffs.append((v_coeffs[src_i], v_xyxy[src_i]))
                    else:
                        by_label_boxes.setdefault(lbl, []).append([float(bx1), float(by1), float(bx2), float(by2)])
                        by_label_scores.setdefault(lbl, []).append(float(v_confs[src_i]))

        road_mask = None
        if build_road_mask and road_coeffs:
            protos = out1[0].reshape(32, -1)
            combined = np.zeros((orig_h, orig_w), dtype=np.uint8)
            for coeff, box640 in road_coeffs:
                raw_m = _sigmoid(coeff @ protos).reshape(160, 160)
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

        # --- 2. v2 Dense-Fog Hazard Detector (merged with v1 via class-aware NMS) ---
        if self.v2_sess is not None:
            v2_out = self.v2_sess.run(None, {self.v2_input: inp})[0]
            v2_preds = v2_out[0].T  # (8400, 9): 4 box + 5 classes
            v2_boxes = v2_preds[:, :4]
            v2_scores = v2_preds[:, 4:9]
            v2_cls = np.argmax(v2_scores, axis=1)
            v2_confs = v2_scores[np.arange(len(v2_preds)), v2_cls]
            v2_valid = v2_confs >= conf_seg
            if np.any(v2_valid):
                vb = v2_boxes[v2_valid]
                vc = v2_cls[v2_valid]
                vcf = v2_confs[v2_valid]
                v_xyxy = np.column_stack(
                    [
                        vb[:, 0] - vb[:, 2] / 2.0,
                        vb[:, 1] - vb[:, 3] / 2.0,
                        vb[:, 0] + vb[:, 2] / 2.0,
                        vb[:, 1] + vb[:, 3] / 2.0,
                    ]
                )
                for cid in np.unique(vc):
                    lbl = V2_CLASS_NAMES[int(cid)]
                    idxs = np.where(vc == cid)[0]
                    for src_i in idxs:
                        bx1, by1, bx2, by2 = v_xyxy[src_i]
                        by_label_boxes.setdefault(lbl, []).append([float(bx1), float(by1), float(bx2), float(by2)])
                        by_label_scores.setdefault(lbl, []).append(float(vcf[src_i]))

        # Run final NMS per hazard label across merged v1 + v2 candidates
        for lbl, boxes_list in by_label_boxes.items():
            scores_list = by_label_scores[lbl]
            ltwh = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes_list]
            keep = cv2.dnn.NMSBoxes(ltwh, scores_list, conf_seg, iou_thresh)
            if len(keep) == 0:
                continue
            cls_id_out = SEG_CLASS_NAMES.index(lbl) if lbl in SEG_CLASS_NAMES else 99
            for k in np.array(keep).flatten():
                bx1, by1, bx2, by2 = boxes_list[k]
                x1 = max(0, min(orig_w - 1, int(round(bx1 * sx))))
                y1 = max(0, min(orig_h - 1, int(round(by1 * sy))))
                x2 = max(x1 + 1, min(orig_w, int(round(bx2 * sx))))
                y2 = max(y1 + 1, min(orig_h, int(round(by2 * sy))))
                detections.append(
                    OnnxDetection(
                        cls_id=cls_id_out,
                        label=lbl,
                        conf=float(scores_list[k]),
                        box_xyxy=(x1, y1, x2, y2),
                    )
                )

        # --- 3. Fog Pothole Detection ---
        if self.pot_sess is not None:
            pot_out = self.pot_sess.run(None, {self.pot_input: inp})[0]
            p_preds = pot_out[0].T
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
