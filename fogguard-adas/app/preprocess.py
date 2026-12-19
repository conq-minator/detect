import time
import cv2
import numpy as np


class FogPreprocessor:
    """Fast LAB-space CLAHE contrast enhancement for foggy/rainy frames."""

    def __init__(self, enabled: bool = True, clip_limit: float = 2.5, tile_grid_size: tuple[int, int] = (8, 8)):
        self.enabled = enabled
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def process(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        """Return (processed_frame_bgr, latency_ms)."""
        t0 = time.perf_counter()
        if not self.enabled:
            return frame_bgr, (time.perf_counter() - t0) * 1000.0

        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = self.clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        out = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return out, latency_ms
