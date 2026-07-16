from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtGui import QImage


def cv_bgr_to_qimage(frame: np.ndarray) -> QImage:
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a BGR image with three channels")

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width, channels = rgb.shape
    bytes_per_line = channels * width
    image = QImage(rgb.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
    return image.copy()


def resize_for_matching(frame: np.ndarray, width: int) -> np.ndarray:
    if width <= 0:
        return frame.copy()
    height, current_width = frame.shape[:2]
    if current_width <= width:
        return frame.copy()
    ratio = width / current_width
    target_size = (width, max(1, int(height * ratio)))
    return cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
