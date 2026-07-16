from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.similarity.matcher import normalize_vector


class ImageEmbedder:
    def __init__(self) -> None:
        self._target_size = (128, 128)
        self._thumbnail_size = (16, 16)

    def embed_frame(self, frame: np.ndarray) -> np.ndarray:
        if frame is None or frame.size == 0:
            raise ValueError("Cannot embed an empty frame")
        return self._describe_bgr(frame)

    def embed_image_file(self, image_path: Path) -> np.ndarray:
        data = np.fromfile(str(image_path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not load image file: {image_path}")
        try:
            return self._describe_bgr(image)
        except cv2.error as exc:
            raise ValueError(f"Could not describe image file: {image_path}") from exc

    def close(self) -> None:
        return None

    def _describe_bgr(self, image: np.ndarray) -> np.ndarray:
        resized = cv2.resize(image, self._target_size, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        color_hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256]).flatten()
        value_hist = cv2.calcHist([hsv], [2], None, [24], [0, 256]).flatten()
        low_gray = cv2.resize(gray, self._thumbnail_size, interpolation=cv2.INTER_AREA).flatten()

        edges = cv2.Canny(gray, 80, 160)
        low_edges = cv2.resize(edges, self._thumbnail_size, interpolation=cv2.INTER_AREA).flatten()

        descriptor = np.concatenate(
            [
                normalize_vector(color_hist),
                normalize_vector(value_hist),
                normalize_vector(low_gray.astype(np.float32)),
                normalize_vector(low_edges.astype(np.float32)),
            ]
        )
        return normalize_vector(descriptor)
