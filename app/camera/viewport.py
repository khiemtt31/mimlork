from __future__ import annotations

from dataclasses import dataclass

import numpy as np


MIN_ZOOM = 1.0
MAX_ZOOM = 4.0
ZOOM_STEP = 0.25


@dataclass(frozen=True)
class CameraViewport:
    zoom: float = MIN_ZOOM
    center_x: float = 0.5
    center_y: float = 0.5

    def with_zoom(self, zoom: float) -> CameraViewport:
        return CameraViewport(zoom, self.center_x, self.center_y).bounded()

    def panned(
        self,
        delta_x: float,
        delta_y: float,
        display_width: int,
        display_height: int,
    ) -> CameraViewport:
        if display_width <= 0 or display_height <= 0 or self.zoom <= MIN_ZOOM:
            return self.bounded()
        return CameraViewport(
            zoom=self.zoom,
            center_x=self.center_x - delta_x / (display_width * self.zoom),
            center_y=self.center_y - delta_y / (display_height * self.zoom),
        ).bounded()

    def bounded(self) -> CameraViewport:
        zoom = min(MAX_ZOOM, max(MIN_ZOOM, float(self.zoom)))
        half_width = 0.5 / zoom
        half_height = 0.5 / zoom
        return CameraViewport(
            zoom=zoom,
            center_x=min(1.0 - half_width, max(half_width, float(self.center_x))),
            center_y=min(1.0 - half_height, max(half_height, float(self.center_y))),
        )

    def crop_bounds(self, width: int, height: int) -> tuple[int, int, int, int]:
        if width <= 0 or height <= 0:
            return 0, 0, 0, 0

        viewport = self.bounded()
        crop_width = max(1, min(width, round(width / viewport.zoom)))
        crop_height = max(1, min(height, round(height / viewport.zoom)))
        left = round(viewport.center_x * width - crop_width / 2)
        top = round(viewport.center_y * height - crop_height / 2)
        left = min(width - crop_width, max(0, left))
        top = min(height - crop_height, max(0, top))
        return left, top, crop_width, crop_height


def crop_frame_to_viewport(frame: np.ndarray, viewport: CameraViewport) -> np.ndarray:
    if frame is None or frame.size == 0:
        raise ValueError("Cannot crop an empty camera frame")
    height, width = frame.shape[:2]
    left, top, crop_width, crop_height = viewport.crop_bounds(width, height)
    return frame[top : top + crop_height, left : left + crop_width].copy()
