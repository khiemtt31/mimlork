from __future__ import annotations

import unittest

import numpy as np

from app.camera.viewport import CameraViewport, crop_frame_to_viewport


class CameraViewportTests(unittest.TestCase):
    def test_default_viewport_preserves_the_full_frame(self) -> None:
        frame = np.arange(80 * 120 * 3, dtype=np.int32).reshape(80, 120, 3)

        cropped = crop_frame_to_viewport(frame, CameraViewport())

        np.testing.assert_array_equal(cropped, frame)
        self.assertIsNot(cropped, frame)

    def test_zoom_crops_around_the_selected_center(self) -> None:
        viewport = CameraViewport(zoom=2.0, center_x=0.75, center_y=0.25)

        self.assertEqual(viewport.crop_bounds(200, 100), (100, 0, 100, 50))

    def test_pan_is_clamped_to_the_source_edges(self) -> None:
        viewport = CameraViewport(zoom=2.0).panned(-1000, 1000, 400, 200)

        self.assertEqual(viewport.center_x, 0.75)
        self.assertEqual(viewport.center_y, 0.25)
        self.assertEqual(viewport.crop_bounds(200, 100), (100, 0, 100, 50))

    def test_zoom_is_limited_to_supported_range(self) -> None:
        self.assertEqual(CameraViewport().with_zoom(0.1).zoom, 1.0)
        self.assertEqual(CameraViewport().with_zoom(99.0).zoom, 4.0)


if __name__ == "__main__":
    unittest.main()
