from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from app.ui.camera_panel import CameraPanel  # noqa: E402


class CameraPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.panel = CameraPanel()
        self.panel.resize(640, 480)
        frame = QImage(640, 480, QImage.Format.Format_RGB32)
        frame.fill(QColor("#24242b"))
        self.panel.set_frame(frame)
        self.panel.show()
        self.app.processEvents()

    def tearDown(self) -> None:
        self.panel.close()

    def test_zoom_controls_and_reset(self) -> None:
        self.panel.zoom_in()
        self.panel.zoom_in()

        self.assertEqual(self.panel.viewport.zoom, 1.5)

        self.panel.zoom_out()
        self.assertEqual(self.panel.viewport.zoom, 1.25)
        self.panel.reset_view()
        self.assertEqual(self.panel.viewport.zoom, 1.0)

    def test_click_and_drag_repositions_a_zoomed_frame(self) -> None:
        self.panel.zoom_in()
        self.panel.zoom_in()
        previous = self.panel.viewport

        QTest.mousePress(
            self.panel, Qt.MouseButton.LeftButton, pos=QPoint(320, 240)
        )
        QTest.mouseMove(self.panel, QPoint(250, 200))
        QTest.mouseRelease(
            self.panel, Qt.MouseButton.LeftButton, pos=QPoint(250, 200)
        )

        self.assertGreater(self.panel.viewport.center_x, previous.center_x)
        self.assertGreater(self.panel.viewport.center_y, previous.center_y)


if __name__ == "__main__":
    unittest.main()
