from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from app.config import load_runtime_config  # noqa: E402
from app.paths import config_path  # noqa: E402
from app.ui.main_window import MainWindow  # noqa: E402


class MainWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_matching_status_and_camera_controls_are_available(self) -> None:
        window = MainWindow(load_runtime_config(config_path("runtime.json")))
        try:
            self.assertEqual(window.start_button.text(), "Start camera")
            self.assertEqual(window.stop_button.text(), "Stop camera")
            self.assertEqual(window.rebuild_button.text(), "Rebuild embeddings")
            self.assertTrue(window.start_button.isEnabled())
            self.assertFalse(window.stop_button.isEnabled())
            self.assertIn("8 memes", window.database_label.text())
        finally:
            window.close()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
