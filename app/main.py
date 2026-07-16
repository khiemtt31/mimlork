from __future__ import annotations

import logging
import signal
import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from app.config import load_runtime_config
from app.paths import config_path
from app.ui.main_window import MainWindow, center_window


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> int:
    configure_logging()
    logger = logging.getLogger(__name__)
    logger.info("Starting Mimlork")
    app = QApplication(sys.argv)
    app.setApplicationName("Mimlork")

    runtime_config = load_runtime_config(config_path("runtime.json"))
    window = MainWindow(runtime_config)
    window.resize(1280, 720)
    center_window(window)
    window.show()
    QTimer.singleShot(0, window.start_camera)

    previous_sigint_handler = signal.signal(signal.SIGINT, lambda *_: window.close())
    signal_timer = QTimer()
    signal_timer.timeout.connect(lambda: None)
    signal_timer.start(100)

    try:
        return app.exec()
    finally:
        signal.signal(signal.SIGINT, previous_sigint_handler)


if __name__ == "__main__":
    raise SystemExit(main())
