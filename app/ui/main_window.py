from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QThread, Signal, Slot
from PySide6.QtGui import QCloseEvent, QGuiApplication
from PySide6.QtWidgets import QApplication, QHBoxLayout, QMainWindow, QMessageBox, QWidget

from app.camera.worker import CameraWorker
from app.memes.store import MemeStore
from app.models import MatchResult, RuntimeConfig
from app.paths import default_meme_pack_path
from app.similarity.embedder import ImageEmbedder
from app.similarity.index import MemeEmbeddingIndex
from app.similarity.worker import MatchingWorker
from app.ui.camera_panel import CameraPanel
from app.ui.meme_panel import MemePanel


logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    match_frame_requested = Signal(object)

    def __init__(self, runtime_config: RuntimeConfig) -> None:
        super().__init__()
        self.runtime_config = runtime_config
        self.setWindowTitle("Mimlork")
        self.setStyleSheet(build_dark_stylesheet())

        self.meme_panel = MemePanel(self)
        self.camera_panel = CameraPanel(self)
        self.meme_panel.set_placeholder()
        self.camera_panel.set_placeholder()

        central = QWidget(self)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(20)
        layout.addWidget(self.meme_panel, 1)
        layout.addWidget(self.camera_panel, 1)
        self.setCentralWidget(central)

        self._camera_worker: CameraWorker | None = None
        self._camera_thread: QThread | None = None
        self._matching_thread: QThread | None = None
        self._matching_worker: MatchingWorker | None = None
        self._embedder: ImageEmbedder | None = None
        self._current_asset_id: str | None = None

        self._build_matching_index(default_meme_pack_path())

    def start_camera(self) -> None:
        if self._camera_thread is not None:
            return

        self._camera_worker = CameraWorker(self.runtime_config)
        self._camera_thread = QThread(self)
        self._camera_worker.moveToThread(self._camera_thread)
        self._camera_thread.started.connect(self._camera_worker.start)
        self._camera_worker.frame_ready.connect(self.on_frame_ready)
        self._camera_worker.match_frame_ready.connect(self.on_match_frame_ready)
        self._camera_worker.fatal_error.connect(self.on_fatal_camera_error)
        self._camera_worker.fatal_error.connect(self._camera_thread.quit)
        self._camera_worker.finished.connect(self._camera_thread.quit)
        self._camera_worker.finished.connect(self._camera_worker.deleteLater)
        self._camera_thread.finished.connect(self._camera_thread.deleteLater)
        self._camera_thread.start()

    @Slot(object)
    def on_frame_ready(self, image) -> None:
        self.camera_panel.set_frame(image)

    @Slot(object)
    def on_match_frame_ready(self, frame) -> None:
        if self._matching_worker is None:
            return
        self.match_frame_requested.emit(frame)

    @Slot(str)
    def on_fatal_camera_error(self, message: str) -> None:
        logger.error("Fatal camera error: %s", message)
        QMessageBox.critical(self, "Mimlork", message)
        app = QApplication.instance()
        if app is not None:
            app.quit()

    @Slot(object)
    def on_match_ready(self, result: MatchResult | None) -> None:
        if result is None:
            return
        if self._current_asset_id is not None and result.similarity < self.runtime_config.min_similarity:
            return
        self.update_meme(result)

    def update_meme(self, result: MatchResult) -> None:
        if result.asset_id == self._current_asset_id:
            return
        self._current_asset_id = result.asset_id
        self.meme_panel.set_image(result.file)
        logger.info("Displayed meme '%s' (similarity %.3f)", result.asset_id, result.similarity)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._stop_workers()
        super().closeEvent(event)

    def _build_matching_index(self, pack_dir: Path) -> None:
        store = MemeStore(pack_dir)
        assets = store.load()
        self._embedder = ImageEmbedder()
        index = MemeEmbeddingIndex(self._embedder)
        index.build(assets)
        if index.size == 0:
            logger.error(
                "The meme index is empty; add valid images to %s and update manifest.json",
                pack_dir / "images",
            )

        self._matching_worker = MatchingWorker(index)
        self._matching_thread = QThread(self)
        self._matching_worker.moveToThread(self._matching_thread)
        self.match_frame_requested.connect(self._matching_worker.process_frame)
        self._matching_worker.match_ready.connect(self.on_match_ready)
        self._matching_thread.finished.connect(self._matching_worker.deleteLater)
        self._matching_thread.start()

    def _stop_workers(self) -> None:
        if self._camera_worker is not None:
            self._camera_worker.stop()
        if self._camera_thread is not None:
            self._camera_thread.quit()
            if not self._camera_thread.wait(2500):
                logger.warning("Camera thread did not stop within 2.5 seconds")
            self._camera_thread = None
            self._camera_worker = None

        if self._matching_thread is not None:
            self._matching_thread.quit()
            if not self._matching_thread.wait(2500):
                logger.warning("Matching thread did not stop within 2.5 seconds")
            self._matching_thread = None
            self._matching_worker = None

        if self._embedder is not None:
            self._embedder.close()
            self._embedder = None


def build_dark_stylesheet() -> str:
    return """
        QMainWindow {
            background: #09090b;
        }
        QWidget {
            background: #09090b;
            color: #f4f4f5;
        }
        QMessageBox {
            background: #141418;
        }
        QMessageBox QLabel {
            color: #f4f4f5;
        }
        QMessageBox QPushButton {
            background: #24242b;
            border: 1px solid #3f3f46;
            border-radius: 6px;
            color: #f4f4f5;
            min-width: 72px;
            min-height: 28px;
        }
    """


def center_window(window: QMainWindow) -> None:
    screen = QGuiApplication.primaryScreen()
    if screen is None:
        return
    frame = window.frameGeometry()
    frame.moveCenter(screen.availableGeometry().center())
    window.move(frame.topLeft())
