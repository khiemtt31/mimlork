from __future__ import annotations

import logging

from PySide6.QtCore import QThread, Signal, Slot
from PySide6.QtGui import QCloseEvent, QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.camera.worker import CameraWorker
from app.embeddings.database import MemeEmbeddingDatabase
from app.embeddings.encoder import GestureEncoder
from app.memes.matcher import MemeMatcher
from app.memes.store import MemeStore
from app.models import MatchResult, MatchUpdate, RuntimeConfig
from app.ui.camera_panel import CameraPanel
from app.ui.meme_panel import MemePanel
from app.workers.inference import InferenceWorker, LatestFrameGate


logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    match_frame_requested = Signal(object)
    rebuild_embeddings_requested = Signal()

    def __init__(self, runtime_config: RuntimeConfig) -> None:
        super().__init__()
        self.runtime_config = runtime_config
        self.setWindowTitle("Mimlork")
        self.setStyleSheet(build_dark_stylesheet())

        self.meme_panel = MemePanel(self)
        self.camera_panel = CameraPanel(self)
        self.camera_panel.viewport_changed.connect(self.on_camera_viewport_changed)
        self.meme_panel.set_placeholder()
        self.camera_panel.set_placeholder()

        self.meme_name_label = QLabel("No confident meme match")
        self.meme_name_label.setObjectName("memeName")
        self.score_label = QLabel("Similarity: —")
        self.status_label = QLabel("Loading model and embeddings…")
        self.status_label.setObjectName("statusLabel")
        self.model_label = QLabel(f"Model: {GestureEncoder.MODEL_NAME}")
        self.database_label = QLabel("Embeddings: loading…")
        self.debug_label = QLabel("Top matches will appear here")
        self.debug_label.setObjectName("debugLabel")
        self.debug_label.setWordWrap(True)

        self.start_button = QPushButton("Start camera")
        self.stop_button = QPushButton("Stop camera")
        self.rebuild_button = QPushButton("Rebuild embeddings")
        self.start_button.clicked.connect(self.start_camera)
        self.stop_button.clicked.connect(self.stop_camera)
        self.rebuild_button.clicked.connect(self.rebuild_embeddings)

        left_layout = QVBoxLayout()
        left_layout.setSpacing(10)
        left_layout.addWidget(self.meme_panel, 1)
        left_layout.addWidget(self.meme_name_label)
        left_layout.addWidget(self.score_label)

        controls = QHBoxLayout()
        controls.addWidget(self.start_button)
        controls.addWidget(self.stop_button)
        controls.addWidget(self.rebuild_button)

        right_layout = QVBoxLayout()
        right_layout.setSpacing(8)
        right_layout.addWidget(self.camera_panel, 1)
        right_layout.addLayout(controls)
        right_layout.addWidget(self.status_label)
        right_layout.addWidget(self.model_label)
        right_layout.addWidget(self.database_label)
        right_layout.addWidget(self.debug_label)

        central = QWidget(self)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(20)
        layout.addLayout(left_layout, 1)
        layout.addLayout(right_layout, 1)
        self.setCentralWidget(central)

        self._camera_worker: CameraWorker | None = None
        self._camera_thread: QThread | None = None
        self._matching_thread: QThread | None = None
        self._matching_worker: InferenceWorker | None = None
        self._encoder: GestureEncoder | None = None
        self._current_asset_id: str | None = None
        self._frame_gate = LatestFrameGate()
        self._rebuild_in_progress = False

        self._build_matching_pipeline()
        self._sync_camera_buttons()

    @Slot()
    def start_camera(self) -> None:
        if self._camera_thread is not None:
            return
        logger.info("Camera started")
        self.status_label.setText("Starting camera…")
        self._camera_worker = CameraWorker(self.runtime_config)
        self._camera_worker.set_viewport(self.camera_panel.viewport)
        thread = QThread(self)
        self._camera_thread = thread
        self._camera_worker.moveToThread(thread)
        thread.started.connect(self._camera_worker.start)
        self._camera_worker.frame_ready.connect(self.on_frame_ready)
        self._camera_worker.match_frame_ready.connect(self.on_match_frame_ready)
        self._camera_worker.fatal_error.connect(self.on_fatal_camera_error)
        self._camera_worker.finished.connect(thread.quit)
        self._camera_worker.finished.connect(self._camera_worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._on_camera_stopped)
        thread.start()
        self._sync_camera_buttons()

    @Slot()
    def stop_camera(self) -> None:
        if self._camera_worker is None:
            return
        self.status_label.setText("Stopping camera…")
        self._camera_worker.stop()
        self.stop_button.setEnabled(False)

    @Slot(object)
    def on_frame_ready(self, image) -> None:
        self.camera_panel.set_frame(image)

    @Slot(object)
    def on_match_frame_ready(self, frame) -> None:
        if self._matching_worker is None or self._rebuild_in_progress:
            return
        dispatch = self._frame_gate.submit(frame)
        if dispatch is not None:
            self.match_frame_requested.emit(dispatch)

    @Slot(object)
    def on_camera_viewport_changed(self, viewport) -> None:
        if self._camera_worker is not None:
            self._camera_worker.set_viewport(viewport)

    @Slot(str)
    def on_fatal_camera_error(self, message: str) -> None:
        logger.error("Fatal camera error: %s", message)
        self.status_label.setText(message)
        QMessageBox.critical(self, "Mimlork", message)

    @Slot(object)
    def on_match_ready(self, update: MatchUpdate) -> None:
        try:
            self.status_label.setText(update.status)
            self._show_top_matches(update)
            if update.selected is None:
                self.meme_name_label.setText("No confident meme match")
                self.score_label.setText("Similarity: —")
            else:
                self.update_meme(update.selected)
        finally:
            pending = self._frame_gate.complete()
            if pending is not None and not self._rebuild_in_progress:
                self.match_frame_requested.emit(pending)

    def update_meme(self, result: MatchResult) -> None:
        self.meme_name_label.setText(result.name)
        self.score_label.setText(f"Similarity: {result.similarity:.3f}")
        if result.asset_id != self._current_asset_id:
            self._current_asset_id = result.asset_id
            self.meme_panel.set_image(result.file)
            logger.info(
                "Displayed meme '%s' (similarity %.3f, margin %.3f)",
                result.asset_id,
                result.similarity,
                result.margin,
            )

    @Slot()
    def rebuild_embeddings(self) -> None:
        if self._matching_worker is None or self._rebuild_in_progress:
            return
        self._rebuild_in_progress = True
        self._frame_gate.reset()
        self.rebuild_button.setEnabled(False)
        self.status_label.setText("Rebuilding meme embeddings…")
        self.rebuild_embeddings_requested.emit()

    @Slot(bool, str, int)
    def on_rebuild_finished(self, success: bool, message: str, count: int) -> None:
        self._rebuild_in_progress = False
        self.rebuild_button.setEnabled(True)
        self.status_label.setText(message)
        self.database_label.setText(f"Embeddings: {count} memes ready")
        if not success:
            QMessageBox.warning(self, "Mimlork", message)

    @Slot()
    def _on_camera_stopped(self) -> None:
        logger.info("Camera stopped")
        self._camera_thread = None
        self._camera_worker = None
        self._frame_gate.reset()
        self.camera_panel.set_placeholder()
        self.status_label.setText("Camera stopped")
        self._sync_camera_buttons()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._stop_workers()
        super().closeEvent(event)

    def _build_matching_pipeline(self) -> None:
        store = MemeStore(self.runtime_config.meme_directory)
        assets = store.load()
        self._encoder = GestureEncoder(self.runtime_config.model_file)
        database = MemeEmbeddingDatabase(
            self._encoder, self.runtime_config.embedding_file
        )
        rebuilt = database.load_or_rebuild(assets)
        if database.reference_count == 0:
            logger.error(
                "The embedding database is empty; add valid images to %s",
                self.runtime_config.meme_directory,
            )
        self.database_label.setText(
            f"Embeddings: {database.meme_count} memes / {database.reference_count} vectors"
        )
        self.status_label.setText(
            "Embedding database rebuilt" if rebuilt else "Model and embeddings ready"
        )

        matcher = MemeMatcher(self._encoder, database)
        self._matching_worker = InferenceWorker(
            matcher,
            database,
            assets,
            top_k=self.runtime_config.top_k,
            history_size=self.runtime_config.result_history_size,
            min_similarity=self.runtime_config.min_similarity,
            switch_margin=self.runtime_config.min_switch_margin,
        )
        thread = QThread(self)
        self._matching_thread = thread
        self._matching_worker.moveToThread(thread)
        self.match_frame_requested.connect(self._matching_worker.process_frame)
        self.rebuild_embeddings_requested.connect(
            self._matching_worker.rebuild_database
        )
        self._matching_worker.match_ready.connect(self.on_match_ready)
        self._matching_worker.rebuild_finished.connect(self.on_rebuild_finished)
        thread.finished.connect(self._matching_worker.deleteLater)
        thread.start()

    def _show_top_matches(self, update: MatchUpdate) -> None:
        if not update.top_matches:
            self.debug_label.setText("Top matches: —")
            return
        values = " · ".join(
            f"{index}. {item.name} {item.similarity:.3f}"
            for index, item in enumerate(update.top_matches, start=1)
        )
        total_ms = update.frame_embedding_ms + update.search_ms
        self.debug_label.setText(f"Top matches: {values}\nMatch time: {total_ms:.1f} ms")

    def _sync_camera_buttons(self) -> None:
        running = self._camera_thread is not None
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running)

    def _stop_workers(self) -> None:
        self._frame_gate.reset()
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

        if self._encoder is not None:
            self._encoder.close()
            self._encoder = None


def build_dark_stylesheet() -> str:
    return """
        QMainWindow, QWidget {
            background: #09090b;
            color: #f4f4f5;
        }
        QLabel#memeName {
            font-size: 20px;
            font-weight: 700;
        }
        QLabel#statusLabel {
            color: #a1a1aa;
        }
        QLabel#debugLabel {
            color: #71717a;
            font-size: 11px;
        }
        QPushButton {
            background: #24242b;
            border: 1px solid #3f3f46;
            border-radius: 7px;
            color: #f4f4f5;
            min-height: 30px;
            padding: 0 10px;
        }
        QPushButton:hover { background: #33333b; }
        QPushButton:disabled { color: #71717a; background: #18181d; }
        QMessageBox { background: #141418; }
    """


def center_window(window: QMainWindow) -> None:
    screen = QGuiApplication.primaryScreen()
    if screen is None:
        return
    frame = window.frameGeometry()
    frame.moveCenter(screen.availableGeometry().center())
    window.move(frame.topLeft())
