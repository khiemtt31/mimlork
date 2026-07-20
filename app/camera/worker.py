from __future__ import annotations

import logging
import threading
import time

import cv2
from PySide6.QtCore import QObject, Signal, Slot

from app.camera.conversion import cv_bgr_to_qimage, resize_for_matching
from app.camera.viewport import CameraViewport, crop_frame_to_viewport
from app.models import RuntimeConfig


logger = logging.getLogger(__name__)


class CameraWorker(QObject):
    frame_ready = Signal(object)
    match_frame_ready = Signal(object)
    fatal_error = Signal(str)
    finished = Signal()

    def __init__(self, config: RuntimeConfig) -> None:
        super().__init__()
        self._config = config
        self._stop_event = threading.Event()
        self._capture: cv2.VideoCapture | None = None
        self._last_match_emit = 0.0
        self._match_interval_seconds = config.match_interval_ms / 1000.0
        self._viewport = CameraViewport()
        self._viewport_lock = threading.Lock()

    @Slot()
    def start(self) -> None:
        self._stop_event.clear()
        try:
            try:
                self._capture = self._open_capture()
                self._read_loop()
            except RuntimeError:
                return
        finally:
            if self._capture is not None:
                self._capture.release()
                self._capture = None
            self.finished.emit()

    @Slot()
    def stop(self) -> None:
        self._stop_event.set()

    @Slot(object)
    def set_viewport(self, viewport: CameraViewport) -> None:
        with self._viewport_lock:
            self._viewport = viewport.bounded()

    def _open_capture(self) -> cv2.VideoCapture:
        capture = cv2.VideoCapture(self._config.camera_index)
        if not capture.isOpened():
            capture.release()
            capture = cv2.VideoCapture(self._config.camera_index, cv2.CAP_AVFOUNDATION)

        if not capture.isOpened():
            self.fatal_error.emit("The default camera could not be opened.")
            raise RuntimeError("Camera could not be opened")

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.requested_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.requested_height)
        logger.info(
            "Camera opened at %dx%d (requested %dx%d)",
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            self._config.requested_width,
            self._config.requested_height,
        )
        return capture

    def _read_loop(self) -> None:
        if self._capture is None:
            return

        failed_reads = 0
        while not self._stop_event.is_set():
            ok, frame = self._capture.read()
            if not ok or frame is None:
                failed_reads += 1
                if failed_reads >= 30:
                    self.fatal_error.emit("The default camera stopped returning frames.")
                    break
                time.sleep(0.03)
                continue

            failed_reads = 0
            mirrored = cv2.flip(frame, 1)
            logger.debug("Frame captured")
            self.frame_ready.emit(cv_bgr_to_qimage(mirrored))

            now = time.monotonic()
            if (
                self._match_interval_seconds == 0.0
                or now - self._last_match_emit >= self._match_interval_seconds
            ):
                self._last_match_emit = now
                with self._viewport_lock:
                    viewport = self._viewport
                visible_frame = crop_frame_to_viewport(mirrored, viewport)
                match_frame = resize_for_matching(
                    visible_frame, self._config.detection_width
                )
                self.match_frame_ready.emit(match_frame.copy())

            time.sleep(0.001)
