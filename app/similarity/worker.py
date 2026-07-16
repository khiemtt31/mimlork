from __future__ import annotations

import logging

from PySide6.QtCore import QObject, Signal, Slot

from app.similarity.index import MemeEmbeddingIndex


logger = logging.getLogger(__name__)


class MatchingWorker(QObject):
    match_ready = Signal(object)

    def __init__(self, index: MemeEmbeddingIndex) -> None:
        super().__init__()
        self._index = index

    @Slot(object)
    def process_frame(self, frame) -> None:
        try:
            result = self._index.search_frame(frame)
        except ValueError as exc:
            logger.warning("Could not describe camera frame: %s", exc)
            result = None
        except Exception:
            logger.exception("Unexpected matching failure")
            result = None
        self.match_ready.emit(result)
