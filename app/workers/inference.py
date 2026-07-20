from __future__ import annotations

import logging

from PySide6.QtCore import QObject, Signal, Slot

from app.embeddings.database import MemeEmbeddingDatabase
from app.embeddings.encoder import NoSubjectError
from app.embeddings.similarity import TemporalStabilizer
from app.memes.matcher import MemeMatcher
from app.models import MatchUpdate, MemeAsset


logger = logging.getLogger(__name__)


class LatestFrameGate:
    """Allow one active inference and retain only the newest pending frame."""

    def __init__(self) -> None:
        self._busy = False
        self._pending = None

    @property
    def busy(self) -> bool:
        return self._busy

    def submit(self, frame):
        if self._busy:
            self._pending = frame
            return None
        self._busy = True
        return frame

    def complete(self):
        if self._pending is not None:
            frame = self._pending
            self._pending = None
            return frame
        self._busy = False
        return None

    def reset(self) -> None:
        self._busy = False
        self._pending = None


class InferenceWorker(QObject):
    match_ready = Signal(object)
    rebuild_finished = Signal(bool, str, int)

    def __init__(
        self,
        matcher: MemeMatcher,
        database: MemeEmbeddingDatabase,
        assets: list[MemeAsset],
        *,
        top_k: int,
        history_size: int,
        min_similarity: float,
        switch_margin: float,
    ) -> None:
        super().__init__()
        self._matcher = matcher
        self._database = database
        self._assets = list(assets)
        self._top_k = top_k
        self._stabilizer = TemporalStabilizer(
            history_size, min_similarity, switch_margin
        )

    @Slot(object)
    def process_frame(self, frame) -> None:
        try:
            matches, embedding_ms, search_ms = self._matcher.match(
                frame, top_k=self._top_k
            )
            selected = self._stabilizer.update(matches)
            if selected is None:
                status = "No confident meme match"
                if matches:
                    logger.info(
                        "Result rejected below threshold: %s %.3f",
                        matches[0].asset_id,
                        matches[0].similarity,
                    )
            elif matches and selected.asset_id != matches[0].asset_id:
                status = f"Keeping stable match: {selected.name}"
            else:
                status = f"Best meme selected: {selected.name}"
            update = MatchUpdate(
                selected=selected,
                top_matches=matches,
                frame_embedding_ms=embedding_ms,
                search_ms=search_ms,
                status=status,
            )
        except NoSubjectError:
            selected = self._stabilizer.update(())
            update = MatchUpdate(
                selected=selected,
                top_matches=(),
                frame_embedding_ms=0.0,
                search_ms=0.0,
                status="No person detected",
            )
        except (ValueError, RuntimeError) as exc:
            logger.warning("Could not match camera frame: %s", exc)
            update = MatchUpdate(None, (), 0.0, 0.0, "Frame matching failed")
        except Exception:
            logger.exception("Unexpected matching failure")
            update = MatchUpdate(None, (), 0.0, 0.0, "Frame matching failed")
        self.match_ready.emit(update)

    @Slot()
    def rebuild_database(self) -> None:
        try:
            self._database.rebuild(self._assets)
        except Exception as exc:
            logger.exception("Embedding database rebuild failed")
            self.rebuild_finished.emit(False, str(exc), self._database.meme_count)
            return
        self._stabilizer.reset()
        self.rebuild_finished.emit(
            True,
            f"Embedding database rebuilt: {self._database.meme_count} memes",
            self._database.meme_count,
        )
