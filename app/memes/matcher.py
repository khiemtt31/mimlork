from __future__ import annotations

import logging
import time

import numpy as np

from app.embeddings.database import MemeEmbeddingDatabase
from app.embeddings.encoder import GestureEncoder
from app.models import MatchResult


logger = logging.getLogger(__name__)


class MemeMatcher:
    def __init__(self, encoder: GestureEncoder, database: MemeEmbeddingDatabase) -> None:
        self._encoder = encoder
        self._database = database

    def match(
        self, frame: np.ndarray, *, top_k: int
    ) -> tuple[tuple[MatchResult, ...], float, float]:
        total_started = time.perf_counter()
        embedding_started = time.perf_counter()
        vector = self._encoder.encode_image(frame, require_detected_subject=True)
        embedding_ms = (time.perf_counter() - embedding_started) * 1000.0
        logger.debug("Frame embedding generated in %.1f ms", embedding_ms)

        search_started = time.perf_counter()
        matches = self._database.search(vector, top_k)
        search_ms = (time.perf_counter() - search_started) * 1000.0
        logger.debug("Similarity search completed in %.1f ms", search_ms)
        logger.debug(
            "Total frame matching completed in %.1f ms",
            (time.perf_counter() - total_started) * 1000.0,
        )
        return matches, embedding_ms, search_ms
