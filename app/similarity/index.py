from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from app.models import MemeAsset, MatchResult
from app.similarity.embedder import ImageEmbedder
from app.similarity.matcher import cosine_similarity


logger = logging.getLogger(__name__)


class MemeEmbeddingIndex:
    def __init__(self, embedder: ImageEmbedder) -> None:
        self._embedder = embedder
        self._embeddings: dict[str, np.ndarray] = {}
        self._files: dict[str, Path] = {}

    def build(self, assets: list[MemeAsset]) -> None:
        self._embeddings.clear()
        self._files.clear()
        for asset in assets:
            try:
                vector = self._embedder.embed_image_file(asset.file)
            except ValueError as exc:
                logger.warning("Skipping unreadable meme asset %s: %s", asset.id, exc)
                continue
            self._embeddings[asset.id] = vector
            self._files[asset.id] = asset.file
        logger.info("Built similarity index with %d meme embeddings", self.size)

    @property
    def size(self) -> int:
        return len(self._embeddings)

    def search(self, frame_vector: np.ndarray) -> MatchResult | None:
        best_id: str | None = None
        best_similarity = -1.0
        for asset_id, vector in self._embeddings.items():
            similarity = cosine_similarity(frame_vector, vector)
            if similarity > best_similarity:
                best_id = asset_id
                best_similarity = similarity

        if best_id is None:
            return None

        return MatchResult(
            asset_id=best_id,
            file=self._files[best_id],
            similarity=best_similarity,
        )

    def search_frame(self, frame) -> MatchResult | None:
        frame_vector = self._embedder.embed_frame(frame)
        return self.search(frame_vector)
