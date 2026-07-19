from __future__ import annotations

import logging
from pathlib import Path

from app.models import MemeAsset, MatchResult
from app.similarity.embedder import ImageEmbedder
from app.similarity.matcher import GestureDescriptor, gesture_similarity


logger = logging.getLogger(__name__)


class MemeEmbeddingIndex:
    def __init__(self, embedder: ImageEmbedder) -> None:
        self._embedder = embedder
        self._embeddings: dict[str, tuple[GestureDescriptor, ...]] = {}
        self._files: dict[str, Path] = {}

    def build(self, assets: list[MemeAsset]) -> None:
        self._embeddings.clear()
        self._files.clear()
        for asset in assets:
            try:
                variants = self._embedder.embed_image_variants(asset.file)
            except ValueError as exc:
                logger.warning("Skipping unreadable meme asset %s: %s", asset.id, exc)
                continue
            self._embeddings[asset.id] = variants
            self._files[asset.id] = asset.file
        logger.info("Built similarity index with %d meme embeddings", self.size)

    @property
    def size(self) -> int:
        return len(self._embeddings)

    def search(self, frame_vector: GestureDescriptor) -> MatchResult | None:
        scored_assets: list[tuple[float, str]] = []
        for asset_id, variants in self._embeddings.items():
            similarity = max(
                gesture_similarity(frame_vector, variant) for variant in variants
            )
            scored_assets.append((similarity, asset_id))

        if not scored_assets:
            return None

        scored_assets.sort(reverse=True)
        best_similarity, best_id = scored_assets[0]
        runner_up_similarity = scored_assets[1][0] if len(scored_assets) > 1 else 0.0
        return MatchResult(
            asset_id=best_id,
            file=self._files[best_id],
            similarity=best_similarity,
            margin=best_similarity - runner_up_similarity,
        )

    def search_frame(self, frame) -> MatchResult | None:
        frame_vector = self._embedder.embed_frame(frame)
        return self.search(frame_vector)
