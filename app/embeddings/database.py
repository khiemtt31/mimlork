from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from app.embeddings.encoder import GestureEncoder
from app.models import MatchResult, MemeAsset
from app.paths import project_root


logger = logging.getLogger(__name__)
_DATABASE_VERSION = 2


@dataclass(frozen=True)
class EmbeddingItem:
    meme_id: str
    name: str
    image_path: str
    variant: str


class MemeEmbeddingDatabase:
    def __init__(self, encoder: GestureEncoder, file: Path) -> None:
        self._encoder = encoder
        self.file = file.resolve()
        self._vectors = np.empty(
            (0, GestureEncoder.EMBEDDING_DIMENSION), dtype=np.float32
        )
        self._items: tuple[EmbeddingItem, ...] = ()

    @property
    def reference_count(self) -> int:
        return len(self._items)

    @property
    def meme_count(self) -> int:
        return len({item.meme_id for item in self._items})

    def load_or_rebuild(self, assets: list[MemeAsset]) -> bool:
        signature = source_signature(assets, self._encoder.model_file)
        if self._load(signature):
            logger.info(
                "Loaded embedding database with %d references across %d memes",
                self.reference_count,
                self.meme_count,
            )
            return False
        self.rebuild(assets, signature=signature)
        return True

    def rebuild(self, assets: list[MemeAsset], *, signature: str | None = None) -> None:
        started = time.perf_counter()
        vectors: list[np.ndarray] = []
        items: list[EmbeddingItem] = []
        for asset in assets:
            data = np.fromfile(str(asset.file), dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if image is None:
                logger.warning("Skipping corrupted meme reference: %s", asset.file)
                continue
            image = np.asarray(image)
            for variant, source in (
                ("original", image),
                ("mirrored", np.asarray(cv2.flip(image, 1))),
            ):
                try:
                    vector = self._encoder.encode_image(source)
                except (ValueError, RuntimeError, cv2.error) as exc:
                    logger.warning(
                        "Skipping unreadable meme reference %s (%s): %s",
                        asset.id,
                        variant,
                        exc,
                    )
                    continue
                vectors.append(vector)
                items.append(
                    EmbeddingItem(
                        meme_id=asset.id,
                        name=asset.name,
                        image_path=_relative_path(asset.file),
                        variant=variant,
                    )
                )

        if vectors:
            self._vectors = np.vstack(vectors).astype(np.float32)
        else:
            self._vectors = np.empty(
                (0, GestureEncoder.EMBEDDING_DIMENSION), dtype=np.float32
            )
        self._items = tuple(items)
        self._save(signature or source_signature(assets, self._encoder.model_file))
        logger.info(
            "Embedding database rebuilt in %.1f ms with %d references across %d memes",
            (time.perf_counter() - started) * 1000.0,
            self.reference_count,
            self.meme_count,
        )

    def search(self, vector: np.ndarray, top_k: int) -> tuple[MatchResult, ...]:
        if self._vectors.size == 0 or not self._items:
            return ()
        query = np.asarray(vector, dtype=np.float32).reshape(-1)
        if query.shape != (self._vectors.shape[1],):
            raise ValueError(
                f"Query dimension {query.size} does not match database dimension "
                f"{self._vectors.shape[1]}"
            )
        scores = np.clip(self._vectors @ query, -1.0, 1.0)
        best_by_meme: dict[str, MatchResult] = {}
        for item, score in zip(self._items, scores, strict=True):
            file = (project_root() / item.image_path).resolve()
            candidate = MatchResult(
                asset_id=item.meme_id,
                name=item.name,
                file=file,
                similarity=float(score),
            )
            previous = best_by_meme.get(item.meme_id)
            if previous is None or candidate.similarity > previous.similarity:
                best_by_meme[item.meme_id] = candidate

        all_ranked = sorted(
            best_by_meme.values(), key=lambda item: (-item.similarity, item.asset_id)
        )
        ranked = all_ranked[:top_k]
        if not all_ranked:
            return ()
        runner_up = all_ranked[1].similarity if len(all_ranked) > 1 else 0.0
        first = ranked[0]
        ranked[0] = MatchResult(
            asset_id=first.asset_id,
            name=first.name,
            file=first.file,
            similarity=first.similarity,
            margin=first.similarity - runner_up,
        )
        return tuple(ranked)

    def _load(self, expected_signature: str) -> bool:
        try:
            with np.load(self.file, allow_pickle=False) as archive:
                vectors = np.asarray(archive["embeddings"], dtype=np.float32)
                metadata = json.loads(str(archive["metadata"].item()))
        except (OSError, KeyError, ValueError, json.JSONDecodeError):
            return False
        if not _valid_metadata(metadata, expected_signature, vectors):
            logger.info("Embedding database is missing, invalid, or stale: %s", self.file)
            return False
        try:
            items = tuple(EmbeddingItem(**item) for item in metadata["items"])
        except (KeyError, TypeError):
            return False
        if len(items) != len(vectors):
            return False
        self._vectors = vectors
        self._items = items
        return True

    def _save(self, signature: str) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "database_version": _DATABASE_VERSION,
            "model_name": GestureEncoder.MODEL_NAME,
            "embedding_dimension": GestureEncoder.EMBEDDING_DIMENSION,
            "created_at": datetime.now(UTC).isoformat(),
            "source_signature": signature,
            "items": [asdict(item) for item in self._items],
        }
        descriptor, temporary_name = tempfile.mkstemp(
            prefix="meme-embeddings-", suffix=".npz", dir=self.file.parent
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            np.savez_compressed(
                temporary,
                embeddings=self._vectors,
                metadata=np.array(json.dumps(metadata, separators=(",", ":"))),
            )
            os.replace(temporary, self.file)
        finally:
            temporary.unlink(missing_ok=True)


def source_signature(assets: list[MemeAsset], model_file: Path) -> str:
    digest = hashlib.sha256()
    digest.update(GestureEncoder.MODEL_NAME.encode())
    digest.update(_hash_file(model_file).encode())
    for asset in sorted(assets, key=lambda item: (item.id, str(item.file))):
        digest.update(asset.id.encode())
        digest.update(asset.name.encode())
        digest.update(_relative_path(asset.file).encode())
        digest.update(_hash_file(asset.file).encode())
    return digest.hexdigest()


def _valid_metadata(metadata: object, signature: str, vectors: np.ndarray) -> bool:
    if not isinstance(metadata, dict):
        return False
    return (
        metadata.get("database_version") == _DATABASE_VERSION
        and metadata.get("model_name") == GestureEncoder.MODEL_NAME
        and metadata.get("embedding_dimension") == GestureEncoder.EMBEDDING_DIMENSION
        and metadata.get("source_signature") == signature
        and isinstance(metadata.get("items"), list)
        and vectors.ndim == 2
        and vectors.shape[1:] == (GestureEncoder.EMBEDDING_DIMENSION,)
        and np.all(np.isfinite(vectors))
        and np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)
    )


def _relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root()))
    except ValueError as exc:
        raise ValueError(f"Meme reference is outside the project: {path}") from exc


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
