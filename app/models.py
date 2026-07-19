from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimeConfig:
    camera_index: int
    requested_width: int
    requested_height: int
    detection_width: int
    match_interval_ms: int
    min_similarity: float
    min_switch_margin: float


@dataclass(frozen=True)
class MemeAsset:
    id: str
    file: Path


@dataclass(frozen=True)
class ImageEmbedding:
    asset_id: str
    vector: list[float]


@dataclass(frozen=True)
class MatchResult:
    asset_id: str
    file: Path
    similarity: float
    margin: float = 0.0
