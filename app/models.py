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
    result_history_size: int
    top_k: int
    model_file: Path
    meme_directory: Path
    embedding_file: Path


@dataclass(frozen=True)
class MemeAsset:
    id: str
    name: str
    file: Path


@dataclass(frozen=True)
class MatchResult:
    asset_id: str
    name: str
    file: Path
    similarity: float
    margin: float = 0.0


@dataclass(frozen=True)
class MatchUpdate:
    selected: MatchResult | None
    top_matches: tuple[MatchResult, ...]
    frame_embedding_ms: float
    search_ms: float
    status: str
