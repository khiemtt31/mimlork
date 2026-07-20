from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.models import RuntimeConfig
from app.paths import project_root


def load_runtime_config(path: Path) -> RuntimeConfig:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RuntimeError(f"Runtime config not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Runtime config is invalid JSON: {path}") from exc

    if not isinstance(data, dict):
        raise RuntimeError(f"Runtime config must contain a JSON object: {path}")

    config = RuntimeConfig(
        camera_index=_int(data, "camera_index"),
        requested_width=_int(data, "requested_width"),
        requested_height=_int(data, "requested_height"),
        detection_width=_int(data, "detection_width"),
        match_interval_ms=_int(data, "match_interval_ms"),
        min_similarity=_float(data, "min_similarity"),
        min_switch_margin=_float(data, "min_switch_margin"),
        result_history_size=_int(data, "result_history_size"),
        top_k=_int(data, "top_k"),
        model_file=_project_path(data, "model_file"),
        meme_directory=_project_path(data, "meme_directory"),
        embedding_file=_project_path(data, "embedding_file"),
    )
    _validate(config)
    return config


def _int(data: dict[str, Any], key: str) -> int:
    value = data.get(key)
    if type(value) is not int:
        raise RuntimeError(f"Runtime config field '{key}' must be an integer")
    return value


def _float(data: dict[str, Any], key: str) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise RuntimeError(f"Runtime config field '{key}' must be a number")
    return float(value)


def _project_path(data: dict[str, Any], key: str) -> Path:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError(f"Runtime config field '{key}' must be a path string")
    path = (project_root() / value).resolve()
    try:
        path.relative_to(project_root())
    except ValueError as exc:
        raise RuntimeError(
            f"Runtime config field '{key}' must stay inside the project directory"
        ) from exc
    return path


def _validate(config: RuntimeConfig) -> None:
    if config.camera_index != 0:
        raise RuntimeError("Runtime config field 'camera_index' must be 0 for the MVP")
    if config.requested_width <= 0 or config.requested_height <= 0:
        raise RuntimeError("Requested camera dimensions must be positive")
    if config.detection_width <= 0:
        raise RuntimeError("Runtime config field 'detection_width' must be positive")
    if config.match_interval_ms < 0:
        raise RuntimeError(
            "Runtime config field 'match_interval_ms' must be zero or positive"
        )
    if not 0.0 <= config.min_similarity <= 1.0:
        raise RuntimeError("Runtime config field 'min_similarity' must be between 0 and 1")
    if not 0.0 <= config.min_switch_margin <= 1.0:
        raise RuntimeError("Runtime config field 'min_switch_margin' must be between 0 and 1")
    if config.result_history_size < 1:
        raise RuntimeError("Runtime config field 'result_history_size' must be positive")
    if config.top_k < 1:
        raise RuntimeError("Runtime config field 'top_k' must be positive")
