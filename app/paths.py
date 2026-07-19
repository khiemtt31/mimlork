from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def config_path(name: str) -> Path:
    return project_root() / "configs" / name


def default_meme_pack_path() -> Path:
    return project_root() / "memes" / "pin-memes"


def model_path(name: str) -> Path:
    return project_root() / "models" / "opencv" / name
