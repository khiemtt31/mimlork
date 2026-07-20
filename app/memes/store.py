from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from app.models import MemeAsset


logger = logging.getLogger(__name__)


class MemeStore:
    _supported_suffixes = {".png", ".jpg", ".jpeg", ".webp"}

    def __init__(self, pack_dir: Path) -> None:
        self._pack_dir = pack_dir.resolve()
        self._assets: list[MemeAsset] = []

    def load(self) -> list[MemeAsset]:
        manifest_path = self._pack_dir / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            logger.error("Meme manifest was not found: %s", manifest_path)
            self._assets = []
            return []
        except json.JSONDecodeError as exc:
            logger.error("Meme manifest is invalid JSON at line %d: %s", exc.lineno, manifest_path)
            self._assets = []
            return []

        if not isinstance(manifest, dict):
            logger.error("Meme manifest must contain a JSON object: %s", manifest_path)
            self._assets = []
            return []

        entries = manifest.get("assets")
        if not isinstance(entries, list):
            logger.error("Meme manifest field 'assets' must be a list: %s", manifest_path)
            self._assets = []
            return []

        assets: list[MemeAsset] = []
        seen_files: set[Path] = set()
        for position, entry in enumerate(entries):
            asset = self._parse_entry(entry, seen_files, position)
            if asset is not None:
                seen_files.add(asset.file)
                assets.append(asset)

        self._assets = assets
        self._warn_for_unlisted_images(assets)
        if assets:
            logger.info("Loaded %d meme assets from %s", len(assets), self._pack_dir)
        else:
            logger.warning("No valid meme assets were loaded from %s", self._pack_dir)
        return list(self._assets)

    def all_assets(self) -> list[MemeAsset]:
        return list(self._assets)

    def _parse_entry(
        self, entry: Any, seen_files: set[Path], position: int
    ) -> MemeAsset | None:
        allowed_keys = {"id", "file", "name"}
        if (
            not isinstance(entry, dict)
            or not {"id", "file"}.issubset(entry)
            or not set(entry).issubset(allowed_keys)
        ):
            logger.warning(
                "Ignoring meme manifest entry %d: expected 'id', 'file', and optional 'name'",
                position,
            )
            return None

        asset_id = entry["id"]
        relative_file = entry["file"]
        if not isinstance(asset_id, str) or not asset_id.strip():
            logger.warning("Ignoring meme manifest entry %d: invalid id", position)
            return None
        if not isinstance(relative_file, str) or not relative_file.strip():
            logger.warning("Ignoring meme manifest entry %d: invalid file path", position)
            return None

        path = (self._pack_dir / relative_file).resolve()
        if not _is_relative_to(path, self._pack_dir):
            logger.warning("Ignoring meme asset outside pack directory: %s", relative_file)
            return None
        if path.suffix.lower() not in self._supported_suffixes:
            logger.warning("Ignoring meme asset with unsupported extension: %s", relative_file)
            return None
        if not path.is_file():
            logger.warning("Ignoring missing meme asset: %s", relative_file)
            return None
        if path in seen_files:
            logger.warning("Ignoring duplicate meme file: %s", relative_file)
            return None

        configured_name = entry.get("name")
        if configured_name is not None and (
            not isinstance(configured_name, str) or not configured_name.strip()
        ):
            logger.warning("Ignoring meme manifest entry %d: invalid name", position)
            return None
        name = configured_name.strip() if configured_name else _display_name(asset_id)
        return MemeAsset(id=asset_id.strip(), name=name, file=path)

    def _warn_for_unlisted_images(self, assets: list[MemeAsset]) -> None:
        indexed_files = {asset.file for asset in assets}
        unlisted_files = sorted(
            path.name
            for path in self._pack_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in self._supported_suffixes
            and path.resolve() not in indexed_files
        )
        if unlisted_files:
            logger.warning(
                "Meme images not listed in manifest.json will not be indexed: %s",
                ", ".join(unlisted_files),
            )


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _display_name(asset_id: str) -> str:
    return asset_id.replace("-", " ").replace("_", " ").title()
