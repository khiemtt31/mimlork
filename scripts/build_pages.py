from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from app.paths import project_root


_SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_SITE_FILES = ("index.html", "styles.css", "app.js")
_ARTIFACT_MARKER = ".mimlork-pages-artifact"
_SCENARIOS = (
    {
        "id": "sample-thinking",
        "label": "Thinking pose",
        "matches": (
            ("thinking-baby", 0.92),
            ("confused-closeup", 0.78),
            ("stunned-webcam-stare", 0.61),
        ),
    },
    {
        "id": "sample-stop",
        "label": "Stop gesture",
        "matches": (
            ("stop-hand", 0.95),
            ("timeout-gesture", 0.72),
            ("hands-up-surrender", 0.58),
        ),
    },
    {
        "id": "sample-surrender",
        "label": "Hands up",
        "matches": (
            ("hands-up-surrender", 0.94),
            ("timeout-gesture", 0.76),
            ("awestruck-looking-up", 0.57),
        ),
    },
    {
        "id": "sample-awestruck",
        "label": "Looking up",
        "matches": (
            ("awestruck-looking-up", 0.93),
            ("stunned-webcam-stare", 0.79),
            ("thinking-baby", 0.60),
        ),
    },
    {
        "id": "sample-confused",
        "label": "Confused close-up",
        "matches": (
            ("confused-closeup", 0.90),
            ("thinking-baby", 0.73),
            ("stunned-webcam-stare", 0.67),
        ),
    },
)


def build_pages(root: Path, output: Path) -> dict[str, Any]:
    root = root.resolve()
    output = output.resolve()
    site_source = root / "site"
    pack = root / "memes" / "pin-memes"
    manifest = pack / "manifest.json"

    if output in {root, Path(output.anchor), Path.home().resolve()}:
        raise RuntimeError(f"Refusing unsafe Pages output path: {output}")
    if output.exists() and (
        not output.is_dir() or not (output / _ARTIFACT_MARKER).is_file()
    ):
        raise RuntimeError(
            f"Refusing to replace an unrecognized Pages output: {output}"
        )

    representatives = _load_representatives(manifest, pack)
    demo_data = {
        "memes": [
            {
                "id": asset["id"],
                "name": asset["name"],
                "file": f"assets/memes/{asset['id']}{asset['source'].suffix.lower()}",
            }
            for asset in representatives
        ],
        "scenarios": _available_scenarios(
            {asset["id"] for asset in representatives}
        ),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix="mimlork-pages-", dir=output.parent)
    ).resolve()
    try:
        for file_name in _SITE_FILES:
            source = site_source / file_name
            if not source.is_file():
                raise RuntimeError(f"Pages source file is missing: {source}")
            shutil.copyfile(source, staging / file_name)

        meme_output = staging / "assets" / "memes"
        meme_output.mkdir(parents=True)
        for asset, published in zip(
            representatives, demo_data["memes"], strict=True
        ):
            shutil.copyfile(asset["source"], staging / published["file"])

        serialized = json.dumps(demo_data, indent=2, ensure_ascii=True)
        (staging / "demo-data.json").write_text(
            f"{serialized}\n", encoding="utf-8"
        )
        (staging / "demo-data.js").write_text(
            f"window.MIMLORK_DEMO_DATA = {serialized};\n",
            encoding="utf-8",
        )
        (staging / ".nojekyll").touch()
        (staging / _ARTIFACT_MARKER).touch()
        _replace_artifact(staging, output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return demo_data


def _replace_artifact(staging: Path, output: Path) -> None:
    if not output.exists():
        os.replace(staging, output)
        return

    backup = Path(
        tempfile.mkdtemp(prefix="mimlork-pages-backup-", dir=output.parent)
    ).resolve()
    backup.rmdir()
    os.replace(output, backup)
    try:
        os.replace(staging, output)
    except Exception:
        os.replace(backup, output)
        raise
    else:
        shutil.rmtree(backup, ignore_errors=True)


def _load_representatives(
    manifest: Path, pack: Path
) -> list[dict[str, Any]]:
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RuntimeError(f"Meme manifest is missing: {manifest}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Meme manifest is invalid JSON: {manifest}") from exc

    assets = payload.get("assets") if isinstance(payload, dict) else None
    if not isinstance(assets, list) or not assets:
        raise RuntimeError("Meme manifest must contain a non-empty assets list")

    resolved_pack = pack.resolve()
    representatives: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(assets):
        if not isinstance(item, dict):
            raise RuntimeError(f"Meme manifest asset {index} must be an object")
        asset_id = item.get("id")
        relative_file = item.get("file")
        name = item.get("name")
        if not isinstance(asset_id, str) or not _ID_PATTERN.fullmatch(asset_id):
            raise RuntimeError(
                f"Meme manifest asset {index} has an unsafe id: {asset_id!r}"
            )
        if not isinstance(relative_file, str) or not relative_file:
            raise RuntimeError(
                f"Meme manifest asset {index} must provide a file"
            )
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise RuntimeError(
                f"Meme manifest asset {index} has an invalid name"
            )

        source = (pack / relative_file).resolve()
        try:
            source.relative_to(resolved_pack)
        except ValueError as exc:
            raise RuntimeError(
                f"Meme manifest asset escapes the pack: {relative_file}"
            ) from exc
        if source.suffix.lower() not in _SUPPORTED_IMAGE_SUFFIXES:
            raise RuntimeError(
                f"Meme manifest asset has an unsupported format: {relative_file}"
            )
        if not source.is_file():
            raise RuntimeError(f"Meme image is missing: {source}")

        representatives.setdefault(
            asset_id,
            {
                "id": asset_id,
                "name": name.strip() if name else _title_case(asset_id),
                "source": source,
            },
        )

    return list(representatives.values())


def _available_scenarios(available_ids: set[str]) -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []
    for scenario in _SCENARIOS:
        matches = [
            {"id": asset_id, "score": score}
            for asset_id, score in scenario["matches"]
            if asset_id in available_ids
        ]
        if matches:
            scenarios.append(
                {
                    "id": scenario["id"],
                    "label": scenario["label"],
                    "matches": matches,
                }
            )
    if not scenarios:
        raise RuntimeError("No browser demo scenarios match the meme manifest")
    return scenarios


def _title_case(asset_id: str) -> str:
    return " ".join(part.capitalize() for part in asset_id.split("-"))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the static Mimlork GitHub Pages artifact."
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory to create or refresh with the Pages artifact.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    data = build_pages(project_root(), args.output)
    print(
        f"Built {args.output} with {len(data['memes'])} memes "
        f"and {len(data['scenarios'])} demo scenarios."
    )


if __name__ == "__main__":
    main()
