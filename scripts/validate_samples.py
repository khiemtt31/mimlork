#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from app.config import load_runtime_config
from app.embeddings.database import MemeEmbeddingDatabase
from app.embeddings.encoder import GestureEncoder, NoSubjectError
from app.memes.store import MemeStore
from app.paths import config_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Match offline camera-like samples")
    parser.add_argument("samples", nargs="+", type=Path)
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    config = load_runtime_config(config_path("runtime.json"))
    assets = MemeStore(config.meme_directory).load()
    encoder = GestureEncoder(config.model_file)
    database = MemeEmbeddingDatabase(encoder, config.embedding_file)
    database.load_or_rebuild(assets)
    try:
        for sample in arguments.samples:
            _validate_sample(sample, encoder, database, config.top_k)
    finally:
        encoder.close()
    return 0


def _validate_sample(
    sample: Path,
    encoder: GestureEncoder,
    database: MemeEmbeddingDatabase,
    top_k: int,
) -> None:
    data = np.fromfile(str(sample), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    print(f"Input: {sample}")
    if image is None:
        print("Error: image could not be decoded\n")
        return
    try:
        vector = encoder.encode_image(image, require_detected_subject=True)
    except NoSubjectError:
        print("Top match: none (no person detected)\n")
        return
    matches = database.search(vector, top_k)
    if not matches:
        print("Top match: none (empty embedding database)\n")
        return
    print(f"Top match: {matches[0].asset_id}")
    print(f"Similarity: {matches[0].similarity:.3f}")
    print(f"Top {len(matches)}:")
    for index, result in enumerate(matches, start=1):
        print(f"{index}. {result.asset_id}: {result.similarity:.3f}")
    print()


if __name__ == "__main__":
    raise SystemExit(main())
