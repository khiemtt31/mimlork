#!/usr/bin/env python3
from __future__ import annotations

import logging

from app.config import load_runtime_config
from app.embeddings.database import MemeEmbeddingDatabase
from app.embeddings.encoder import GestureEncoder
from app.memes.store import MemeStore
from app.paths import config_path


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_runtime_config(config_path("runtime.json"))
    assets = MemeStore(config.meme_directory).load()
    encoder = GestureEncoder(config.model_file)
    try:
        database = MemeEmbeddingDatabase(encoder, config.embedding_file)
        database.rebuild(assets)
    finally:
        encoder.close()
    print(
        f"Built {database.reference_count} vectors for {database.meme_count} memes "
        f"at {database.file}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
