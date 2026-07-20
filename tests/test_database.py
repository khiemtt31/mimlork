from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.embeddings.database import MemeEmbeddingDatabase
from app.embeddings.encoder import GestureEncoder
from app.models import MemeAsset
from app.paths import project_root


class _FakeEncoder:
    def __init__(self, model_file: Path) -> None:
        self.model_file = model_file

    def encode_image(self, image: np.ndarray) -> np.ndarray:
        vector = np.zeros(GestureEncoder.EMBEDDING_DIMENSION, dtype=np.float32)
        channel = int(image[0, 0, 0]) % 2
        vector[channel] = 1.0
        return vector


class EmbeddingDatabaseTests(unittest.TestCase):
    def test_valid_database_loads_without_rebuilding(self) -> None:
        with tempfile.TemporaryDirectory(dir=project_root()) as directory:
            root = Path(directory)
            model = root / "model.onnx"
            model.write_bytes(b"model")
            image_file = root / "image.png"
            cv2.imwrite(str(image_file), np.zeros((8, 8, 3), dtype=np.uint8))
            assets = [MemeAsset("one", "One", image_file)]
            file = root / "db.npz"
            MemeEmbeddingDatabase(_FakeEncoder(model), file).rebuild(assets)
            loaded = MemeEmbeddingDatabase(_FakeEncoder(model), file)

            rebuilt = loaded.load_or_rebuild(assets)

            self.assertFalse(rebuilt)
            self.assertEqual(loaded.meme_count, 1)

    def test_top_k_is_sorted_and_references_are_grouped(self) -> None:
        with tempfile.TemporaryDirectory(dir=project_root()) as directory:
            root = Path(directory)
            model = root / "model.onnx"
            model.write_bytes(b"model")
            first = root / "first.png"
            second = root / "second.png"
            cv2.imwrite(str(first), np.zeros((8, 8, 3), dtype=np.uint8))
            cv2.imwrite(str(second), np.ones((8, 8, 3), dtype=np.uint8))
            database = MemeEmbeddingDatabase(_FakeEncoder(model), root / "db.npz")
            database.rebuild(
                [
                    MemeAsset("first", "First", first),
                    MemeAsset("second", "Second", second),
                    MemeAsset("first", "First", first),
                ]
            )
            query = np.zeros(GestureEncoder.EMBEDDING_DIMENSION, dtype=np.float32)
            query[1] = 1.0

            matches = database.search(query, 2)

            self.assertEqual([item.asset_id for item in matches], ["second", "first"])
            self.assertGreaterEqual(matches[0].similarity, matches[1].similarity)

    def test_empty_database_does_not_crash_search(self) -> None:
        with tempfile.TemporaryDirectory(dir=project_root()) as directory:
            root = Path(directory)
            model = root / "model.onnx"
            model.write_bytes(b"model")
            database = MemeEmbeddingDatabase(_FakeEncoder(model), root / "db.npz")
            database.rebuild([])
            query = np.zeros(GestureEncoder.EMBEDDING_DIMENSION, dtype=np.float32)

            self.assertEqual(database.search(query, 5), ())

    def test_corrupted_reference_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory(dir=project_root()) as directory:
            root = Path(directory)
            model = root / "model.onnx"
            model.write_bytes(b"model")
            corrupt = root / "broken.jpg"
            corrupt.write_bytes(b"not an image")
            database = MemeEmbeddingDatabase(_FakeEncoder(model), root / "db.npz")

            database.rebuild([MemeAsset("broken", "Broken", corrupt)])

            self.assertEqual(database.reference_count, 0)
            self.assertEqual(database.meme_count, 0)

    def test_corrupted_database_is_rebuilt_safely(self) -> None:
        with tempfile.TemporaryDirectory(dir=project_root()) as directory:
            root = Path(directory)
            model = root / "model.onnx"
            model.write_bytes(b"model")
            image_file = root / "image.png"
            cv2.imwrite(str(image_file), np.zeros((8, 8, 3), dtype=np.uint8))
            file = root / "db.npz"
            file.write_bytes(b"broken database")
            database = MemeEmbeddingDatabase(_FakeEncoder(model), file)

            rebuilt = database.load_or_rebuild(
                [MemeAsset("one", "One", image_file)]
            )

            self.assertTrue(rebuilt)
            self.assertEqual(database.meme_count, 1)


if __name__ == "__main__":
    unittest.main()
