from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.config import load_runtime_config
from app.embeddings.database import MemeEmbeddingDatabase
from app.embeddings.encoder import GestureEncoder
from app.memes.store import MemeStore
from app.paths import config_path, project_root


class MemePackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_runtime_config(config_path("runtime.json"))
        cls.assets = MemeStore(cls.config.meme_directory).load()
        cls.encoder = GestureEncoder(cls.config.model_file)
        cls.database = MemeEmbeddingDatabase(cls.encoder, cls.config.embedding_file)
        cls.database.load_or_rebuild(cls.assets)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.encoder.close()

    def test_manifest_indexes_every_supported_image(self) -> None:
        indexed_files = {asset.file.name for asset in self.assets}
        pack_files = {
            path.name
            for path in self.config.meme_directory.iterdir()
            if path.suffix.lower() in MemeStore._supported_suffixes
        }

        self.assertEqual(indexed_files, pack_files)
        self.assertEqual(len(self.assets), 8)
        self.assertEqual(self.database.meme_count, 8)
        self.assertEqual(self.database.reference_count, 16)

    def test_every_reference_self_matches_when_mirrored(self) -> None:
        failures: list[tuple[str, str | None]] = []
        for asset in self.assets:
            data = np.fromfile(asset.file, dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            self.assertIsNotNone(image, asset.id)
            vector = self.encoder.encode_image(cv2.flip(image, 1))
            matches = self.database.search(vector, 5)
            if not matches or matches[0].asset_id != asset.id:
                failures.append((asset.id, matches[0].asset_id if matches else None))

        self.assertEqual(failures, [])

    def test_human_reference_produces_a_foreground_mask(self) -> None:
        reference = next(
            asset for asset in self.assets if asset.id == "hands-up-surrender"
        )
        image = cv2.imread(str(reference.file))

        mask = self.encoder.extract_subject_mask(image)

        self.assertIsNotNone(mask)
        self.assertGreater(int(np.count_nonzero(mask)), 0)

    def test_empty_frame_does_not_produce_a_subject(self) -> None:
        image = np.zeros((240, 320, 3), dtype=np.uint8)

        self.assertIsNone(self.encoder.extract_subject_mask(image))

    def test_duplicate_ids_form_multiple_references(self) -> None:
        with tempfile.TemporaryDirectory(dir=project_root()) as directory:
            pack = Path(directory)
            image = np.full((32, 32, 3), 127, dtype=np.uint8)
            cv2.imwrite(str(pack / "one.jpg"), image)
            cv2.imwrite(str(pack / "two.jpg"), image)
            (pack / "manifest.json").write_text(
                json.dumps(
                    {
                        "assets": [
                            {"id": "same", "file": "one.jpg", "name": "Same Meme"},
                            {"id": "same", "file": "two.jpg", "name": "Same Meme"},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            assets = MemeStore(pack).load()

            self.assertEqual(len(assets), 2)
            self.assertEqual({asset.id for asset in assets}, {"same"})


if __name__ == "__main__":
    unittest.main()
