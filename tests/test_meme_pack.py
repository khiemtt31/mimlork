from __future__ import annotations

import unittest

import cv2
import numpy as np

from app.memes.store import MemeStore
from app.paths import default_meme_pack_path
from app.similarity.embedder import ImageEmbedder
from app.similarity.index import MemeEmbeddingIndex


class MemePackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pack_path = default_meme_pack_path()
        cls.assets = MemeStore(cls.pack_path).load()
        cls.embedder = ImageEmbedder()
        cls.index = MemeEmbeddingIndex(cls.embedder)
        cls.index.build(cls.assets)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.embedder.close()

    def test_manifest_indexes_every_supported_image(self) -> None:
        indexed_files = {asset.file.name for asset in self.assets}
        pack_files = {
            path.name
            for path in self.pack_path.iterdir()
            if path.suffix.lower() in MemeStore._supported_suffixes
        }

        self.assertEqual(indexed_files, pack_files)
        self.assertEqual(len(self.assets), 15)

    def test_every_asset_self_matches_when_mirrored(self) -> None:
        failures: list[tuple[str, str | None]] = []
        for asset in self.assets:
            data = np.fromfile(asset.file, dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if image is None:
                self.fail(f"Could not decode meme asset: {asset.file}")
            result = self.index.search_frame(cv2.flip(image, 1))
            if result is None or result.asset_id != asset.id:
                failures.append((asset.id, result.asset_id if result else None))

        self.assertEqual(failures, [])

    def test_human_gesture_memes_receive_landmark_features(self) -> None:
        assets_by_id = {asset.id: asset for asset in self.assets}
        expected_features = {
            "hands-up-surrender": (True, 2),
            "timeout-gesture": (True, 1),
            "stop-hand": (False, 1),
        }

        for asset_id, (expects_pose, minimum_hands) in expected_features.items():
            descriptor = self.embedder.embed_image_file(assets_by_id[asset_id].file)
            self.assertEqual(descriptor.pose is not None, expects_pose, asset_id)
            self.assertGreaterEqual(len(descriptor.hands), minimum_hands, asset_id)

    def test_animal_memes_do_not_get_human_landmarks(self) -> None:
        assets_by_id = {asset.id: asset for asset in self.assets}
        for asset_id in ("dog-side-eye", "content-dog"):
            descriptor = self.embedder.embed_image_file(assets_by_id[asset_id].file)
            self.assertIsNone(descriptor.pose, asset_id)
            self.assertEqual(descriptor.hands, (), asset_id)


if __name__ == "__main__":
    unittest.main()
