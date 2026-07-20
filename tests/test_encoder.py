from __future__ import annotations

import unittest

import numpy as np

from app.embeddings.encoder import GestureEncoder, encode_mask


class GestureEncoderTests(unittest.TestCase):
    def test_mask_encoding_has_fixed_shape_and_unit_norm(self) -> None:
        mask = np.zeros((240, 320), dtype=np.uint8)
        mask[30:220, 110:210] = 255
        mask[70:105, 50:270] = 255

        vector = encode_mask(mask)

        self.assertEqual(vector.shape, (GestureEncoder.EMBEDDING_DIMENSION,))
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=5)

    def test_mask_encoding_is_independent_of_source_colors(self) -> None:
        mask = np.zeros((120, 80), dtype=np.uint8)
        mask[10:110, 25:55] = 255

        first = encode_mask(mask)
        second = encode_mask(mask.copy())

        np.testing.assert_array_equal(first, second)

    def test_empty_mask_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            encode_mask(np.zeros((20, 20), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
