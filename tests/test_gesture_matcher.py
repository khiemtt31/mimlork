from __future__ import annotations

import unittest

import numpy as np

from app.similarity.matcher import (
    GestureDescriptor,
    LandmarkGesture,
    gesture_similarity,
)


class GestureMatcherTests(unittest.TestCase):
    def test_matching_pose_outweighs_unrelated_shape(self) -> None:
        pose = LandmarkGesture(
            points=np.array(
                [
                    [-1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [-1.5, 1.0, 0.0],
                    [1.5, 1.0, 0.0],
                    [-2.0, 2.0, 0.0],
                    [2.0, 2.0, 0.0],
                ],
                dtype=np.float32,
            ),
            confidence=np.ones(6, dtype=np.float32),
        )
        left = GestureDescriptor(
            shape=np.array([1.0, 0.0], dtype=np.float32),
            faces=(),
            pose=pose,
        )
        right = GestureDescriptor(
            shape=np.array([0.0, 1.0], dtype=np.float32),
            faces=(),
            pose=pose,
        )

        self.assertGreater(gesture_similarity(left, right), 0.60)

    def test_one_sided_landmarks_do_not_create_false_evidence(self) -> None:
        pose = LandmarkGesture(
            points=np.zeros((6, 3), dtype=np.float32),
            confidence=np.ones(6, dtype=np.float32),
        )
        left = GestureDescriptor(
            shape=np.array([1.0, 0.0], dtype=np.float32),
            faces=(),
            pose=pose,
        )
        right = GestureDescriptor(
            shape=np.array([0.0, 1.0], dtype=np.float32),
            faces=(),
        )

        self.assertEqual(gesture_similarity(left, right), 0.0)


if __name__ == "__main__":
    unittest.main()
