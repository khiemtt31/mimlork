from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from app.embeddings.similarity import TemporalStabilizer, cosine_similarity
from app.models import MatchResult


def _result(asset_id: str, score: float) -> MatchResult:
    return MatchResult(asset_id, asset_id.title(), Path(f"{asset_id}.jpg"), score)


class SimilarityTests(unittest.TestCase):
    def test_cosine_similarity_orders_near_vectors_first(self) -> None:
        query = np.array([1.0, 0.0], dtype=np.float32)

        self.assertGreater(
            cosine_similarity(query, np.array([0.9, 0.1], dtype=np.float32)),
            cosine_similarity(query, np.array([0.1, 0.9], dtype=np.float32)),
        )

    def test_threshold_rejection(self) -> None:
        stabilizer = TemporalStabilizer(5, 0.60, 0.05)

        self.assertIsNone(stabilizer.update((_result("weak", 0.59),)))

    def test_temporal_votes_prevent_one_frame_switch(self) -> None:
        stabilizer = TemporalStabilizer(5, 0.50, 0.05)
        initial = stabilizer.update((_result("first", 0.80), _result("second", 0.70)))
        transient = stabilizer.update((_result("second", 0.90), _result("first", 0.70)))

        self.assertEqual(initial.asset_id, "first")
        self.assertEqual(transient.asset_id, "first")

    def test_stable_stronger_result_eventually_switches(self) -> None:
        stabilizer = TemporalStabilizer(3, 0.50, 0.05)
        stabilizer.update((_result("first", 0.70), _result("second", 0.60)))
        stabilizer.update((_result("second", 0.90), _result("first", 0.70)))
        switched = stabilizer.update((_result("second", 0.91), _result("first", 0.69)))

        self.assertEqual(switched.asset_id, "second")

    def test_persistent_top_result_switches_despite_a_small_margin(self) -> None:
        stabilizer = TemporalStabilizer(5, 0.55, 0.05)
        stabilizer.update(
            (_result("thinking-baby", 0.870), _result("beluga-cat", 0.861))
        )

        for _ in range(4):
            selected = stabilizer.update(
                (_result("beluga-cat", 0.854), _result("thinking-baby", 0.819))
            )
            self.assertEqual(selected.asset_id, "thinking-baby")

        selected = stabilizer.update(
            (_result("beluga-cat", 0.854), _result("thinking-baby", 0.819))
        )

        self.assertEqual(selected.asset_id, "beluga-cat")


if __name__ == "__main__":
    unittest.main()
