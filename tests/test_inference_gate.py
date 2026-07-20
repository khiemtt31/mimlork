from __future__ import annotations

import unittest

from app.workers.inference import LatestFrameGate


class LatestFrameGateTests(unittest.TestCase):
    def test_only_one_job_runs_and_pending_frame_is_replaced(self) -> None:
        gate = LatestFrameGate()

        self.assertEqual(gate.submit("first"), "first")
        self.assertIsNone(gate.submit("stale"))
        self.assertIsNone(gate.submit("newest"))
        self.assertEqual(gate.complete(), "newest")
        self.assertTrue(gate.busy)
        self.assertIsNone(gate.complete())
        self.assertFalse(gate.busy)


if __name__ == "__main__":
    unittest.main()
