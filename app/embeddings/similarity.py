from __future__ import annotations

from collections import Counter, deque

import numpy as np

from app.models import MatchResult


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left_array = np.asarray(left, dtype=np.float32).reshape(-1)
    right_array = np.asarray(right, dtype=np.float32).reshape(-1)
    if left_array.size == 0 or left_array.shape != right_array.shape:
        return 0.0
    denominator = float(np.linalg.norm(left_array) * np.linalg.norm(right_array))
    if denominator <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(left_array, right_array) / denominator, -1.0, 1.0))


class TemporalStabilizer:
    """Use recent votes and a score margin to avoid rapid result switching."""

    def __init__(self, history_size: int, min_similarity: float, switch_margin: float) -> None:
        self._history: deque[tuple[MatchResult, ...]] = deque(maxlen=history_size)
        self._min_similarity = min_similarity
        self._switch_margin = switch_margin
        self._current: MatchResult | None = None

    def update(self, matches: tuple[MatchResult, ...]) -> MatchResult | None:
        confident = tuple(item for item in matches if item.similarity >= self._min_similarity)
        self._history.append(confident)
        if not confident:
            if self._history and all(not result for result in self._history):
                self._current = None
            return self._current

        latest = confident[0]
        if self._current is None:
            self._current = latest
            return latest
        if latest.asset_id == self._current.asset_id:
            self._current = latest
            return latest

        current_result = next(
            (
                result
                for result in confident
                if result.asset_id == self._current.asset_id
            ),
            self._current,
        )

        winners = [result[0].asset_id for result in self._history if result]
        counts = Counter(winners)
        candidate_id, votes = counts.most_common(1)[0]
        required_votes = len(self._history) // 2 + 1
        if candidate_id != latest.asset_id or votes < required_votes:
            self._current = current_result
            return current_result

        has_switch_margin = (
            latest.similarity >= current_result.similarity + self._switch_margin
        )
        has_persistent_consensus = (
            len(self._history) == self._history.maxlen
            and votes == len(self._history)
        )
        if not has_switch_margin and not has_persistent_consensus:
            self._current = current_result
            return current_result
        self._current = latest
        return latest

    def reset(self) -> None:
        self._history.clear()
        self._current = None
