from __future__ import annotations

import numpy as np


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    if norm == 0.0:
        return array
    return array / norm


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = normalize_vector(left)
    right_norm = normalize_vector(right)
    if left_norm.size == 0 or right_norm.size == 0 or left_norm.shape != right_norm.shape:
        return 0.0
    return float(np.clip(np.dot(left_norm, right_norm), -1.0, 1.0))
