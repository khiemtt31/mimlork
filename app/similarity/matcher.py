from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FaceGesture:
    expression: np.ndarray
    geometry: np.ndarray


@dataclass(frozen=True)
class LandmarkGesture:
    points: np.ndarray
    confidence: np.ndarray


@dataclass(frozen=True)
class GestureDescriptor:
    shape: np.ndarray
    faces: tuple[FaceGesture, ...]
    pose: LandmarkGesture | None = None
    hands: tuple[LandmarkGesture, ...] = ()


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


def gesture_similarity(left: GestureDescriptor, right: GestureDescriptor) -> float:
    shape_score = max(0.0, cosine_similarity(left.shape, right.shape))
    visual_score = shape_score
    if left.faces and right.faces:
        face_score = max(
            _face_similarity(left_face, right_face)
            for left_face in left.faces
            for right_face in right.faces
        )
        visual_score = 0.70 * face_score + 0.30 * shape_score

    pose_score = _optional_landmark_similarity(left.pose, right.pose, min_points=6)
    hand_score = _hand_similarity(left.hands, right.hands)
    if pose_score is not None and hand_score is not None:
        return 0.55 * pose_score + 0.30 * hand_score + 0.15 * visual_score
    if pose_score is not None:
        return 0.65 * pose_score + 0.35 * visual_score
    if hand_score is not None:
        return 0.55 * hand_score + 0.45 * visual_score
    return visual_score


def _face_similarity(left: FaceGesture, right: FaceGesture) -> float:
    expression_score = max(0.0, cosine_similarity(left.expression, right.expression))
    geometry_score = (cosine_similarity(left.geometry, right.geometry) + 1.0) / 2.0
    return 0.85 * expression_score + 0.15 * geometry_score


def _hand_similarity(
    left: tuple[LandmarkGesture, ...], right: tuple[LandmarkGesture, ...]
) -> float | None:
    scores: list[float] = []
    for left_hand in left:
        for right_hand in right:
            score = _optional_landmark_similarity(
                left_hand, right_hand, min_points=10
            )
            if score is not None:
                scores.append(score)
    return max(scores) if scores else None


def _optional_landmark_similarity(
    left: LandmarkGesture | None,
    right: LandmarkGesture | None,
    *,
    min_points: int,
) -> float | None:
    if left is None or right is None or left.points.shape != right.points.shape:
        return None
    if left.points.ndim != 2 or left.points.shape[1] != 3:
        return None

    weights = np.sqrt(
        np.clip(left.confidence, 0.0, 1.0)
        * np.clip(right.confidence, 0.0, 1.0)
    )
    usable = weights >= 0.25
    if int(np.count_nonzero(usable)) < min_points:
        return None

    weights = weights[usable]
    left_points = _normalize_landmarks(left.points[usable], weights)
    right_points = _normalize_landmarks(right.points[usable], weights)
    difference = left_points - right_points
    squared_distance = (
        difference[:, 0] ** 2
        + difference[:, 1] ** 2
        + 0.35 * difference[:, 2] ** 2
    )
    error = float(np.sqrt(np.average(squared_distance, weights=weights)))
    return float(np.clip(np.exp(-1.6 * error), 0.0, 1.0))


def _normalize_landmarks(points: np.ndarray, weights: np.ndarray) -> np.ndarray:
    center = np.average(points, axis=0, weights=weights)
    centered = points - center
    planar_energy = centered[:, 0] ** 2 + centered[:, 1] ** 2
    scale = float(np.sqrt(np.average(planar_energy, weights=weights)))
    if scale <= 1e-6:
        return centered
    return centered / scale
