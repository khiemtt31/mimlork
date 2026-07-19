from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.similarity.matcher import LandmarkGesture


@dataclass(frozen=True)
class _PalmDetection:
    bounds: np.ndarray
    landmarks: np.ndarray
    confidence: float


class MediaPipeLandmarkDetector:
    """Run OpenCV Zoo's MediaPipe-converted body and hand landmark models."""

    _PERSON_INPUT = 224
    _POSE_INPUT = 256
    _PALM_INPUT = 192
    _HAND_INPUT = 224

    def __init__(
        self,
        person_model: Path,
        pose_model: Path,
        palm_model: Path,
        hand_model: Path,
    ) -> None:
        self._person_net: cv2.dnn.Net | None = cv2.dnn.readNet(str(person_model))
        self._pose_net: cv2.dnn.Net | None = cv2.dnn.readNet(str(pose_model))
        self._palm_net: cv2.dnn.Net | None = cv2.dnn.readNet(str(palm_model))
        self._hand_net: cv2.dnn.Net | None = cv2.dnn.readNet(str(hand_model))
        self._person_anchors = _ssd_anchor_centers(
            self._PERSON_INPUT, ((8, 1), (16, 1), (32, 3))
        )
        self._palm_anchors = _ssd_anchor_centers(
            self._PALM_INPUT, ((8, 1), (16, 3))
        )

    def describe_pose(self, image: np.ndarray) -> LandmarkGesture | None:
        pose_net = _require_open_net(self._pose_net)
        person = self._detect_person(image)
        if person is None:
            return None

        blob, angle = self._prepare_pose_input(image, person)
        pose_net.setInput(blob)
        outputs = pose_net.forward(pose_net.getUnconnectedOutLayersNames())

        screen = next((item for item in outputs if item.size == 195), None)
        world = next((item for item in outputs if item.size == 117), None)
        scalar_outputs = [item for item in outputs if item.size == 1]
        if screen is None or world is None or not scalar_outputs:
            return None

        pose_confidence = float(scalar_outputs[0].reshape(-1)[0])
        if pose_confidence < 0.70:
            return None

        screen_landmarks = screen.reshape(39, 5).astype(np.float32)
        visibility = _sigmoid(screen_landmarks[:, 3])
        presence = _sigmoid(screen_landmarks[:, 4])
        point_confidence = visibility * presence * pose_confidence

        world_landmarks = world.reshape(39, 3).astype(np.float32)
        points = _rotate_points(world_landmarks[:33], angle)
        return LandmarkGesture(
            points=points,
            confidence=point_confidence[:33].astype(np.float32),
        )

    def describe_hands(
        self, image: np.ndarray, max_hands: int = 2
    ) -> tuple[LandmarkGesture, ...]:
        observations: list[LandmarkGesture] = []
        for palm in self._detect_palms(image, max_hands=max_hands):
            described = self._describe_hand(image, palm)
            if described is not None:
                observations.append(described)
        if not observations:
            centered = self._describe_centered_hand(image)
            if centered is not None:
                observations.append(centered)
        return tuple(observations)

    def close(self) -> None:
        self._person_net = None
        self._pose_net = None
        self._palm_net = None
        self._hand_net = None

    def _detect_person(self, image: np.ndarray) -> np.ndarray | None:
        person_net = _require_open_net(self._person_net)
        blob, pad_bias, scale = _detector_input(
            image, self._PERSON_INPUT, channels_first=True, signed=True
        )
        person_net.setInput(blob)
        outputs = person_net.forward(person_net.getUnconnectedOutLayersNames())
        scores, deltas = _detector_outputs(outputs, expected_delta_size=12)
        probabilities = _sigmoid(np.clip(scores, -100.0, 100.0))
        best_index = int(np.argmax(probabilities))
        best_score = float(probabilities[best_index])
        if best_score < 0.60:
            return None

        landmarks = deltas[best_index, 4:].reshape(4, 2)
        landmarks = (
            landmarks / self._PERSON_INPUT + self._person_anchors[best_index]
        ) * scale
        landmarks -= pad_bias
        return np.concatenate(
            [np.zeros(4, dtype=np.float32), landmarks.reshape(-1), [best_score]]
        ).astype(np.float32)

    def _prepare_pose_input(
        self, image: np.ndarray, person: np.ndarray
    ) -> tuple[np.ndarray, float]:
        keypoints = person[4:12].reshape(4, 2).astype(np.float32)
        hip_center, full_body_point = keypoints[:2]
        radius = max(float(np.linalg.norm(hip_center - full_body_point)), 1.0)
        full_bounds = np.array(
            [hip_center - radius, hip_center + radius], dtype=np.int32
        )
        crop, bias = _crop_and_pad(image, full_bounds, square=True)

        local_hip = hip_center - bias
        local_full_body = full_body_point - bias
        angle = _upright_rotation(local_hip, local_full_body)
        matrix = cv2.getRotationMatrix2D(tuple(local_hip), angle, 1.0)
        rotated = cv2.warpAffine(crop, matrix, (crop.shape[1], crop.shape[0]))
        resized = cv2.resize(
            rotated,
            (self._POSE_INPUT, self._POSE_INPUT),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB) / 255.0
        return rgb[np.newaxis, ...], angle

    def _detect_palms(
        self, image: np.ndarray, max_hands: int
    ) -> list[_PalmDetection]:
        palm_net = _require_open_net(self._palm_net)
        blob, pad_bias, scale = _detector_input(
            image, self._PALM_INPUT, channels_first=False, signed=False
        )
        palm_net.setInput(blob)
        outputs = palm_net.forward(palm_net.getUnconnectedOutLayersNames())
        scores, deltas = _detector_outputs(outputs, expected_delta_size=18)
        probabilities = _sigmoid(np.clip(scores, -100.0, 100.0))
        candidate_ids = np.flatnonzero(probabilities >= 0.60)
        if candidate_ids.size == 0:
            return []

        candidate_deltas = deltas[candidate_ids]
        candidate_anchors = self._palm_anchors[candidate_ids]
        centers = (
            candidate_deltas[:, :2] / self._PALM_INPUT + candidate_anchors
        ) * scale
        sizes = candidate_deltas[:, 2:4] / self._PALM_INPUT * scale
        top_left = centers - sizes / 2.0 - pad_bias
        boxes_xywh = np.column_stack([top_left, sizes]).astype(np.float32)
        keep = cv2.dnn.NMSBoxes(
            boxes_xywh.tolist(),
            probabilities[candidate_ids].tolist(),
            score_threshold=0.60,
            nms_threshold=0.30,
            top_k=max_hands,
        )
        if len(keep) == 0:
            return []

        detections: list[_PalmDetection] = []
        for relative_index in np.asarray(keep).reshape(-1)[:max_hands]:
            delta = candidate_deltas[relative_index]
            anchor = candidate_anchors[relative_index]
            landmarks = (delta[4:].reshape(7, 2) / self._PALM_INPUT + anchor) * scale
            landmarks -= pad_bias
            x, y, width, height = boxes_xywh[relative_index]
            detections.append(
                _PalmDetection(
                    bounds=np.array([[x, y], [x + width, y + height]], np.float32),
                    landmarks=landmarks.astype(np.float32),
                    confidence=float(probabilities[candidate_ids[relative_index]]),
                )
            )
        return detections

    def _describe_hand(
        self, image: np.ndarray, palm: _PalmDetection
    ) -> LandmarkGesture | None:
        hand_net = _require_open_net(self._hand_net)
        prepared = self._prepare_hand_input(image, palm)
        if prepared is None:
            return None
        blob, angle = prepared
        hand_net.setInput(blob)
        outputs = hand_net.forward(hand_net.getUnconnectedOutLayersNames())
        if len(outputs) != 4:
            return None

        landmarks, confidence_blob, _handedness, world = outputs
        confidence = float(confidence_blob.reshape(-1)[0])
        if landmarks.size != 63 or world.size != 63 or confidence < 0.80:
            return None

        world_landmarks = world.reshape(21, 3).astype(np.float32)
        points = _rotate_points(world_landmarks, angle)
        combined_confidence = min(confidence, palm.confidence)
        return LandmarkGesture(
            points=points,
            confidence=np.full(21, combined_confidence, dtype=np.float32),
        )

    def _describe_centered_hand(self, image: np.ndarray) -> LandmarkGesture | None:
        """Recover very close hands that are larger than the palm detector's range."""
        hand_net = _require_open_net(self._hand_net)
        height, width = image.shape[:2]
        side = max(height, width)
        top = (side - height) // 2
        left = (side - width) // 2
        square = cv2.copyMakeBorder(
            image,
            top,
            side - height - top,
            left,
            side - width - left,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
        resized = cv2.resize(
            cv2.cvtColor(square, cv2.COLOR_BGR2RGB),
            (self._HAND_INPUT, self._HAND_INPUT),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32)
        hand_net.setInput((resized / 255.0)[np.newaxis, ...])
        outputs = hand_net.forward(hand_net.getUnconnectedOutLayersNames())
        if len(outputs) != 4:
            return None
        landmarks, confidence_blob, _handedness, world = outputs
        confidence = float(confidence_blob.reshape(-1)[0])
        if landmarks.size != 63 or world.size != 63 or confidence < 0.60:
            return None
        return LandmarkGesture(
            points=world.reshape(21, 3).astype(np.float32),
            confidence=np.full(21, confidence, dtype=np.float32),
        )

    def _prepare_hand_input(
        self, image: np.ndarray, palm: _PalmDetection
    ) -> tuple[np.ndarray, float] | None:
        bounds = _shift_and_enlarge_bounds(palm.bounds, (0.0, 0.0), 4.0)
        crop, bias = _crop_and_pad(image, bounds, diagonal=True)
        if crop.size == 0:
            return None
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        local_bounds = palm.bounds - bias
        local_landmarks = palm.landmarks - bias
        angle = _upright_rotation(local_landmarks[0], local_landmarks[2])
        center = tuple(np.mean(local_bounds, axis=0))
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(rgb, matrix, (rgb.shape[1], rgb.shape[0]))

        homogeneous = np.column_stack(
            [local_landmarks, np.ones(len(local_landmarks), dtype=np.float32)]
        )
        rotated_landmarks = homogeneous @ matrix.T
        rotated_bounds = np.array(
            [np.min(rotated_landmarks, axis=0), np.max(rotated_landmarks, axis=0)]
        )
        hand_bounds = _shift_and_enlarge_bounds(rotated_bounds, (0.0, -0.4), 3.0)
        hand_crop, _ = _crop_and_pad(rotated, hand_bounds, square=True)
        if hand_crop.size == 0:
            return None
        resized = cv2.resize(
            hand_crop,
            (self._HAND_INPUT, self._HAND_INPUT),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32)
        return (resized / 255.0)[np.newaxis, ...], angle


def _require_open_net(net: cv2.dnn.Net | None) -> cv2.dnn.Net:
    if net is None:
        raise RuntimeError("Landmark detector is closed")
    return net


def _detector_outputs(
    outputs: Sequence[cv2.typing.MatLike], expected_delta_size: int
) -> tuple[np.ndarray, np.ndarray]:
    arrays = tuple(np.asarray(item) for item in outputs)
    score_blob = next((item for item in arrays if item.shape[-1] == 1), None)
    delta_blob = next(
        (item for item in arrays if item.shape[-1] == expected_delta_size), None
    )
    if score_blob is None or delta_blob is None:
        raise RuntimeError("MediaPipe detector returned unexpected output tensors")
    return score_blob[0, :, 0].astype(np.float32), delta_blob[0].astype(np.float32)


def _detector_input(
    image: np.ndarray, size: int, channels_first: bool, signed: bool
) -> tuple[np.ndarray, np.ndarray, float]:
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    resized_height = max(1, int(height * ratio))
    resized_width = max(1, int(width * ratio))
    resized = cv2.resize(image, (resized_width, resized_height))
    pad_height = size - resized_height
    pad_width = size - resized_width
    left = pad_width // 2
    top = pad_height // 2
    padded = cv2.copyMakeBorder(
        resized,
        top,
        pad_height - top,
        left,
        pad_width - left,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if signed:
        rgb = (rgb - 0.5) * 2.0
    blob = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...] if channels_first else rgb[np.newaxis, ...]
    pad_bias = np.array([left / ratio, top / ratio], dtype=np.float32)
    return blob, pad_bias, float(max(width, height))


def _ssd_anchor_centers(
    input_size: int, stride_layers: tuple[tuple[int, int], ...]
) -> np.ndarray:
    anchors: list[tuple[float, float]] = []
    for stride, layer_count in stride_layers:
        feature_size = int(np.ceil(input_size / stride))
        anchors_per_cell = 2 * layer_count
        for row in range(feature_size):
            center_y = (row + 0.5) / feature_size
            for column in range(feature_size):
                center_x = (column + 0.5) / feature_size
                anchors.extend([(center_x, center_y)] * anchors_per_cell)
    return np.asarray(anchors, dtype=np.float32)


def _crop_and_pad(
    image: np.ndarray,
    bounds: np.ndarray,
    *,
    square: bool = False,
    diagonal: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    integer_bounds = np.asarray(bounds, dtype=np.int32).copy()
    clipped = integer_bounds.copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0, image.shape[1])
    clipped[:, 1] = np.clip(clipped[:, 1], 0, image.shape[0])
    crop = image[clipped[0, 1] : clipped[1, 1], clipped[0, 0] : clipped[1, 0]]
    if crop.size == 0:
        return image, np.zeros(2, dtype=np.float32)

    if diagonal:
        target_side = int(np.linalg.norm(crop.shape[:2]))
    elif square:
        target_side = max(crop.shape[:2])
    else:
        target_side = 0

    if target_side:
        pad_height = target_side - crop.shape[0]
        pad_width = target_side - crop.shape[1]
        left = pad_width // 2
        top = pad_height // 2
        crop = cv2.copyMakeBorder(
            crop,
            top,
            pad_height - top,
            left,
            pad_width - left,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
        bias = clipped[0].astype(np.float32) - [left, top]
    else:
        bias = clipped[0].astype(np.float32)
    return crop, np.asarray(bias, dtype=np.float32)


def _shift_and_enlarge_bounds(
    bounds: np.ndarray, shift: tuple[float, float], factor: float
) -> np.ndarray:
    size = bounds[1] - bounds[0]
    shifted = bounds + np.asarray(shift, dtype=np.float32) * size
    center = np.mean(shifted, axis=0)
    half_size = (shifted[1] - shifted[0]) * factor / 2.0
    return np.array([center - half_size, center + half_size], dtype=np.float32)


def _upright_rotation(base: np.ndarray, top: np.ndarray) -> float:
    radians = np.pi / 2.0 - np.arctan2(-(top[1] - base[1]), top[0] - base[0])
    radians -= 2.0 * np.pi * np.floor((radians + np.pi) / (2.0 * np.pi))
    return float(np.rad2deg(radians))


def _rotate_points(points: np.ndarray, angle: float) -> np.ndarray:
    rotation = cv2.getRotationMatrix2D((0.0, 0.0), angle, 1.0)[:, :2]
    rotated_xy = points[:, :2] @ rotation
    return np.column_stack([rotated_xy, points[:, 2]]).astype(np.float32)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    array = np.clip(np.asarray(values, dtype=np.float32), -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-array))
