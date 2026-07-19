from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.paths import model_path
from app.similarity.landmarks import MediaPipeLandmarkDetector
from app.similarity.matcher import FaceGesture, GestureDescriptor, normalize_vector

_FACE_MODEL = "face_detection_yunet_2023mar.onnx"
_EXPRESSION_MODEL = "facial_expression_recognition_mobilefacenet_2022july.onnx"
_PERSON_MODEL = "person_detection_mediapipe_2023mar.onnx"
_POSE_MODEL = "pose_estimation_mediapipe_2023mar.onnx"
_PALM_MODEL = "palm_detection_mediapipe_2023feb.onnx"
_HAND_MODEL = "handpose_estimation_mediapipe_2023feb.onnx"
_ALIGNED_FACE_SIZE = (112, 112)
_STANDARD_FACE_POINTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


class ImageEmbedder:
    def __init__(self) -> None:
        face_model = model_path(_FACE_MODEL)
        expression_model = model_path(_EXPRESSION_MODEL)
        person_model = model_path(_PERSON_MODEL)
        pose_model = model_path(_POSE_MODEL)
        palm_model = model_path(_PALM_MODEL)
        hand_model = model_path(_HAND_MODEL)
        model_files = (
            face_model,
            expression_model,
            person_model,
            pose_model,
            palm_model,
            hand_model,
        )
        missing = [path.name for path in model_files if not path.is_file()]
        if missing:
            raise RuntimeError(
                "Gesture model files are missing from models/opencv: "
                + ", ".join(missing)
            )

        self._face_detector: cv2.FaceDetectorYN | None = cv2.FaceDetectorYN.create(
            str(face_model), "", (320, 320), 0.45, 0.3, 50
        )
        self._expression_model: cv2.dnn.Net | None = cv2.dnn.readNet(
            str(expression_model)
        )
        self._landmark_detector: MediaPipeLandmarkDetector | None = MediaPipeLandmarkDetector(
            person_model=person_model,
            pose_model=pose_model,
            palm_model=palm_model,
            hand_model=hand_model,
        )
        self._target_size = (192, 192)

    def embed_frame(self, frame: np.ndarray) -> GestureDescriptor:
        if frame is None or frame.size == 0:
            raise ValueError("Cannot embed an empty frame")
        return self._describe_bgr(frame, max_faces=1)

    def embed_image_file(self, image_path: Path) -> GestureDescriptor:
        return self.embed_image_variants(image_path)[0]

    def embed_image_variants(self, image_path: Path) -> tuple[GestureDescriptor, ...]:
        data = np.fromfile(str(image_path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not load image file: {image_path}")
        try:
            original = self._describe_bgr(image, max_faces=2)
            mirrored = self._describe_bgr(cv2.flip(image, 1), max_faces=2)
            return original, mirrored
        except cv2.error as exc:
            raise ValueError(f"Could not describe image file: {image_path}") from exc

    def close(self) -> None:
        landmark_detector = self._landmark_detector
        if landmark_detector is not None:
            landmark_detector.close()
        self._face_detector = None
        self._expression_model = None
        self._landmark_detector = None

    def _describe_bgr(self, image: np.ndarray, max_faces: int) -> GestureDescriptor:
        landmark_detector = self._landmark_detector
        if landmark_detector is None:
            raise RuntimeError("Image embedder is closed")

        faces = self._detect_faces(image, max_faces)
        focus = _focus_on_subject(image, faces[0] if faces else None)
        return GestureDescriptor(
            shape=_shape_descriptor(focus, self._target_size),
            faces=tuple(self._describe_face(image, face) for face in faces),
            pose=landmark_detector.describe_pose(image),
            hands=landmark_detector.describe_hands(image),
        )

    def _detect_faces(self, image: np.ndarray, max_faces: int) -> list[np.ndarray]:
        face_detector = self._face_detector
        if face_detector is None:
            raise RuntimeError("Image embedder is closed")

        height, width = image.shape[:2]
        face_detector.setInputSize((width, height))
        _, detected = face_detector.detect(image)
        if detected is None:
            return []

        center = np.array([width / 2.0, height / 2.0], dtype=np.float32)

        def priority(face: np.ndarray) -> float:
            x, y, face_width, face_height = face[:4]
            face_center = np.array([x + face_width / 2.0, y + face_height / 2.0])
            distance = np.linalg.norm((face_center - center) / np.array([width, height]))
            return float(face_width * face_height * max(0.25, 1.0 - distance))

        return sorted(detected, key=priority, reverse=True)[:max_faces]

    def _describe_face(self, image: np.ndarray, face: np.ndarray) -> FaceGesture:
        expression_model = self._expression_model
        if expression_model is None:
            raise RuntimeError("Image embedder is closed")

        landmarks = face[4:14].reshape(5, 2).astype(np.float32)
        aligned = _align_face(image, landmarks, face[:4])
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb = rgb / 127.5 - 1.0
        expression_model.setInput(cv2.dnn.blobFromImage(rgb), "data")
        logits = expression_model.forward(["label"])[0].reshape(-1)
        expression = _softmax(logits, temperature=0.45)
        geometry = _face_geometry(landmarks, face[:4])
        return FaceGesture(expression=expression, geometry=geometry)


def _focus_on_subject(image: np.ndarray, face: np.ndarray | None) -> np.ndarray:
    height, width = image.shape[:2]
    if face is None:
        side = int(min(width, height) * 0.92)
        left = (width - side) // 2
        top = (height - side) // 2
        return image[top : top + side, left : left + side]

    x, y, face_width, face_height = face[:4]
    center_x = x + face_width / 2.0
    left = max(0, int(center_x - 1.45 * face_width))
    right = min(width, int(center_x + 1.45 * face_width))
    top = max(0, int(y - 1.15 * face_height))
    bottom = min(height, int(y + 2.35 * face_height))
    crop = image[top:bottom, left:right]
    return crop if crop.size else image


def _shape_descriptor(image: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    square = _pad_to_square(image)
    resized = cv2.resize(square, target_size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    height, width = gray.shape
    y_coords, x_coords = np.mgrid[-1:1:complex(height), -1:1:complex(width)]
    attention = np.exp(-1.8 * (x_coords * x_coords + y_coords * y_coords)).astype(np.float32)

    gray_float = gray.astype(np.float32) / 255.0
    local_contrast = gray_float - cv2.GaussianBlur(gray_float, (0, 0), 7.0)
    gradient_x = cv2.Sobel(gray_float, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray_float, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(gradient_x, gradient_y, angleInDegrees=True)
    magnitude *= attention
    angle %= 180.0

    hog = _orientation_histogram(magnitude, angle, cells=4, bins=9)
    edge_map = cv2.resize(magnitude, (16, 16), interpolation=cv2.INTER_AREA).flatten()
    edge_map -= float(np.mean(edge_map))
    contrast_map = cv2.resize(
        local_contrast * attention, (16, 16), interpolation=cv2.INTER_AREA
    ).flatten()

    descriptor = np.concatenate(
        [
            np.sqrt(0.55) * normalize_vector(hog),
            np.sqrt(0.30) * normalize_vector(edge_map),
            np.sqrt(0.15) * normalize_vector(contrast_map),
        ]
    )
    return normalize_vector(descriptor)


def _orientation_histogram(
    magnitude: np.ndarray, angle: np.ndarray, cells: int, bins: int
) -> np.ndarray:
    height, width = magnitude.shape
    cell_height = height // cells
    cell_width = width // cells
    histograms: list[np.ndarray] = []
    for row in range(cells):
        for column in range(cells):
            row_slice = slice(row * cell_height, (row + 1) * cell_height)
            column_slice = slice(column * cell_width, (column + 1) * cell_width)
            cell_angles = angle[row_slice, column_slice]
            cell_magnitudes = magnitude[row_slice, column_slice]
            bin_ids = np.minimum((cell_angles * bins / 180.0).astype(np.int32), bins - 1)
            histogram = np.bincount(
                bin_ids.flatten(), weights=cell_magnitudes.flatten(), minlength=bins
            )
            histogram = histogram.astype(np.float32)
            total = float(np.sum(histogram))
            if total > 0.0:
                histogram = histogram / total - 1.0 / bins
            histograms.append(histogram)
    return np.concatenate(histograms)


def _pad_to_square(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    side = max(height, width)
    top = (side - height) // 2
    bottom = side - height - top
    left = (side - width) // 2
    right = side - width - left
    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_REPLICATE)


def _align_face(
    image: np.ndarray, landmarks: np.ndarray, bounds: np.ndarray
) -> np.ndarray:
    transform, _ = cv2.estimateAffinePartial2D(
        landmarks, _STANDARD_FACE_POINTS, method=cv2.LMEDS
    )
    if transform is not None:
        return cv2.warpAffine(image, transform, _ALIGNED_FACE_SIZE)

    x, y, width, height = bounds.astype(np.int32)
    crop = image[max(0, y) : max(0, y) + height, max(0, x) : max(0, x) + width]
    return cv2.resize(crop, _ALIGNED_FACE_SIZE, interpolation=cv2.INTER_AREA)


def _face_geometry(landmarks: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    x, y, width, height = bounds
    scale = np.array([max(width, 1.0), max(height, 1.0)], dtype=np.float32)
    center = np.array([x + width / 2.0, y + height / 2.0], dtype=np.float32)
    return normalize_vector(((landmarks - center) / scale).flatten())


def _softmax(values: np.ndarray, temperature: float) -> np.ndarray:
    shifted = values.astype(np.float32) - float(np.max(values))
    shifted /= max(temperature, 1e-6)
    exponential = np.exp(shifted)
    return normalize_vector(exponential / float(np.sum(exponential)))
