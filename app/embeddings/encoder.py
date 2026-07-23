from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np


logger = logging.getLogger(__name__)


class NoSubjectError(ValueError):
    """Raised when a live frame does not contain a segmented person."""


class GestureEncoder:
    """Build a normalized gesture-detail vector from one segmentation model.

    PPHumanSeg is the only learned model in the pipeline. Its binary foreground
    mask locates the subject, then the encoder compares whole-body geometry plus
    masked interior luminance and edge detail.
    """

    MODEL_NAME = "pphumanseg-gesture-detail-v1"
    INPUT_SIZE = 192
    GEOMETRY_DIMENSION = 3216
    EMBEDDING_DIMENSION = 5408
    _MIN_SUBJECT_COVERAGE = 0.015
    _MAX_SUBJECT_COVERAGE = 0.98

    def __init__(self, model_file: Path) -> None:
        if not model_file.is_file():
            raise RuntimeError(f"Foreground model is missing: {model_file}")
        started = time.perf_counter()
        try:
            self._net: cv2.dnn.Net | None = cv2.dnn.readNet(str(model_file))
        except cv2.error as exc:
            raise RuntimeError(f"Could not load foreground model: {model_file}") from exc
        self.model_file = model_file.resolve()
        logger.info(
            "Foreground model loaded in %.1f ms: %s",
            (time.perf_counter() - started) * 1000.0,
            self.MODEL_NAME,
        )

    def encode_image(
        self, image: np.ndarray, *, require_detected_subject: bool = False
    ) -> np.ndarray:
        if image is None or image.size == 0:
            raise ValueError("Cannot encode an empty image")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a BGR image with three channels")

        mask = self.extract_subject_mask(image)
        if mask is None:
            if require_detected_subject:
                raise NoSubjectError("No person was segmented in the camera frame")
            mask = _fallback_foreground_mask(image)
        return encode_subject(image, mask)

    def encode_file(self, image_path: Path) -> np.ndarray:
        data = np.fromfile(str(image_path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not load image file: {image_path}")
        image = np.asarray(image)
        try:
            return self.encode_image(image)
        except cv2.error as exc:
            raise ValueError(f"Could not encode image file: {image_path}") from exc

    def extract_subject_mask(self, image: np.ndarray) -> np.ndarray | None:
        net = self._net
        if net is None:
            raise RuntimeError("Gesture encoder is closed")

        resized = cv2.resize(
            image,
            (self.INPUT_SIZE, self.INPUT_SIZE),
            interpolation=cv2.INTER_AREA,
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalized = (rgb - 0.5) / 0.5
        net.setInput(cv2.dnn.blobFromImage(normalized))
        output = net.forward()
        if output.ndim != 4 or output.shape[1] != 2:
            raise RuntimeError(
                f"Foreground model returned an unexpected tensor: {output.shape}"
            )
        raw_mask = np.argmax(output[0], axis=0).astype(np.uint8) * 255
        mask = cv2.resize(
            raw_mask,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        return _clean_subject_mask(mask)

    def close(self) -> None:
        self._net = None


def encode_subject(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Convert a subject crop to a fixed-length normalized gesture-detail vector."""
    if image is None or image.size == 0:
        raise ValueError("Cannot encode an empty image")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a BGR image with three channels")
    if mask.shape[:2] != image.shape[:2]:
        raise ValueError("Subject mask shape must match image shape")

    normalized_mask, normalized_image = _normalize_subject(mask, image, 96)
    if normalized_image is None:
        raise RuntimeError("Subject image normalization did not return an image")
    geometry = _encode_normalized_mask(normalized_mask)

    gray = cv2.cvtColor(normalized_image, cv2.COLOR_BGR2GRAY)
    mask_float = (normalized_mask >= 128).astype(np.float32)
    gray_float = gray.astype(np.float32) / 255.0
    interior = gray_float * mask_float
    foreground_values = interior[mask_float > 0.0]
    if foreground_values.size:
        interior = (interior - float(np.mean(foreground_values))) * mask_float

    interior_32 = cv2.resize(
        interior, (32, 32), interpolation=cv2.INTER_AREA
    ).reshape(-1)

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 48, 128)
    edge_32 = cv2.resize(
        (edges.astype(np.float32) / 255.0) * mask_float,
        (32, 32),
        interpolation=cv2.INTER_AREA,
    ).reshape(-1)

    gradient_x = cv2.Sobel(interior, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(interior, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(
        gradient_x, gradient_y, angleInDegrees=True
    )
    interior_hog = _orientation_histogram(
        magnitude * mask_float, angle % 180.0, cells=4, bins=9
    )

    vector = np.concatenate(
        [
            np.sqrt(0.60) * normalize_vector(geometry),
            np.sqrt(0.20) * _normalize_or_zero(interior_32),
            np.sqrt(0.12) * _normalize_or_zero(edge_32),
            np.sqrt(0.08) * _normalize_or_zero(interior_hog),
        ]
    ).astype(np.float32)
    if vector.size != GestureEncoder.EMBEDDING_DIMENSION:
        raise RuntimeError(f"Unexpected embedding dimension: {vector.size}")
    return normalize_vector(vector)


def encode_mask(mask: np.ndarray) -> np.ndarray:
    """Convert a binary silhouette to a fixed-length normalized vector."""
    if mask is None or mask.size == 0:
        raise ValueError("Cannot encode an empty subject mask")
    normalized_mask, _ = _normalize_subject(mask, None, 96)
    return _encode_normalized_mask(normalized_mask)


def _encode_normalized_mask(normalized_mask: np.ndarray) -> np.ndarray:
    """Convert a normalized binary silhouette to geometry features."""

    mask_48 = cv2.resize(
        normalized_mask, (48, 48), interpolation=cv2.INTER_AREA
    ).astype(np.float32) / 255.0

    binary = (normalized_mask >= 128).astype(np.uint8)
    inside = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    outside = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 3)
    signed_distance = inside - outside
    distance_24 = cv2.resize(
        signed_distance, (24, 24), interpolation=cv2.INTER_AREA
    ).reshape(-1)

    mask_float = binary.astype(np.float32)
    gradient_x = cv2.Sobel(mask_float, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(mask_float, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(
        gradient_x, gradient_y, angleInDegrees=True
    )
    contour_hog = _orientation_histogram(magnitude, angle % 180.0, cells=4, bins=9)

    projections = np.concatenate(
        [np.mean(mask_float, axis=0), np.mean(mask_float, axis=1)]
    )
    vector = np.concatenate(
        [
            np.sqrt(0.45) * normalize_vector(mask_48.reshape(-1)),
            np.sqrt(0.25) * normalize_vector(distance_24),
            np.sqrt(0.20) * normalize_vector(contour_hog),
            np.sqrt(0.10) * normalize_vector(projections),
        ]
    ).astype(np.float32)
    if vector.size != GestureEncoder.GEOMETRY_DIMENSION:
        raise RuntimeError(f"Unexpected embedding dimension: {vector.size}")
    return normalize_vector(vector)


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    if norm <= 1e-12:
        raise ValueError("Cannot normalize a zero-length gesture vector")
    return array / norm


def _normalize_or_zero(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    if norm <= 1e-12:
        return np.zeros_like(array)
    return array / norm


def _clean_subject_mask(mask: np.ndarray) -> np.ndarray | None:
    binary = np.where(mask >= 128, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if count <= 1:
        return None
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    largest = np.where(labels == largest_label, 255, 0).astype(np.uint8)
    coverage = float(np.count_nonzero(largest)) / float(largest.size)
    if not (
        GestureEncoder._MIN_SUBJECT_COVERAGE
        <= coverage
        <= GestureEncoder._MAX_SUBJECT_COVERAGE
    ):
        return None
    return largest


def _fallback_foreground_mask(image: np.ndarray) -> np.ndarray:
    """Create a reference-only mask for animals, cartoons, and other subjects."""
    height, width = image.shape[:2]
    reduced_width = min(width, 384)
    scale = reduced_width / width
    reduced = cv2.resize(
        image,
        (reduced_width, max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    rh, rw = reduced.shape[:2]
    inset_x = max(1, round(rw * 0.04))
    inset_y = max(1, round(rh * 0.04))
    rectangle = (
        inset_x,
        inset_y,
        max(1, rw - 2 * inset_x),
        max(1, rh - 2 * inset_y),
    )
    labels = np.zeros((rh, rw), dtype=np.uint8)
    background = np.zeros((1, 65), dtype=np.float64)
    foreground = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(
            reduced,
            labels,
            rectangle,
            background,
            foreground,
            3,
            cv2.GC_INIT_WITH_RECT,
        )
        candidate = np.where(
            (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD), 255, 0
        ).astype(np.uint8)
        candidate = cv2.resize(
            candidate, (width, height), interpolation=cv2.INTER_NEAREST
        )
        cleaned = _clean_subject_mask(candidate)
        if cleaned is not None:
            return cleaned
    except cv2.error:
        pass

    fallback = np.zeros((height, width), dtype=np.uint8)
    cv2.ellipse(
        fallback,
        (width // 2, height // 2),
        (max(1, round(width * 0.42)), max(1, round(height * 0.46))),
        0,
        0,
        360,
        255,
        -1,
    )
    return fallback


def _normalize_subject(
    mask: np.ndarray, image: np.ndarray | None, size: int
) -> tuple[np.ndarray, np.ndarray | None]:
    binary = np.where(mask >= 128, 255, 0).astype(np.uint8)
    points = cv2.findNonZero(binary)
    if points is None:
        raise ValueError("Subject mask contains no foreground")
    x, y, width, height = cv2.boundingRect(points)
    margin_x = max(1, round(width * 0.08))
    margin_y = max(1, round(height * 0.08))
    left = max(0, x - margin_x)
    top = max(0, y - margin_y)
    right = min(binary.shape[1], x + width + margin_x)
    bottom = min(binary.shape[0], y + height + margin_y)
    crop = binary[top:bottom, left:right]
    image_crop = image[top:bottom, left:right] if image is not None else None

    side = max(crop.shape)
    canvas = np.zeros((side, side), dtype=np.uint8)
    offset_y = (side - crop.shape[0]) // 2
    offset_x = (side - crop.shape[1]) // 2
    canvas[
        offset_y : offset_y + crop.shape[0],
        offset_x : offset_x + crop.shape[1],
    ] = crop
    normalized_mask = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    if image_crop is None:
        return normalized_mask, None

    image_canvas = np.zeros((side, side, 3), dtype=image.dtype)
    image_canvas[
        offset_y : offset_y + image_crop.shape[0],
        offset_x : offset_x + image_crop.shape[1],
    ] = image_crop
    normalized_image = cv2.resize(
        image_canvas, (size, size), interpolation=cv2.INTER_AREA
    )
    normalized_image = np.where(normalized_mask[..., None] >= 128, normalized_image, 0)
    return normalized_mask, normalized_image


def _orientation_histogram(
    magnitude: np.ndarray, angle: np.ndarray, *, cells: int, bins: int
) -> np.ndarray:
    height, width = magnitude.shape
    cell_height = height // cells
    cell_width = width // cells
    histograms: list[np.ndarray] = []
    for row in range(cells):
        for column in range(cells):
            rows = slice(row * cell_height, (row + 1) * cell_height)
            columns = slice(column * cell_width, (column + 1) * cell_width)
            cell_angles = angle[rows, columns]
            cell_magnitudes = magnitude[rows, columns]
            bin_ids = np.minimum(
                (cell_angles * bins / 180.0).astype(np.int32), bins - 1
            )
            histogram = np.bincount(
                bin_ids.reshape(-1),
                weights=cell_magnitudes.reshape(-1),
                minlength=bins,
            ).astype(np.float32)
            histograms.append(histogram)
    return np.concatenate(histograms)
