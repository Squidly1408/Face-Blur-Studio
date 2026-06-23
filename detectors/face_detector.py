"""AI face detection based on MediaPipe Tasks API."""
from __future__ import annotations

import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


@dataclass(frozen=True, slots=True)
class FaceBox:
    """Detected face bounding box in pixel coordinates."""

    x: int
    y: int
    width: int
    height: int
    confidence: float


_thread_local = threading.local()

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
_MODEL_PATH = Path(__file__).parent / "blaze_face_short_range.tflite"


def _ensure_model() -> str:
    if not _MODEL_PATH.exists():
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
    return str(_MODEL_PATH)


class FaceDetector:
    """MediaPipe Tasks face detector wrapper.

    One detector instance is created per worker thread because MediaPipe graph
    objects should not be shared across threads.
    """

    def __init__(self, confidence_threshold: float = 0.6) -> None:
        self.confidence_threshold = confidence_threshold
        model_path = _ensure_model()

        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            min_detection_confidence=float(confidence_threshold),
        )
        self._detector = mp.tasks.vision.FaceDetector.create_from_options(options)

    def detect(self, image_bgr: np.ndarray) -> list[FaceBox]:
        """Detect faces in a BGR OpenCV image."""
        height, width = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        results = self._detector.detect(mp_image)
        boxes: list[FaceBox] = []

        if not results.detections:
            return boxes

        for detection in results.detections:
            confidence = float(detection.categories[0].score) if detection.categories else 0.0
            if confidence < self.confidence_threshold:
                continue

            bbox = detection.bounding_box
            x = max(0, bbox.origin_x)
            y = max(0, bbox.origin_y)
            w = min(width - x, bbox.width)
            h = min(height - y, bbox.height)

            # Expand slightly so blur covers face edges, hairline, and chin.
            pad_x = int(w * 0.18)
            pad_y = int(h * 0.22)
            x = max(0, x - pad_x)
            y = max(0, y - pad_y)
            w = min(width - x, w + pad_x * 2)
            h = min(height - y, h + pad_y * 2)

            if w > 0 and h > 0:
                boxes.append(FaceBox(x=x, y=y, width=w, height=h, confidence=confidence))

        return boxes

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._detector.close()


def get_thread_detector(confidence_threshold: float) -> FaceDetector:
    """Return a per-thread detector matching the requested confidence."""
    current = getattr(_thread_local, "detector", None)
    current_threshold = getattr(_thread_local, "threshold", None)
    if current is None or current_threshold != confidence_threshold:
        if current is not None:
            current.close()
        _thread_local.detector = FaceDetector(confidence_threshold)
        _thread_local.threshold = confidence_threshold
    return _thread_local.detector
