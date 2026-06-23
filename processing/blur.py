"""Face anonymisation effects."""
from __future__ import annotations

import cv2
import numpy as np

from detectors.face_detector import FaceBox


def _odd_kernel(value: int) -> int:
    """Gaussian blur kernels must be positive odd numbers."""
    value = max(3, int(value))
    return value if value % 2 == 1 else value + 1


def apply_gaussian_blur(image: np.ndarray, box: FaceBox, strength: int) -> None:
    """Apply Gaussian blur to one face region in-place."""
    roi = image[box.y:box.y + box.height, box.x:box.x + box.width]
    if roi.size == 0:
        return
    kernel = _odd_kernel(strength)
    image[box.y:box.y + box.height, box.x:box.x + box.width] = cv2.GaussianBlur(roi, (kernel, kernel), 0)


def apply_pixelation(image: np.ndarray, box: FaceBox, strength: int) -> None:
    """Apply pixelation to one face region in-place."""
    roi = image[box.y:box.y + box.height, box.x:box.x + box.width]
    if roi.size == 0:
        return
    pixel_size = max(4, int(strength / 2))
    small_w = max(1, box.width // pixel_size)
    small_h = max(1, box.height // pixel_size)
    small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    pixelated = cv2.resize(small, (box.width, box.height), interpolation=cv2.INTER_NEAREST)
    image[box.y:box.y + box.height, box.x:box.x + box.width] = pixelated


def anonymise_faces(image: np.ndarray, boxes: list[FaceBox], mode: str, strength: int) -> np.ndarray:
    """Return an image copy with all faces anonymised."""
    output = image.copy()
    for box in boxes:
        if mode == "Pixelation":
            apply_pixelation(output, box, strength)
        else:
            apply_gaussian_blur(output, box, strength)
    return output
