"""Image loading, face detection, anonymisation, and saving."""
from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from detectors.face_detector import FaceBox, get_thread_detector
from processing.blur import anonymise_faces
from utils.file_scanner import output_path_for


@dataclass(frozen=True, slots=True)
class ProcessingOptions:
    """Options used for one batch run."""

    input_root: Path
    output_root: Path
    blur_strength: int
    blur_mode: str
    confidence_threshold: float
    copy_unmodified_backup: bool = False
    backup_root: Path | None = None


@dataclass(frozen=True, slots=True)
class ProcessingResult:
    """Result returned after processing one image."""

    input_path: Path
    output_path: Path
    faces_detected: int
    faces_blurred: int
    processing_time_seconds: float
    status: str
    error: str = ""


def _pil_to_bgr(image: Image.Image) -> np.ndarray:
    """Convert a Pillow RGB image to OpenCV BGR."""
    rgb = np.array(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _bgr_to_pil(image_bgr: np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR image to Pillow RGB."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _save_image(image: Image.Image, source: Image.Image, output_path: Path) -> None:
    """Save image while preserving metadata where Pillow supports it."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    save_kwargs: dict[str, Any] = {}

    if "exif" in source.info and suffix in {".jpg", ".jpeg", ".webp", ".tif", ".tiff"}:
        save_kwargs["exif"] = source.info["exif"]
    if "icc_profile" in source.info:
        save_kwargs["icc_profile"] = source.info["icc_profile"]

    if suffix in {".jpg", ".jpeg"}:
        save_kwargs.update({"quality": 95, "subsampling": 0, "optimize": True})
    elif suffix == ".png":
        save_kwargs.update({"optimize": True})
    elif suffix == ".webp":
        save_kwargs.update({"quality": 95, "method": 6})

    image.save(output_path, **save_kwargs)


def process_image(input_path: Path, options: ProcessingOptions) -> ProcessingResult:
    """Process a single image file and return stats. Never raises for normal file errors."""
    start = time.perf_counter()
    output_path = output_path_for(input_path, options.input_root, options.output_root)

    try:
        if output_path.resolve() == input_path.resolve():
            raise ValueError("Output path would overwrite the original image.")

        with Image.open(input_path) as original:
            # Rotate according to EXIF orientation, then clear orientation by saving the transformed pixels.
            oriented = ImageOps.exif_transpose(original)
            bgr = _pil_to_bgr(oriented)
            detector = get_thread_detector(options.confidence_threshold)
            boxes = detector.detect(bgr)
            processed = anonymise_faces(bgr, boxes, options.blur_mode, options.blur_strength)
            result_pil = _bgr_to_pil(processed)
            _save_image(result_pil, original, output_path)

        if options.copy_unmodified_backup and options.backup_root is not None:
            backup_path = output_path_for(input_path, options.input_root, options.backup_root)
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            if backup_path.resolve() != input_path.resolve():
                shutil.copy2(input_path, backup_path)

        elapsed = time.perf_counter() - start
        return ProcessingResult(
            input_path=input_path,
            output_path=output_path,
            faces_detected=len(boxes),
            faces_blurred=len(boxes),
            processing_time_seconds=elapsed,
            status="ok",
        )
    except (UnidentifiedImageError, OSError, PermissionError, MemoryError, ValueError) as exc:
        elapsed = time.perf_counter() - start
        return ProcessingResult(
            input_path=input_path,
            output_path=output_path,
            faces_detected=0,
            faces_blurred=0,
            processing_time_seconds=elapsed,
            status="error",
            error=str(exc),
        )


def preview_image(input_path: Path, blur_strength: int, blur_mode: str, confidence_threshold: float) -> tuple[Image.Image, Image.Image, Image.Image, list[FaceBox]]:
    """Return original, boxed preview, blurred result, and detected face boxes."""
    with Image.open(input_path) as original:
        oriented = ImageOps.exif_transpose(original).convert("RGB")
    bgr = cv2.cvtColor(np.array(oriented), cv2.COLOR_RGB2BGR)
    boxes = get_thread_detector(confidence_threshold).detect(bgr)

    boxed = bgr.copy()
    for box in boxes:
        cv2.rectangle(boxed, (box.x, box.y), (box.x + box.width, box.y + box.height), (0, 255, 255), 3)

    blurred = anonymise_faces(bgr, boxes, blur_mode, blur_strength)
    return (
        oriented,
        _bgr_to_pil(boxed),
        _bgr_to_pil(blurred),
        boxes,
    )
