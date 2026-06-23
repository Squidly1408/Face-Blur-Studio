"""File scanning helpers."""
from __future__ import annotations

from pathlib import Path

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def scan_images(input_folder: Path, include_subfolders: bool = True) -> list[Path]:
    """Return supported image paths without loading them into memory."""
    iterator = input_folder.rglob("*") if include_subfolders else input_folder.glob("*")
    return sorted(
        path for path in iterator
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def output_path_for(input_path: Path, input_root: Path, output_root: Path) -> Path:
    """Map an input path to the output path while preserving folder structure."""
    return output_root / input_path.relative_to(input_root)
