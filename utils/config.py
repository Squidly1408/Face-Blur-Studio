"""JSON settings persistence."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class AppSettings:
    """Persistent user settings."""

    input_folder: str = ""
    output_folder: str = ""
    backup_folder: str = ""
    blur_strength: int = 31
    blur_mode: str = "Gaussian Blur"
    confidence_threshold: float = 0.60
    include_subfolders: bool = True
    copy_unmodified_backup: bool = False
    workers: int = 0


class ConfigManager:
    """Loads and saves the application config file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> AppSettings:
        """Load settings from disk, returning defaults on failure."""
        if not self.path.exists():
            return AppSettings()
        try:
            data: dict[str, Any] = json.loads(self.path.read_text(encoding="utf-8"))
            defaults = asdict(AppSettings())
            defaults.update({k: v for k, v in data.items() if k in defaults})
            return AppSettings(**defaults)
        except Exception:
            return AppSettings()

    def save(self, settings: AppSettings) -> None:
        """Save settings to disk."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
