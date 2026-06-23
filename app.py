"""Application entry point for Face Blur Studio."""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from ui.main_window import MainWindow
from utils.config import ConfigManager


APP_NAME = "Face Blur Studio"


def main() -> int:
    """Start the desktop application."""
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("FaceBlurStudio")

    config = ConfigManager(Path.home() / ".face_blur_studio" / "config.json")
    window = MainWindow(config)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
