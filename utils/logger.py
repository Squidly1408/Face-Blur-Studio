"""CSV export logging."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class CsvLogRow:
    """One processed-image log row."""

    filename: str
    faces_detected: int
    processing_time_seconds: float
    status: str
    error: str = ""


class CsvLogWriter:
    """Writes processing rows to a CSV file."""

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(
            self._file,
            fieldnames=["filename", "faces_detected", "processing_time_seconds", "status", "error"],
        )
        self._writer.writeheader()

    def write_row(self, row: CsvLogRow) -> None:
        """Append a row and flush immediately to protect progress during long jobs."""
        self._writer.writerow(
            {
                "filename": row.filename,
                "faces_detected": row.faces_detected,
                "processing_time_seconds": f"{row.processing_time_seconds:.4f}",
                "status": row.status,
                "error": row.error,
            }
        )
        self._file.flush()

    def close(self) -> None:
        """Close the underlying file."""
        self._file.close()
