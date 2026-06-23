"""Main PySide6 GUI for Face Blur Studio."""
from __future__ import annotations

import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal, Slot
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QSlider,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from PIL.ImageQt import ImageQt

from processing.image_processor import ProcessingOptions, ProcessingResult, preview_image, process_image
from utils.config import AppSettings, ConfigManager
from utils.file_scanner import scan_images
from utils.logger import CsvLogRow, CsvLogWriter


DARK_STYLESHEET = """
QWidget { background: #111318; color: #eef2f7; font-size: 13px; }
QGroupBox { border: 1px solid #303642; border-radius: 10px; margin-top: 12px; padding: 12px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 14px; padding: 0 6px; color: #7dd3fc; }
QLineEdit, QTextEdit, QComboBox, QSpinBox { background: #1b1f2a; border: 1px solid #343b4a; border-radius: 8px; padding: 8px; }
QPushButton { background: #2563eb; border: 0; border-radius: 8px; padding: 9px 14px; font-weight: 600; }
QPushButton:hover { background: #3b82f6; }
QPushButton:disabled { background: #3a4050; color: #8b93a3; }
QPushButton#danger { background: #dc2626; }
QPushButton#secondary { background: #374151; }
QProgressBar { background: #1b1f2a; border: 1px solid #343b4a; border-radius: 8px; text-align: center; height: 20px; }
QProgressBar::chunk { background: #22c55e; border-radius: 8px; }
QSlider::groove:horizontal { height: 6px; background: #343b4a; border-radius: 3px; }
QSlider::handle:horizontal { width: 18px; margin: -6px 0; border-radius: 9px; background: #7dd3fc; }
"""


class WorkerSignals(QObject):
    """Signals sent from background processing to the UI thread."""

    started = Signal(int)
    progress = Signal(object)
    log = Signal(str)
    finished = Signal(dict)
    failed = Signal(str)


class BatchWorker(QRunnable):
    """Thread-pool runnable that manages a multi-threaded image batch."""

    def __init__(self, files: list[Path], options: ProcessingOptions, workers: int) -> None:
        super().__init__()
        self.files = files
        self.options = options
        self.workers = workers
        self.signals = WorkerSignals()
        self.cancelled = False

    def cancel(self) -> None:
        """Ask the worker to stop scheduling new work."""
        self.cancelled = True

    @Slot()
    def run(self) -> None:
        """Run the batch and report progress."""
        start = time.perf_counter()
        total = len(self.files)
        processed = 0
        faces_detected = 0
        faces_blurred = 0
        errors = 0
        images_with_faces = 0
        csv_writer: CsvLogWriter | None = None

        try:
            self.signals.started.emit(total)
            csv_writer = CsvLogWriter(self.options.output_root / "face_blur_log.csv")
            max_workers = self.workers or max(1, min(8, (os.cpu_count() or 4)))

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                pending: set[Future[ProcessingResult]] = set()
                file_iter = iter(self.files)

                def submit_next() -> None:
                    if self.cancelled:
                        return
                    try:
                        path = next(file_iter)
                    except StopIteration:
                        return
                    pending.add(executor.submit(process_image, path, self.options))

                for _ in range(min(max_workers * 2, total)):
                    submit_next()

                while pending:
                    done = {future for future in pending if future.done()}
                    if not done:
                        time.sleep(0.05)
                        continue

                    for future in done:
                        pending.remove(future)
                        result = future.result()
                        processed += 1
                        faces_detected += result.faces_detected
                        faces_blurred += result.faces_blurred
                        if result.faces_detected > 0:
                            images_with_faces += 1
                        if result.status != "ok":
                            errors += 1

                        csv_writer.write_row(
                            CsvLogRow(
                                filename=str(result.input_path),
                                faces_detected=result.faces_detected,
                                processing_time_seconds=result.processing_time_seconds,
                                status=result.status,
                                error=result.error,
                            )
                        )
                        self.signals.progress.emit(result)
                        if result.status == "ok":
                            self.signals.log.emit(f"OK: {result.input_path.name} | faces: {result.faces_detected}")
                        else:
                            self.signals.log.emit(f"ERROR: {result.input_path.name} | {result.error}")
                        submit_next()

                    if self.cancelled:
                        for future in pending:
                            future.cancel()
                        break

            elapsed = time.perf_counter() - start
            self.signals.finished.emit(
                {
                    "cancelled": self.cancelled,
                    "total": total,
                    "processed": processed,
                    "images_with_faces": images_with_faces,
                    "faces_detected": faces_detected,
                    "faces_blurred": faces_blurred,
                    "errors": errors,
                    "elapsed": elapsed,
                }
            )
        except Exception as exc:
            self.signals.failed.emit(str(exc))
        finally:
            if csv_writer is not None:
                csv_writer.close()


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self, config: ConfigManager) -> None:
        super().__init__()
        self.config = config
        self.settings = self.config.load()
        self.worker: BatchWorker | None = None
        self.thread_pool = QThreadPool.globalInstance()
        self.total_files = 0
        self.processed_files = 0
        self.faces_detected = 0
        self.faces_blurred = 0
        self.errors = 0
        self.start_time = 0.0

        self.setWindowTitle("Face Blur Studio")
        self.resize(1280, 820)
        QApplication.instance().setStyleSheet(DARK_STYLESHEET)

        self._build_ui()
        self._load_settings()

    def _build_ui(self) -> None:
        central = QWidget()
        root = QHBoxLayout(central)
        splitter = QSplitter(Qt.Horizontal)
        root.addWidget(splitter)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([520, 760])

        folders = QGroupBox("Folders")
        folder_form = QFormLayout(folders)
        self.input_edit = QLineEdit()
        self.output_edit = QLineEdit()
        self.backup_edit = QLineEdit()
        folder_form.addRow("Input Folder", self._browse_row(self.input_edit, self._choose_input))
        folder_form.addRow("Output Folder", self._browse_row(self.output_edit, self._choose_output))
        folder_form.addRow("Backup Folder", self._browse_row(self.backup_edit, self._choose_backup))
        left_layout.addWidget(folders)

        options = QGroupBox("Processing Options")
        options_form = QFormLayout(options)
        self.blur_slider = QSlider(Qt.Horizontal)
        self.blur_slider.setRange(3, 101)
        self.blur_slider.setSingleStep(2)
        self.blur_value = QLabel()
        self.blur_slider.valueChanged.connect(lambda v: self.blur_value.setText(str(v if v % 2 == 1 else v + 1)))
        blur_row = QHBoxLayout()
        blur_row.addWidget(self.blur_slider)
        blur_row.addWidget(self.blur_value)
        blur_widget = QWidget()
        blur_widget.setLayout(blur_row)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Gaussian Blur", "Pixelation"])
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(10, 95)
        self.conf_value = QLabel()
        self.conf_slider.valueChanged.connect(lambda v: self.conf_value.setText(f"{v / 100:.2f}"))
        conf_row = QHBoxLayout()
        conf_row.addWidget(self.conf_slider)
        conf_row.addWidget(self.conf_value)
        conf_widget = QWidget()
        conf_widget.setLayout(conf_row)

        self.include_subfolders_check = QCheckBox("Include subfolders")
        self.backup_check = QCheckBox("Undo mode: copy originals to backup folder")
        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(0, 32)
        self.workers_spin.setToolTip("0 = automatic")
        options_form.addRow("Blur Strength", blur_widget)
        options_form.addRow("Blur Mode", self.mode_combo)
        options_form.addRow("Confidence Threshold", conf_widget)
        options_form.addRow("Workers", self.workers_spin)
        options_form.addRow("", self.include_subfolders_check)
        options_form.addRow("", self.backup_check)
        left_layout.addWidget(options)

        controls = QHBoxLayout()
        self.start_button = QPushButton("Start")
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("danger")
        self.cancel_button.setEnabled(False)
        self.preview_button = QPushButton("Preview First Image")
        self.preview_button.setObjectName("secondary")
        controls.addWidget(self.start_button)
        controls.addWidget(self.cancel_button)
        controls.addWidget(self.preview_button)
        left_layout.addLayout(controls)

        progress_box = QGroupBox("Progress")
        progress_layout = QVBoxLayout(progress_box)
        self.progress_bar = QProgressBar()
        self.current_file = QLabel("Current file: -")
        self.eta_label = QLabel("ETA: -")
        self.stats_label = QLabel("Images processed: 0 | Faces detected: 0 | Faces blurred: 0 | Errors: 0")
        progress_layout.addWidget(self.progress_bar)
        progress_layout.addWidget(self.current_file)
        progress_layout.addWidget(self.eta_label)
        progress_layout.addWidget(self.stats_label)
        left_layout.addWidget(progress_box)

        self.log_window = QTextEdit()
        self.log_window.setReadOnly(True)
        left_layout.addWidget(QLabel("Log"))
        left_layout.addWidget(self.log_window, 1)

        preview_box = QGroupBox("Preview")
        preview_layout = QGridLayout(preview_box)
        self.original_preview = QLabel("Original")
        self.box_preview = QLabel("Bounding boxes")
        self.result_preview = QLabel("Blurred result")
        for label in (self.original_preview, self.box_preview, self.result_preview):
            label.setAlignment(Qt.AlignCenter)
            label.setMinimumSize(220, 220)
            label.setStyleSheet("border: 1px solid #303642; border-radius: 10px; background: #0b0d12;")
            label.setScaledContents(False)
        preview_layout.addWidget(QLabel("Original"), 0, 0)
        preview_layout.addWidget(QLabel("Face bounding boxes"), 0, 1)
        preview_layout.addWidget(QLabel("Blurred result"), 0, 2)
        preview_layout.addWidget(self.original_preview, 1, 0)
        preview_layout.addWidget(self.box_preview, 1, 1)
        preview_layout.addWidget(self.result_preview, 1, 2)
        right_layout.addWidget(preview_box, 1)

        help_text = QLabel(
            "CSV log is exported to the output folder as face_blur_log.csv. "
            "Original images are never modified. Use a separate output folder."
        )
        help_text.setWordWrap(True)
        right_layout.addWidget(help_text)

        self.start_button.clicked.connect(self.start_processing)
        self.cancel_button.clicked.connect(self.cancel_processing)
        self.preview_button.clicked.connect(self.preview_first_image)
        self.setCentralWidget(central)

    def _browse_row(self, edit: QLineEdit, callback) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        button = QPushButton("Browse")
        button.setObjectName("secondary")
        button.clicked.connect(callback)
        layout.addWidget(edit)
        layout.addWidget(button)
        return row

    def _choose_input(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose input folder", self.input_edit.text())
        if folder:
            self.input_edit.setText(folder)

    def _choose_output(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose output folder", self.output_edit.text())
        if folder:
            self.output_edit.setText(folder)

    def _choose_backup(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose backup folder", self.backup_edit.text())
        if folder:
            self.backup_edit.setText(folder)

    def _load_settings(self) -> None:
        s = self.settings
        self.input_edit.setText(s.input_folder)
        self.output_edit.setText(s.output_folder)
        self.backup_edit.setText(s.backup_folder)
        self.blur_slider.setValue(s.blur_strength)
        self.blur_value.setText(str(s.blur_strength))
        self.mode_combo.setCurrentText(s.blur_mode)
        self.conf_slider.setValue(int(s.confidence_threshold * 100))
        self.conf_value.setText(f"{s.confidence_threshold:.2f}")
        self.include_subfolders_check.setChecked(s.include_subfolders)
        self.backup_check.setChecked(s.copy_unmodified_backup)
        self.workers_spin.setValue(s.workers)

    def _save_settings(self) -> None:
        settings = AppSettings(
            input_folder=self.input_edit.text(),
            output_folder=self.output_edit.text(),
            backup_folder=self.backup_edit.text(),
            blur_strength=self._blur_strength(),
            blur_mode=self.mode_combo.currentText(),
            confidence_threshold=self.conf_slider.value() / 100,
            include_subfolders=self.include_subfolders_check.isChecked(),
            copy_unmodified_backup=self.backup_check.isChecked(),
            workers=self.workers_spin.value(),
        )
        self.config.save(settings)

    def _blur_strength(self) -> int:
        value = self.blur_slider.value()
        return value if value % 2 == 1 else value + 1

    def _options(self) -> ProcessingOptions:
        backup_root = Path(self.backup_edit.text()) if self.backup_edit.text() else None
        return ProcessingOptions(
            input_root=Path(self.input_edit.text()).resolve(),
            output_root=Path(self.output_edit.text()).resolve(),
            blur_strength=self._blur_strength(),
            blur_mode=self.mode_combo.currentText(),
            confidence_threshold=self.conf_slider.value() / 100,
            copy_unmodified_backup=self.backup_check.isChecked(),
            backup_root=backup_root,
        )

    def _validate(self) -> bool:
        input_root = Path(self.input_edit.text())
        output_root = Path(self.output_edit.text())
        if not input_root.exists() or not input_root.is_dir():
            QMessageBox.warning(self, "Missing input", "Choose a valid input folder.")
            return False
        if not output_root:
            QMessageBox.warning(self, "Missing output", "Choose an output folder.")
            return False
        try:
            if input_root.resolve() == output_root.resolve():
                QMessageBox.warning(self, "Unsafe output", "Output folder must be different from the input folder.")
                return False
        except Exception:
            return False
        if self.backup_check.isChecked() and not self.backup_edit.text():
            QMessageBox.warning(self, "Missing backup", "Choose a backup folder or disable undo mode.")
            return False
        return True

    def start_processing(self) -> None:
        """Start a cancellable batch run."""
        if not self._validate():
            return
        self._save_settings()
        options = self._options()
        try:
            files = scan_images(options.input_root, self.include_subfolders_check.isChecked())
        except PermissionError as exc:
            QMessageBox.critical(self, "Scan failed", str(exc))
            return

        if not files:
            QMessageBox.information(self, "No images", "No supported image files were found.")
            return

        options.output_root.mkdir(parents=True, exist_ok=True)
        self.total_files = len(files)
        self.processed_files = 0
        self.faces_detected = 0
        self.faces_blurred = 0
        self.errors = 0
        self.start_time = time.perf_counter()
        self.log_window.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(len(files))
        self.start_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.preview_button.setEnabled(False)

        self.worker = BatchWorker(files, options, self.workers_spin.value())
        self.worker.signals.started.connect(lambda total: self._append_log(f"Started batch: {total} images"))
        self.worker.signals.progress.connect(self._on_progress)
        self.worker.signals.log.connect(self._append_log)
        self.worker.signals.finished.connect(self._on_finished)
        self.worker.signals.failed.connect(self._on_failed)
        self.thread_pool.start(self.worker)

    def cancel_processing(self) -> None:
        """Request cancellation."""
        if self.worker is not None:
            self.worker.cancel()
            self.cancel_button.setEnabled(False)
            self._append_log("Cancellation requested. Finishing in-progress images...")

    def preview_first_image(self) -> None:
        """Preview detection on the first supported image in the input folder."""
        if not self._validate():
            return
        options = self._options()
        files = scan_images(options.input_root, self.include_subfolders_check.isChecked())
        if not files:
            QMessageBox.information(self, "No images", "No supported image files were found.")
            return
        try:
            original, boxed, blurred, boxes = preview_image(
                files[0],
                options.blur_strength,
                options.blur_mode,
                options.confidence_threshold,
            )
            self._set_preview(self.original_preview, original)
            self._set_preview(self.box_preview, boxed)
            self._set_preview(self.result_preview, blurred)
            self._append_log(f"Preview: {files[0].name} | faces detected: {len(boxes)}")
        except Exception as exc:
            QMessageBox.critical(self, "Preview failed", str(exc))

    def _set_preview(self, label: QLabel, image: Image.Image) -> None:
        qimage = ImageQt(image)
        pixmap = QPixmap.fromImage(qimage)
        label.setPixmap(pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    @Slot(object)
    def _on_progress(self, result: ProcessingResult) -> None:
        self.processed_files += 1
        self.faces_detected += result.faces_detected
        self.faces_blurred += result.faces_blurred
        if result.status != "ok":
            self.errors += 1
        self.progress_bar.setValue(self.processed_files)
        self.current_file.setText(f"Current file: {result.input_path}")
        elapsed = max(0.001, time.perf_counter() - self.start_time)
        rate = self.processed_files / elapsed
        remaining = max(0, self.total_files - self.processed_files)
        eta = remaining / rate if rate > 0 else 0
        percent = (self.processed_files / self.total_files) * 100 if self.total_files else 0
        self.eta_label.setText(f"ETA: {eta:,.0f}s | {percent:.1f}%")
        self.stats_label.setText(
            f"Images processed: {self.processed_files} / {self.total_files} | "
            f"Faces detected: {self.faces_detected} | Faces blurred: {self.faces_blurred} | Errors: {self.errors}"
        )

    @Slot(dict)
    def _on_finished(self, summary: dict) -> None:
        self.start_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.preview_button.setEnabled(True)
        status = "Cancelled" if summary.get("cancelled") else "Complete"
        self._append_log(
            f"{status}. Processed {summary['processed']}/{summary['total']} images, "
            f"images with faces: {summary['images_with_faces']}, faces: {summary['faces_detected']}, "
            f"errors: {summary['errors']}, elapsed: {summary['elapsed']:.1f}s"
        )
        QMessageBox.information(
            self,
            "Batch Summary",
            f"{status}\n\n"
            f"Total images: {summary['total']}\n"
            f"Images processed: {summary['processed']}\n"
            f"Images containing faces: {summary['images_with_faces']}\n"
            f"Total faces detected: {summary['faces_detected']}\n"
            f"Faces blurred: {summary['faces_blurred']}\n"
            f"Errors: {summary['errors']}\n"
            f"Total processing time: {summary['elapsed']:.1f}s\n\n"
            f"CSV log: {Path(self.output_edit.text()) / 'face_blur_log.csv'}",
        )

    @Slot(str)
    def _on_failed(self, message: str) -> None:
        self.start_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.preview_button.setEnabled(True)
        QMessageBox.critical(self, "Processing failed", message)

    @Slot(str)
    def _append_log(self, message: str) -> None:
        self.log_window.append(message)
