# Face Blur Studio

A desktop application for automatically detecting and blurring faces in batches of images. Powered by MediaPipe's BlazeFace neural network and built with PySide6.

## Features

- **AI face detection** using MediaPipe BlazeFace (short-range model)
- **Two anonymisation modes** — Gaussian blur or pixelation
- **Batch processing** with multi-threaded workers and a live progress bar
- **Non-destructive** — originals are never modified; output goes to a separate folder with the folder structure preserved
- **Preview mode** — inspect bounding boxes and the blurred result before committing a full batch run
- **Undo mode** — optionally copy originals to a backup folder before processing
- **CSV log** — every processed image is recorded in `face_blur_log.csv` in the output folder
- **Persistent settings** — all options are saved to `~/.face_blur_studio/config.json` between sessions

## Supported formats

`.jpg` / `.jpeg`, `.png`, `.webp`, `.bmp`, `.tif` / `.tiff`

## Requirements

- Python 3.10+
- The dependencies listed in `requirements.txt`

## Installation

```bash
pip install -r requirements.txt
```

On first launch the app downloads the BlazeFace model (~224 KB) from Google's model storage and caches it next to the detector module. An internet connection is only needed once.

## Usage

```bash
python app.py
```

1. Set an **Input Folder** containing the images to process.
2. Set an **Output Folder** where blurred copies will be saved (must be different from input).
3. Adjust processing options (see below).
4. Click **Preview First Image** to verify detection quality before running.
5. Click **Start** to process the entire folder.

### Processing options

| Option | Default | Description |
|---|---|---|
| Blur Strength | 31 | Kernel size for Gaussian blur or block size for pixelation (3–101, odd) |
| Blur Mode | Gaussian Blur | `Gaussian Blur` or `Pixelation` |
| Confidence Threshold | 0.60 | Minimum detection score to accept a face (0.10–0.95) |
| Workers | 0 (auto) | Thread count; 0 picks `min(8, cpu_count)` automatically |
| Include Subfolders | on | Recurse into subdirectories |
| Undo mode | off | Copy originals to a Backup Folder before writing blurred output |

## Project structure

```
face_blur_app/
├── app.py                      # Entry point
├── requirements.txt
├── detectors/
│   ├── face_detector.py        # MediaPipe Tasks wrapper, per-thread detector pool
│   └── blaze_face_short_range.tflite   # Downloaded on first run
├── processing/
│   ├── image_processor.py      # Load → detect → blur → save pipeline
│   └── blur.py                 # Gaussian blur and pixelation implementations
├── ui/
│   └── main_window.py          # PySide6 main window and batch worker
└── utils/
    ├── config.py               # JSON settings persistence
    ├── file_scanner.py         # Folder scanning and output path mapping
    └── logger.py               # CSV log writer
```

## Notes

- EXIF orientation is applied before detection so portrait photos are handled correctly.
- EXIF and ICC profile metadata are preserved in the output files where Pillow supports it.
- The face bounding box is expanded by ~18% horizontally and ~22% vertically to cover hairlines and chins before blurring.
- Settings are stored at `~/.face_blur_studio/config.json`.
