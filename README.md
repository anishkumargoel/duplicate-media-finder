# Duplicate Photo & Video Finder

A browser-based local web application to detect, preview, and safely delete duplicate photos and videos in a folder (and optional subfolders).

## Features

- **Exact Duplicate Detection**: Fast multi-stage scan (file size → partial hash → full SHA-256) with zero false positives.
- **Visually Similar Detection**: Optional 64-bit perceptual hashing (`dHash`) for photos and sampled video frames, with adjustable sensitivity.
- **Browser Media Previews**: Side-by-side comparison of every duplicate case, including lightbox photo zoom, range-streamed video playback, and automatic `.heic` → JPEG conversion via `ffmpeg`.
- **Safe Deletion**: Delete individual files or bulk-delete selected duplicates (with "Keep 1 per case" auto-selection). Defaults to moving files to the Windows Recycle Bin.

## Requirements

- Python 3.10+
- `pip install -r requirements.txt`
- Optional: `ffmpeg` on `PATH` for `.heic` / `.heif` photo previews.

## Usage

```bash
python duplicate_finder.py
```

This starts a local server at `http://127.0.0.1:5050` and opens it in your browser. Click **Start Scan** to begin.

### CLI Options

- `--dir PATH`: Default folder to scan (defaults to the script's directory).
- `--port PORT`: Port to listen on (default: `5050`).
- `--host HOST`: Host to bind (default: `127.0.0.1`).
- `--no-browser`: Do not automatically open the browser.
