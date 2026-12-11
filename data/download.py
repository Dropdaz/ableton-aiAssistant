"""Download and extract the Groove MIDI Dataset (MIDI-only version).

Dataset: https://magenta.tensorflow.org/datasets/groove
License: CC BY 4.0, Google LLC. Attribution is required when using it.

Usage:
    python data/download.py

The script is idempotent: if the dataset is already extracted, it does nothing.
"""

import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip"
EXPECTED_SIZE = 3_260_318  # bytes, checked on 2026-12-11

RAW_DIR = Path(__file__).resolve().parent / "raw"
ZIP_PATH = RAW_DIR / "groove-v1.0.0-midionly.zip"
EXTRACT_DIR = RAW_DIR / "groove"


def download() -> None:
    if ZIP_PATH.exists() and ZIP_PATH.stat().st_size == EXPECTED_SIZE:
        print(f"Already downloaded: {ZIP_PATH}")
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...")
    tmp_path = ZIP_PATH.with_suffix(".part")
    urllib.request.urlretrieve(URL, tmp_path)
    size = tmp_path.stat().st_size
    if size != EXPECTED_SIZE:
        tmp_path.unlink()
        sys.exit(f"Unexpected file size: {size} bytes (expected {EXPECTED_SIZE}). Aborting.")
    tmp_path.replace(ZIP_PATH)
    print(f"Saved {ZIP_PATH} ({size / 1e6:.1f} MB)")


def extract() -> None:
    # A marker file is written only after a full, successful extraction,
    # so a half-finished extraction is never mistaken for a complete one.
    marker = EXTRACT_DIR / ".extracted"
    if marker.exists():
        print(f"Already extracted: {EXTRACT_DIR}")
        return
    with zipfile.ZipFile(ZIP_PATH) as zf:
        # The archive's top-level folder is "groove/", so extract into RAW_DIR.
        # It was created on macOS and contains "Icon\r" folder-icon files,
        # which are invalid file names on Windows: extract only what we need.
        wanted = [
            name for name in zf.namelist()
            if name.endswith((".mid", ".csv", "/LICENSE", "/README"))
        ]
        zf.extractall(RAW_DIR, members=wanted)
    n_files = sum(1 for _ in EXTRACT_DIR.rglob("*.mid"))
    marker.touch()
    print(f"Extracted {n_files} MIDI files into {EXTRACT_DIR}")


if __name__ == "__main__":
    download()
    extract()
