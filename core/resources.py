"""Resource path resolver supporting both source and PyInstaller --onefile modes."""

from __future__ import annotations

import sys
from pathlib import Path


def get_bundle_dir() -> Path:
    """Return the root directory containing bundled assets (models, bin, etc.)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent


def get_models_dir() -> Path:
    """Return the directory containing MediaPipe .task model files."""
    return get_bundle_dir() / "models"


def get_ffmpeg_path() -> str:
    """Return path to bundled ffmpeg.exe if present, else fall back to imageio-ffmpeg."""
    base = get_bundle_dir()
    candidates: list[Path] = [base / "bin" / "ffmpeg.exe"]
    bin_dir = base / "bin"
    if bin_dir.is_dir():
        candidates.extend(sorted(bin_dir.glob("ffmpeg*.exe")))
    candidates.append(base / "ffmpeg.exe")
    for cand in candidates:
        if cand.is_file():
            return str(cand)

    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()
