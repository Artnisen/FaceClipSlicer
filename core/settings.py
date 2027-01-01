"""Persistent user settings and advanced thresholds for FaceClip Slicer."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path


def get_settings_path() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "FaceClipSlicer" / "settings.json"
    return Path.home() / ".faceclipslicer_settings.json"


@dataclass
class AppSettings:
    # Slicer defaults
    clip_duration: float = 5.0
    sample_fps: float = 4.0
    min_face_coverage: int = 50
    export_mode: str = "turbo_copy"
    aspect_ratio: str = "original"
    scene_cut_align: bool = True

    # Advanced thresholds
    front_yaw_max: float = 15.0
    front_pitch_max: float = 18.0
    slight_yaw_max: float = 32.0
    blur_threshold: float = 35.0
    occlusion_deviation_threshold: float = 0.35
    min_face_area: float = 0.008
    parallel_chunks: int = 3

    # Last folders
    last_video_dir: str = ""
    last_output_dir: str = ""

    # Post-Processing (Face Blur) defaults
    blur_style: str = "gaussian"
    blur_strength: int = 45
    blur_padding: int = 20
    blur_feather: int = 15
    detect_every_n: int = 2

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "AppSettings":
        valid = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


def load_settings(path: Path | None = None) -> AppSettings:
    target = path or get_settings_path()
    try:
        if target.is_file():
            raw = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return AppSettings.from_dict(raw)
    except Exception:
        pass
    return AppSettings()


def save_settings(settings: AppSettings, path: Path | None = None) -> Path:
    target = path or get_settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(settings.to_dict(), indent=2), encoding="utf-8")
    tmp.replace(target)
    return target
