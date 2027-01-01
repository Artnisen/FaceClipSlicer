"""Core data models, categories, configuration, and JSON manifest persistence."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


class Category(str, Enum):
    FRONT_PERFECT = "01_Front_Perfect"
    FRONT_SLIGHT = "02_Front_Slight_Angle"
    SIDE_VIEW = "03_Side_View"
    OBSTRUCTED_FRONT = "04_Obstructed_Front"
    OBSTRUCTED_OTHER = "05_Obstructed_Other_Views"

    @property
    def folder_name(self) -> str:
        return self.value

    @property
    def display_name(self) -> str:
        return CATEGORY_DISPLAY_NAMES[self]

    @property
    def short_name(self) -> str:
        return CATEGORY_SHORT_NAMES[self]

    @property
    def is_obstructed(self) -> bool:
        return self in (Category.OBSTRUCTED_FRONT, Category.OBSTRUCTED_OTHER)


CATEGORY_DISPLAY_NAMES: dict[Category, str] = {
    Category.FRONT_PERFECT: "Front Facing (Perfect)",
    Category.FRONT_SLIGHT: "Slight Side Angle",
    Category.SIDE_VIEW: "Side Views",
    Category.OBSTRUCTED_FRONT: "Obstructed — Front Facing",
    Category.OBSTRUCTED_OTHER: "Obstructed — Other Views",
}

CATEGORY_SHORT_NAMES: dict[Category, str] = {
    Category.FRONT_PERFECT: "Front Perfect",
    Category.FRONT_SLIGHT: "Slight Angle",
    Category.SIDE_VIEW: "Side View",
    Category.OBSTRUCTED_FRONT: "Obs. Front",
    Category.OBSTRUCTED_OTHER: "Obs. Other",
}

CLEAR_CATEGORIES: tuple[Category, ...] = (
    Category.FRONT_PERFECT,
    Category.FRONT_SLIGHT,
    Category.SIDE_VIEW,
)

OBSTRUCTED_CATEGORIES: tuple[Category, ...] = (
    Category.OBSTRUCTED_FRONT,
    Category.OBSTRUCTED_OTHER,
)

ALL_CATEGORIES: tuple[Category, ...] = CLEAR_CATEGORIES + OBSTRUCTED_CATEGORIES


@dataclass
class AnalysisConfig:
    clip_duration: float = 5.0
    sample_fps: float = 4.0
    min_face_coverage: float = 0.50
    front_yaw_max: float = 15.0
    front_pitch_max: float = 18.0
    slight_yaw_max: float = 32.0
    obstructed_ratio_threshold: float = 0.25
    export_mode: str = "turbo_copy"  # "turbo_copy" or "nvenc_exact"
    workers: int = 4
    max_analysis_width: int = 640
    blur_threshold: float = 35.0
    occlusion_deviation_threshold: float = 0.35
    aspect_ratio: str = "original"   # "original", "9:16", "1:1", "16:9", "4:5"
    scene_cut_align: bool = True
    scene_cut_threshold: float = 0.42
    min_face_area: float = 0.008
    parallel_chunks: int = 3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnalysisConfig":
        valid = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


@dataclass
class FrameSample:
    timestamp: float
    has_face: bool
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    face_area_ratio: float = 0.0
    sharpness: float = 0.0
    is_obstructed: bool = False
    obstruction_reasons: list[str] = field(default_factory=list)
    bbox: tuple[float, float, float, float] | None = None
    frame_score: float = 0.0
    scene_cut_before: bool = False
    thumb_jpeg: bytes | None = None


@dataclass
class ClipInfo:
    clip_id: str
    rank: int
    category: Category
    score: float
    start_sec: float
    end_sec: float
    avg_yaw: float
    avg_pitch: float
    face_coverage: float
    obstructed_ratio: float
    obstruction_reasons: list[str] = field(default_factory=list)
    best_frame_time: float = 0.0
    output_path: str = ""
    thumb_path: str = ""
    favorite: bool = False
    avg_face_cx: float = 0.5
    avg_face_cy: float = 0.45
    _thumb_jpeg: bytes | None = field(default=None, repr=False, compare=False)

    @property
    def duration(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    @property
    def filename(self) -> str:
        return os.path.basename(self.output_path) if self.output_path else ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "rank": self.rank,
            "category": self.category.value,
            "score": round(self.score, 2),
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "avg_yaw": round(self.avg_yaw, 2),
            "avg_pitch": round(self.avg_pitch, 2),
            "face_coverage": round(self.face_coverage, 4),
            "obstructed_ratio": round(self.obstructed_ratio, 4),
            "obstruction_reasons": list(self.obstruction_reasons),
            "best_frame_time": round(self.best_frame_time, 3),
            "output_path": self.output_path,
            "thumb_path": self.thumb_path,
            "favorite": bool(self.favorite),
            "avg_face_cx": round(self.avg_face_cx, 4),
            "avg_face_cy": round(self.avg_face_cy, 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], base_dir: Path | None = None) -> "ClipInfo":
        out_path = data.get("output_path", "")
        thumb_path = data.get("thumb_path", "")
        if base_dir is not None:
            if out_path and not os.path.isabs(out_path):
                out_path = str((base_dir / out_path).resolve())
            if thumb_path and not os.path.isabs(thumb_path):
                thumb_path = str((base_dir / thumb_path).resolve())
        return cls(
            clip_id=data["clip_id"],
            rank=int(data.get("rank", 0)),
            category=Category(data["category"]),
            score=float(data.get("score", 0.0)),
            start_sec=float(data.get("start_sec", 0.0)),
            end_sec=float(data.get("end_sec", 0.0)),
            avg_yaw=float(data.get("avg_yaw", 0.0)),
            avg_pitch=float(data.get("avg_pitch", 0.0)),
            face_coverage=float(data.get("face_coverage", 0.0)),
            obstructed_ratio=float(data.get("obstructed_ratio", 0.0)),
            obstruction_reasons=list(data.get("obstruction_reasons", [])),
            best_frame_time=float(data.get("best_frame_time", data.get("start_sec", 0.0))),
            output_path=out_path,
            thumb_path=thumb_path,
            favorite=bool(data.get("favorite", False)),
            avg_face_cx=float(data.get("avg_face_cx", 0.5)),
            avg_face_cy=float(data.get("avg_face_cy", 0.45)),
        )


MANIFEST_FILENAME = "manifest.json"


def _rel_if_inside(path_str: str, base_dir: Path) -> str:
    if not path_str:
        return ""
    try:
        p = Path(path_str).resolve()
        return p.relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return path_str


def save_manifest(
    output_dir: str | Path,
    source_video: str,
    config: AnalysisConfig,
    clips: list[ClipInfo],
) -> Path:
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    serialized_clips = []
    for clip in clips:
        d = clip.to_dict()
        d["output_path"] = _rel_if_inside(clip.output_path, out_dir)
        d["thumb_path"] = _rel_if_inside(clip.thumb_path, out_dir)
        serialized_clips.append(d)

    payload = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_video": source_video,
        "config": config.to_dict(),
        "clip_count": len(clips),
        "clips": serialized_clips,
    }
    manifest_path = out_dir / MANIFEST_FILENAME
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(manifest_path)
    return manifest_path


def load_manifest(output_dir: str | Path) -> tuple[str, AnalysisConfig, list[ClipInfo]]:
    out_dir = Path(output_dir).resolve()
    manifest_path = out_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No manifest.json found in {out_dir}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_video = data.get("source_video", "")
    config = AnalysisConfig.from_dict(data.get("config", {}))
    clips = [ClipInfo.from_dict(item, base_dir=out_dir) for item in data.get("clips", [])]
    return source_video, config, clips


def format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    m, s = divmod(total, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"
