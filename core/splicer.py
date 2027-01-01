"""Parallel FFmpeg clip splicing, thumbnail extraction, and manifest saving."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import cv2

from core.models import AnalysisConfig, ClipInfo, save_manifest
from core.resources import get_ffmpeg_path

ProgressCallback = Callable[[float, str], None]

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


def get_ffmpeg_exe() -> str:
    return get_ffmpeg_path()


def _fmt_mmss(sec: float) -> str:
    total = max(0, int(round(sec)))
    m, s = divmod(total, 60)
    return f"{m:02d}m{s:02d}s"


def build_clip_filename(clip: ClipInfo) -> str:
    return (
        f"{clip.rank:03d}_score{int(round(clip.score)):02d}_"
        f"{_fmt_mmss(clip.start_sec)}-{_fmt_mmss(clip.end_sec)}.mp4"
    )


def _run_ffmpeg(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        creationflags=_CREATE_NO_WINDOW,
    )


def _splice_single_clip(
    ffmpeg: str,
    source_video: str,
    clip: ClipInfo,
    out_path: Path,
    export_mode: str,
) -> tuple[bool, str]:
    duration = max(0.1, clip.end_sec - clip.start_sec)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if export_mode == "turbo_copy":
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-ss", f"{clip.start_sec:.3f}",
            "-i", source_video,
            "-t", f"{duration:.3f}",
            "-c", "copy",
            "-avoid_negative_ts", "make_zero",
            "-movflags", "+faststart",
            str(out_path),
        ]
        res = _run_ffmpeg(cmd)
        if res.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
            return True, ""
        # Fallback to fast re-encode if stream copy failed
    # NVENC exact cut (try hardware first, fall back to libx264)
    nvenc_cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-ss", f"{clip.start_sec:.3f}",
        "-i", source_video,
        "-t", f"{duration:.3f}",
        "-c:v", "h264_nvenc",
        "-preset", "p4",
        "-cq", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(out_path),
    ]
    res = _run_ffmpeg(nvenc_cmd)
    if res.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
        return True, ""

    x264_cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-ss", f"{clip.start_sec:.3f}",
        "-i", source_video,
        "-t", f"{duration:.3f}",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(out_path),
    ]
    res = _run_ffmpeg(x264_cmd)
    if res.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
        return True, ""
    return False, (res.stderr or "FFmpeg failed").strip()


def _extract_thumbnails(
    source_video: str,
    clips: list[ClipInfo],
    thumbs_dir: Path,
    cancel_event: threading.Event | None = None,
) -> None:
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(source_video)
    if not cap.isOpened():
        return
    try:
        for clip in sorted(clips, key=lambda c: c.best_frame_time):
            if cancel_event and cancel_event.is_set():
                break
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, clip.best_frame_time * 1000.0))
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, clip.start_sec * 1000.0))
                ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                target_h = 180
                target_w = max(2, int(round(w * (target_h / float(h)))))
                if target_w > 320:
                    target_w = 320
                    target_h = max(2, int(round(h * (target_w / float(w)))))
                thumb = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
                t_path = thumbs_dir / f"{clip.clip_id}.jpg"
                cv2.imwrite(str(t_path), thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                clip.thumb_path = str(t_path)
    finally:
        cap.release()


class VideoSplicer:
    """Exports ranked clips into organized category folders in parallel using FFmpeg."""

    def __init__(self, config: AnalysisConfig) -> None:
        self.config = config
        self.ffmpeg = get_ffmpeg_exe()

    def splice_all(
        self,
        source_video: str | Path,
        output_dir: str | Path,
        clips: list[ClipInfo],
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[ClipInfo]:
        source_video = str(Path(source_video).resolve())
        out_dir = Path(output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        thumbs_dir = out_dir / ".thumbs"

        if not clips:
            save_manifest(out_dir, source_video, self.config, [])
            return []

        if progress_cb:
            progress_cb(68.0, f"Generating thumbnails for {len(clips)} clips...")
        _extract_thumbnails(source_video, clips, thumbs_dir, cancel_event)

        if cancel_event and cancel_event.is_set():
            return []

        # Assign output paths organized by category folder
        for clip in clips:
            cat_dir = out_dir / clip.category.folder_name
            clip.output_path = str(cat_dir / build_clip_filename(clip))

        completed = 0
        total = len(clips)
        succeeded: list[ClipInfo] = []
        workers = max(1, min(int(self.config.workers), total))

        if progress_cb:
            progress_cb(72.0, f"Splicing {total} clips in parallel ({workers} workers)...")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(
                    _splice_single_clip,
                    self.ffmpeg,
                    source_video,
                    clip,
                    Path(clip.output_path),
                    self.config.export_mode,
                ): clip
                for clip in clips
            }
            for fut in as_completed(future_map):
                clip = future_map[fut]
                if cancel_event and cancel_event.is_set():
                    break
                ok, err = fut.result()
                completed += 1
                if ok:
                    succeeded.append(clip)
                else:
                    print(f"[FaceClipSlicer] Failed to splice {clip.clip_id}: {err}")
                if progress_cb:
                    pct = 72.0 + 26.0 * (completed / float(total))
                    progress_cb(pct, f"Spliced {completed} / {total} clips...")

        if cancel_event and cancel_event.is_set():
            return []

        # Preserve category + rank ordering
        succeeded.sort(key=lambda c: (list(type(c.category)).index(c.category), c.rank))
        save_manifest(out_dir, source_video, self.config, succeeded)

        if progress_cb:
            progress_cb(100.0, f"Done! Exported {len(succeeded)} face clips.")
        return succeeded
