"""NVIDIA-only CUDA/NVENC hardware video upscaler & downscaler (unavailable on AMD/non-NVIDIA GPUs)."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from core.resources import get_ffmpeg_path

ProgressCallback = Callable[[float, str], None]

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
_GPU_CACHE: tuple[bool, str] | None = None

RESOLUTION_PRESETS: dict[str, int] = {
    "4K (2160p)": 2160,
    "1440p (QHD)": 1440,
    "1080p (Full HD)": 1080,
    "720p (HD)": 720,
    "512p (AI / ComfyUI)": 512,
    "480p (SD)": 480,
    "Custom": 0,
}

ASPECT_RATIOS: dict[str, tuple[int, int] | None] = {
    "Original": None,
    "16:9": (16, 9),
    "9:16": (9, 16),
    "1:1": (1, 1),
    "4:5": (4, 5),
    "4:3": (4, 3),
    "21:9": (21, 9),
}


@dataclass
class ScaleConfig:
    preset: str = "1080p (Full HD)"
    aspect_ratio: str = "Original"
    custom_width: int = 1920
    custom_height: int = 1080
    fit_mode: str = "crop"      # "crop" | "letterbox" | "stretch"
    codec: str = "h264_nvenc"   # "h264_nvenc" | "hevc_nvenc"
    cq: int = 19


def detect_nvidia_gpu(force_refresh: bool = False) -> tuple[bool, str]:
    """Fast check verifying an NVIDIA GPU (via nvidia-smi) and FFmpeg scale_cuda support."""
    global _GPU_CACHE
    if _GPU_CACHE is not None and not force_refresh:
        return _GPU_CACHE

    # 1) Check nvidia-smi (strictly rejects AMD/Intel/no-GPU systems; ~40ms)
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
            creationflags=_CREATE_NO_WINDOW,
        )
    except FileNotFoundError:
        _GPU_CACHE = (
            False,
            "No NVIDIA GPU driver detected (nvidia-smi not found). "
            "This feature uses NVIDIA CUDA/NVENC and is unavailable on AMD or Intel GPUs.",
        )
        return _GPU_CACHE
    except Exception as exc:
        _GPU_CACHE = (False, f"Could not verify NVIDIA GPU: {exc}")
        return _GPU_CACHE

    gpu_name = (smi.stdout or "").strip().splitlines()
    if smi.returncode != 0 or not gpu_name or not gpu_name[0].strip():
        _GPU_CACHE = (
            False,
            "No supported NVIDIA GPU detected. This upscaler/downscaler is unavailable on AMD cards.",
        )
        return _GPU_CACHE
    name = gpu_name[0].strip()

    # 2) Fast check that bundled FFmpeg exposes scale_cuda (no slow cold CUDA context init on startup)
    ffmpeg = get_ffmpeg_path()
    try:
        flt = subprocess.run(
            [ffmpeg, "-hide_banner", "-filters"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=8,
            creationflags=_CREATE_NO_WINDOW,
        )
        if flt.returncode != 0 or "scale_cuda" not in (flt.stdout or ""):
            _GPU_CACHE = (False, f"Detected {name}, but bundled FFmpeg lacks scale_cuda support.")
            return _GPU_CACHE
    except Exception as exc:
        _GPU_CACHE = (False, f"FFmpeg capability check failed: {exc}")
        return _GPU_CACHE

    _GPU_CACHE = (True, name)
    return _GPU_CACHE


def _even(val: float) -> int:
    n = max(16, int(round(val)))
    return n - (n % 2)


def compute_target_dimensions(src_w: int, src_h: int, config: ScaleConfig) -> tuple[int, int]:
    """Compute even target (width, height) from preset, custom size, and aspect ratio."""
    safe_sw = max(16, int(src_w or 1920))
    safe_sh = max(16, int(src_h or 1080))
    ratio_pair = ASPECT_RATIOS.get(config.aspect_ratio)

    if config.preset == "Custom":
        tw = _even(config.custom_width)
        th = _even(config.custom_height)
        if ratio_pair is not None:
            rw, rh = ratio_pair
            th = _even(tw * (rh / float(rw)))
        return tw, th

    short_side = RESOLUTION_PRESETS.get(config.preset, 1080)
    if short_side <= 0:
        short_side = min(safe_sw, safe_sh)

    if ratio_pair is not None:
        rw, rh = ratio_pair
        target_ar = rw / float(rh)
    else:
        target_ar = safe_sw / float(safe_sh)

    if target_ar >= 1.0:
        # Landscape or square: short side is height
        th = _even(short_side)
        tw = _even(th * target_ar)
    else:
        # Portrait: short side is width
        tw = _even(short_side)
        th = _even(tw / target_ar)
    return tw, th


def probe_video_info(video_path: str | Path) -> tuple[int, int, float, float]:
    """Return (width, height, fps, duration_sec)."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.1 or math.isnan(fps):
            fps = 24.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = frames / fps if frames > 0 else 0.0
        return w, h, fps, dur
    finally:
        cap.release()


def _build_cuda_filter(src_w: int, src_h: int, dst_w: int, dst_h: int, fit_mode: str) -> str:
    """Build GPU-accelerated CUDA filtergraph supporting crop, letterbox, and stretch."""
    mode = (fit_mode or "crop").lower()
    src_ar = src_w / float(max(1, src_h))
    dst_ar = dst_w / float(max(1, dst_h))

    if mode == "crop" and abs(src_ar - dst_ar) > 0.01:
        if src_ar > dst_ar:
            cw = _even(src_h * dst_ar)
            ch = src_h - (src_h % 2)
        else:
            cw = src_w - (src_w % 2)
            ch = _even(src_w / dst_ar)
        cw = max(16, min(src_w, cw))
        ch = max(16, min(src_h, ch))
        return f"crop={cw}:{ch},format=nv12,hwupload_cuda,scale_cuda={dst_w}:{dst_h}:interp_algo=lanczos"

    if mode == "letterbox" and abs(src_ar - dst_ar) > 0.01:
        if src_ar > dst_ar:
            sw = dst_w
            sh = _even(dst_w / src_ar)
        else:
            sh = dst_h
            sw = _even(dst_h * src_ar)
        sw = max(16, min(dst_w, sw))
        sh = max(16, min(dst_h, sh))
        px = max(0, (dst_w - sw) // 2)
        py = max(0, (dst_h - sh) // 2)
        return (
            f"format=nv12,hwupload_cuda,"
            f"scale_cuda={sw}:{sh}:interp_algo=lanczos,"
            f"hwdownload,format=nv12,"
            f"pad={dst_w}:{dst_h}:{px}:{py}:black"
        )

    # Stretch (or matching aspect ratio) — 100% GPU Lanczos path
    return f"format=nv12,hwupload_cuda,scale_cuda={dst_w}:{dst_h}:interp_algo=lanczos"


class NvidiaVideoScaler:
    """Scales video using NVIDIA CUDA Lanczos + NVENC hardware encoding."""

    def __init__(self, ffmpeg_path: str | None = None) -> None:
        self.ffmpeg = ffmpeg_path or get_ffmpeg_path()

    def scale_video(
        self,
        video_path: str | Path,
        output_path: str | Path,
        config: ScaleConfig,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        ok, info = detect_nvidia_gpu()
        if not ok:
            raise RuntimeError(info)

        src = Path(video_path).resolve()
        dst = Path(output_path).resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = dst.with_name(f"{dst.stem}.scale_tmp.mp4")

        src_w, src_h, _fps, dur = probe_video_info(src)
        if src_w < 16 or src_h < 16:
            raise RuntimeError(f"Invalid source video dimensions: {src_w}x{src_h}")

        dst_w, dst_h = compute_target_dimensions(src_w, src_h, config)
        vf = _build_cuda_filter(src_w, src_h, dst_w, dst_h, config.fit_mode)
        codec = config.codec if config.codec in ("h264_nvenc", "hevc_nvenc") else "h264_nvenc"
        cq = max(14, min(35, int(config.cq)))

        cmd = [
            self.ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-i", str(src),
            "-vf", vf,
            "-c:v", codec,
            "-preset", "p5",
            "-cq", str(cq),
            "-c:a", "copy",
            "-movflags", "+faststart",
            "-progress", "pipe:1",
            "-nostats",
            str(tmp_out),
        ]

        if progress_cb:
            progress_cb(2.0, f"NVIDIA CUDA scaling {src_w}x{src_h} → {dst_w}x{dst_h}...")

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=_CREATE_NO_WINDOW,
        )
        succeeded = False
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                if cancel_event and cancel_event.is_set():
                    proc.terminate()
                    raise RuntimeError("Cancelled by user.")
                line = line.strip()
                if line.startswith("out_time_us=") and dur > 0:
                    try:
                        us = int(line.split("=", 1)[1])
                        pct = 2.0 + 96.0 * min(1.0, (us / 1_000_000.0) / dur)
                        if progress_cb:
                            progress_cb(
                                pct,
                                f"Scaling ({codec}) {dst_w}×{dst_h} — {us / 1_000_000.0:.1f}s / {dur:.1f}s",
                            )
                    except ValueError:
                        pass
            stderr_out = (proc.stderr.read() if proc.stderr else "").strip()
            rc = proc.wait(timeout=30)
            if rc != 0 or not tmp_out.is_file() or tmp_out.stat().st_size == 0:
                raise RuntimeError(f"NVIDIA scaling failed (code {rc}): {stderr_out}")

            os.replace(tmp_out, dst)
            succeeded = True
            if progress_cb:
                progress_cb(100.0, f"Done! Saved {dst_w}×{dst_h} video to {dst.name}")
            return dst
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
            if not succeeded and tmp_out.exists():
                try:
                    tmp_out.unlink()
                except OSError:
                    pass
