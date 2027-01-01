"""Multi-face detection, keyframe-interpolated tracking, and selective feathered blurring."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from core.analyzer import ensure_models
from core.resources import get_ffmpeg_path

if TYPE_CHECKING:
    import numpy as np

ProgressCallback = Callable[[float, str], None]
BBox = tuple[float, float, float, float]  # normalized (x1, y1, x2, y2)

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
_NVENC_CACHE: dict[str, bool] = {}


@dataclass
class DetectedFace:
    face_id: int
    bbox: BBox
    is_manual: bool = False

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) * 0.5, (self.bbox[1] + self.bbox[3]) * 0.5)


@dataclass
class BlurConfig:
    blur_style: str = "gaussian"  # "gaussian" | "pixelate" | "solid"
    strength: int = 45            # 5..100
    padding: float = 0.20         # 0.0..0.6
    feather: int = 15             # 0..45
    max_detect_width: int = 720
    max_missing_frames: int = 12
    track_backward: bool = True
    detect_every_n: int = 2       # 1=exact, 2=fast & smooth, 3=turbo


def _bbox_center(b: BBox) -> tuple[float, float]:
    return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)


def _bbox_size(b: BBox) -> tuple[float, float]:
    return (max(0.0, b[2] - b[0]), max(0.0, b[3] - b[1]))


def _bbox_iou(a: BBox, b: BBox) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aw, ah = _bbox_size(a)
    bw, bh = _bbox_size(b)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


def _clamp_bbox(b: BBox) -> BBox:
    x1, y1, x2, y2 = b
    w = max(0.001, min(1.0, x2 - x1))
    h = max(0.001, min(1.0, y2 - y1))
    cx = max(0.0, min(1.0, (x1 + x2) * 0.5))
    cy = max(0.0, min(1.0, (y1 + y2) * 0.5))
    nx1 = max(0.0, min(1.0 - 0.001, cx - w * 0.5))
    ny1 = max(0.0, min(1.0 - 0.001, cy - h * 0.5))
    nx2 = max(nx1 + 0.001, min(1.0, nx1 + w))
    ny2 = max(ny1 + 0.001, min(1.0, ny1 + h))
    return (nx1, ny1, nx2, ny2)


def interpolate_bboxes(b1: BBox, b2: BBox, alpha: float) -> BBox:
    """Linearly interpolate between two normalized bounding boxes."""
    a = max(0.0, min(1.0, alpha))
    return _clamp_bbox((
        b1[0] + (b2[0] - b1[0]) * a,
        b1[1] + (b2[1] - b1[1]) * a,
        b1[2] + (b2[2] - b1[2]) * a,
        b1[3] + (b2[3] - b1[3]) * a,
    ))


class FaceTrack:
    """Single tracked face bounding box with smoothed velocity and brief occlusion persistence."""

    def __init__(self, bbox: BBox) -> None:
        self.bbox: BBox = _clamp_bbox(bbox)
        self.velocity: tuple[float, float] = (0.0, 0.0)
        self.missing_count: int = 0
        self.active: bool = True

    def predict(self) -> BBox:
        dx = self.velocity[0] * 0.85
        dy = self.velocity[1] * 0.85
        return _clamp_bbox((self.bbox[0] + dx, self.bbox[1] + dy, self.bbox[2] + dx, self.bbox[3] + dy))

    def update(self, new_bbox: BBox) -> None:
        nb = _clamp_bbox(new_bbox)
        old_cx, old_cy = _bbox_center(self.bbox)
        new_cx, new_cy = _bbox_center(nb)
        step = max(1, self.missing_count + 1)
        inst_vx = (new_cx - old_cx) / float(step)
        inst_vy = (new_cy - old_cy) / float(step)
        self.velocity = (
            0.6 * self.velocity[0] + 0.4 * inst_vx,
            0.6 * self.velocity[1] + 0.4 * inst_vy,
        )
        self.bbox = nb
        self.missing_count = 0
        self.active = True

    def mark_missing(self, max_missing: int) -> None:
        self.missing_count += 1
        if self.missing_count <= max_missing:
            self.bbox = self.predict()
            self.velocity = (self.velocity[0] * 0.7, self.velocity[1] * 0.7)
        else:
            self.active = False


def match_tracks_to_detections(
    tracks: list[FaceTrack],
    detections: list[BBox],
) -> dict[int, int]:
    """Greedy lowest-cost 1-to-1 matching from active track indices to detection indices."""
    pairs: list[tuple[float, int, int]] = []
    for t_idx, track in enumerate(tracks):
        if not track.active:
            continue
        pred = track.predict()
        px, py = _bbox_center(pred)
        pw, ph = _bbox_size(pred)
        diag = math.hypot(pw, ph)
        max_dist = max(0.28, 2.2 * diag)

        for d_idx, det in enumerate(detections):
            iou = _bbox_iou(pred, det)
            dx, dy = _bbox_center(det)
            dw, dh = _bbox_size(det)
            center_dist = math.hypot(px - dx, py - dy)
            if iou == 0.0 and center_dist > max_dist:
                continue
            size_diff = abs(pw - dw) + abs(ph - dh)
            cost = (1.0 - iou) + 1.2 * center_dist + 0.35 * size_diff
            pairs.append((cost, t_idx, d_idx))

    pairs.sort(key=lambda item: item[0])
    matched: dict[int, int] = {}
    used_tracks: set[int] = set()
    used_dets: set[int] = set()
    for _, t_idx, d_idx in pairs:
        if t_idx in used_tracks or d_idx in used_dets:
            continue
        matched[t_idx] = d_idx
        used_tracks.add(t_idx)
        used_dets.add(d_idx)
    return matched


def _step_tracks_indexed(
    tracks: list[FaceTrack], detections: list[BBox], max_missing: int
) -> dict[int, BBox]:
    matched = match_tracks_to_detections(tracks, detections)
    out: dict[int, BBox] = {}
    for t_idx, track in enumerate(tracks):
        if not track.active:
            continue
        if t_idx in matched:
            track.update(detections[matched[t_idx]])
        else:
            track.mark_missing(max_missing)
        if track.active:
            out[t_idx] = track.bbox
    return out


def interpolate_track_keyframes(
    keyframes: list[tuple[int, dict[int, BBox]]],
    total_frames: int,
) -> dict[int, list[BBox]]:
    """Expand sparse per-track keyframe dicts into smooth per-frame bbox lists."""
    if not keyframes:
        return {}
    keyframes_sorted = sorted(keyframes, key=lambda kv: kv[0])
    result: dict[int, list[BBox]] = {}

    for i in range(len(keyframes_sorted)):
        f0, d0 = keyframes_sorted[i]
        result.setdefault(f0, [])
        result[f0] = list(d0.values())
        if i + 1 >= len(keyframes_sorted):
            continue
        f1, d1 = keyframes_sorted[i + 1]
        span = f1 - f0
        if span <= 1:
            continue
        for f in range(f0 + 1, f1):
            alpha = (f - f0) / float(span)
            boxes: list[BBox] = []
            for tid, b0 in d0.items():
                if tid in d1:
                    boxes.append(interpolate_bboxes(b0, d1[tid], alpha))
                else:
                    boxes.append(b0)
            result[f] = boxes

    # Hold last known boxes if final keyframe is slightly before EOF
    last_f, last_d = keyframes_sorted[-1]
    if last_d and last_f < total_frames - 1:
        tail = list(last_d.values())
        for f in range(last_f + 1, total_frames):
            result[f] = tail
    return result


def _landmark_bbox(landmarks: list) -> BBox:
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    return _clamp_bbox((float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))))


def _detect_bboxes_in_bgr(
    face_landmarker,
    bgr_frame,
    max_detect_width: int = 720,
) -> list[BBox]:
    import cv2
    import mediapipe as mp

    h, w = bgr_frame.shape[:2]
    if w > max_detect_width:
        scale = max_detect_width / float(w)
        small = cv2.resize(
            bgr_frame,
            (max_detect_width, max(2, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = bgr_frame

    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = face_landmarker.detect(mp_img)
    if not res.face_landmarks:
        return []
    return [_landmark_bbox(lms) for lms in res.face_landmarks]


class CachedFaceDetector:
    """Reusable MediaPipe FaceLandmarker + VideoCapture for near-instant scrubbing."""

    def __init__(self, max_faces: int = 8, max_detect_width: int = 720) -> None:
        self.max_faces = max_faces
        self.max_detect_width = max_detect_width
        self._detector = None
        self._cap = None
        self._cap_path: str = ""
        self._lock = threading.Lock()

    def _ensure_detector(self):
        if self._detector is not None:
            return self._detector
        from mediapipe.tasks.python import BaseOptions, vision

        face_model, _ = ensure_models()
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(face_model)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=self.max_faces,
            min_face_detection_confidence=0.40,
            min_face_presence_confidence=0.40,
            output_facial_transformation_matrixes=False,
        )
        self._detector = vision.FaceLandmarker.create_from_options(opts)
        return self._detector

    def release_video(self) -> None:
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
                self._cap_path = ""

    def detect_frame(self, video_path: str | Path, frame_idx: int = 0):
        import cv2

        p = str(Path(video_path).resolve())
        with self._lock:
            if self._cap is None or self._cap_path != p:
                if self._cap is not None:
                    self._cap.release()
                self._cap = cv2.VideoCapture(p)
                if not self._cap.isOpened():
                    self._cap = None
                    raise RuntimeError(f"Could not open video: {video_path}")
                self._cap_path = p

            cap = self._cap
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0.1 or math.isnan(fps):
                fps = 24.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            safe_idx = max(0, int(frame_idx))
            if total_frames > 0:
                safe_idx = min(total_frames - 1, safe_idx)
            cap.set(cv2.CAP_PROP_POS_FRAMES, safe_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError(f"Could not decode frame {safe_idx} from {video_path}")

            detector = self._ensure_detector()
            bboxes = _detect_bboxes_in_bgr(detector, frame, self.max_detect_width)

        bboxes.sort(key=lambda b: _bbox_center(b)[0])
        faces = [DetectedFace(face_id=i + 1, bbox=b) for i, b in enumerate(bboxes)]
        return frame, faces, max(1, total_frames), fps

    def close(self) -> None:
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
                self._cap_path = ""
            if self._detector is not None:
                try:
                    self._detector.close()
                except Exception:
                    pass
                self._detector = None


def detect_faces_in_frame(
    video_path: str | Path,
    frame_idx: int = 0,
    max_faces: int = 8,
    max_detect_width: int = 720,
):
    """One-shot frame face detection sorted left-to-right."""
    helper = CachedFaceDetector(max_faces=max_faces, max_detect_width=max_detect_width)
    try:
        return helper.detect_frame(video_path, frame_idx)
    finally:
        helper.close()


def apply_face_blur(frame, bboxes: list[BBox], config: BlurConfig):
    """Apply smooth feathered blur/pixelate/solid oval to selected normalized bboxes."""
    if not bboxes:
        return frame

    import cv2
    import numpy as np

    out = frame.copy()
    fh, fw = out.shape[:2]
    strength = max(5, min(100, int(config.strength)))
    pad = max(0.0, min(0.8, float(config.padding)))
    feather = max(0, min(60, int(config.feather)))
    style = config.blur_style.lower()

    for b in bboxes:
        bx1, by1, bx2, by2 = b
        bw = bx2 - bx1
        bh = by2 - by1
        px = bw * pad
        py = bh * pad
        x1 = max(0, int(math.floor((bx1 - px) * fw)))
        y1 = max(0, int(math.floor((by1 - py) * fh)))
        x2 = min(fw, int(math.ceil((bx2 + px) * fw)))
        y2 = min(fh, int(math.ceil((by2 + py) * fh)))
        rw = x2 - x1
        rh = y2 - y1
        if rw < 4 or rh < 4:
            continue

        roi = out[y1:y2, x1:x2]

        if style == "pixelate":
            blocks = max(3, int(round(20 - strength * 0.16)))
            small_w = max(2, min(rw, blocks if rw <= rh else int(round(blocks * (rw / float(rh))))))
            small_h = max(2, min(rh, blocks if rh <= rw else int(round(blocks * (rh / float(rw))))))
            tiny = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_AREA)
            effect = cv2.resize(tiny, (rw, rh), interpolation=cv2.INTER_NEAREST)
        elif style == "solid":
            effect = np.full_like(roi, (18, 20, 26))
        else:
            factor = max(2, int(2 + strength / 14))
            sw = max(4, rw // factor)
            sh = max(4, rh // factor)
            small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
            k = max(3, int(round(3 + strength / 5.0)))
            if k % 2 == 0:
                k += 1
            blurred_small = cv2.GaussianBlur(small, (k, k), 0)
            effect = cv2.resize(blurred_small, (rw, rh), interpolation=cv2.INTER_LINEAR)

        mask = np.zeros((rh, rw), dtype=np.float32)
        cx, cy = rw // 2, rh // 2
        if feather > 0:
            fk = max(3, min(min(rw, rh) // 2 * 2 - 1, feather * 2 + 1))
            if fk < 3:
                fk = 3
            if fk % 2 == 0:
                fk += 1
            ax = max(1, int(rw * 0.48))
            ay = max(1, int(rh * 0.48))
            cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (fk, fk), 0)
            mask[0, :] = 0.0
            mask[-1, :] = 0.0
            mask[:, 0] = 0.0
            mask[:, -1] = 0.0
        else:
            cv2.ellipse(mask, (cx, cy), (max(1, rw // 2), max(1, rh // 2)), 0, 0, 360, 1.0, -1)

        m3 = mask[:, :, np.newaxis]
        blended = roi.astype(np.float32) * (1.0 - m3) + effect.astype(np.float32) * m3
        out[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

    return out


def _has_nvenc(ffmpeg: str) -> bool:
    if ffmpeg in _NVENC_CACHE:
        return _NVENC_CACHE[ffmpeg]
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-f", "lavfi",
        "-i", "color=black:s=256x256:d=0.1",
        "-c:v", "h264_nvenc",
        "-f", "null",
        "-",
    ]
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            creationflags=_CREATE_NO_WINDOW,
        )
        ok = res.returncode == 0
    except Exception:
        ok = False
    _NVENC_CACHE[ffmpeg] = ok
    return ok


class FaceBlurProcessor:
    """Keyframe-interpolated multi-face tracker & blur exporter preserving audio."""

    def __init__(self, ffmpeg_path: str | None = None) -> None:
        self.ffmpeg = ffmpeg_path or get_ffmpeg_path()

    def process_clip(
        self,
        video_path: str | Path,
        output_path: str | Path,
        ref_frame_idx: int,
        selected_bboxes: list[BBox],
        config: BlurConfig,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        import cv2
        from mediapipe.tasks.python import BaseOptions, vision

        if not selected_bboxes:
            raise ValueError("Select at least one face or draw a blur box.")

        src = Path(video_path).resolve()
        dst = Path(output_path).resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = dst.with_name(f"{dst.stem}.blur_tmp.mp4")

        face_model, _ = ensure_models(progress_cb)
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(face_model)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=8,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
            output_facial_transformation_matrixes=False,
        )

        cap_meta = cv2.VideoCapture(str(src))
        if not cap_meta.isOpened():
            raise RuntimeError(f"Could not open video: {src}")
        try:
            width = int(cap_meta.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap_meta.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap_meta.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0.1 or math.isnan(fps):
                fps = 24.0
            total_frames = int(cap_meta.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        finally:
            cap_meta.release()

        enc_w = width - (width % 2)
        enc_h = height - (height % 2)
        if enc_w < 2 or enc_h < 2:
            raise RuntimeError(f"Invalid video dimensions: {width}x{height}")

        safe_ref = max(0, int(ref_frame_idx))
        if total_frames > 0:
            safe_ref = min(total_frames - 1, safe_ref)

        every_n = max(1, int(config.detect_every_n))
        # Adjust missing tolerance for sparser keyframe cadence
        kf_max_missing = max(2, math.ceil(config.max_missing_frames / float(every_n)))

        proc: subprocess.Popen | None = None
        cap: cv2.VideoCapture | None = None
        succeeded = False

        try:
            # Pass 1: fast sparse keyframe detection across relevant frames
            kf_dets: dict[int, list[BBox]] = {}
            actual_total = 0
            with vision.FaceLandmarker.create_from_options(opts) as detector:
                cap_scan = cv2.VideoCapture(str(src))
                if not cap_scan.isOpened():
                    raise RuntimeError(f"Could not open video: {src}")
                try:
                    idx = 0
                    start_scan = 0 if config.track_backward else safe_ref
                    if start_scan > 0:
                        cap_scan.set(cv2.CAP_PROP_POS_FRAMES, start_scan)
                        idx = start_scan
                    while True:
                        if cancel_event and cancel_event.is_set():
                            raise RuntimeError("Cancelled by user.")
                        if not cap_scan.grab():
                            break
                        is_key = (
                            (idx == safe_ref)
                            or (idx % every_n == 0)
                            or (total_frames > 0 and idx == total_frames - 1)
                        )
                        if is_key:
                            ok, frame = cap_scan.retrieve()
                            if ok and frame is not None:
                                kf_dets[idx] = _detect_bboxes_in_bgr(
                                    detector, frame, config.max_detect_width
                                )
                        idx += 1
                        if progress_cb and idx % 6 == 0:
                            denom = max(1, total_frames if total_frames > 0 else idx)
                            pct = 2.0 + 36.0 * min(1.0, idx / float(denom))
                            progress_cb(pct, f"Tracking faces (every {every_n}f) {idx} / {denom}...")
                    actual_total = idx
                finally:
                    cap_scan.release()

            # Build smooth per-frame boxes via forward & backward keyframe interpolation
            keyframes_dict: list[tuple[int, dict[int, BBox]]] = []
            ref_map = {i: b for i, b in enumerate(selected_bboxes)}

            if config.track_backward and safe_ref > 0:
                b_tracks = [FaceTrack(b) for b in selected_bboxes]
                b_keys = sorted([k for k in kf_dets if k < safe_ref], reverse=True)
                for k in b_keys:
                    state = _step_tracks_indexed(b_tracks, kf_dets[k], kf_max_missing)
                    keyframes_dict.append((k, state))

            keyframes_dict.append((safe_ref, ref_map))

            f_tracks = [FaceTrack(b) for b in selected_bboxes]
            f_keys = sorted([k for k in kf_dets if k > safe_ref])
            for k in f_keys:
                state = _step_tracks_indexed(f_tracks, kf_dets[k], kf_max_missing)
                keyframes_dict.append((k, state))

            frame_boxes = interpolate_track_keyframes(keyframes_dict, max(actual_total, total_frames))

            # Pass 2: render blurred frames into FFmpeg (preserving audio)
            use_nvenc = _has_nvenc(self.ffmpeg)
            codec_args = (
                ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"]
                if use_nvenc
                else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
            )
            cmd = [
                self.ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel", "error",
                "-f", "rawvideo",
                "-pix_fmt", "bgr24",
                "-s", f"{enc_w}x{enc_h}",
                "-r", f"{fps:.6f}",
                "-i", "pipe:0",
                "-i", str(src),
                "-map", "0:v:0",
                "-map", "1:a?",
                *codec_args,
                "-pix_fmt", "yuv420p",
                "-c:a", "copy",
                "-movflags", "+faststart",
                str(tmp_out),
            ]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                creationflags=_CREATE_NO_WINDOW,
            )

            cap = cv2.VideoCapture(str(src))
            if not cap.isOpened():
                raise RuntimeError(f"Could not reopen video: {src}")

            frame_idx = 0
            denom = max(1, actual_total or total_frames)
            while True:
                if cancel_event and cancel_event.is_set():
                    raise RuntimeError("Cancelled by user.")
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame.shape[1] != enc_w or frame.shape[0] != enc_h:
                    frame = frame[:enc_h, :enc_w]

                boxes = frame_boxes.get(frame_idx, [])
                processed = apply_face_blur(frame, boxes, config)
                assert proc.stdin is not None
                try:
                    proc.stdin.write(processed.tobytes())
                except BrokenPipeError as exc:
                    err_txt = (proc.stderr.read() if proc.stderr else b"").decode(errors="replace")
                    raise RuntimeError(f"FFmpeg pipe closed unexpectedly: {err_txt}") from exc

                frame_idx += 1
                if progress_cb and (frame_idx % 5 == 0 or frame_idx == denom):
                    pct = 38.0 + 60.0 * min(1.0, frame_idx / float(denom))
                    enc_label = "NVENC" if use_nvenc else "x264"
                    progress_cb(pct, f"Rendering blur ({enc_label}) frame {frame_idx} / {denom}...")

            if proc.stdin:
                proc.stdin.close()
            stderr_out = (proc.stderr.read() if proc.stderr else b"").decode(errors="replace").strip()
            rc = proc.wait(timeout=60)
            if rc != 0 or not tmp_out.is_file() or tmp_out.stat().st_size == 0:
                raise RuntimeError(f"FFmpeg encoding failed (code {rc}): {stderr_out}")

            cap.release()
            cap = None

            os.replace(tmp_out, dst)
            succeeded = True
            if progress_cb:
                progress_cb(100.0, f"Done! Saved blurred clip to {dst.name}")
            return dst
        finally:
            if cap is not None:
                cap.release()
            if proc is not None and proc.poll() is None:
                try:
                    if proc.stdin and not proc.stdin.closed:
                        proc.stdin.close()
                except Exception:
                    pass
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
