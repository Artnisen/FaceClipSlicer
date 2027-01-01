"""Fast video face detection, 3D head-pose estimation, obstruction detection, and clip ranking."""

from __future__ import annotations

import math
import threading
import urllib.request
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from core.models import AnalysisConfig, Category, ClipInfo, FrameSample
from core.resources import get_models_dir

MODEL_DIR = get_models_dir()

FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

FACE_MODEL_PATH = MODEL_DIR / "face_landmarker.task"
HAND_MODEL_PATH = MODEL_DIR / "hand_landmarker.task"

ProgressCallback = Callable[[float, str], None]

# Key MediaPipe FaceMesh landmark indices for central facial zones
_LEFT_CHEEK_IDX = [50, 101, 118, 119, 120, 121, 128, 205, 206, 207, 187]
_RIGHT_CHEEK_IDX = [280, 330, 347, 348, 349, 350, 357, 425, 426, 427, 411]
_FOREHEAD_IDX = [10, 67, 69, 104, 108, 109, 151, 297, 299, 333, 337, 338]
_NOSE_BRIDGE_IDX = [1, 2, 4, 5, 6, 19, 45, 48, 168, 195, 197, 275, 278]
_MOUTH_CHIN_IDX = [0, 13, 14, 17, 18, 37, 39, 40, 61, 84, 91, 146, 152, 175, 181, 199, 200, 267, 269, 270, 291, 314, 321, 375, 405]


def ensure_models(progress_cb: ProgressCallback | None = None) -> tuple[Path, Path]:
    """Return bundled MediaPipe models, downloading once only if missing in dev mode."""
    models_dir = get_models_dir()
    face_path = models_dir / "face_landmarker.task"
    hand_path = models_dir / "hand_landmarker.task"
    if (
        face_path.is_file()
        and face_path.stat().st_size > 100_000
        and hand_path.is_file()
        and hand_path.stat().st_size > 100_000
    ):
        return face_path, hand_path

    models_dir.mkdir(parents=True, exist_ok=True)
    for url, dest, label in (
        (FACE_MODEL_URL, face_path, "FaceLandmarker"),
        (HAND_MODEL_URL, hand_path, "HandLandmarker"),
    ):
        if dest.is_file() and dest.stat().st_size > 100_000:
            continue
        if progress_cb:
            progress_cb(2.0, f"Downloading {label} model...")
        tmp = dest.with_suffix(".tmp")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    return face_path, hand_path


def rotation_matrix_to_euler_deg(matrix: np.ndarray) -> tuple[float, float, float]:
    """Extract (yaw, pitch, roll) in degrees from a 3x3 or 4x4 transformation matrix.

    Front-facing identity matrix yields (0.0, 0.0, 0.0).
    Uses Y-X-Z style decomposition consistent with MediaPipe camera coordinates:
      - yaw: rotation around Y axis (left/right head turn)
      - pitch: rotation around X axis (up/down nod)
      - roll: rotation around Z axis (side tilt)
    """
    m = np.asarray(matrix, dtype=np.float64)
    r = m[:3, :3]
    # Re-orthonormalize slightly skewed affine matrices safely
    sy = math.sqrt(r[0, 0] * r[0, 0] + r[2, 0] * r[2, 0])
    # Extract yaw (Y), pitch (X), roll (Z) from standard right-handed rotation matrix
    # R = Rz(roll) @ Rx(pitch) @ Ry(yaw) -> r[2, 1] = sin(pitch) or r[1, 2] = -sin(pitch)
    sin_pitch = max(-1.0, min(1.0, -r[1, 2]))
    pitch = math.asin(sin_pitch)
    if abs(math.cos(pitch)) > 1e-6:
        yaw = math.atan2(r[0, 2], r[2, 2])
        roll = math.atan2(r[1, 0], r[1, 1])
    else:
        yaw = math.atan2(-r[2, 0], r[0, 0])
        roll = 0.0
    # Fallback check: compare with cv2.RQDecomp3x3 only when sy is degenerate
    if math.isnan(yaw) or math.isnan(pitch) or math.isnan(roll) or sy < 1e-12:
        angles, *_ = cv2.RQDecomp3x3(r)
        return float(angles[1]), float(angles[0]), float(angles[2])
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def _landmark_bbox(landmarks: list) -> tuple[float, float, float, float]:
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))


def _check_edge_cutoff(bbox: tuple[float, float, float, float], margin: float = 0.015) -> bool:
    x_min, y_min, x_max, y_max = bbox
    return x_min < margin or y_min < margin or x_max > (1.0 - margin) or y_max > (1.0 - margin)


def _check_hand_overlap(hand_results, face_bbox: tuple[float, float, float, float]) -> bool:
    if not hand_results or not hand_results.hand_landmarks:
        return False
    fx1, fy1, fx2, fy2 = face_bbox
    fw = fx2 - fx1
    fh = fy2 - fy1
    # Expand slightly around face boundary to catch hands right beside cheek/chin/eyes
    ex1 = fx1 - 0.06 * fw
    ex2 = fx2 + 0.06 * fw
    ey1 = fy1 - 0.04 * fh
    ey2 = fy2 + 0.06 * fh
    for hand_lms in hand_results.hand_landmarks:
        hits = 0
        for lm in hand_lms:
            if ex1 <= lm.x <= ex2 and ey1 <= lm.y <= ey2:
                hits += 1
                if hits >= 2:
                    return True
    return False


def _zone_pixels_ycrcb(
    ycrcb: np.ndarray,
    landmarks: list,
    indices: list[int],
    img_w: int,
    img_h: int,
) -> np.ndarray:
    pts = []
    for idx in indices:
        if idx < len(landmarks):
            lm = landmarks[idx]
            x = int(np.clip(lm.x * img_w, 0, img_w - 1))
            y = int(np.clip(lm.y * img_h, 0, img_h - 1))
            pts.append(ycrcb[y, x])
    if not pts:
        return np.empty((0, 3), dtype=np.float32)
    return np.asarray(pts, dtype=np.float32)


def _check_facial_occlusion(
    bgr_frame: np.ndarray,
    landmarks: list,
    bbox: tuple[float, float, float, float],
    deviation_threshold: float,
) -> bool:
    """Detect foreign objects / hair / masks covering central facial skin zones using YCrCb consistency."""
    h, w = bgr_frame.shape[:2]
    ycrcb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2YCrCb)

    # Reference skin tone from cheeks & forehead
    ref_parts = [
        _zone_pixels_ycrcb(ycrcb, landmarks, _LEFT_CHEEK_IDX, w, h),
        _zone_pixels_ycrcb(ycrcb, landmarks, _RIGHT_CHEEK_IDX, w, h),
        _zone_pixels_ycrcb(ycrcb, landmarks, _FOREHEAD_IDX, w, h),
    ]
    ref_pixels = np.concatenate([p for p in ref_parts if len(p) > 0], axis=0)
    if len(ref_pixels) < 10:
        return False

    # Use median Cr/Cb across reference skin pixels (robust even if one cheek is shadowed)
    ref_cr = float(np.median(ref_pixels[:, 1]))
    ref_cb = float(np.median(ref_pixels[:, 2]))

    # Sample the full central facial rectangle (inner 65% width, 70% height)
    x1, y1, x2, y2 = bbox
    fw, fh = x2 - x1, y2 - y1
    cx1 = max(0, int((x1 + 0.175 * fw) * w))
    cx2 = min(w, int((x2 - 0.175 * fw) * w))
    cy1 = max(0, int((y1 + 0.15 * fh) * h))
    cy2 = min(h, int((y2 - 0.12 * fh) * h))
    if cx2 - cx1 < 12 or cy2 - cy1 < 12:
        return False

    roi = ycrcb[cy1:cy2, cx1:cx2].astype(np.float32)
    cr_diff = np.abs(roi[:, :, 1] - ref_cr)
    cb_diff = np.abs(roi[:, :, 2] - ref_cb)
    chroma_dist = np.sqrt(cr_diff * cr_diff + cb_diff * cb_diff)

    # Pixels deviating strongly from face skin chroma (phone, mask, cup, sunglasses, dark hair)
    # Normal eyes/brows/lips typically account for ~12-22% of the central ROI.
    deviant_ratio = float(np.mean(chroma_dist > 22.0))

    # Also check vertical/central landmark sample zones for localized occlusion
    nose_px = _zone_pixels_ycrcb(ycrcb, landmarks, _NOSE_BRIDGE_IDX, w, h)
    mouth_px = _zone_pixels_ycrcb(ycrcb, landmarks, _MOUTH_CHIN_IDX, w, h)
    if len(nose_px) >= 6:
        nose_dist = np.sqrt((nose_px[:, 1] - ref_cr) ** 2 + (nose_px[:, 2] - ref_cb) ** 2)
        if float(np.mean(nose_dist > 24.0)) > 0.55:
            return True
    if len(mouth_px) >= 8:
        mouth_dist = np.sqrt((mouth_px[:, 1] - ref_cr) ** 2 + (mouth_px[:, 2] - ref_cb) ** 2)
        if float(np.mean(mouth_dist > 28.0)) > 0.65:
            return True

    return deviant_ratio > deviation_threshold


def _compute_sharpness(bgr_frame: np.ndarray, bbox: tuple[float, float, float, float]) -> float:
    h, w = bgr_frame.shape[:2]
    x1 = max(0, int(bbox[0] * w))
    y1 = max(0, int(bbox[1] * h))
    x2 = min(w, int(bbox[2] * w))
    y2 = min(h, int(bbox[3] * h))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return 0.0
    crop = bgr_frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _score_frame(
    yaw: float,
    pitch: float,
    face_area_ratio: float,
    sharpness: float,
    is_obstructed: bool,
    config: AnalysisConfig,
) -> float:
    abs_yaw = abs(yaw)
    abs_pitch = abs(pitch)
    # Frontality score (0..1)
    yaw_score = max(0.0, 1.0 - abs_yaw / 60.0)
    pitch_score = max(0.0, 1.0 - abs_pitch / 45.0)
    frontality = 0.72 * yaw_score + 0.28 * pitch_score
    # Size score (saturates at 15% of frame area)
    size_score = min(1.0, face_area_ratio / 0.15)
    # Sharpness score (saturates at 250 Laplacian variance)
    sharp_score = min(1.0, sharpness / max(1.0, max(200.0, config.blur_threshold * 5.0)))
    base = 100.0 * (0.55 * frontality + 0.25 * size_score + 0.20 * sharp_score)
    if is_obstructed:
        base *= 0.65
    return max(0.0, min(100.0, base))


def classify_and_rank_clips(
    samples: list[FrameSample],
    video_duration: float,
    config: AnalysisConfig,
) -> list[ClipInfo]:
    """Group sampled frames into contiguous clip windows, discard no-face clips, categorize, and rank."""
    clip_dur = max(0.5, float(config.clip_duration))
    min_tail = max(1.5, 0.5 * clip_dur)
    clips: list[ClipInfo] = []

    start = 0.0
    seg_idx = 0
    while start < video_duration:
        end = min(video_duration, start + clip_dur)
        if (end - start) < min_tail and start > 0.0:
            break
        if (end - start) < 0.5:
            break

        window = [s for s in samples if start <= s.timestamp < end]
        if not window:
            start += clip_dur
            seg_idx += 1
            continue

        face_frames = [s for s in window if s.has_face]
        coverage = len(face_frames) / len(window)
        if coverage < config.min_face_coverage or not face_frames:
            start += clip_dur
            seg_idx += 1
            continue

        # Aggregate weighted metrics (larger face = slightly higher influence)
        weights = np.array([max(0.001, s.face_area_ratio) for s in face_frames], dtype=np.float64)
        w_sum = float(np.sum(weights))
        avg_abs_yaw = float(np.sum(np.abs([s.yaw for s in face_frames]) * weights) / w_sum)
        avg_abs_pitch = float(np.sum(np.abs([s.pitch for s in face_frames]) * weights) / w_sum)
        avg_size = float(np.mean([s.face_area_ratio for s in face_frames]))
        avg_sharp = float(np.mean([s.sharpness for s in face_frames]))
        yaw_std = float(np.std([s.yaw for s in face_frames]))

        obstructed_frames = [s for s in face_frames if s.is_obstructed]
        obstructed_ratio = len(obstructed_frames) / len(face_frames)
        is_obstructed = obstructed_ratio >= config.obstructed_ratio_threshold

        # Collect top unique obstruction reasons
        reason_counts: dict[str, int] = {}
        for s in obstructed_frames:
            for r in s.obstruction_reasons:
                reason_counts[r] = reason_counts.get(r, 0) + 1
        reasons = [k for k, _ in sorted(reason_counts.items(), key=lambda kv: -kv[1])]

        # Categorize into 5 buckets
        if not is_obstructed:
            if avg_abs_yaw <= config.front_yaw_max and avg_abs_pitch <= config.front_pitch_max:
                category = Category.FRONT_PERFECT
            elif avg_abs_yaw <= config.slight_yaw_max:
                category = Category.FRONT_SLIGHT
            else:
                category = Category.SIDE_VIEW
        else:
            if avg_abs_yaw <= config.front_yaw_max:
                category = Category.OBSTRUCTED_FRONT
            else:
                category = Category.OBSTRUCTED_OTHER

        # Compute composite clip quality score (0..100)
        frontality = max(0.0, 1.0 - (0.75 * avg_abs_yaw / 55.0 + 0.25 * avg_abs_pitch / 40.0))
        size_norm = min(1.0, avg_size / 0.14)
        sharp_norm = min(1.0, avg_sharp / 220.0)
        quality = 0.55 * size_norm + 0.45 * sharp_norm
        stability = max(0.0, 1.0 - yaw_std / 30.0)

        score = 100.0 * (0.45 * frontality + 0.25 * coverage + 0.20 * quality + 0.10 * stability)
        if is_obstructed:
            score *= max(0.45, 1.0 - 0.35 * obstructed_ratio)
        score = max(0.0, min(100.0, score))

        best_frame = max(face_frames, key=lambda s: s.frame_score)
        clips.append(
            ClipInfo(
                clip_id=f"clip_{seg_idx:04d}",
                rank=0,
                category=category,
                score=score,
                start_sec=start,
                end_sec=end,
                avg_yaw=avg_abs_yaw,
                avg_pitch=avg_abs_pitch,
                face_coverage=coverage,
                obstructed_ratio=obstructed_ratio,
                obstruction_reasons=reasons,
                best_frame_time=best_frame.timestamp,
            )
        )
        start += clip_dur
        seg_idx += 1

    # Rank descending by score within each category
    by_cat: dict[Category, list[ClipInfo]] = {}
    for c in clips:
        by_cat.setdefault(c.category, []).append(c)

    ordered: list[ClipInfo] = []
    for cat in Category:
        group = sorted(by_cat.get(cat, []), key=lambda c: (-c.score, c.start_sec))
        for idx, clip in enumerate(group, start=1):
            clip.rank = idx
            ordered.append(clip)
    return ordered


class VideoAnalyzer:
    """Runs fast strided MediaPipe face + hand analysis on a video file."""

    def __init__(self, config: AnalysisConfig) -> None:
        self.config = config

    def analyze(
        self,
        video_path: str | Path,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[list[ClipInfo], float, float]:
        """Analyze video and return (ranked_clips, video_duration, fps)."""
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        video_path = str(video_path)
        face_model, hand_model = ensure_models(progress_cb)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        samples: list[FrameSample] = []
        frame_idx = 0
        sampled_count = 0
        duration = 0.0
        fps = 24.0
        stride = 1

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0.1 or math.isnan(fps):
                fps = 24.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration = total_frames / fps if total_frames > 0 else 0.0
            stride = max(1, int(round(fps / max(0.5, self.config.sample_fps))))

            face_opts = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(face_model)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=3,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
                output_facial_transformation_matrixes=True,
            )
            hand_opts = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(hand_model)),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=0.4,
                min_hand_presence_confidence=0.4,
            )

            with (
                vision.FaceLandmarker.create_from_options(face_opts) as face_landmarker,
                vision.HandLandmarker.create_from_options(hand_opts) as hand_landmarker,
            ):
                while True:
                    if cancel_event and cancel_event.is_set():
                        break

                    if not cap.grab():
                        break

                    if frame_idx % stride == 0:
                        ok, frame = cap.retrieve()
                        if not ok or frame is None:
                            frame_idx += 1
                            continue

                        ts = frame_idx / fps
                        if ts > duration:
                            duration = ts

                        # Downscale for blazing-fast analysis
                        h, w = frame.shape[:2]
                        if w > self.config.max_analysis_width:
                            scale = self.config.max_analysis_width / float(w)
                            small = cv2.resize(
                                frame,
                                (self.config.max_analysis_width, max(2, int(round(h * scale)))),
                                interpolation=cv2.INTER_AREA,
                            )
                        else:
                            small = frame

                        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        face_res = face_landmarker.detect(mp_img)

                        if not face_res.face_landmarks:
                            samples.append(FrameSample(timestamp=ts, has_face=False))
                        else:
                            # Pick the largest face if multiple are present
                            best_i = 0
                            best_area = -1.0
                            best_bbox = (0.0, 0.0, 0.0, 0.0)
                            for i, lms in enumerate(face_res.face_landmarks):
                                bb = _landmark_bbox(lms)
                                area = max(0.0, (bb[2] - bb[0]) * (bb[3] - bb[1]))
                                if area > best_area:
                                    best_area = area
                                    best_i = i
                                    best_bbox = bb

                            lms = face_res.face_landmarks[best_i]
                            if (
                                face_res.facial_transformation_matrixes
                                and best_i < len(face_res.facial_transformation_matrixes)
                            ):
                                yaw, pitch, roll = rotation_matrix_to_euler_deg(
                                    face_res.facial_transformation_matrixes[best_i]
                                )
                            else:
                                yaw, pitch, roll = 0.0, 0.0, 0.0

                            sharpness = _compute_sharpness(small, best_bbox)
                            reasons: list[str] = []

                            if _check_edge_cutoff(best_bbox):
                                reasons.append("Edge")

                            hand_res = hand_landmarker.detect(mp_img)
                            if _check_hand_overlap(hand_res, best_bbox):
                                reasons.append("Hand")

                            if _check_facial_occlusion(
                                small, lms, best_bbox, self.config.occlusion_deviation_threshold
                            ):
                                reasons.append("Occlusion")

                            if sharpness < self.config.blur_threshold:
                                reasons.append("Blur")

                            is_obs = any(r in ("Edge", "Hand", "Occlusion") for r in reasons)
                            f_score = _score_frame(yaw, pitch, best_area, sharpness, is_obs, self.config)

                            samples.append(
                                FrameSample(
                                    timestamp=ts,
                                    has_face=True,
                                    yaw=yaw,
                                    pitch=pitch,
                                    roll=roll,
                                    face_area_ratio=best_area,
                                    sharpness=sharpness,
                                    is_obstructed=is_obs,
                                    obstruction_reasons=reasons,
                                    bbox=best_bbox,
                                    frame_score=f_score,
                                )
                            )

                        sampled_count += 1
                        if progress_cb and total_frames > 0 and sampled_count % 5 == 0:
                            pct = 5.0 + 60.0 * min(1.0, frame_idx / float(total_frames))
                            progress_cb(
                                pct,
                                f"Analyzing faces... {int(round(ts))}s / {int(round(duration))}s "
                                f"({sampled_count} frames)",
                            )

                    frame_idx += 1
        finally:
            cap.release()

        if duration <= 0.0 and samples:
            duration = samples[-1].timestamp + (stride / fps)

        if cancel_event and cancel_event.is_set():
            return [], duration, fps

        if progress_cb:
            progress_cb(66.0, "Ranking & categorizing clips...")

        clips = classify_and_rank_clips(samples, duration, self.config)
        return clips, duration, fps
