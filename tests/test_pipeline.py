"""Automated verification suite for FaceClip Slicer Studio."""

from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.analyzer import (
    VideoAnalyzer,
    classify_and_rank_clips,
    rotation_matrix_to_euler_deg,
)
from core.face_blur import (
    BlurConfig,
    DetectedFace,
    FaceTrack,
    apply_face_blur,
    interpolate_track_keyframes,
    match_tracks_to_detections,
)
from core.models import (
    AnalysisConfig,
    Category,
    ClipInfo,
    FrameSample,
    load_manifest,
    save_manifest,
)
from core.nvidia_scaler import (
    NvidiaVideoScaler,
    ScaleConfig,
    compute_target_dimensions,
    detect_nvidia_gpu,
)
from core.settings import AppSettings, load_settings, save_settings
from core.splicer import VideoSplicer, compute_face_crop_filter


def test_euler_decomposition() -> None:
    yaw, pitch, roll = rotation_matrix_to_euler_deg(np.eye(4))
    assert abs(yaw) < 1e-4 and abs(pitch) < 1e-4 and abs(roll) < 1e-4

    a = math.radians(25.0)
    ry = np.array([
        [math.cos(a), 0.0, math.sin(a)],
        [0.0, 1.0, 0.0],
        [-math.sin(a), 0.0, math.cos(a)],
    ])
    yaw, pitch, roll = rotation_matrix_to_euler_deg(ry)
    assert abs(yaw - 25.0) < 1e-3 and abs(pitch) < 1e-3 and abs(roll) < 1e-3

    b = math.radians(15.0)
    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(b), -math.sin(b)],
        [0.0, math.sin(b), math.cos(b)],
    ])
    yaw, pitch, roll = rotation_matrix_to_euler_deg(rx)
    assert abs(pitch - 15.0) < 1e-3 and abs(yaw) < 1e-3 and abs(roll) < 1e-3
    print("PASS: test_euler_decomposition")


def test_classification_and_ranking() -> None:
    cfg = AnalysisConfig(clip_duration=2.0, sample_fps=2.0, min_face_coverage=0.5, scene_cut_align=False)
    samples: list[FrameSample] = []

    def add_window(start: float, has_face: bool, yaw: float = 0.0, obs: bool = False, reasons=None, area: float = 0.12):
        for dt in (0.0, 0.5, 1.0, 1.5):
            samples.append(
                FrameSample(
                    timestamp=start + dt,
                    has_face=has_face,
                    yaw=yaw,
                    pitch=2.0,
                    face_area_ratio=area,
                    sharpness=180.0,
                    is_obstructed=obs,
                    obstruction_reasons=list(reasons or []),
                    bbox=(0.4, 0.2, 0.6, 0.5) if has_face else None,
                    frame_score=80.0 if not obs else 50.0,
                )
            )

    add_window(0.0, has_face=False)
    add_window(2.0, has_face=True, yaw=4.0, obs=False, area=0.14)
    add_window(4.0, has_face=True, yaw=11.0, obs=False, area=0.09)
    add_window(6.0, has_face=True, yaw=22.0, obs=False)
    add_window(8.0, has_face=True, yaw=44.0, obs=False)
    add_window(10.0, has_face=True, yaw=5.0, obs=True, reasons=["Hand"])
    add_window(12.0, has_face=True, yaw=28.0, obs=True, reasons=["Occlusion"])

    clips = classify_and_rank_clips(samples, video_duration=14.0, config=cfg)
    assert len(clips) == 6
    by_cat: dict[Category, list[ClipInfo]] = {}
    for c in clips:
        by_cat.setdefault(c.category, []).append(c)

    assert len(by_cat[Category.FRONT_PERFECT]) == 2
    assert by_cat[Category.FRONT_PERFECT][0].start_sec == 2.0
    assert by_cat[Category.FRONT_PERFECT][0].rank == 1
    assert by_cat[Category.FRONT_PERFECT][1].rank == 2
    assert len(by_cat[Category.OBSTRUCTED_FRONT]) == 1

    # Scene-cut alignment test: a hard cut at t=2.0 must split a 4s shot cleanly into 2 clips
    cfg_sc = AnalysisConfig(clip_duration=4.0, sample_fps=2.0, min_face_coverage=0.5, scene_cut_align=True)
    sc_samples = [
        FrameSample(timestamp=t, has_face=True, yaw=3.0, face_area_ratio=0.12, sharpness=180.0,
                    scene_cut_before=(t == 2.0), frame_score=85.0)
        for t in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
    ]
    sc_clips = classify_and_rank_clips(sc_samples, video_duration=4.0, config=cfg_sc)
    assert len(sc_clips) == 2, f"Expected 2 clips split at scene cut, got {len(sc_clips)}"
    assert all(abs(c.duration - 2.0) < 0.6 for c in sc_clips)
    print("PASS: test_classification_and_ranking")


def test_face_tracking_and_blur() -> None:
    track_a = FaceTrack((0.10, 0.20, 0.26, 0.44))
    track_b = FaceTrack((0.60, 0.20, 0.76, 0.44))
    tracks = [track_a, track_b]

    dets1 = [(0.12, 0.20, 0.28, 0.44), (0.62, 0.20, 0.78, 0.44)]
    assert match_tracks_to_detections(tracks, dets1) == {0: 0, 1: 1}
    track_a.update(dets1[0])
    track_b.update(dets1[1])

    dets_only_b = [(0.64, 0.20, 0.80, 0.44)]
    for _ in range(4):
        m = match_tracks_to_detections(tracks, dets_only_b)
        assert 0 not in m and m.get(1) == 0
        track_a.mark_missing(max_missing=12)
        track_b.update(dets_only_b[0])
        assert track_a.active

    dets_return = [(0.18, 0.20, 0.34, 0.44), (0.65, 0.20, 0.81, 0.44)]
    assert match_tracks_to_detections(tracks, dets_return) == {0: 0, 1: 1}

    # Test keyframe interpolation
    kf = [
        (0, {0: (0.10, 0.20, 0.30, 0.40)}),
        (4, {0: (0.30, 0.20, 0.50, 0.40)}),
    ]
    expanded = interpolate_track_keyframes(kf, total_frames=5)
    assert len(expanded[2]) == 1
    assert abs(expanded[2][0][0] - 0.20) < 1e-4

    # Pixel-level blur check for all 3 styles
    h, w = 240, 320
    yy, xx = np.indices((h, w))
    checker = (((xx // 8) + (yy // 8)) % 2 * 255).astype(np.uint8)
    frame = np.stack([checker, checker, checker], axis=-1)
    sel_bbox = (0.10, 0.20, 0.35, 0.60)
    keep_region = (slice(48, 144), slice(220, 300))
    blur_center = (slice(64, 128), slice(48, 96))

    for style in ("gaussian", "pixelate", "solid"):
        cfg = BlurConfig(blur_style=style, strength=60, padding=0.10, feather=10)
        res = apply_face_blur(frame, [sel_bbox], cfg)
        assert np.array_equal(res[keep_region], frame[keep_region])
        diff = float(np.mean(np.abs(res[blur_center].astype(np.float32) - frame[blur_center].astype(np.float32))))
        assert diff > 25.0
    print("PASS: test_face_tracking_and_blur")


def test_nvidia_scaler_and_settings() -> None:
    # Dimension math
    w, h = compute_target_dimensions(1920, 1080, ScaleConfig(preset="1080p (Full HD)", aspect_ratio="9:16"))
    assert (w, h) == (1080, 1920), (w, h)
    w2, h2 = compute_target_dimensions(1920, 1080, ScaleConfig(preset="720p (HD)", aspect_ratio="1:1"))
    assert (w2, h2) == (720, 720), (w2, h2)
    w3, h3 = compute_target_dimensions(1280, 720, ScaleConfig(preset="Custom", custom_width=512, custom_height=512))
    assert (w3, h3) == (512, 512), (w3, h3)

    # Face-centered crop filter
    cf = compute_face_crop_filter(1920, 1080, "9:16", face_cx=0.8, face_cy=0.5)
    assert cf is not None and cf.startswith("crop=")

    # Settings persistence round-trip
    with tempfile.TemporaryDirectory() as tmp:
        sp = Path(tmp) / "settings.json"
        s = AppSettings(clip_duration=7.5, front_yaw_max=12.0, parallel_chunks=4, blur_style="pixelate")
        save_settings(s, sp)
        loaded = load_settings(sp)
        assert loaded.clip_duration == 7.5
        assert loaded.front_yaw_max == 12.0
        assert loaded.parallel_chunks == 4
        assert loaded.blur_style == "pixelate"

        # If NVIDIA GPU is available, verify real CUDA Lanczos scaling on a synthetic clip
        gpu_ok, gpu_info = detect_nvidia_gpu()
        if gpu_ok:
            src = Path(tmp) / "in.mp4"
            dst = Path(tmp) / "out_scaled.mp4"
            vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 12, (320, 240))
            for i in range(18):
                vw.write(np.full((240, 320, 3), (40 + i * 5, 90, 140), dtype=np.uint8))
            vw.release()
            scaler = NvidiaVideoScaler()
            out = scaler.scale_video(
                src, dst, ScaleConfig(preset="Custom", custom_width=480, custom_height=480, fit_mode="crop")
            )
            assert out.is_file() and out.stat().st_size > 0
            cap = cv2.VideoCapture(str(out))
            try:
                assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 480
                assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 480
            finally:
                cap.release()
            print(f"PASS: test_nvidia_scaler_and_settings (CUDA verified on {gpu_info})")
        else:
            print(f"PASS: test_nvidia_scaler_and_settings (non-NVIDIA gate: {gpu_info})")


def test_analyzer_splicer_and_manifest() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        vid_path = tmp_path / "synthetic.mp4"
        out_dir = tmp_path / "out"

        w, h, fps = 320, 240, 12
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        assert writer.isOpened()
        for i in range(fps * 6):
            frame = np.full((h, w, 3), (30 + (i * 2) % 100, 40, 60), dtype=np.uint8)
            cv2.putText(frame, f"F{i}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            writer.write(frame)
        writer.release()

        cfg = AnalysisConfig(clip_duration=2.0, sample_fps=2.0, min_face_coverage=0.5, export_mode="turbo_copy")
        analyzer = VideoAnalyzer(cfg)
        clips, duration, det_fps = analyzer.analyze(vid_path)
        assert len(clips) == 0
        assert duration >= 5.5 and det_fps > 0

        # Precomputed in-memory thumbnail test
        ok, buf = cv2.imencode(".jpg", np.full((90, 160, 3), 120, dtype=np.uint8))
        assert ok
        test_clips = [
            ClipInfo(
                clip_id="clip_0000", rank=1, category=Category.FRONT_PERFECT, score=92.5,
                start_sec=0.0, end_sec=2.0, avg_yaw=3.2, avg_pitch=1.5,
                face_coverage=1.0, obstructed_ratio=0.0, best_frame_time=1.0,
                _thumb_jpeg=buf.tobytes(),
            ),
            ClipInfo(
                clip_id="clip_0001", rank=1, category=Category.OBSTRUCTED_FRONT, score=55.0,
                start_sec=2.0, end_sec=4.0, avg_yaw=6.0, avg_pitch=2.0,
                face_coverage=0.9, obstructed_ratio=0.5, obstruction_reasons=["Hand"], best_frame_time=3.0,
            ),
        ]
        splicer = VideoSplicer(cfg)
        exported = splicer.splice_all(vid_path, out_dir, test_clips)
        assert len(exported) == 2
        for c in exported:
            assert Path(c.output_path).is_file() and Path(c.output_path).stat().st_size > 0
            assert Path(c.thumb_path).is_file()

        src, loaded_cfg, loaded_clips = load_manifest(out_dir)
        assert len(loaded_clips) == 2
        loaded_clips[0].favorite = True
        save_manifest(out_dir, src, loaded_cfg, loaded_clips)
        _, _, reloaded = load_manifest(out_dir)
        assert reloaded[0].favorite is True
        print("PASS: test_analyzer_splicer_and_manifest")


def test_ui_offscreen() -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow
    from ui.settings_dialog import AdvancedSettingsDialog
    from ui.theme import DARK_THEME_QSS

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(DARK_THEME_QSS)
    win = MainWindow()
    assert win.nav_stack.count() == 3, f"Expected 3 workspaces, got {win.nav_stack.count()}"
    assert win.postprocess_tab is not None
    assert win.scaler_tab is not None

    win.clips = [
        ClipInfo(
            clip_id="c1", rank=1, category=Category.FRONT_PERFECT, score=91.0,
            start_sec=0.0, end_sec=5.0, avg_yaw=4.0, avg_pitch=2.0,
            face_coverage=1.0, obstructed_ratio=0.0,
        ),
        ClipInfo(
            clip_id="c2", rank=1, category=Category.OBSTRUCTED_FRONT, score=58.0,
            start_sec=5.0, end_sec=10.0, avg_yaw=7.0, avg_pitch=1.0,
            face_coverage=0.85, obstructed_ratio=0.4, obstruction_reasons=["Hand"],
        ),
    ]
    win._refresh_sidebar_counts()
    win._populate_clip_list()
    assert win.clip_list.count() == 1

    # PostProcessTab live blur preview & manual box draw
    blank = np.full((240, 320, 3), 60, dtype=np.uint8)
    faces = [
        DetectedFace(face_id=1, bbox=(0.1, 0.2, 0.35, 0.65)),
        DetectedFace(face_id=2, bbox=(0.55, 0.2, 0.85, 0.65)),
    ]
    win.postprocess_tab.canvas.set_frame_and_faces(blank, faces, selected_ids=set())
    win.postprocess_tab._rebuild_face_checkboxes()
    win.postprocess_tab.canvas.toggle_face(1)
    assert win.postprocess_tab.canvas.selected_ids() == {1}
    mf = win.postprocess_tab.canvas.add_manual_box((0.40, 0.30, 0.52, 0.55))
    assert mf.is_manual and len(win.postprocess_tab.canvas.selected_bboxes()) == 2
    win.postprocess_tab.canvas.clear_manual_boxes()
    assert len(win.postprocess_tab.canvas.selected_bboxes()) == 1

    # AdvancedSettingsDialog instantiation
    dlg = AdvancedSettingsDialog(win.settings, parent=win)
    dlg.close()

    win.close()
    print("PASS: test_ui_offscreen")


if __name__ == "__main__":
    test_euler_decomposition()
    test_classification_and_ranking()
    test_face_tracking_and_blur()
    test_nvidia_scaler_and_settings()
    test_analyzer_splicer_and_manifest()
    test_ui_offscreen()
    print("\nALL TESTS PASSED!")
