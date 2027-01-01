"""Automated verification suite for FaceClip Slicer."""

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
from core.models import (
    AnalysisConfig,
    Category,
    ClipInfo,
    FrameSample,
    load_manifest,
    save_manifest,
)
from core.face_blur import (
    BlurConfig,
    DetectedFace,
    FaceTrack,
    apply_face_blur,
    match_tracks_to_detections,
)
from core.splicer import VideoSplicer


def test_euler_decomposition() -> None:
    # Identity => (0, 0, 0)
    yaw, pitch, roll = rotation_matrix_to_euler_deg(np.eye(4))
    assert abs(yaw) < 1e-4 and abs(pitch) < 1e-4 and abs(roll) < 1e-4, (yaw, pitch, roll)

    # Pure yaw = +25 deg around Y
    a = math.radians(25.0)
    ry = np.array([
        [math.cos(a), 0.0, math.sin(a)],
        [0.0, 1.0, 0.0],
        [-math.sin(a), 0.0, math.cos(a)],
    ])
    yaw, pitch, roll = rotation_matrix_to_euler_deg(ry)
    assert abs(yaw - 25.0) < 1e-3 and abs(pitch) < 1e-3 and abs(roll) < 1e-3, (yaw, pitch, roll)

    # Pure pitch = +15 deg around X
    b = math.radians(15.0)
    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(b), -math.sin(b)],
        [0.0, math.sin(b), math.cos(b)],
    ])
    yaw, pitch, roll = rotation_matrix_to_euler_deg(rx)
    assert abs(pitch - 15.0) < 1e-3 and abs(yaw) < 1e-3 and abs(roll) < 1e-3, (yaw, pitch, roll)
    print("PASS: test_euler_decomposition")


def test_classification_and_ranking() -> None:
    cfg = AnalysisConfig(clip_duration=2.0, sample_fps=2.0, min_face_coverage=0.5)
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
                    frame_score=80.0 if not obs else 50.0,
                )
            )

    add_window(0.0, has_face=False)                                 # MUST be excluded
    add_window(2.0, has_face=True, yaw=4.0, obs=False, area=0.14)   # FRONT_PERFECT #1
    add_window(4.0, has_face=True, yaw=11.0, obs=False, area=0.09)  # FRONT_PERFECT #2
    add_window(6.0, has_face=True, yaw=22.0, obs=False)             # FRONT_SLIGHT
    add_window(8.0, has_face=True, yaw=44.0, obs=False)             # SIDE_VIEW
    add_window(10.0, has_face=True, yaw=5.0, obs=True, reasons=["Hand"])       # OBSTRUCTED_FRONT
    add_window(12.0, has_face=True, yaw=28.0, obs=True, reasons=["Occlusion"]) # OBSTRUCTED_OTHER

    clips = classify_and_rank_clips(samples, video_duration=14.0, config=cfg)
    assert len(clips) == 6, f"Expected 6 clips (no-face dropped), got {len(clips)}"

    by_cat: dict[Category, list[ClipInfo]] = {}
    for c in clips:
        by_cat.setdefault(c.category, []).append(c)

    assert len(by_cat[Category.FRONT_PERFECT]) == 2
    assert by_cat[Category.FRONT_PERFECT][0].start_sec == 2.0  # higher score ranked #1
    assert by_cat[Category.FRONT_PERFECT][0].rank == 1
    assert by_cat[Category.FRONT_PERFECT][1].rank == 2
    assert len(by_cat[Category.FRONT_SLIGHT]) == 1
    assert len(by_cat[Category.SIDE_VIEW]) == 1
    assert len(by_cat[Category.OBSTRUCTED_FRONT]) == 1
    assert by_cat[Category.OBSTRUCTED_FRONT][0].obstruction_reasons == ["Hand"]
    assert len(by_cat[Category.OBSTRUCTED_OTHER]) == 1
    assert by_cat[Category.OBSTRUCTED_OTHER][0].obstruction_reasons == ["Occlusion"]
    print("PASS: test_classification_and_ranking")


def test_analyzer_splicer_and_manifest() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        vid_path = tmp_path / "synthetic.mp4"
        out_dir = tmp_path / "out"

        # Generate a 6s synthetic video (no faces => analyzer must return 0 clips cleanly)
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
        assert len(clips) == 0, f"Expected 0 face clips on blank video, got {len(clips)}"
        assert duration >= 5.5 and det_fps > 0

        # Test splicer directly with two synthetic clips + manifest round-trip
        test_clips = [
            ClipInfo(
                clip_id="clip_0000", rank=1, category=Category.FRONT_PERFECT, score=92.5,
                start_sec=0.0, end_sec=2.0, avg_yaw=3.2, avg_pitch=1.5,
                face_coverage=1.0, obstructed_ratio=0.0, best_frame_time=1.0,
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

        # Verify organized folder layout
        assert (out_dir / Category.FRONT_PERFECT.folder_name).is_dir()
        assert (out_dir / Category.OBSTRUCTED_FRONT.folder_name).is_dir()

        # Verify manifest round-trip
        src, loaded_cfg, loaded_clips = load_manifest(out_dir)
        assert len(loaded_clips) == 2
        assert loaded_cfg.clip_duration == 2.0
        assert Path(loaded_clips[0].output_path).is_file()
        loaded_clips[0].favorite = True
        save_manifest(out_dir, src, loaded_cfg, loaded_clips)
        _, _, reloaded = load_manifest(out_dir)
        assert reloaded[0].favorite is True
        print("PASS: test_analyzer_splicer_and_manifest")


def test_face_tracking_and_blur() -> None:
    # Two faces moving across frames; face A temporarily occluded then returns
    track_a = FaceTrack((0.10, 0.20, 0.26, 0.44))
    track_b = FaceTrack((0.60, 0.20, 0.76, 0.44))
    tracks = [track_a, track_b]

    # Frame 1: both shift slightly right
    dets1 = [(0.12, 0.20, 0.28, 0.44), (0.62, 0.20, 0.78, 0.44)]
    m1 = match_tracks_to_detections(tracks, dets1)
    assert m1 == {0: 0, 1: 1}, f"Expected identity match, got {m1}"
    track_a.update(dets1[0])
    track_b.update(dets1[1])

    # Frame 2..5: face A occluded (only face B detected)
    dets_only_b = [(0.64, 0.20, 0.80, 0.44)]
    for _ in range(4):
        m = match_tracks_to_detections(tracks, dets_only_b)
        assert 0 not in m and m.get(1) == 0, f"Track A must NOT jump to Face B! Got {m}"
        track_a.mark_missing(max_missing=12)
        track_b.update(dets_only_b[0])
        assert track_a.active, "Track A should stay active during short occlusion"

    # Frame 6: face A re-appears near predicted position
    dets_return = [(0.18, 0.20, 0.34, 0.44), (0.65, 0.20, 0.81, 0.44)]
    m_ret = match_tracks_to_detections(tracks, dets_return)
    assert m_ret == {0: 0, 1: 1}, f"Track A should re-acquire cleanly, got {m_ret}"

    # Pixel-level blur check on high-contrast checkerboard for all 3 styles
    h, w = 240, 320
    yy, xx = np.indices((h, w))
    checker = (((xx // 8) + (yy // 8)) % 2 * 255).astype(np.uint8)
    frame = np.stack([checker, checker, checker], axis=-1)

    sel_bbox = (0.10, 0.20, 0.35, 0.60)      # left region (blur this)
    keep_region = (slice(48, 144), slice(220, 300))  # far right region (must be untouched)
    blur_center = (slice(64, 128), slice(48, 96))

    for style in ("gaussian", "pixelate", "solid"):
        cfg = BlurConfig(blur_style=style, strength=60, padding=0.10, feather=10)
        res = apply_face_blur(frame, [sel_bbox], cfg)
        assert np.array_equal(res[keep_region], frame[keep_region]), (
            f"Unselected region modified under style={style}"
        )
        diff = float(np.mean(np.abs(res[blur_center].astype(np.float32) - frame[blur_center].astype(np.float32))))
        assert diff > 25.0, f"Selected region barely changed (diff={diff:.1f}) for style={style}"
    print("PASS: test_face_tracking_and_blur")


def test_ui_offscreen() -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow
    from ui.theme import DARK_THEME_QSS

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(DARK_THEME_QSS)
    win = MainWindow()
    assert win.tabs.count() == 2, f"Expected 2 tabs, got {win.tabs.count()}"
    assert win.postprocess_tab is not None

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
    assert win.clip_list.count() == 1  # default filter = All Clear Clips
    win.current_filter = Category.OBSTRUCTED_FRONT.value
    win._populate_clip_list()
    assert win.clip_list.count() == 1

    # Verify PostProcessTab canvas & selection toggling
    blank = np.full((240, 320, 3), 40, dtype=np.uint8)
    faces = [
        DetectedFace(face_id=1, bbox=(0.1, 0.2, 0.35, 0.65)),
        DetectedFace(face_id=2, bbox=(0.55, 0.2, 0.85, 0.65)),
    ]
    win.postprocess_tab.faces = faces
    win.postprocess_tab.canvas.set_frame_and_faces(blank, faces, selected_ids=set())
    win.postprocess_tab._rebuild_face_checkboxes()
    win.postprocess_tab.canvas.toggle_face(1)
    assert win.postprocess_tab.canvas.selected_ids() == {1}
    assert win.postprocess_tab._face_checkboxes[1].isChecked()
    assert not win.postprocess_tab._face_checkboxes[2].isChecked()
    win.close()
    print("PASS: test_ui_offscreen")


if __name__ == "__main__":
    test_euler_decomposition()
    test_classification_and_ranking()
    test_face_tracking_and_blur()
    test_analyzer_splicer_and_manifest()
    test_ui_offscreen()
    print("\nALL TESTS PASSED!")
