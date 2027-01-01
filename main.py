"""Entrypoint for FaceClip Slicer Studio."""

from __future__ import annotations

import os
import subprocess
import sys
import traceback
from pathlib import Path

# Ensure package imports work regardless of working directory
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_self_test(out_file: str | None = None) -> int:
    def _write(msg: str) -> None:
        if out_file:
            Path(out_file).write_text(msg, encoding="utf-8")
        try:
            print(msg)
        except Exception:
            pass

    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from core.analyzer import ensure_models
        from core.resources import get_ffmpeg_path

        face_model, hand_model = ensure_models()
        assert face_model.is_file() and face_model.stat().st_size > 100_000, f"Missing {face_model}"
        assert hand_model.is_file() and hand_model.stat().st_size > 100_000, f"Missing {hand_model}"

        import mediapipe as mp
        import numpy as np
        from mediapipe.tasks.python import BaseOptions, vision

        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy)
        face_opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(face_model)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=2,
        )
        hand_opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(hand_model)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
        )
        with (
            vision.FaceLandmarker.create_from_options(face_opts) as fd,
            vision.HandLandmarker.create_from_options(hand_opts) as hd,
        ):
            fd.detect(mp_img)
            hd.detect(mp_img)

        ffmpeg = get_ffmpeg_path()
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        res = subprocess.run(
            [ffmpeg, "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
            creationflags=creationflags,
        )
        assert res.returncode == 0, f"FFmpeg failed: {ffmpeg}"

        from PySide6.QtWidgets import QApplication
        from ui.main_window import MainWindow
        from ui.theme import DARK_THEME_QSS

        app = QApplication.instance() or QApplication(sys.argv)
        app.setStyleSheet(DARK_THEME_QSS)
        win = MainWindow()
        assert win.nav_stack.count() == 3, f"Expected 3 pages, got {win.nav_stack.count()}"
        win.close()

        _write(f"SELF_TEST_OK\nmodels={face_model.parent}\nffmpeg={ffmpeg}\n")
        return 0
    except Exception:
        _write("SELF_TEST_FAILED\n" + traceback.format_exc())
        return 1


def main() -> int:
    if "--self-test" in sys.argv:
        idx = sys.argv.index("--self-test")
        out_file: str | None = None
        if idx + 1 < len(sys.argv) and not sys.argv[idx + 1].startswith("-"):
            out_file = sys.argv[idx + 1]
        return _run_self_test(out_file)

    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow
    from ui.theme import DARK_THEME_QSS

    app = QApplication(sys.argv)
    app.setApplicationName("FaceClip Slicer Studio")
    app.setStyleSheet(DARK_THEME_QSS)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
