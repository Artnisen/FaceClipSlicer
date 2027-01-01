"""Build a trimmed, single-file standalone FaceClipSlicer.exe bundling models, FFmpeg, MediaPipe, and PySide6."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import imageio_ffmpeg

from core.analyzer import ensure_models


SPEC_TEMPLATE = r'''# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_all

ROOT = Path(r"{root}")
face_model = r"{face_model}"
hand_model = r"{hand_model}"
ffmpeg_bin = r"{ffmpeg_bin}"

mp_datas, mp_bins, mp_hidden = collect_all("mediapipe")

# Drop MediaPipe test suites from hidden imports and data
mp_hidden = [h for h in mp_hidden if ".test." not in h and not h.endswith(".test")]
mp_datas = [d for d in mp_datas if "mediapipe/tasks/python/test" not in d[0].replace("\\", "/").lower()
            and "mediapipe/tasks/python/test" not in d[1].replace("\\", "/").lower()]

datas = [
    (face_model, "models"),
    (hand_model, "models"),
] + mp_datas

binaries = [
    (ffmpeg_bin, "bin"),
] + mp_bins

hiddenimports = list(set(mp_hidden + [
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
]))

excludes = [
    "imageio_ffmpeg",
    "torch",
    "tensorflow",
    "scipy",
    "pandas",
    "IPython",
    "jupyter",
    "notebook",
    "tkinter",
    "onnxruntime",
    "pytest",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtSql",
    "PySide6.QtWebEngineCore",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtTest",
    "PySide6.Qt3DCore",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtPdf",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtWebSockets",
    "PySide6.QtXml",
]

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={{}},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

def _keep_entry(entry) -> bool:
    dest = entry[0].replace("\\", "/").lower()
    # Eliminate duplicate FFmpeg pulled in by imageio_ffmpeg hook
    if "imageio_ffmpeg" in dest:
        return False
    # Drop software OpenGL fallback (19.7 MB)
    if dest.endswith("opengl32sw.dll"):
        return False
    # Drop unused Qt translations
    if "pyside6/translations/" in dest:
        return False
    # Drop matplotlib sample data & tests
    if "matplotlib/mpl-data/sample_data/" in dest or "matplotlib/tests/" in dest:
        return False
    # Drop MediaPipe test suites
    if "mediapipe/tasks/python/test" in dest:
        return False
    return True

a.binaries = [b for b in a.binaries if _keep_entry(b)]
a.datas = [d for d in a.datas if _keep_entry(d)]
a.pure = [p for p in a.pure if _keep_entry(p)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="FaceClipSlicer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
'''


def main() -> int:
    face_model, hand_model = ensure_models()
    print(f"Models verified:\n  {face_model}\n  {hand_model}")

    staging = ROOT / "build_staging"
    staging.mkdir(parents=True, exist_ok=True)
    ffmpeg_src = Path(imageio_ffmpeg.get_ffmpeg_exe())
    ffmpeg_dst = staging / "ffmpeg.exe"
    shutil.copy2(ffmpeg_src, ffmpeg_dst)
    print(f"Staged FFmpeg: {ffmpeg_dst} ({ffmpeg_dst.stat().st_size / 1_048_576:.1f} MB)")

    spec_path = ROOT / "FaceClipSlicer.spec"
    spec_text = SPEC_TEMPLATE.format(
        root=str(ROOT),
        face_model=str(face_model),
        hand_model=str(hand_model),
        ffmpeg_bin=str(ffmpeg_dst),
    )
    spec_path.write_text(spec_text, encoding="utf-8")
    print(f"Wrote trimmed spec: {spec_path}")

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        str(spec_path),
    ]

    print("Running PyInstaller with trimmed spec...")
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        print(f"PyInstaller failed with exit code {res.returncode}")
        return res.returncode

    dist_exe = ROOT / "dist" / "FaceClipSlicer.exe"
    if not dist_exe.is_file():
        print(f"Expected output executable not found: {dist_exe}")
        return 1

    final_exe = ROOT.parent / "FaceClipSlicer.exe"
    shutil.copy2(dist_exe, final_exe)
    size_mb = final_exe.stat().st_size / 1_048_576
    print(f"\nBUILD SUCCESS!")
    print(f"  dist:  {dist_exe} ({size_mb:.1f} MB)")
    print(f"  final: {final_exe} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
