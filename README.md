# FaceClip Slicer

A fast desktop video tool built with Python, PySide6, MediaPipe, OpenCV, and FFmpeg that:

1. **Slices & Ranks Face Clips (`1. Clip Slicer`)** — splits any video into user-defined clip durations, drops segments with no detected face, detects obstructions (hand overlap, edge cutoff, facial occlusion, blur), and organizes/ranks clips into 5 folders:
   - `01_Front_Perfect`
   - `02_Front_Slight_Angle`
   - `03_Side_View`
   - `04_Obstructed_Front`
   - `05_Obstructed_Other_Views`
2. **Multi-Face Tracking & Selective Blur (`2. Post-Processing (Face Blur)`)** — click one or more detected faces on any reference frame (**Red = Blur**, **Green = Keep**) to automatically track (forward and backward) and blur only the selected face(s) while preserving original audio.
   - Blur styles: Gaussian Blur, Pixelate (Mosaic), and Solid Oval Mask
   - Adjustable strength, padding, and edge feathering
   - Hardware-accelerated `h264_nvenc` encoding with automatic `libx264` fallback

## Download Standalone Executable (Windows)

Grab `FaceClipSlicer.exe` from the [Releases](../../releases) page. It is a single standalone file with MediaPipe models and FFmpeg embedded — no Python or external files required.

## Run From Source

```powershell
pip install -r requirements.txt
python main.py
```

MediaPipe `face_landmarker.task` and `hand_landmarker.task` models are automatically downloaded into `models/` on first run.

## Build Standalone `.exe`

```powershell
python build_exe.py
```

The trimmed single-file executable is written to `dist/FaceClipSlicer.exe`.

## Run Tests

```powershell
python tests/test_pipeline.py
```
