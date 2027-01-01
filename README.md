# FaceClip Slicer Studio

A fast desktop video tool built with Python, PySide6, MediaPipe, OpenCV, and FFmpeg — licensed under the **MIT License**.

## Workspaces

1. **Clip Slicer**
   - Multi-core chunked video analysis with smart **scene-cut alignment** (avoids slicing across hard shot cuts).
   - 3D head-pose estimation & obstruction detection (hand overlap, edge cutoff, facial occlusion, blur), auto-organized into 5 folders:
     - `01_Front_Perfect`
     - `02_Front_Slight_Angle`
     - `03_Side_View`
     - `04_Obstructed_Front`
     - `05_Obstructed_Other_Views`
   - **Face-centered aspect ratio crop** export (`Original`, `9:16`, `1:1`, `16:9`, `4:5`).
   - **Batch video queue** (queue multiple files or an entire folder).
   - **Multi-clip bulk actions** (multi-select Favorite/Delete + **Export All Favorites**).
   - **Settings persistence** and **Advanced Thresholds** dialog.
2. **Face Blur (Post-Processing)**
   - Click detected faces (**Red = Blur**, **Green = Keep**) or **drag to draw manual blur boxes** (right-click to remove).
   - **Live blur preview** directly on the frame before exporting.
   - **Keyframe-interpolated tracking** (forward & backward) with **Gaussian Blur**, **Pixelate**, and **Solid Oval Mask** styles; preserves original audio.
3. **NVIDIA Scaler (CUDA / NVENC)**
   - Hardware-accelerated upscaling and downscaling using FFmpeg `scale_cuda` (Lanczos) + `h264_nvenc` / `hevc_nvenc`.
   - Supports presets (`4K 2160p`, `1440p`, `1080p`, `720p`, `512p`, `480p`), custom `W×H`, multiple aspect ratios (`Original`, `16:9`, `9:16`, `1:1`, `4:5`, `4:3`, `21:9`), and fit modes (`Crop`, `Letterbox`, `Stretch`).
   - **Automatically disabled on AMD / non-NVIDIA GPUs.**

## Download Standalone Executable (Windows)

Grab `FaceClipSlicer.exe` from the [Releases](../../releases) page. It embeds MediaPipe models and FFmpeg — no Python or external files required.

## Run From Source

```powershell
pip install -r requirements.txt
python main.py
```

## Build Standalone `.exe`

```powershell
python build_exe.py
```

## Run Tests

```powershell
python tests/test_pipeline.py
```

## License

[MIT License](LICENSE) © 2027 Artnisen
