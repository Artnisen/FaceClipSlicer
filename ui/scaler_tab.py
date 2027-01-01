"""NVIDIA-only CUDA/NVENC Video Upscaler & Downscaler tab (disabled on AMD/non-NVIDIA GPUs)."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.models import format_timestamp
from core.nvidia_scaler import (
    ASPECT_RATIOS,
    RESOLUTION_PRESETS,
    NvidiaVideoScaler,
    ScaleConfig,
    compute_target_dimensions,
    detect_nvidia_gpu,
    probe_video_info,
)

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv"}


class ScaleWorker(QThread):
    progress = Signal(float, str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, video_path: str, output_path: str, config: ScaleConfig) -> None:
        super().__init__()
        self.video_path = video_path
        self.output_path = output_path
        self.config = config
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            scaler = NvidiaVideoScaler()
            out = scaler.scale_video(
                self.video_path,
                self.output_path,
                self.config,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
                cancel_event=self.cancel_event,
            )
            self.finished_ok.emit(str(out))
        except Exception as exc:
            self.failed.emit(str(exc))


class NvidiaScalerTab(QWidget):
    """Hardware-accelerated video upscaler/downscaler locked strictly to NVIDIA GPUs."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.video_path: str = ""
        self.last_output_path: str = ""
        self._src_w: int = 0
        self._src_h: int = 0
        self._src_fps: float = 0.0
        self._src_dur: float = 0.0
        self._run_start_time: float = 0.0
        self.worker: ScaleWorker | None = None

        self.player = None
        self.audio_output = None

        self._gpu_ok, self._gpu_info = detect_nvidia_gpu()
        self._build_ui()
        self._apply_gpu_gate()
        self._update_preview_label()

    def _ensure_player(self) -> None:
        if self.player is not None:
            return
        from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.audio_output.setVolume(0.8)
        self.player.setAudioOutput(self.audio_output)
        self.player.setVideoOutput(self.video_widget)
        self.player.positionChanged.connect(self._on_pos_changed)
        self.player.durationChanged.connect(self._on_dur_changed)
        self.player.playbackStateChanged.connect(self._on_state_changed)

    def _build_ui(self) -> None:
        from PySide6.QtMultimediaWidgets import QVideoWidget

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top bar
        bar = QFrame(objectName="topBar")
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(16, 10, 16, 10)
        bar_layout.setSpacing(8)
        bar_layout.addWidget(QLabel("Video:"))
        self.video_edit = QLineEdit()
        self.video_edit.setPlaceholderText("Select a video or send a clip from Clip Slicer...")
        bar_layout.addWidget(self.video_edit, 2)
        self.browse_btn = QPushButton("Browse Video")
        self.browse_btn.clicked.connect(self._browse_video)
        bar_layout.addWidget(self.browse_btn)
        self.status_label = QLabel("NVIDIA CUDA Lanczos scaling", objectName="mutedLabel")
        self.status_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar_layout.addWidget(self.status_label, 1)
        root.addWidget(bar)

        body = QVBoxLayout()
        body.setContentsMargins(14, 12, 14, 14)
        body.setSpacing(10)

        # GPU status banner
        self.gpu_banner = QFrame(objectName="gpuBannerOk" if self._gpu_ok else "gpuBannerErr")
        b_layout = QHBoxLayout(self.gpu_banner)
        b_layout.setContentsMargins(14, 10, 14, 10)
        self.gpu_banner_lbl = QLabel()
        self.gpu_banner_lbl.setWordWrap(True)
        b_layout.addWidget(self.gpu_banner_lbl, 1)
        body.addWidget(self.gpu_banner)

        # Split main area: left controls card, right preview card
        row = QHBoxLayout()
        row.setSpacing(12)

        # Left controls card
        self.controls_card = QFrame(objectName="panelCard")
        self.controls_card.setFixedWidth(410)
        c_layout = QVBoxLayout(self.controls_card)
        c_layout.setContentsMargins(16, 14, 16, 14)
        c_layout.setSpacing(12)

        c_layout.addWidget(QLabel("RESOLUTION & ASPECT RATIO", objectName="sectionTitle"))

        form = QFormLayout()
        form.setSpacing(10)

        self.preset_combo = QComboBox()
        for name in RESOLUTION_PRESETS:
            self.preset_combo.addItem(name, name)
        self.preset_combo.setCurrentText("1080p (Full HD)")
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        form.addRow("Preset:", self.preset_combo)

        self.aspect_combo = QComboBox()
        for name in ASPECT_RATIOS:
            self.aspect_combo.addItem(name, name)
        self.aspect_combo.currentIndexChanged.connect(self._update_preview_label)
        form.addRow("Aspect Ratio:", self.aspect_combo)

        custom_row = QHBoxLayout()
        self.custom_w_spin = QSpinBox()
        self.custom_w_spin.setRange(64, 7680)
        self.custom_w_spin.setSingleStep(2)
        self.custom_w_spin.setValue(1920)
        self.custom_w_spin.valueChanged.connect(self._update_preview_label)
        self.custom_h_spin = QSpinBox()
        self.custom_h_spin.setRange(64, 4320)
        self.custom_h_spin.setSingleStep(2)
        self.custom_h_spin.setValue(1080)
        self.custom_h_spin.valueChanged.connect(self._update_preview_label)
        custom_row.addWidget(self.custom_w_spin)
        custom_row.addWidget(QLabel("×"))
        custom_row.addWidget(self.custom_h_spin)
        form.addRow("Custom W×H:", custom_row)

        self.fit_combo = QComboBox()
        self.fit_combo.addItem("Crop to Fill (No bars)", "crop")
        self.fit_combo.addItem("Letterbox / Pad (Keep all)", "letterbox")
        self.fit_combo.addItem("Stretch (Exact fill)", "stretch")
        form.addRow("Fit Mode:", self.fit_combo)

        self.codec_combo = QComboBox()
        self.codec_combo.addItem("H.264 NVENC (Best compatibility)", "h264_nvenc")
        self.codec_combo.addItem("HEVC / H.265 NVENC (Smaller file)", "hevc_nvenc")
        form.addRow("Codec:", self.codec_combo)

        cq_row = QHBoxLayout()
        self.cq_slider = QSlider(Qt.Orientation.Horizontal)
        self.cq_slider.setRange(14, 32)
        self.cq_slider.setValue(19)
        self.cq_lbl = QLabel("CQ 19", objectName="mutedLabel")
        self.cq_lbl.setFixedWidth(48)
        self.cq_slider.valueChanged.connect(lambda v: self.cq_lbl.setText(f"CQ {v}"))
        cq_row.addWidget(self.cq_slider, 1)
        cq_row.addWidget(self.cq_lbl)
        form.addRow("Quality:", cq_row)

        c_layout.addLayout(form)

        # Output dimension preview card
        dim_card = QFrame(objectName="statsCard")
        d_layout = QVBoxLayout(dim_card)
        d_layout.setContentsMargins(12, 10, 12, 10)
        d_layout.setSpacing(4)
        d_layout.addWidget(QLabel("OUTPUT PREVIEW", objectName="sectionTitle"))
        self.dim_preview_lbl = QLabel("Load a video to calculate target dimensions.")
        self.dim_preview_lbl.setStyleSheet("font-weight: 700; font-size: 13.5px; color: #f8faff;")
        self.dim_preview_lbl.setWordWrap(True)
        d_layout.addWidget(self.dim_preview_lbl)
        c_layout.addWidget(dim_card)

        c_layout.addStretch()

        act_row = QHBoxLayout()
        self.scale_btn = QPushButton("Scale Video (NVIDIA CUDA)", objectName="primaryBtn")
        self.scale_btn.clicked.connect(self._start_scale)
        act_row.addWidget(self.scale_btn, 1)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_scale)
        act_row.addWidget(self.cancel_btn)
        c_layout.addLayout(act_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        c_layout.addWidget(self.progress_bar)

        self.reveal_btn = QPushButton("Show Output in Explorer")
        self.reveal_btn.setEnabled(False)
        self.reveal_btn.clicked.connect(self._reveal_output)
        c_layout.addWidget(self.reveal_btn)

        row.addWidget(self.controls_card)

        # Right preview card
        prev_card = QFrame(objectName="panelCard")
        p_layout = QVBoxLayout(prev_card)
        p_layout.setContentsMargins(12, 10, 12, 12)
        p_layout.setSpacing(8)
        p_layout.addWidget(QLabel("RESULT PREVIEW", objectName="sectionTitle"))

        self.video_widget = QVideoWidget()
        self.video_widget.setStyleSheet("background-color: #090b10; border-radius: 10px;")
        p_layout.addWidget(self.video_widget, 1)

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)
        self.play_btn = QPushButton("Play")
        self.play_btn.setFixedWidth(72)
        self.play_btn.clicked.connect(self._toggle_play)
        ctrl_row.addWidget(self.play_btn)

        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.sliderMoved.connect(lambda p: self.player.setPosition(p) if self.player else None)
        ctrl_row.addWidget(self.seek_slider, 1)

        self.time_lbl = QLabel("00:00 / 00:00", objectName="mutedLabel")
        self.time_lbl.setFixedWidth(92)
        ctrl_row.addWidget(self.time_lbl)
        p_layout.addLayout(ctrl_row)

        row.addWidget(prev_card, 1)
        body.addLayout(row, 1)

        wrap = QWidget()
        wrap.setLayout(body)
        root.addWidget(wrap, 1)

        self._on_preset_changed()

    def _apply_gpu_gate(self) -> None:
        if self._gpu_ok:
            self.gpu_banner.setObjectName("gpuBannerOk")
            self.gpu_banner_lbl.setText(
                f"✓  NVIDIA GPU Ready: <b>{self._gpu_info}</b>  •  CUDA Lanczos scaling + NVENC encoding enabled"
            )
            self.controls_card.setEnabled(True)
            self.browse_btn.setEnabled(True)
        else:
            self.gpu_banner.setObjectName("gpuBannerErr")
            self.gpu_banner_lbl.setText(
                f"⚠  <b>NVIDIA GPU Required (Unavailable on AMD / Intel cards)</b><br>{self._gpu_info}"
            )
            self.controls_card.setEnabled(False)
            self.browse_btn.setEnabled(False)
            self.status_label.setText("Disabled — requires NVIDIA GPU with CUDA/NVENC.")
        self.gpu_banner.style().unpolish(self.gpu_banner)
        self.gpu_banner.style().polish(self.gpu_banner)

    def _on_preset_changed(self) -> None:
        is_custom = self.preset_combo.currentText() == "Custom"
        self.custom_w_spin.setEnabled(is_custom)
        self.custom_h_spin.setEnabled(is_custom)
        self._update_preview_label()

    def _current_config(self) -> ScaleConfig:
        return ScaleConfig(
            preset=self.preset_combo.currentText(),
            aspect_ratio=self.aspect_combo.currentText(),
            custom_width=int(self.custom_w_spin.value()),
            custom_height=int(self.custom_h_spin.value()),
            fit_mode=str(self.fit_combo.currentData()),
            codec=str(self.codec_combo.currentData()),
            cq=int(self.cq_slider.value()),
        )

    def _update_preview_label(self) -> None:
        cfg = self._current_config()
        if self._src_w > 0 and self._src_h > 0:
            tw, th = compute_target_dimensions(self._src_w, self._src_h, cfg)
            mode = "Upscale" if (tw * th > self._src_w * self._src_h) else ("Downscale" if (tw * th < self._src_w * self._src_h) else "Same size")
            self.dim_preview_lbl.setText(
                f"{self._src_w} × {self._src_h}  →  {tw} × {th}  ({mode})\n"
                f"FPS: {self._src_fps:.2f}  •  Duration: {format_timestamp(self._src_dur)}"
            )
        else:
            tw, th = compute_target_dimensions(1920, 1080, cfg)
            self.dim_preview_lbl.setText(f"Target: {tw} × {th} ({cfg.aspect_ratio})")

    # ------------------------------------------------------------ Public API
    def load_video(self, path: str) -> None:
        if not path or not os.path.isfile(path):
            return
        self.video_path = path
        self.video_edit.setText(path)
        self.reveal_btn.setEnabled(False)
        try:
            self._src_w, self._src_h, self._src_fps, self._src_dur = probe_video_info(path)
            self.status_label.setText(f"Loaded {Path(path).name} ({self._src_w}×{self._src_h})")
        except Exception as exc:
            self._src_w = self._src_h = 0
            self.status_label.setText(f"Probe failed: {exc}")
        self._update_preview_label()

    def shutdown(self) -> None:
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(2000)
        if self.player is not None:
            self.player.stop()
            self.player.setSource(QUrl())

    def toggle_play_if_preview(self) -> None:
        if self.player is not None:
            self._toggle_play()

    # ------------------------------------------------------------- Actions
    def _browse_video(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(VIDEO_EXTENSIONS))
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video to Scale", "", f"Video Files ({exts});;All Files (*.*)"
        )
        if path:
            self.load_video(path)

    def _start_scale(self) -> None:
        if not self._gpu_ok:
            QMessageBox.warning(self, "NVIDIA GPU Required", self._gpu_info)
            return
        path = self.video_edit.text().strip()
        if not path or not os.path.isfile(path):
            QMessageBox.warning(self, "Missing Video", "Please select a valid video file first.")
            return
        self.video_path = path
        cfg = self._current_config()
        src = Path(path)
        tw, th = compute_target_dimensions(self._src_w or 1920, self._src_h or 1080, cfg)
        out_path = src.with_name(f"{src.stem}_{tw}x{th}.mp4")

        if self.player is not None:
            self.player.stop()
            self.player.setSource(QUrl())

        self.scale_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.reveal_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self._run_start_time = time.monotonic()

        self.worker = ScaleWorker(str(src), str(out_path), cfg)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_ok.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _cancel_scale(self) -> None:
        if self.worker:
            self.worker.cancel()
            self.cancel_btn.setEnabled(False)
            self.status_label.setText("Cancelling...")

    def _on_progress(self, pct: float, msg: str) -> None:
        self.progress_bar.setValue(max(0, min(100, int(round(pct)))))
        elapsed = time.monotonic() - self._run_start_time
        self.status_label.setText(f"{msg}  [{elapsed:.1f}s]")

    def _on_finished(self, out_path: str) -> None:
        elapsed = time.monotonic() - self._run_start_time
        self.scale_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setValue(100)
        self.last_output_path = out_path
        self.reveal_btn.setEnabled(os.path.isfile(out_path))
        self.status_label.setText(f"Done in {elapsed:.1f}s — saved {Path(out_path).name}")

        self._ensure_player()
        self.player.setSource(QUrl.fromLocalFile(out_path))
        self.player.play()

    def _on_failed(self, err: str) -> None:
        self.scale_btn.setEnabled(self._gpu_ok)
        self.cancel_btn.setEnabled(False)
        self.status_label.setText(f"Stopped: {err}")
        if "Cancelled" not in err:
            QMessageBox.critical(self, "Scaling Error", err)

    def _toggle_play(self) -> None:
        if self.player is None:
            return
        from PySide6.QtMultimedia import QMediaPlayer

        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _on_pos_changed(self, pos: int) -> None:
        if not self.seek_slider.isSliderDown():
            self.seek_slider.setValue(pos)
        dur = self.player.duration() if self.player else 0
        self.time_lbl.setText(f"{format_timestamp(pos / 1000.0)} / {format_timestamp(dur / 1000.0)}")

    def _on_dur_changed(self, dur: int) -> None:
        self.seek_slider.setRange(0, dur)

    def _on_state_changed(self, state) -> None:
        from PySide6.QtMultimedia import QMediaPlayer

        self.play_btn.setText("Pause" if state == QMediaPlayer.PlaybackState.PlayingState else "Play")

    def _reveal_output(self) -> None:
        if not self.last_output_path or not os.path.exists(self.last_output_path):
            return
        p = Path(self.last_output_path)
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", str(p)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p.parent)])
