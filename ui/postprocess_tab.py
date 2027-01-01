"""Post-Processing tab: multi-face selection, tracking, and selective blurring."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.face_blur import (
    BBox,
    BlurConfig,
    DetectedFace,
    FaceBlurProcessor,
    detect_faces_in_frame,
)
from core.models import format_timestamp

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv"}


class FaceDetectWorker(QThread):
    detected = Signal(object, list, int, int, float)  # (bgr_frame, faces, frame_idx, total_frames, fps)
    failed = Signal(str)

    def __init__(self, video_path: str, frame_idx: int) -> None:
        super().__init__()
        self.video_path = video_path
        self.frame_idx = frame_idx

    def run(self) -> None:
        try:
            frame, faces, total_frames, fps = detect_faces_in_frame(
                self.video_path, frame_idx=self.frame_idx, max_faces=8
            )
            self.detected.emit(frame, faces, self.frame_idx, total_frames, fps)
        except Exception as exc:
            self.failed.emit(str(exc))


class FaceBlurWorker(QThread):
    progress = Signal(float, str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        video_path: str,
        output_path: str,
        ref_frame_idx: int,
        selected_bboxes: list[BBox],
        config: BlurConfig,
    ) -> None:
        super().__init__()
        self.video_path = video_path
        self.output_path = output_path
        self.ref_frame_idx = ref_frame_idx
        self.selected_bboxes = selected_bboxes
        self.config = config
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            processor = FaceBlurProcessor()
            out = processor.process_clip(
                video_path=self.video_path,
                output_path=self.output_path,
                ref_frame_idx=self.ref_frame_idx,
                selected_bboxes=self.selected_bboxes,
                config=self.config,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
                cancel_event=self.cancel_event,
            )
            self.finished_ok.emit(str(out))
        except Exception as exc:
            self.failed.emit(str(exc))


class FaceCanvasLabel(QLabel):
    """Interactive frame viewer with clickable numbered face boxes (Red = Blur, Green = Keep)."""

    selection_changed = Signal(set)  # set[int] of selected face_ids

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(460, 320)
        self.setStyleSheet("background-color: #090b10; border-radius: 8px; color: #7d87a3;")
        self.setText("Load a clip or send one from Clip Slicer to detect and select faces.")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._pixmap: QPixmap | None = None
        self._faces: list[DetectedFace] = []
        self._selected_ids: set[int] = set()
        self._draw_rect: QRectF = QRectF()

    def set_frame_and_faces(
        self,
        bgr_frame: np.ndarray,
        faces: list[DetectedFace],
        selected_ids: set[int] | None = None,
    ) -> None:
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, w * ch, QImage.Format.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self._faces = list(faces)
        self._selected_ids = set(selected_ids) if selected_ids is not None else set()
        self.setText("")
        self.update()

    def clear_canvas(self, message: str = "Load a clip to detect faces.") -> None:
        self._pixmap = None
        self._faces = []
        self._selected_ids = set()
        self._draw_rect = QRectF()
        self.setText(message)
        self.update()

    def set_selected_ids(self, selected_ids: set[int]) -> None:
        self._selected_ids = set(selected_ids)
        self.update()

    def toggle_face(self, face_id: int) -> None:
        if face_id in self._selected_ids:
            self._selected_ids.remove(face_id)
        else:
            self._selected_ids.add(face_id)
        self.update()
        self.selection_changed.emit(set(self._selected_ids))

    def selected_ids(self) -> set[int]:
        return set(self._selected_ids)

    def _compute_draw_rect(self) -> QRectF:
        if self._pixmap is None or self._pixmap.isNull():
            return QRectF()
        pw = float(self._pixmap.width())
        ph = float(self._pixmap.height())
        ww = float(max(1, self.width()))
        wh = float(max(1, self.height()))
        scale = min(ww / pw, wh / ph)
        dw = pw * scale
        dh = ph * scale
        ox = (ww - dw) * 0.5
        oy = (wh - dh) * 0.5
        return QRectF(ox, oy, dw, dh)

    def paintEvent(self, event) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            super().paintEvent(event)
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        painter.fillRect(self.rect(), QColor("#090b10"))
        rect = self._compute_draw_rect()
        self._draw_rect = rect
        painter.drawPixmap(rect.toRect(), self._pixmap)

        font = QFont("Segoe UI", 10)
        font.setBold(True)
        painter.setFont(font)

        for face in self._faces:
            fx1 = rect.x() + face.bbox[0] * rect.width()
            fy1 = rect.y() + face.bbox[1] * rect.height()
            fx2 = rect.x() + face.bbox[2] * rect.width()
            fy2 = rect.y() + face.bbox[3] * rect.height()
            box = QRectF(fx1, fy1, max(4.0, fx2 - fx1), max(4.0, fy2 - fy1))

            is_blur = face.face_id in self._selected_ids
            border_color = QColor("#fb7185") if is_blur else QColor("#34d399")
            fill_color = QColor(251, 113, 133, 46) if is_blur else QColor(52, 211, 153, 24)
            badge_text = f"#{face.face_id} BLUR" if is_blur else f"#{face.face_id} KEEP"

            painter.fillRect(box, fill_color)
            pen = QPen(border_color, 2.5)
            painter.setPen(pen)
            painter.drawRoundedRect(box, 6, 6)

            # Badge pill above (or inside top of) face box
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(badge_text) + 12
            th = fm.height() + 4
            by = box.y() - th - 2 if box.y() - th - 2 >= rect.y() else box.y() + 2
            bx = max(rect.x(), min(rect.x() + rect.width() - tw, box.x()))
            pill = QRectF(bx, by, tw, th)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(border_color)
            painter.drawRoundedRect(pill, 4, 4)
            painter.setPen(QColor("#0f1117"))
            painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, badge_text)

        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self._faces or self._draw_rect.isEmpty():
            return
        pos = event.position()
        nx = (pos.x() - self._draw_rect.x()) / self._draw_rect.width()
        ny = (pos.y() - self._draw_rect.y()) / self._draw_rect.height()
        if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            return

        # Hit test: pick smallest containing box, with slight forgiving margin
        candidates: list[tuple[float, DetectedFace]] = []
        for face in self._faces:
            x1, y1, x2, y2 = face.bbox
            pad_x = (x2 - x1) * 0.08
            pad_y = (y2 - y1) * 0.08
            if (x1 - pad_x) <= nx <= (x2 + pad_x) and (y1 - pad_y) <= ny <= (y2 + pad_y):
                area = (x2 - x1) * (y2 - y1)
                candidates.append((area, face))
        if candidates:
            candidates.sort(key=lambda item: item[0])
            self.toggle_face(candidates[0][1].face_id)


class PostProcessTab(QWidget):
    """Tab widget for selecting, tracking, and blurring specific faces in a video clip."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.video_path: str = ""
        self.last_output_path: str = ""
        self.current_frame_idx: int = 0
        self.total_frames: int = 1
        self.fps: float = 24.0
        self.faces: list[DetectedFace] = []
        self._face_checkboxes: dict[int, QCheckBox] = {}
        self._syncing_checks: bool = False
        self._run_start_time: float = 0.0

        self.detect_worker: FaceDetectWorker | None = None
        self.blur_worker: FaceBlurWorker | None = None

        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.audio_output.setVolume(0.8)
        self.player.setAudioOutput(self.audio_output)

        self._build_ui()
        self._wire_player()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top bar
        bar = QFrame(objectName="topBar")
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(14, 10, 14, 10)
        bar_layout.setSpacing(8)

        bar_layout.addWidget(QLabel("Clip:"))
        self.clip_edit = QLineEdit()
        self.clip_edit.setPlaceholderText("Open a clip or click 'Face Blur →' in Clip Slicer...")
        bar_layout.addWidget(self.clip_edit, 2)

        btn_browse = QPushButton("Browse Clip")
        btn_browse.clicked.connect(self._browse_clip)
        bar_layout.addWidget(btn_browse)

        self.detect_btn = QPushButton("Detect Faces")
        self.detect_btn.clicked.connect(lambda: self._run_detect(self.current_frame_idx))
        bar_layout.addWidget(self.detect_btn)

        self.status_label = QLabel("Load a clip to detect multiple faces.", objectName="mutedLabel")
        self.status_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar_layout.addWidget(self.status_label, 1)

        root.addWidget(bar)

        # Body splitter
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(12, 10, 12, 12)
        body_layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_viewer_pane())
        splitter.addWidget(self._build_controls_pane())
        splitter.setSizes([940, 390])
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        body_layout.addWidget(splitter, 1)

        root.addWidget(body, 1)

    def _build_viewer_pane(self) -> QFrame:
        card = QFrame(objectName="panelCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)

        hdr = QHBoxLayout()
        self.viewer_title = QLabel("FACE SELECTOR", objectName="sectionTitle")
        hdr.addWidget(self.viewer_title)
        hdr.addStretch()
        hint = QLabel("Red = Blur   •   Green = Keep   (Click a face box to toggle)", objectName="mutedLabel")
        hdr.addWidget(hint)
        layout.addLayout(hdr)

        self.stack = QStackedWidget()

        # Page 0: Face selector canvas + frame scrubber
        sel_page = QWidget()
        sel_layout = QVBoxLayout(sel_page)
        sel_layout.setContentsMargins(0, 0, 0, 0)
        sel_layout.setSpacing(8)

        self.canvas = FaceCanvasLabel()
        self.canvas.selection_changed.connect(self._on_canvas_selection_changed)
        sel_layout.addWidget(self.canvas, 1)

        scrub_row = QHBoxLayout()
        scrub_row.setSpacing(6)
        for delta, label in ((-10, "-10"), (-1, "-1")):
            b = QPushButton(label)
            b.setFixedWidth(44)
            b.clicked.connect(lambda _checked=False, d=delta: self._step_frame(d))
            scrub_row.addWidget(b)

        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.sliderReleased.connect(self._on_frame_slider_released)
        self.frame_slider.valueChanged.connect(self._on_frame_slider_changed)
        scrub_row.addWidget(self.frame_slider, 1)

        for delta, label in ((1, "+1"), (10, "+10")):
            b = QPushButton(label)
            b.setFixedWidth(44)
            b.clicked.connect(lambda _checked=False, d=delta: self._step_frame(d))
            scrub_row.addWidget(b)

        self.frame_label = QLabel("Frame 0 / 0 (00:00)", objectName="mutedLabel")
        self.frame_label.setFixedWidth(135)
        scrub_row.addWidget(self.frame_label)

        sel_layout.addLayout(scrub_row)
        self.stack.addWidget(sel_page)

        # Page 1: Blurred video preview player
        prev_page = QWidget()
        prev_layout = QVBoxLayout(prev_page)
        prev_layout.setContentsMargins(0, 0, 0, 0)
        prev_layout.setSpacing(8)

        self.video_widget = QVideoWidget()
        self.video_widget.setStyleSheet("background-color: #090b10; border-radius: 8px;")
        self.player.setVideoOutput(self.video_widget)
        prev_layout.addWidget(self.video_widget, 1)

        p_row = QHBoxLayout()
        p_row.setSpacing(8)
        self.back_btn = QPushButton("← Back to Face Selector")
        self.back_btn.clicked.connect(self._show_selector_view)
        p_row.addWidget(self.back_btn)

        self.play_btn = QPushButton("Play")
        self.play_btn.setFixedWidth(72)
        self.play_btn.clicked.connect(self._toggle_play)
        p_row.addWidget(self.play_btn)

        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.sliderMoved.connect(self.player.setPosition)
        p_row.addWidget(self.seek_slider, 1)

        self.time_label = QLabel("00:00 / 00:00", objectName="mutedLabel")
        self.time_label.setFixedWidth(92)
        p_row.addWidget(self.time_label)

        self.mute_btn = QPushButton("Mute")
        self.mute_btn.setFixedWidth(64)
        self.mute_btn.clicked.connect(self._toggle_mute)
        p_row.addWidget(self.mute_btn)

        prev_layout.addLayout(p_row)
        self.stack.addWidget(prev_page)

        layout.addWidget(self.stack, 1)
        return card

    def _build_controls_pane(self) -> QFrame:
        card = QFrame(objectName="panelCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(10)

        # Detected faces section
        layout.addWidget(QLabel("DETECTED FACES (CHECK TO BLUR)", objectName="sectionTitle"))

        self.faces_scroll = QScrollArea()
        self.faces_scroll.setWidgetResizable(True)
        self.faces_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.faces_scroll.setMinimumHeight(130)
        self.faces_container = QWidget()
        self.faces_layout = QVBoxLayout(self.faces_container)
        self.faces_layout.setContentsMargins(4, 4, 4, 4)
        self.faces_layout.setSpacing(4)
        self.empty_faces_lbl = QLabel("No faces detected yet.", objectName="mutedLabel")
        self.faces_layout.addWidget(self.empty_faces_lbl)
        self.faces_layout.addStretch()
        self.faces_scroll.setWidget(self.faces_container)
        layout.addWidget(self.faces_scroll, 1)

        sel_btns = QHBoxLayout()
        btn_all = QPushButton("Select All")
        btn_all.clicked.connect(self._select_all_faces)
        sel_btns.addWidget(btn_all)
        btn_clear = QPushButton("Clear Selection")
        btn_clear.clicked.connect(self._clear_face_selection)
        sel_btns.addWidget(btn_clear)
        layout.addLayout(sel_btns)

        # Blur settings card
        settings = QFrame(objectName="statsCard")
        s_layout = QVBoxLayout(settings)
        s_layout.setContentsMargins(12, 10, 12, 10)
        s_layout.setSpacing(8)
        s_layout.addWidget(QLabel("BLUR & TRACKING SETTINGS", objectName="sectionTitle"))

        style_row = QHBoxLayout()
        style_row.addWidget(QLabel("Style:"))
        self.style_combo = QComboBox()
        self.style_combo.addItem("Gaussian Blur", "gaussian")
        self.style_combo.addItem("Pixelate (Mosaic)", "pixelate")
        self.style_combo.addItem("Solid Oval Mask", "solid")
        style_row.addWidget(self.style_combo, 1)
        s_layout.addLayout(style_row)

        self.strength_slider, self.strength_lbl = self._add_slider_row(s_layout, "Strength:", 10, 100, 45, "")
        self.pad_slider, self.pad_lbl = self._add_slider_row(s_layout, "Padding:", 0, 50, 20, "%")
        self.feather_slider, self.feather_lbl = self._add_slider_row(s_layout, "Feather:", 0, 40, 15, " px")

        self.backward_chk = QCheckBox("Track backward to start of clip")
        self.backward_chk.setChecked(True)
        s_layout.addWidget(self.backward_chk)

        out_row = QHBoxLayout()
        out_row.addWidget(QLabel("Output:"))
        self.output_combo = QComboBox()
        self.output_combo.addItem("Save as *_blurred.mp4", "new_file")
        self.output_combo.addItem("Overwrite original clip", "overwrite")
        out_row.addWidget(self.output_combo, 1)
        s_layout.addLayout(out_row)

        layout.addWidget(settings)

        # Action buttons + progress
        act_row = QHBoxLayout()
        self.blur_btn = QPushButton("Track && Blur Clip", objectName="primaryBtn")
        self.blur_btn.setEnabled(False)
        self.blur_btn.clicked.connect(self._start_blur)
        act_row.addWidget(self.blur_btn, 1)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_blur)
        act_row.addWidget(self.cancel_btn)
        layout.addLayout(act_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.reveal_btn = QPushButton("Show Output in Explorer")
        self.reveal_btn.setEnabled(False)
        self.reveal_btn.clicked.connect(self._reveal_output)
        layout.addWidget(self.reveal_btn)

        return card

    def _add_slider_row(
        self, parent: QVBoxLayout, label: str, lo: int, hi: int, val: int, suffix: str
    ) -> tuple[QSlider, QLabel]:
        row = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setFixedWidth(64)
        row.addWidget(lbl)
        sl = QSlider(Qt.Orientation.Horizontal)
        sl.setRange(lo, hi)
        sl.setValue(val)
        row.addWidget(sl, 1)
        val_lbl = QLabel(f"{val}{suffix}", objectName="mutedLabel")
        val_lbl.setFixedWidth(44)
        val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        sl.valueChanged.connect(lambda v, target=val_lbl, s=suffix: target.setText(f"{v}{s}"))
        row.addWidget(val_lbl)
        parent.addLayout(row)
        return sl, val_lbl

    def _wire_player(self) -> None:
        self.player.positionChanged.connect(self._on_position_changed)
        self.player.durationChanged.connect(self._on_duration_changed)
        self.player.playbackStateChanged.connect(self._on_playback_state_changed)

    # ------------------------------------------------------------ Public API
    def load_clip(self, video_path: str) -> None:
        if not video_path or not os.path.isfile(video_path):
            return
        self.player.stop()
        self.player.setSource(QUrl())
        self.video_path = video_path
        self.clip_edit.setText(video_path)
        self.current_frame_idx = 0
        self.stack.setCurrentIndex(0)
        self.viewer_title.setText("FACE SELECTOR")
        self.progress_bar.setValue(0)
        self.reveal_btn.setEnabled(False)
        self._run_detect(0)

    def shutdown(self) -> None:
        if self.blur_worker and self.blur_worker.isRunning():
            self.blur_worker.cancel()
            self.blur_worker.wait(2000)
        if self.detect_worker and self.detect_worker.isRunning():
            self.detect_worker.wait(1000)
        self.player.stop()
        self.player.setSource(QUrl())

    def toggle_play_if_preview(self) -> None:
        if self.stack.currentIndex() == 1:
            self._toggle_play()

    # ------------------------------------------------------------- Detection
    def _browse_clip(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(VIDEO_EXTENSIONS))
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video Clip", "", f"Video Files ({exts});;All Files (*.*)"
        )
        if path:
            self.load_clip(path)

    def _run_detect(self, frame_idx: int) -> None:
        path = self.clip_edit.text().strip()
        if not path or not os.path.isfile(path):
            return
        if self.detect_worker and self.detect_worker.isRunning():
            return
        self.video_path = path
        self.detect_btn.setEnabled(False)
        self.status_label.setText(f"Detecting faces on frame {frame_idx}...")
        self.detect_worker = FaceDetectWorker(path, frame_idx)
        self.detect_worker.detected.connect(self._on_faces_detected)
        self.detect_worker.failed.connect(self._on_detect_failed)
        self.detect_worker.start()

    def _on_faces_detected(
        self,
        bgr_frame: np.ndarray,
        faces: list[DetectedFace],
        frame_idx: int,
        total_frames: int,
        fps: float,
    ) -> None:
        self.detect_btn.setEnabled(True)
        self.current_frame_idx = max(0, min(max(0, total_frames - 1), frame_idx))
        self.total_frames = max(1, total_frames)
        self.fps = fps if fps > 0.1 else 24.0
        self.faces = faces

        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, max(0, self.total_frames - 1))
        self.frame_slider.setValue(self.current_frame_idx)
        self.frame_slider.blockSignals(False)
        self._update_frame_label(self.current_frame_idx)

        self.canvas.set_frame_and_faces(bgr_frame, faces, selected_ids=set())
        self._rebuild_face_checkboxes()
        self.blur_btn.setEnabled(len(faces) > 0)
        self.stack.setCurrentIndex(0)
        self.viewer_title.setText("FACE SELECTOR")

        if faces:
            self.status_label.setText(
                f"Detected {len(faces)} face(s) on frame {self.current_frame_idx}. Click faces to blur."
            )
        else:
            self.status_label.setText(
                f"No faces detected on frame {self.current_frame_idx}. Try scrubbing to another frame."
            )

    def _on_detect_failed(self, err: str) -> None:
        self.detect_btn.setEnabled(True)
        self.status_label.setText(f"Detection failed: {err}")
        QMessageBox.warning(self, "Face Detection Error", err)

    def _update_frame_label(self, idx: int) -> None:
        sec = idx / self.fps if self.fps > 0 else 0.0
        self.frame_label.setText(f"Frame {idx} / {max(0, self.total_frames - 1)} ({format_timestamp(sec)})")

    def _on_frame_slider_changed(self, value: int) -> None:
        self._update_frame_label(value)

    def _on_frame_slider_released(self) -> None:
        target = self.frame_slider.value()
        if target != self.current_frame_idx or not self.faces:
            self._run_detect(target)

    def _step_frame(self, delta: int) -> None:
        if not self.video_path:
            return
        target = max(0, min(max(0, self.total_frames - 1), self.current_frame_idx + delta))
        if target != self.current_frame_idx:
            self._run_detect(target)

    # ------------------------------------------------------------ Selection
    def _rebuild_face_checkboxes(self) -> None:
        while self.faces_layout.count():
            item = self.faces_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._face_checkboxes.clear()

        if not self.faces:
            self.faces_layout.addWidget(QLabel("No faces on this frame.", objectName="mutedLabel"))
            self.faces_layout.addStretch()
            return

        selected = self.canvas.selected_ids()
        for face in self.faces:
            w_pct = int(round((face.bbox[2] - face.bbox[0]) * 100))
            cb = QCheckBox(f"Face #{face.face_id}  (width {w_pct}%) — Blur")
            cb.setChecked(face.face_id in selected)
            cb.toggled.connect(lambda checked, fid=face.face_id: self._on_checkbox_toggled(fid, checked))
            self._face_checkboxes[face.face_id] = cb
            self.faces_layout.addWidget(cb)
        self.faces_layout.addStretch()

    def _on_checkbox_toggled(self, face_id: int, checked: bool) -> None:
        if self._syncing_checks:
            return
        cur = self.canvas.selected_ids()
        if checked:
            cur.add(face_id)
        else:
            cur.discard(face_id)
        self.canvas.set_selected_ids(cur)
        self._update_selection_status(cur)

    def _on_canvas_selection_changed(self, selected: set[int]) -> None:
        self._syncing_checks = True
        try:
            for fid, cb in self._face_checkboxes.items():
                cb.setChecked(fid in selected)
        finally:
            self._syncing_checks = False
        self._update_selection_status(selected)

    def _select_all_faces(self) -> None:
        ids = {f.face_id for f in self.faces}
        self.canvas.set_selected_ids(ids)
        self._on_canvas_selection_changed(ids)

    def _clear_face_selection(self) -> None:
        self.canvas.set_selected_ids(set())
        self._on_canvas_selection_changed(set())

    def _update_selection_status(self, selected: set[int]) -> None:
        if not self.faces:
            return
        if selected:
            ids_str = ", ".join(f"#{i}" for i in sorted(selected))
            self.status_label.setText(f"Marked for blurring: {ids_str} (other faces stay sharp).")
        else:
            self.status_label.setText("No faces selected for blurring.")

    # ------------------------------------------------------------ Processing
    def _start_blur(self) -> None:
        if not self.video_path or not os.path.isfile(self.video_path):
            QMessageBox.warning(self, "Missing Clip", "Load a valid video clip first.")
            return
        selected_ids = self.canvas.selected_ids()
        if not selected_ids:
            QMessageBox.information(
                self,
                "Select Face(s)",
                "Click at least one face box (or check a face on the right) to blur it.",
            )
            return

        selected_bboxes = [f.bbox for f in self.faces if f.face_id in selected_ids]
        src = Path(self.video_path)
        mode = str(self.output_combo.currentData())
        if mode == "overwrite":
            out_path = src
        else:
            out_path = src.with_name(f"{src.stem}_blurred.mp4")

        # Release media player lock before writing
        self.player.stop()
        self.player.setSource(QUrl())

        cfg = BlurConfig(
            blur_style=str(self.style_combo.currentData()),
            strength=int(self.strength_slider.value()),
            padding=float(self.pad_slider.value()) / 100.0,
            feather=int(self.feather_slider.value()),
            track_backward=bool(self.backward_chk.isChecked()),
        )

        self.blur_btn.setEnabled(False)
        self.detect_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.reveal_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self._run_start_time = time.monotonic()
        self.status_label.setText("Starting face tracking & blur...")

        self.blur_worker = FaceBlurWorker(
            video_path=str(src),
            output_path=str(out_path),
            ref_frame_idx=self.current_frame_idx,
            selected_bboxes=selected_bboxes,
            config=cfg,
        )
        self.blur_worker.progress.connect(self._on_blur_progress)
        self.blur_worker.finished_ok.connect(self._on_blur_finished)
        self.blur_worker.failed.connect(self._on_blur_failed)
        self.blur_worker.start()

    def _cancel_blur(self) -> None:
        if self.blur_worker:
            self.blur_worker.cancel()
            self.cancel_btn.setEnabled(False)
            self.status_label.setText("Cancelling...")

    def _on_blur_progress(self, pct: float, msg: str) -> None:
        self.progress_bar.setValue(max(0, min(100, int(round(pct)))))
        elapsed = time.monotonic() - self._run_start_time
        self.status_label.setText(f"{msg}  [{elapsed:.1f}s]")

    def _on_blur_finished(self, out_path: str) -> None:
        elapsed = time.monotonic() - self._run_start_time
        self.blur_btn.setEnabled(len(self.faces) > 0)
        self.detect_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setValue(100)
        self.last_output_path = out_path
        self.reveal_btn.setEnabled(os.path.isfile(out_path))
        self.status_label.setText(f"Done in {elapsed:.1f}s — saved {Path(out_path).name}")

        # Switch to preview player
        self.viewer_title.setText(f"BLURRED PREVIEW — {Path(out_path).name}")
        self.stack.setCurrentIndex(1)
        self.player.setSource(QUrl.fromLocalFile(out_path))
        self.player.play()

    def _on_blur_failed(self, err: str) -> None:
        self.blur_btn.setEnabled(len(self.faces) > 0)
        self.detect_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.status_label.setText(f"Stopped: {err}")
        if "Cancelled" not in err:
            QMessageBox.critical(self, "Face Blur Error", err)

    # ------------------------------------------------------------ Preview Player
    def _show_selector_view(self) -> None:
        self.player.pause()
        self.stack.setCurrentIndex(0)
        self.viewer_title.setText("FACE SELECTOR")

    def _toggle_play(self) -> None:
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _toggle_mute(self) -> None:
        muted = not self.audio_output.isMuted()
        self.audio_output.setMuted(muted)
        self.mute_btn.setText("Unmute" if muted else "Mute")

    def _on_position_changed(self, pos: int) -> None:
        if not self.seek_slider.isSliderDown():
            self.seek_slider.setValue(pos)
        dur = self.player.duration()
        self.time_label.setText(f"{format_timestamp(pos / 1000.0)} / {format_timestamp(dur / 1000.0)}")

    def _on_duration_changed(self, dur: int) -> None:
        self.seek_slider.setRange(0, dur)

    def _on_playback_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        self.play_btn.setText("Pause" if state == QMediaPlayer.PlaybackState.PlayingState else "Play")

    def _reveal_output(self) -> None:
        target = self.last_output_path
        if not target or not os.path.exists(target):
            return
        p = Path(target)
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", str(p)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p.parent)])
