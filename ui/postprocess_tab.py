"""Post-Processing tab: multi-face selection, manual box draw, live blur preview, and fast tracking."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QPixmap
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
    CachedFaceDetector,
    DetectedFace,
    FaceBlurProcessor,
    apply_face_blur,
)
from core.models import format_timestamp
from core.settings import AppSettings

if TYPE_CHECKING:
    import numpy as np

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv"}


class FaceDetectWorker(QThread):
    detected = Signal(object, list, int, int, float)  # (bgr_frame, faces, frame_idx, total_frames, fps)
    failed = Signal(str)

    def __init__(self, detector: CachedFaceDetector, video_path: str, frame_idx: int) -> None:
        super().__init__()
        self.detector = detector
        self.video_path = video_path
        self.frame_idx = frame_idx

    def run(self) -> None:
        try:
            frame, faces, total_frames, fps = self.detector.detect_frame(
                self.video_path, frame_idx=self.frame_idx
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
    """Interactive frame viewer: click faces to toggle blur, drag to draw manual boxes, live preview."""

    selection_changed = Signal(set)       # set[int] of selected face_ids
    manual_boxes_changed = Signal(list)   # list[DetectedFace]

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(460, 320)
        self.setStyleSheet("background-color: #090b10; border-radius: 10px; color: #7d87a3;")
        self.setText("Load a clip or send one from Clip Slicer to detect and select faces.")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._raw_frame = None
        self._pixmap: QPixmap | None = None
        self._faces: list[DetectedFace] = []
        self._manual_faces: list[DetectedFace] = []
        self._next_manual_id: int = 1001
        self._selected_ids: set[int] = set()
        self._draw_rect: QRectF = QRectF()

        self._live_preview: bool = True
        self._blur_config: BlurConfig = BlurConfig()
        self._draw_mode: bool = False
        self._drag_start: QPointF | None = None
        self._drag_curr: QPointF | None = None

    def set_frame_and_faces(
        self,
        bgr_frame,
        faces: list[DetectedFace],
        selected_ids: set[int] | None = None,
    ) -> None:
        self._raw_frame = bgr_frame
        self._faces = list(faces)
        self._selected_ids = set(selected_ids) if selected_ids is not None else set()
        self.setText("")
        self._refresh_pixmap()

    def set_blur_preview(self, enabled: bool, config: BlurConfig) -> None:
        self._live_preview = enabled
        self._blur_config = config
        self._refresh_pixmap()

    def set_draw_mode(self, enabled: bool) -> None:
        self._draw_mode = enabled
        self._drag_start = None
        self._drag_curr = None
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.PointingHandCursor)
        self.update()

    def add_manual_box(self, bbox: BBox) -> DetectedFace:
        mf = DetectedFace(face_id=self._next_manual_id, bbox=bbox, is_manual=True)
        self._next_manual_id += 1
        self._manual_faces.append(mf)
        self._selected_ids.add(mf.face_id)
        self._refresh_pixmap()
        self.manual_boxes_changed.emit(list(self._manual_faces))
        self.selection_changed.emit(set(self._selected_ids))
        return mf

    def clear_manual_boxes(self) -> None:
        for mf in self._manual_faces:
            self._selected_ids.discard(mf.face_id)
        self._manual_faces.clear()
        self._refresh_pixmap()
        self.manual_boxes_changed.emit([])
        self.selection_changed.emit(set(self._selected_ids))

    def all_faces(self) -> list[DetectedFace]:
        return list(self._faces) + list(self._manual_faces)

    def manual_faces(self) -> list[DetectedFace]:
        return list(self._manual_faces)

    def selected_bboxes(self) -> list[BBox]:
        return [f.bbox for f in self.all_faces() if f.face_id in self._selected_ids]

    def _refresh_pixmap(self) -> None:
        if self._raw_frame is None:
            self._pixmap = None
            self.update()
            return
        import cv2

        frame = self._raw_frame
        if self._live_preview:
            sel_boxes = self.selected_bboxes()
            if sel_boxes:
                frame = apply_face_blur(frame, sel_boxes, self._blur_config)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, w * ch, QImage.Format.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self.update()

    def clear_canvas(self, message: str = "Load a clip to detect faces.") -> None:
        self._raw_frame = None
        self._pixmap = None
        self._faces = []
        self._manual_faces = []
        self._selected_ids = set()
        self._draw_rect = QRectF()
        self.setText(message)
        self.update()

    def set_selected_ids(self, selected_ids: set[int]) -> None:
        self._selected_ids = set(selected_ids)
        self._refresh_pixmap()

    def toggle_face(self, face_id: int) -> None:
        if face_id in self._selected_ids:
            self._selected_ids.remove(face_id)
        else:
            self._selected_ids.add(face_id)
        self._refresh_pixmap()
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
        return QRectF((ww - dw) * 0.5, (wh - dh) * 0.5, dw, dh)

    def _widget_to_norm(self, pt: QPointF) -> tuple[float, float] | None:
        if self._draw_rect.isEmpty():
            return None
        nx = (pt.x() - self._draw_rect.x()) / self._draw_rect.width()
        ny = (pt.y() - self._draw_rect.y()) / self._draw_rect.height()
        return (max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny)))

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

        font = QFont("Segoe UI", 9)
        font.setBold(True)
        painter.setFont(font)

        manual_counter = 1
        for face in self.all_faces():
            fx1 = rect.x() + face.bbox[0] * rect.width()
            fy1 = rect.y() + face.bbox[1] * rect.height()
            fx2 = rect.x() + face.bbox[2] * rect.width()
            fy2 = rect.y() + face.bbox[3] * rect.height()
            box = QRectF(fx1, fy1, max(4.0, fx2 - fx1), max(4.0, fy2 - fy1))

            is_blur = face.face_id in self._selected_ids
            if face.is_manual:
                border_color = QColor("#fbbf24") if is_blur else QColor("#94a3b8")
                fill_color = QColor(251, 191, 36, 18 if self._live_preview else 36)
                badge_text = f"M{manual_counter} BLUR" if is_blur else f"M{manual_counter} OFF"
                manual_counter += 1
            else:
                border_color = QColor("#fb7185") if is_blur else QColor("#34d399")
                fill_alpha = 10 if (self._live_preview and is_blur) else (44 if is_blur else 20)
                fill_color = QColor(251, 113, 133, fill_alpha) if is_blur else QColor(52, 211, 153, fill_alpha)
                badge_text = f"#{face.face_id} BLUR" if is_blur else f"#{face.face_id} KEEP"

            painter.fillRect(box, fill_color)
            pen = QPen(border_color, 2.2)
            if face.is_manual:
                pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRoundedRect(box, 6, 6)

            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(badge_text) + 12
            th = fm.height() + 4
            by = box.y() - th - 2 if box.y() - th - 2 >= rect.y() else box.y() + 2
            bx = max(rect.x(), min(rect.x() + rect.width() - tw, box.x()))
            pill = QRectF(bx, by, tw, th)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(border_color)
            painter.drawRoundedRect(pill, 4, 4)
            painter.setPen(QColor("#0b0e14"))
            painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, badge_text)

        # In-progress manual drag rectangle
        if self._draw_mode and self._drag_start and self._drag_curr:
            drag_rect = QRectF(self._drag_start, self._drag_curr).normalized()
            pen = QPen(QColor("#fbbf24"), 2.0, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.fillRect(drag_rect, QColor(251, 191, 36, 40))
            painter.drawRoundedRect(drag_rect, 4, 4)

        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._draw_rect.isEmpty():
            return
        pos = event.position()

        # Right-click removes a manual box directly under the cursor
        if event.button() == Qt.MouseButton.RightButton:
            norm = self._widget_to_norm(pos)
            if norm is None:
                return
            nx, ny = norm
            for i in range(len(self._manual_faces) - 1, -1, -1):
                x1, y1, x2, y2 = self._manual_faces[i].bbox
                if x1 <= nx <= x2 and y1 <= ny <= y2:
                    removed = self._manual_faces.pop(i)
                    self._selected_ids.discard(removed.face_id)
                    self._refresh_pixmap()
                    self.manual_boxes_changed.emit(list(self._manual_faces))
                    self.selection_changed.emit(set(self._selected_ids))
                    return
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        if self._draw_mode:
            self._drag_start = pos
            self._drag_curr = pos
            self.update()
            return

        norm = self._widget_to_norm(pos)
        if norm is None:
            return
        nx, ny = norm
        candidates: list[tuple[float, DetectedFace]] = []
        for face in self.all_faces():
            x1, y1, x2, y2 = face.bbox
            pad_x = (x2 - x1) * 0.08
            pad_y = (y2 - y1) * 0.08
            if (x1 - pad_x) <= nx <= (x2 + pad_x) and (y1 - pad_y) <= ny <= (y2 + pad_y):
                candidates.append(((x2 - x1) * (y2 - y1), face))
        if candidates:
            candidates.sort(key=lambda item: item[0])
            self.toggle_face(candidates[0][1].face_id)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._draw_mode and self._drag_start is not None:
            self._drag_curr = event.position()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._draw_mode and self._drag_start is not None and event.button() == Qt.MouseButton.LeftButton:
            p1 = self._widget_to_norm(self._drag_start)
            p2 = self._widget_to_norm(event.position())
            self._drag_start = None
            self._drag_curr = None
            if p1 and p2:
                x1, x2 = min(p1[0], p2[0]), max(p1[0], p2[0])
                y1, y2 = min(p1[1], p2[1]), max(p1[1], p2[1])
                if (x2 - x1) >= 0.025 and (y2 - y1) >= 0.025:
                    self.add_manual_box((x1, y1, x2, y2))
                    return
            self.update()


class PostProcessTab(QWidget):
    """Multi-face selection, live blur preview, manual box draw, and keyframe-interpolated tracking."""

    def __init__(self, settings: AppSettings | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.settings = settings or AppSettings()
        self.video_path: str = ""
        self.last_output_path: str = ""
        self.current_frame_idx: int = 0
        self.total_frames: int = 1
        self.fps: float = 24.0
        self.faces: list[DetectedFace] = []
        self._face_checkboxes: dict[int, QCheckBox] = {}
        self._syncing_checks: bool = False
        self._run_start_time: float = 0.0

        self._detector = CachedFaceDetector(max_faces=8, max_detect_width=720)
        self.detect_worker: FaceDetectWorker | None = None
        self.blur_worker: FaceBlurWorker | None = None

        # Deferred QMediaPlayer for instant app startup
        self.player = None
        self.audio_output = None

        self._build_ui()

    def _ensure_player(self) -> None:
        if self.player is not None:
            return
        from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.audio_output.setVolume(0.8)
        self.player.setAudioOutput(self.audio_output)
        self.player.setVideoOutput(self.video_widget)
        self.player.positionChanged.connect(self._on_position_changed)
        self.player.durationChanged.connect(self._on_duration_changed)
        self.player.playbackStateChanged.connect(self._on_playback_state_changed)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        bar = QFrame(objectName="topBar")
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(16, 10, 16, 10)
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

        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(12, 10, 12, 12)
        body_layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_viewer_pane())
        splitter.addWidget(self._build_controls_pane())
        splitter.setSizes([920, 390])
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
        self.viewer_title = QLabel("FACE SELECTOR & LIVE PREVIEW", objectName="sectionTitle")
        hdr.addWidget(self.viewer_title)
        hdr.addStretch()

        self.live_preview_chk = QCheckBox("Live Blur Preview")
        self.live_preview_chk.setChecked(True)
        self.live_preview_chk.toggled.connect(self._sync_live_preview)
        hdr.addWidget(self.live_preview_chk)

        self.draw_mode_btn = QPushButton("＋ Draw Manual Box")
        self.draw_mode_btn.setCheckable(True)
        self.draw_mode_btn.toggled.connect(self._on_draw_mode_toggled)
        hdr.addWidget(self.draw_mode_btn)

        self.clear_manual_btn = QPushButton("Clear Manual")
        self.clear_manual_btn.clicked.connect(self._clear_manual_boxes)
        hdr.addWidget(self.clear_manual_btn)

        layout.addLayout(hdr)

        self.stack = QStackedWidget()

        # Page 0: Face selector canvas + frame scrubber
        sel_page = QWidget()
        sel_layout = QVBoxLayout(sel_page)
        sel_layout.setContentsMargins(0, 0, 0, 0)
        sel_layout.setSpacing(8)

        self.canvas = FaceCanvasLabel()
        self.canvas.selection_changed.connect(self._on_canvas_selection_changed)
        self.canvas.manual_boxes_changed.connect(lambda _m: self._rebuild_face_checkboxes())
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
        self.frame_label.setFixedWidth(138)
        scrub_row.addWidget(self.frame_label)

        sel_layout.addLayout(scrub_row)
        self.stack.addWidget(sel_page)

        # Page 1: Blurred video preview player
        from PySide6.QtMultimediaWidgets import QVideoWidget

        prev_page = QWidget()
        prev_layout = QVBoxLayout(prev_page)
        prev_layout.setContentsMargins(0, 0, 0, 0)
        prev_layout.setSpacing(8)

        self.video_widget = QVideoWidget()
        self.video_widget.setStyleSheet("background-color: #090b10; border-radius: 10px;")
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
        self.seek_slider.sliderMoved.connect(self._seek_preview)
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

        layout.addWidget(QLabel("DETECTED & MANUAL FACES", objectName="sectionTitle"))

        self.faces_scroll = QScrollArea()
        self.faces_scroll.setWidgetResizable(True)
        self.faces_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.faces_scroll.setMinimumHeight(110)
        self.faces_container = QWidget()
        self.faces_layout = QVBoxLayout(self.faces_container)
        self.faces_layout.setContentsMargins(4, 4, 4, 4)
        self.faces_layout.setSpacing(4)
        self.faces_layout.addWidget(QLabel("No faces detected yet.", objectName="mutedLabel"))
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

        settings_card = QFrame(objectName="statsCard")
        s_layout = QVBoxLayout(settings_card)
        s_layout.setContentsMargins(12, 10, 12, 10)
        s_layout.setSpacing(8)
        s_layout.addWidget(QLabel("BLUR & TRACKING SETTINGS", objectName="sectionTitle"))

        style_row = QHBoxLayout()
        style_row.addWidget(QLabel("Style:"))
        self.style_combo = QComboBox()
        self.style_combo.addItem("Gaussian Blur", "gaussian")
        self.style_combo.addItem("Pixelate (Mosaic)", "pixelate")
        self.style_combo.addItem("Solid Oval Mask", "solid")
        idx = self.style_combo.findData(self.settings.blur_style)
        if idx >= 0:
            self.style_combo.setCurrentIndex(idx)
        self.style_combo.currentIndexChanged.connect(self._sync_live_preview)
        style_row.addWidget(self.style_combo, 1)
        s_layout.addLayout(style_row)

        self.strength_slider, self.strength_lbl = self._add_slider_row(
            s_layout, "Strength:", 10, 100, self.settings.blur_strength, ""
        )
        self.pad_slider, self.pad_lbl = self._add_slider_row(
            s_layout, "Padding:", 0, 50, self.settings.blur_padding, "%"
        )
        self.feather_slider, self.feather_lbl = self._add_slider_row(
            s_layout, "Feather:", 0, 40, self.settings.blur_feather, " px"
        )

        spd_row = QHBoxLayout()
        spd_row.addWidget(QLabel("Track:"))
        self.speed_combo = QComboBox()
        self.speed_combo.addItem("Every 2nd frame (Fast & Smooth)", 2)
        self.speed_combo.addItem("Every 3rd frame (Turbo)", 3)
        self.speed_combo.addItem("Every frame (Exact)", 1)
        sidx = self.speed_combo.findData(self.settings.detect_every_n)
        if sidx >= 0:
            self.speed_combo.setCurrentIndex(sidx)
        spd_row.addWidget(self.speed_combo, 1)
        s_layout.addLayout(spd_row)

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

        layout.addWidget(settings_card)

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
        sl.valueChanged.connect(lambda _v: self._sync_live_preview())
        row.addWidget(val_lbl)
        parent.addLayout(row)
        return sl, val_lbl

    def _current_blur_config(self) -> BlurConfig:
        return BlurConfig(
            blur_style=str(self.style_combo.currentData()),
            strength=int(self.strength_slider.value()),
            padding=float(self.pad_slider.value()) / 100.0,
            feather=int(self.feather_slider.value()),
            track_backward=bool(self.backward_chk.isChecked()),
            detect_every_n=int(self.speed_combo.currentData()),
        )

    def _sync_live_preview(self) -> None:
        self.canvas.set_blur_preview(
            self.live_preview_chk.isChecked(), self._current_blur_config()
        )
        self._update_blur_btn_state()

    def _on_draw_mode_toggled(self, checked: bool) -> None:
        self.canvas.set_draw_mode(checked)
        if checked:
            self.status_label.setText("Draw mode ON: drag on the frame to add a manual blur box. Right-click removes it.")
        else:
            self.status_label.setText("Click any face box to toggle blur.")

    def _clear_manual_boxes(self) -> None:
        self.canvas.clear_manual_boxes()
        self._update_blur_btn_state()

    def _update_blur_btn_state(self) -> None:
        self.blur_btn.setEnabled(bool(self.canvas.all_faces()))

    # ------------------------------------------------------------ Public API
    def save_to_settings(self, settings: AppSettings) -> None:
        settings.blur_style = str(self.style_combo.currentData())
        settings.blur_strength = int(self.strength_slider.value())
        settings.blur_padding = int(self.pad_slider.value())
        settings.blur_feather = int(self.feather_slider.value())
        settings.detect_every_n = int(self.speed_combo.currentData())

    def load_clip(self, video_path: str) -> None:
        if not video_path or not os.path.isfile(video_path):
            return
        if self.player is not None:
            self.player.stop()
            self.player.setSource(QUrl())
        self.video_path = video_path
        self.clip_edit.setText(video_path)
        self.current_frame_idx = 0
        self.stack.setCurrentIndex(0)
        self.viewer_title.setText("FACE SELECTOR & LIVE PREVIEW")
        self.progress_bar.setValue(0)
        self.reveal_btn.setEnabled(False)
        self.canvas.clear_manual_boxes()
        self._run_detect(0)

    def shutdown(self) -> None:
        if self.blur_worker and self.blur_worker.isRunning():
            self.blur_worker.cancel()
            self.blur_worker.wait(2000)
        if self.detect_worker and self.detect_worker.isRunning():
            self.detect_worker.wait(1000)
        self._detector.close()
        if self.player is not None:
            self.player.stop()
            self.player.setSource(QUrl())

    def toggle_play_if_preview(self) -> None:
        if self.stack.currentIndex() == 1 and self.player is not None:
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
        self.detect_worker = FaceDetectWorker(self._detector, path, frame_idx)
        self.detect_worker.detected.connect(self._on_faces_detected)
        self.detect_worker.failed.connect(self._on_detect_failed)
        self.detect_worker.start()

    def _on_faces_detected(
        self,
        bgr_frame,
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

        self.canvas.set_blur_preview(self.live_preview_chk.isChecked(), self._current_blur_config())
        # Keep any manually drawn boxes checked
        manual_sel = {f.face_id for f in self.canvas.manual_faces()}
        self.canvas.set_frame_and_faces(bgr_frame, faces, selected_ids=manual_sel)
        self._rebuild_face_checkboxes()
        self._update_blur_btn_state()
        self.stack.setCurrentIndex(0)
        self.viewer_title.setText("FACE SELECTOR & LIVE PREVIEW")

        if faces:
            self.status_label.setText(
                f"Detected {len(faces)} face(s) on frame {self.current_frame_idx}. Click faces to blur."
            )
        else:
            self.status_label.setText(
                f"No faces detected on frame {self.current_frame_idx}. Scrub or draw a manual box."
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

        all_f = self.canvas.all_faces()
        if not all_f:
            self.faces_layout.addWidget(QLabel("No faces on this frame.", objectName="mutedLabel"))
            self.faces_layout.addStretch()
            return

        selected = self.canvas.selected_ids()
        m_idx = 1
        for face in all_f:
            w_pct = int(round((face.bbox[2] - face.bbox[0]) * 100))
            if face.is_manual:
                title = f"Manual #M{m_idx}  (width {w_pct}%) — Blur"
                m_idx += 1
            else:
                title = f"Face #{face.face_id}  (width {w_pct}%) — Blur"
            cb = QCheckBox(title)
            cb.setChecked(face.face_id in selected)
            cb.toggled.connect(lambda checked, fid=face.face_id: self._on_checkbox_toggled(fid, checked))
            self._face_checkboxes[face.face_id] = cb
            self.faces_layout.addWidget(cb)
        self.faces_layout.addStretch()
        self._update_blur_btn_state()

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
        ids = {f.face_id for f in self.canvas.all_faces()}
        self.canvas.set_selected_ids(ids)
        self._on_canvas_selection_changed(ids)

    def _clear_face_selection(self) -> None:
        self.canvas.set_selected_ids(set())
        self._on_canvas_selection_changed(set())

    def _update_selection_status(self, selected: set[int]) -> None:
        if selected:
            self.status_label.setText(f"{len(selected)} blur target(s) active (other faces stay sharp).")
        else:
            self.status_label.setText("No faces selected for blurring.")

    # ------------------------------------------------------------ Processing
    def _start_blur(self) -> None:
        if not self.video_path or not os.path.isfile(self.video_path):
            QMessageBox.warning(self, "Missing Clip", "Load a valid video clip first.")
            return
        selected_bboxes = self.canvas.selected_bboxes()
        if not selected_bboxes:
            QMessageBox.information(
                self,
                "Select Face(s)",
                "Click at least one face box or draw a manual blur box first.",
            )
            return

        src = Path(self.video_path)
        mode = str(self.output_combo.currentData())
        out_path = src if mode == "overwrite" else src.with_name(f"{src.stem}_blurred.mp4")

        # Release media player & cached video capture before overwriting
        if self.player is not None:
            self.player.stop()
            self.player.setSource(QUrl())
        self._detector.release_video()

        cfg = self._current_blur_config()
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
        self._update_blur_btn_state()
        self.detect_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setValue(100)
        self.last_output_path = out_path
        self.reveal_btn.setEnabled(os.path.isfile(out_path))
        self.status_label.setText(f"Done in {elapsed:.1f}s — saved {Path(out_path).name}")

        self._ensure_player()
        self.viewer_title.setText(f"BLURRED PREVIEW — {Path(out_path).name}")
        self.stack.setCurrentIndex(1)
        self.player.setSource(QUrl.fromLocalFile(out_path))
        self.player.play()

    def _on_blur_failed(self, err: str) -> None:
        self._update_blur_btn_state()
        self.detect_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.status_label.setText(f"Stopped: {err}")
        if "Cancelled" not in err:
            QMessageBox.critical(self, "Face Blur Error", err)

    # ------------------------------------------------------------ Preview Player
    def _show_selector_view(self) -> None:
        if self.player is not None:
            self.player.pause()
        self.stack.setCurrentIndex(0)
        self.viewer_title.setText("FACE SELECTOR & LIVE PREVIEW")

    def _seek_preview(self, pos: int) -> None:
        if self.player is not None:
            self.player.setPosition(pos)

    def _toggle_play(self) -> None:
        if self.player is None:
            return
        from PySide6.QtMultimedia import QMediaPlayer

        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _toggle_mute(self) -> None:
        if self.audio_output is None:
            return
        muted = not self.audio_output.isMuted()
        self.audio_output.setMuted(muted)
        self.mute_btn.setText("Unmute" if muted else "Mute")

    def _on_position_changed(self, pos: int) -> None:
        if not self.seek_slider.isSliderDown():
            self.seek_slider.setValue(pos)
        dur = self.player.duration() if self.player else 0
        self.time_label.setText(f"{format_timestamp(pos / 1000.0)} / {format_timestamp(dur / 1000.0)}")

    def _on_duration_changed(self, dur: int) -> None:
        self.seek_slider.setRange(0, dur)

    def _on_playback_state_changed(self, state) -> None:
        from PySide6.QtMultimedia import QMediaPlayer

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
