"""Main desktop UI for FaceClip Slicer (PySide6)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QKeySequence, QPixmap, QShortcut
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.analyzer import VideoAnalyzer
from core.models import (
    CLEAR_CATEGORIES,
    OBSTRUCTED_CATEGORIES,
    AnalysisConfig,
    Category,
    ClipInfo,
    format_timestamp,
    load_manifest,
    save_manifest,
)
from core.splicer import VideoSplicer
from ui.postprocess_tab import PostProcessTab

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv"}

# Special sidebar filter keys
FILTER_ALL_CLEAR = "__all_clear__"
FILTER_FAVORITES = "__favorites__"
FILTER_ALL = "__all__"


def _score_color(score: float) -> str:
    if score >= 80:
        return "#2dd4bf"
    if score >= 60:
        return "#fbbf24"
    return "#fb7185"


class PipelineWorker(QThread):
    progress = Signal(float, str)
    finished_ok = Signal(list, str)  # (clips, output_dir)
    failed = Signal(str)

    def __init__(self, video_path: str, output_dir: str, config: AnalysisConfig) -> None:
        super().__init__()
        self.video_path = video_path
        self.output_dir = output_dir
        self.config = config
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            analyzer = VideoAnalyzer(self.config)
            clips, _, _ = analyzer.analyze(
                self.video_path,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
                cancel_event=self.cancel_event,
            )
            if self.cancel_event.is_set():
                self.failed.emit("Cancelled by user.")
                return
            splicer = VideoSplicer(self.config)
            exported = splicer.splice_all(
                self.video_path,
                self.output_dir,
                clips,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
                cancel_event=self.cancel_event,
            )
            if self.cancel_event.is_set():
                self.failed.emit("Cancelled by user.")
                return
            self.finished_ok.emit(exported, self.output_dir)
        except Exception as exc:
            self.failed.emit(str(exc))


class ClipCardWidget(QWidget):
    """Compact ranked clip card rendered inside the center QListWidget."""

    def __init__(self, clip: ClipInfo, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 7, 10, 7)
        layout.setSpacing(10)

        # Thumbnail
        thumb = QLabel()
        thumb.setFixedSize(96, 60)
        thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb.setStyleSheet("background-color: #10131c; border-radius: 5px;")
        if clip.thumb_path and os.path.isfile(clip.thumb_path):
            pm = QPixmap(clip.thumb_path)
            if not pm.isNull():
                thumb.setPixmap(
                    pm.scaled(
                        96,
                        60,
                        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
        layout.addWidget(thumb)

        # Metadata column
        info = QVBoxLayout()
        info.setContentsMargins(0, 0, 0, 0)
        info.setSpacing(3)

        top_row = QHBoxLayout()
        top_row.setSpacing(6)

        star = "★ " if clip.favorite else ""
        rank_lbl = QLabel(f"{star}#{clip.rank}  {format_timestamp(clip.start_sec)} – {format_timestamp(clip.end_sec)}")
        rank_lbl.setStyleSheet("font-weight: 700; font-size: 13px; color: #f2f5fc;")
        top_row.addWidget(rank_lbl)
        top_row.addStretch()

        score_pill = QLabel(f"{int(round(clip.score))}")
        sc = _score_color(clip.score)
        score_pill.setStyleSheet(
            f"background-color: #12151f; color: {sc}; border: 1px solid {sc}; "
            f"border-radius: 9px; padding: 1px 7px; font-weight: 700; font-size: 11px;"
        )
        top_row.addWidget(score_pill)
        info.addLayout(top_row)

        sub_lbl = QLabel(
            f"{clip.category.short_name}  •  Yaw {clip.avg_yaw:.0f}°  •  "
            f"Face {int(round(clip.face_coverage * 100))}%"
        )
        sub_lbl.setStyleSheet("color: #939db8; font-size: 11.5px;")
        info.addWidget(sub_lbl)

        if clip.obstruction_reasons:
            tags_row = QHBoxLayout()
            tags_row.setSpacing(4)
            for reason in clip.obstruction_reasons[:3]:
                color = "#f87171" if reason in ("Hand", "Occlusion", "Edge") else "#fbbf24"
                tag = QLabel(reason)
                tag.setStyleSheet(
                    f"background-color: #241920; color: {color}; border-radius: 4px; "
                    f"padding: 1px 5px; font-size: 10px; font-weight: 600;"
                )
                tags_row.addWidget(tag)
            tags_row.addStretch()
            info.addLayout(tags_row)
        else:
            clean_lbl = QLabel("Clear view")
            clean_lbl.setStyleSheet("color: #34d399; font-size: 10.5px; font-weight: 600;")
            info.addWidget(clean_lbl)

        layout.addLayout(info, 1)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("FaceClip Slicer — Smart Face-Ranked Video Splitter")
        self.resize(1380, 860)
        self.setAcceptDrops(True)

        self.clips: list[ClipInfo] = []
        self.current_filter: str = FILTER_ALL_CLEAR
        self.current_sort: str = "score"
        self.current_clip: ClipInfo | None = None
        self.output_dir: str = ""
        self.source_video: str = ""
        self.worker: PipelineWorker | None = None
        self._run_start_time: float = 0.0
        self._tree_items: dict[str, QTreeWidgetItem] = {}

        # Video player
        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.audio_output.setVolume(0.8)
        self.player.setAudioOutput(self.audio_output)

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(250)
        self._elapsed_timer.timeout.connect(self._update_elapsed)

        self._build_ui()
        self._wire_player()
        self._wire_shortcuts()
        self._refresh_sidebar_counts()

    # ------------------------------------------------------------------ UI Setup
    def _build_ui(self) -> None:
        root = QWidget(objectName="rootWidget")
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.tabs = QTabWidget()

        # Tab 1: Clip Slicer
        slicer_tab = QWidget()
        slicer_layout = QVBoxLayout(slicer_tab)
        slicer_layout.setContentsMargins(0, 0, 0, 0)
        slicer_layout.setSpacing(0)
        slicer_layout.addWidget(self._build_top_bar())

        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(12, 10, 12, 12)
        body_layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_sidebar())
        splitter.addWidget(self._build_clip_list_pane())
        splitter.addWidget(self._build_preview_pane())
        splitter.setSizes([255, 430, 670])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 2)
        body_layout.addWidget(splitter, 1)
        slicer_layout.addWidget(body, 1)

        self.tabs.addTab(slicer_tab, "1. Clip Slicer")

        # Tab 2: Post-Processing (Multi-Face Blur)
        self.postprocess_tab = PostProcessTab()
        self.tabs.addTab(self.postprocess_tab, "2. Post-Processing (Face Blur)")

        root_layout.addWidget(self.tabs, 1)

    def _build_top_bar(self) -> QFrame:
        bar = QFrame(objectName="topBar")
        outer = QVBoxLayout(bar)
        outer.setContentsMargins(14, 10, 14, 10)
        outer.setSpacing(8)

        # Row 1: Title + Video + Output + Open Project
        row1 = QHBoxLayout()
        row1.setSpacing(8)

        title = QLabel("FaceClip Slicer", objectName="appTitle")
        row1.addWidget(title)
        row1.addSpacing(10)

        row1.addWidget(QLabel("Video:"))
        self.video_edit = QLineEdit()
        self.video_edit.setPlaceholderText("Drop a video file here or click Browse...")
        row1.addWidget(self.video_edit, 2)
        btn_vid = QPushButton("Browse")
        btn_vid.clicked.connect(self._browse_video)
        row1.addWidget(btn_vid)

        row1.addWidget(QLabel("Output:"))
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("Output folder for organized clips...")
        row1.addWidget(self.out_edit, 2)
        btn_out = QPushButton("Browse")
        btn_out.clicked.connect(self._browse_output)
        row1.addWidget(btn_out)

        btn_open_proj = QPushButton("Open Project")
        btn_open_proj.clicked.connect(self._open_existing_project)
        row1.addWidget(btn_open_proj)
        outer.addLayout(row1)

        # Row 2: Controls + Action + Progress
        row2 = QHBoxLayout()
        row2.setSpacing(10)

        row2.addWidget(QLabel("Clip Sec:"))
        self.dur_spin = QDoubleSpinBox()
        self.dur_spin.setRange(1.0, 60.0)
        self.dur_spin.setDecimals(1)
        self.dur_spin.setSingleStep(0.5)
        self.dur_spin.setValue(5.0)
        self.dur_spin.setSuffix(" s")
        self.dur_spin.setFixedWidth(94)
        row2.addWidget(self.dur_spin)

        row2.addWidget(QLabel("Sample:"))
        self.fps_spin = QDoubleSpinBox()
        self.fps_spin.setRange(1.0, 15.0)
        self.fps_spin.setDecimals(1)
        self.fps_spin.setSingleStep(1.0)
        self.fps_spin.setValue(4.0)
        self.fps_spin.setSuffix(" fps")
        self.fps_spin.setFixedWidth(98)
        row2.addWidget(self.fps_spin)

        row2.addWidget(QLabel("Min Face:"))
        self.cov_spin = QSpinBox()
        self.cov_spin.setRange(10, 100)
        self.cov_spin.setSingleStep(5)
        self.cov_spin.setValue(50)
        self.cov_spin.setSuffix(" %")
        self.cov_spin.setFixedWidth(82)
        row2.addWidget(self.cov_spin)

        row2.addWidget(QLabel("Cut:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Turbo Copy (Instant)", "turbo_copy")
        self.mode_combo.addItem("NVENC Exact (Frame-accurate)", "nvenc_exact")
        self.mode_combo.setFixedWidth(185)
        row2.addWidget(self.mode_combo)

        self.run_btn = QPushButton("Analyze && Splice", objectName="primaryBtn")
        self.run_btn.clicked.connect(self._start_pipeline)
        row2.addWidget(self.run_btn)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_pipeline)
        row2.addWidget(self.cancel_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedWidth(170)
        row2.addWidget(self.progress_bar)

        self.status_label = QLabel("Ready — drop a video to begin.", objectName="mutedLabel")
        self.status_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        row2.addWidget(self.status_label, 1)

        outer.addLayout(row2)
        return bar

    def _build_sidebar(self) -> QFrame:
        card = QFrame(objectName="panelCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        header = QLabel("CATEGORIES", objectName="sectionTitle")
        layout.addWidget(header)

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.itemClicked.connect(self._on_category_selected)

        def add_item(parent, key: str, label: str) -> QTreeWidgetItem:
            it = QTreeWidgetItem(parent, [label])
            it.setData(0, Qt.ItemDataRole.UserRole, key)
            self._tree_items[key] = it
            return it

        clear_root = QTreeWidgetItem(self.tree, ["Clear Views"])
        clear_root.setFlags(Qt.ItemFlag.ItemIsEnabled)
        clear_root.setForeground(0, QColor("#7d87a3"))
        add_item(clear_root, FILTER_ALL_CLEAR, "All Clear Clips")
        for cat in CLEAR_CATEGORIES:
            add_item(clear_root, cat.value, cat.display_name)
        clear_root.setExpanded(True)

        obs_root = QTreeWidgetItem(self.tree, ["Obstructed Views"])
        obs_root.setFlags(Qt.ItemFlag.ItemIsEnabled)
        obs_root.setForeground(0, QColor("#e07a8a"))
        for cat in OBSTRUCTED_CATEGORIES:
            add_item(obs_root, cat.value, cat.display_name)
        obs_root.setExpanded(True)

        lib_root = QTreeWidgetItem(self.tree, ["Library"])
        lib_root.setFlags(Qt.ItemFlag.ItemIsEnabled)
        lib_root.setForeground(0, QColor("#7d87a3"))
        add_item(lib_root, FILTER_FAVORITES, "★ Favorites")
        add_item(lib_root, FILTER_ALL, "All Kept Clips")
        lib_root.setExpanded(True)

        self.tree.setCurrentItem(self._tree_items[FILTER_ALL_CLEAR])
        layout.addWidget(self.tree, 1)

        btn_open_cat = QPushButton("Open Category Folder")
        btn_open_cat.clicked.connect(self._open_category_folder)
        layout.addWidget(btn_open_cat)

        return card

    def _build_clip_list_pane(self) -> QFrame:
        card = QFrame(objectName="panelCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        hdr_row = QHBoxLayout()
        self.list_title = QLabel("CLIPS", objectName="sectionTitle")
        hdr_row.addWidget(self.list_title)
        hdr_row.addStretch()

        hdr_row.addWidget(QLabel("Sort:", objectName="mutedLabel"))
        self.sort_combo = QComboBox()
        self.sort_combo.addItem("Score ↓", "score")
        self.sort_combo.addItem("Time ↑", "time")
        self.sort_combo.addItem("Frontality (Yaw ↑)", "yaw")
        self.sort_combo.currentIndexChanged.connect(self._on_sort_changed)
        self.sort_combo.setFixedWidth(135)
        hdr_row.addWidget(self.sort_combo)
        layout.addLayout(hdr_row)

        self.clip_list = QListWidget()
        self.clip_list.setSpacing(3)
        self.clip_list.currentItemChanged.connect(self._on_clip_selected)
        layout.addWidget(self.clip_list, 1)

        return card

    def _build_preview_pane(self) -> QFrame:
        card = QFrame(objectName="panelCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)

        layout.addWidget(QLabel("PREVIEW PLAYER", objectName="sectionTitle"))

        self.video_widget = QVideoWidget()
        self.video_widget.setStyleSheet("background-color: #090b10; border-radius: 8px;")
        self.video_widget.setMinimumHeight(340)
        self.player.setVideoOutput(self.video_widget)
        layout.addWidget(self.video_widget, 1)

        # Playback controls
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)
        self.play_btn = QPushButton("Play")
        self.play_btn.setFixedWidth(72)
        self.play_btn.clicked.connect(self._toggle_play)
        ctrl_row.addWidget(self.play_btn)

        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.sliderMoved.connect(self.player.setPosition)
        ctrl_row.addWidget(self.seek_slider, 1)

        self.time_label = QLabel("00:00 / 00:00", objectName="mutedLabel")
        self.time_label.setFixedWidth(92)
        ctrl_row.addWidget(self.time_label)

        self.mute_btn = QPushButton("Mute")
        self.mute_btn.setFixedWidth(64)
        self.mute_btn.clicked.connect(self._toggle_mute)
        ctrl_row.addWidget(self.mute_btn)
        layout.addLayout(ctrl_row)

        # Clip stats card
        stats = QFrame(objectName="statsCard")
        stats_layout = QVBoxLayout(stats)
        stats_layout.setContentsMargins(12, 10, 12, 10)
        stats_layout.setSpacing(4)

        self.stats_title = QLabel("No clip selected")
        self.stats_title.setStyleSheet("font-weight: 700; font-size: 14px; color: #f4f6fc;")
        stats_layout.addWidget(self.stats_title)

        self.stats_detail = QLabel(
            "Analyze a video or open an existing project folder to preview ranked clips.",
            objectName="mutedLabel",
        )
        self.stats_detail.setWordWrap(True)
        stats_layout.addWidget(self.stats_detail)
        layout.addWidget(stats)

        # QoL action row
        act_row = QHBoxLayout()
        act_row.setSpacing(8)

        self.fav_btn = QPushButton("★ Favorite (F)")
        self.fav_btn.clicked.connect(self._toggle_favorite)
        act_row.addWidget(self.fav_btn)

        self.explorer_btn = QPushButton("Show in Explorer")
        self.explorer_btn.clicked.connect(self._show_in_explorer)
        act_row.addWidget(self.explorer_btn)

        self.copy_btn = QPushButton("Copy Path")
        self.copy_btn.clicked.connect(self._copy_clip_path)
        act_row.addWidget(self.copy_btn)

        self.export_btn = QPushButton("Export Copy...")
        self.export_btn.clicked.connect(self._export_clip_copy)
        act_row.addWidget(self.export_btn)

        self.blur_btn = QPushButton("Face Blur →", objectName="primaryBtn")
        self.blur_btn.clicked.connect(self._send_to_face_blur)
        act_row.addWidget(self.blur_btn)

        self.del_btn = QPushButton("Delete (Del)", objectName="dangerBtn")
        self.del_btn.clicked.connect(self._delete_current_clip)
        act_row.addWidget(self.del_btn)

        layout.addLayout(act_row)
        self._set_clip_actions_enabled(False)
        return card

    def _wire_player(self) -> None:
        self.player.positionChanged.connect(self._on_position_changed)
        self.player.durationChanged.connect(self._on_duration_changed)
        self.player.playbackStateChanged.connect(self._on_playback_state_changed)

    def _wire_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self._on_space_shortcut)
        QShortcut(QKeySequence(Qt.Key.Key_F), self, activated=self._on_fav_shortcut)
        QShortcut(QKeySequence(Qt.Key.Key_Delete), self, activated=self._on_del_shortcut)

    def _on_space_shortcut(self) -> None:
        if self.tabs.currentIndex() == 0:
            self._toggle_play()
        else:
            self.postprocess_tab.toggle_play_if_preview()

    def _on_fav_shortcut(self) -> None:
        if self.tabs.currentIndex() == 0:
            self._toggle_favorite()

    def _on_del_shortcut(self) -> None:
        if self.tabs.currentIndex() == 0:
            self._delete_current_clip()

    # ------------------------------------------------------------- Drag & Drop
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if Path(url.toLocalFile()).suffix.lower() in VIDEO_EXTENSIONS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.suffix.lower() in VIDEO_EXTENSIONS and p.is_file():
                if self.tabs.currentWidget() is self.postprocess_tab:
                    self.postprocess_tab.load_clip(str(p))
                else:
                    self._set_source_video(str(p))
                break

    # ----------------------------------------------------------------- Actions
    def _set_source_video(self, path: str) -> None:
        self.video_edit.setText(path)
        self.source_video = path
        if not self.out_edit.text().strip():
            p = Path(path)
            self.out_edit.setText(str(p.parent / f"{p.stem}_FaceClips"))
        self.status_label.setText(f"Loaded: {Path(path).name}")

    def _browse_video(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(VIDEO_EXTENSIONS))
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Source Video", "", f"Video Files ({exts});;All Files (*.*)"
        )
        if path:
            self._set_source_video(path)

    def _browse_output(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder:
            self.out_edit.setText(folder)

    def _open_existing_project(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open Folder Containing manifest.json")
        if not folder:
            return
        try:
            src, cfg, clips = load_manifest(folder)
        except Exception as exc:
            QMessageBox.warning(self, "Cannot Open Project", str(exc))
            return
        self.source_video = src
        self.output_dir = folder
        self.video_edit.setText(src)
        self.out_edit.setText(folder)
        self.dur_spin.setValue(cfg.clip_duration)
        self.fps_spin.setValue(cfg.sample_fps)
        self.cov_spin.setValue(int(round(cfg.min_face_coverage * 100)))
        self.clips = [c for c in clips if c.output_path and os.path.isfile(c.output_path)]
        self._refresh_sidebar_counts()
        self._populate_clip_list()
        self.status_label.setText(f"Opened project: {len(self.clips)} clips loaded.")

    def _start_pipeline(self) -> None:
        video = self.video_edit.text().strip()
        out_dir = self.out_edit.text().strip()
        if not video or not os.path.isfile(video):
            QMessageBox.warning(self, "Missing Video", "Please select a valid video file first.")
            return
        if not out_dir:
            p = Path(video)
            out_dir = str(p.parent / f"{p.stem}_FaceClips")
            self.out_edit.setText(out_dir)

        self.player.stop()
        self.player.setSource(QUrl())

        cfg = AnalysisConfig(
            clip_duration=float(self.dur_spin.value()),
            sample_fps=float(self.fps_spin.value()),
            min_face_coverage=float(self.cov_spin.value()) / 100.0,
            export_mode=str(self.mode_combo.currentData()),
            workers=max(2, min(6, (os.cpu_count() or 4) // 2)),
        )
        self.source_video = video
        self.output_dir = out_dir

        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        self._run_start_time = time.monotonic()
        self._elapsed_timer.start()
        self.status_label.setText("Starting analysis...")

        self.worker = PipelineWorker(video, out_dir, cfg)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_ok.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _cancel_pipeline(self) -> None:
        if self.worker:
            self.worker.cancel()
            self.status_label.setText("Cancelling...")
            self.cancel_btn.setEnabled(False)

    def _update_elapsed(self) -> None:
        if self.worker and self.worker.isRunning():
            elapsed = time.monotonic() - self._run_start_time
            base = self.status_label.text().split("  [")[0]
            self.status_label.setText(f"{base}  [{elapsed:.1f}s]")

    def _on_progress(self, pct: float, msg: str) -> None:
        self.progress_bar.setValue(max(0, min(100, int(round(pct)))))
        elapsed = time.monotonic() - self._run_start_time
        self.status_label.setText(f"{msg}  [{elapsed:.1f}s]")

    def _on_finished(self, clips: list[ClipInfo], out_dir: str) -> None:
        self._elapsed_timer.stop()
        elapsed = time.monotonic() - self._run_start_time
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setValue(100)
        self.clips = clips
        self.output_dir = out_dir
        self._refresh_sidebar_counts()
        # Jump directly to Front Facing (Perfect) if available, otherwise All Clear
        if any(c.category == Category.FRONT_PERFECT for c in clips):
            self.current_filter = Category.FRONT_PERFECT.value
        else:
            self.current_filter = FILTER_ALL
        if self.current_filter in self._tree_items:
            self.tree.setCurrentItem(self._tree_items[self.current_filter])
        self._populate_clip_list()
        self.status_label.setText(f"Done in {elapsed:.1f}s — {len(clips)} face clips saved!")

    def _on_failed(self, err: str) -> None:
        self._elapsed_timer.stop()
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.status_label.setText(f"Stopped: {err}")
        if "Cancelled" not in err:
            QMessageBox.critical(self, "Processing Error", err)

    # ------------------------------------------------------------ Filtering & UI
    def _filtered_clips(self) -> list[ClipInfo]:
        f = self.current_filter
        if f == FILTER_ALL_CLEAR:
            items = [c for c in self.clips if not c.category.is_obstructed]
        elif f == FILTER_FAVORITES:
            items = [c for c in self.clips if c.favorite]
        elif f == FILTER_ALL:
            items = list(self.clips)
        else:
            items = [c for c in self.clips if c.category.value == f]

        if self.current_sort == "time":
            items.sort(key=lambda c: c.start_sec)
        elif self.current_sort == "yaw":
            items.sort(key=lambda c: (c.avg_yaw, -c.score))
        else:
            items.sort(key=lambda c: (-c.score, c.start_sec))
        return items

    def _refresh_sidebar_counts(self) -> None:
        clear_n = sum(1 for c in self.clips if not c.category.is_obstructed)
        fav_n = sum(1 for c in self.clips if c.favorite)
        self._tree_items[FILTER_ALL_CLEAR].setText(0, f"All Clear Clips ({clear_n})")
        self._tree_items[FILTER_FAVORITES].setText(0, f"★ Favorites ({fav_n})")
        self._tree_items[FILTER_ALL].setText(0, f"All Kept Clips ({len(self.clips)})")
        for cat in (*CLEAR_CATEGORIES, *OBSTRUCTED_CATEGORIES):
            cnt = sum(1 for c in self.clips if c.category == cat)
            self._tree_items[cat.value].setText(0, f"{cat.display_name} ({cnt})")

    def _populate_clip_list(self) -> None:
        prev_id = self.current_clip.clip_id if self.current_clip else None
        self.clip_list.clear()
        items = self._filtered_clips()
        self.list_title.setText(f"CLIPS ({len(items)})")
        restore_row = 0 if items else -1
        for row, clip in enumerate(items):
            li = QListWidgetItem(self.clip_list)
            li.setSizeHint(QSize(0, 78))
            li.setData(Qt.ItemDataRole.UserRole, clip)
            self.clip_list.addItem(li)
            self.clip_list.setItemWidget(li, ClipCardWidget(clip))
            if clip.clip_id == prev_id:
                restore_row = row
        if restore_row >= 0:
            self.clip_list.setCurrentRow(restore_row)
        else:
            self.current_clip = None
            self.player.stop()
            self.player.setSource(QUrl())
            self.stats_title.setText("No clips in this category")
            self.stats_detail.setText("Choose another category on the left or analyze a video.")
            self._set_clip_actions_enabled(False)

    def _on_category_selected(self, item: QTreeWidgetItem, _col: int) -> None:
        key = item.data(0, Qt.ItemDataRole.UserRole)
        if not key:
            return
        self.current_filter = key
        self._populate_clip_list()

    def _on_sort_changed(self) -> None:
        self.current_sort = str(self.sort_combo.currentData())
        self._populate_clip_list()

    def _on_clip_selected(self, cur: QListWidgetItem | None, _prev: QListWidgetItem | None) -> None:
        if cur is None:
            return
        clip: ClipInfo = cur.data(Qt.ItemDataRole.UserRole)
        self.current_clip = clip
        self._set_clip_actions_enabled(True)
        self._update_clip_stats(clip)
        if clip.output_path and os.path.isfile(clip.output_path):
            self.player.setSource(QUrl.fromLocalFile(clip.output_path))
            self.player.play()
        else:
            self.player.stop()
            self.player.setSource(QUrl())

    def _update_clip_stats(self, clip: ClipInfo) -> None:
        obs_str = ", ".join(clip.obstruction_reasons) if clip.obstruction_reasons else "None (Clear)"
        self.stats_title.setText(
            f"#{clip.rank}  {clip.category.display_name}  —  Score {clip.score:.1f} / 100"
        )
        self.stats_detail.setText(
            f"Time: {format_timestamp(clip.start_sec)} – {format_timestamp(clip.end_sec)} "
            f"({clip.duration:.1f}s)   •   Yaw: {clip.avg_yaw:.1f}°   •   Pitch: {clip.avg_pitch:.1f}°\n"
            f"Face Coverage: {clip.face_coverage * 100:.0f}%   •   "
            f"Obstruction: {obs_str} ({clip.obstructed_ratio * 100:.0f}%)\n"
            f"File: {clip.filename}"
        )
        if clip.favorite:
            self.fav_btn.setText("★ Unfavorite (F)")
            self.fav_btn.setObjectName("favBtnActive")
        else:
            self.fav_btn.setText("☆ Favorite (F)")
            self.fav_btn.setObjectName("")
        self.fav_btn.style().unpolish(self.fav_btn)
        self.fav_btn.style().polish(self.fav_btn)

    def _set_clip_actions_enabled(self, enabled: bool) -> None:
        for w in (self.fav_btn, self.explorer_btn, self.copy_btn, self.export_btn, self.blur_btn, self.del_btn):
            w.setEnabled(enabled)

    def _send_to_face_blur(self) -> None:
        if not self.current_clip or not self.current_clip.output_path:
            return
        if not os.path.isfile(self.current_clip.output_path):
            QMessageBox.warning(self, "Clip Missing", "The selected clip file no longer exists on disk.")
            return
        self.player.pause()
        self.postprocess_tab.load_clip(self.current_clip.output_path)
        self.tabs.setCurrentWidget(self.postprocess_tab)

    # ------------------------------------------------------------ Player Controls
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

    # --------------------------------------------------------------- QoL Actions
    def _persist_manifest(self) -> None:
        if not self.output_dir:
            return
        cfg = AnalysisConfig(
            clip_duration=float(self.dur_spin.value()),
            sample_fps=float(self.fps_spin.value()),
            min_face_coverage=float(self.cov_spin.value()) / 100.0,
            export_mode=str(self.mode_combo.currentData()),
        )
        save_manifest(self.output_dir, self.source_video, cfg, self.clips)

    def _toggle_favorite(self) -> None:
        if not self.current_clip:
            return
        self.current_clip.favorite = not self.current_clip.favorite
        self._persist_manifest()
        self._refresh_sidebar_counts()
        self._update_clip_stats(self.current_clip)
        self._populate_clip_list()

    def _show_in_explorer(self) -> None:
        if not self.current_clip or not self.current_clip.output_path:
            return
        p = Path(self.current_clip.output_path)
        if not p.exists():
            return
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", str(p)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p.parent)])

    def _open_category_folder(self) -> None:
        if not self.output_dir:
            return
        out = Path(self.output_dir)
        target = out
        if self.current_filter not in (FILTER_ALL, FILTER_ALL_CLEAR, FILTER_FAVORITES):
            cand = out / self.current_filter
            if cand.is_dir():
                target = cand
        if target.is_dir():
            if sys.platform == "win32":
                os.startfile(str(target))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(target)])
            else:
                subprocess.Popen(["xdg-open", str(target)])

    def _copy_clip_path(self) -> None:
        if not self.current_clip:
            return
        QApplication.clipboard().setText(self.current_clip.output_path)
        self.status_label.setText(f"Copied path: {self.current_clip.filename}")

    def _export_clip_copy(self) -> None:
        if not self.current_clip or not os.path.isfile(self.current_clip.output_path):
            return
        dest_dir = QFileDialog.getExistingDirectory(self, "Export Clip Copy To Folder")
        if not dest_dir:
            return
        dst = Path(dest_dir) / self.current_clip.filename
        shutil.copy2(self.current_clip.output_path, dst)
        self.status_label.setText(f"Exported copy to {dst}")

    def _delete_current_clip(self) -> None:
        if not self.current_clip:
            return
        clip = self.current_clip
        reply = QMessageBox.question(
            self,
            "Delete Clip",
            f"Permanently delete this clip from disk?\n\n{clip.filename}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self.player.stop()
        self.player.setSource(QUrl())
        try:
            if clip.output_path and os.path.isfile(clip.output_path):
                os.remove(clip.output_path)
            if clip.thumb_path and os.path.isfile(clip.thumb_path):
                os.remove(clip.thumb_path)
        except OSError as exc:
            QMessageBox.warning(self, "Delete Error", str(exc))
            return
        self.clips = [c for c in self.clips if c.clip_id != clip.clip_id]
        self.current_clip = None
        self._persist_manifest()
        self._refresh_sidebar_counts()
        self._populate_clip_list()
        self.status_label.setText(f"Deleted {clip.filename}")

    def closeEvent(self, event) -> None:
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(2000)
        self.postprocess_tab.shutdown()
        self.player.stop()
        super().closeEvent(event)
