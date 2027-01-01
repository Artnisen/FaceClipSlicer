"""Advanced detection & ranking threshold settings dialog."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.settings import AppSettings


class AdvancedSettingsDialog(QDialog):
    """Modal dialog allowing users to tune head-pose, occlusion, blur, and concurrency settings."""

    def __init__(self, settings: AppSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Advanced Analysis Thresholds")
        self.setMinimumWidth(420)
        self._settings = settings

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        hdr = QLabel("DETECTION & RANKING THRESHOLDS", objectName="sectionTitle")
        layout.addWidget(hdr)

        card = QFrame(objectName="statsCard")
        form = QFormLayout(card)
        form.setContentsMargins(14, 14, 14, 14)
        form.setSpacing(10)

        self.yaw_front_spin = QDoubleSpinBox()
        self.yaw_front_spin.setRange(5.0, 30.0)
        self.yaw_front_spin.setSingleStep(1.0)
        self.yaw_front_spin.setSuffix(" °")
        form.addRow("Front Perfect max yaw:", self.yaw_front_spin)

        self.pitch_front_spin = QDoubleSpinBox()
        self.pitch_front_spin.setRange(5.0, 35.0)
        self.pitch_front_spin.setSingleStep(1.0)
        self.pitch_front_spin.setSuffix(" °")
        form.addRow("Front Perfect max pitch:", self.pitch_front_spin)

        self.yaw_slight_spin = QDoubleSpinBox()
        self.yaw_slight_spin.setRange(15.0, 60.0)
        self.yaw_slight_spin.setSingleStep(1.0)
        self.yaw_slight_spin.setSuffix(" °")
        form.addRow("Slight Angle max yaw:", self.yaw_slight_spin)

        self.blur_spin = QDoubleSpinBox()
        self.blur_spin.setRange(5.0, 200.0)
        self.blur_spin.setSingleStep(5.0)
        form.addRow("Blur sharpness threshold:", self.blur_spin)

        self.occ_spin = QDoubleSpinBox()
        self.occ_spin.setRange(0.10, 0.80)
        self.occ_spin.setSingleStep(0.05)
        form.addRow("Occlusion sensitivity:", self.occ_spin)

        self.area_spin = QDoubleSpinBox()
        self.area_spin.setRange(0.001, 0.25)
        self.area_spin.setDecimals(3)
        self.area_spin.setSingleStep(0.002)
        form.addRow("Min face area ratio:", self.area_spin)

        self.chunks_spin = QSpinBox()
        self.chunks_spin.setRange(1, 8)
        form.addRow("Parallel analysis threads:", self.chunks_spin)

        layout.addWidget(card)

        note = QLabel(
            "Tip: Higher parallel threads speed up long videos (≥20s). "
            "Lower occlusion sensitivity if shadows trigger false flags.",
            objectName="mutedLabel",
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        btn_row = QHBoxLayout()
        reset_btn = QPushButton("Reset Defaults")
        reset_btn.clicked.connect(self._reset_defaults)
        btn_row.addWidget(reset_btn)
        btn_row.addStretch()

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        save_btn = QPushButton("Apply && Save", objectName="primaryBtn")
        save_btn.clicked.connect(self._apply_and_accept)
        btn_row.addWidget(save_btn)
        layout.addLayout(btn_row)

        self._load_values(settings)

    def _load_values(self, s: AppSettings) -> None:
        self.yaw_front_spin.setValue(s.front_yaw_max)
        self.pitch_front_spin.setValue(s.front_pitch_max)
        self.yaw_slight_spin.setValue(s.slight_yaw_max)
        self.blur_spin.setValue(s.blur_threshold)
        self.occ_spin.setValue(s.occlusion_deviation_threshold)
        self.area_spin.setValue(s.min_face_area)
        self.chunks_spin.setValue(s.parallel_chunks)

    def _reset_defaults(self) -> None:
        self._load_values(AppSettings())

    def _apply_and_accept(self) -> None:
        self._settings.front_yaw_max = float(self.yaw_front_spin.value())
        self._settings.front_pitch_max = float(self.pitch_front_spin.value())
        self._settings.slight_yaw_max = max(
            self._settings.front_yaw_max + 2.0, float(self.yaw_slight_spin.value())
        )
        self._settings.blur_threshold = float(self.blur_spin.value())
        self._settings.occlusion_deviation_threshold = float(self.occ_spin.value())
        self._settings.min_face_area = float(self.area_spin.value())
        self._settings.parallel_chunks = int(self.chunks_spin.value())
        self.accept()
