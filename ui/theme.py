"""Modern dark slate/indigo QSS theme for FaceClip Slicer."""

DARK_THEME_QSS = """
* {
    font-family: "Segoe UI", "Inter", system-ui, sans-serif;
    font-size: 13px;
    color: #e6e9f2;
}

QMainWindow, QWidget#rootWidget {
    background-color: #0f1117;
}

QFrame#topBar {
    background-color: #161923;
    border-bottom: 1px solid #262b3b;
}

QFrame#panelCard {
    background-color: #151822;
    border: 1px solid #242938;
    border-radius: 10px;
}

QFrame#statsCard {
    background-color: #191d29;
    border: 1px solid #282e40;
    border-radius: 8px;
}

QLabel#sectionTitle {
    font-size: 11px;
    font-weight: 700;
    color: #7d87a3;
    letter-spacing: 0.8px;
    padding: 4px 2px;
}

QLabel#appTitle {
    font-size: 17px;
    font-weight: 700;
    color: #f4f6fc;
}

QLabel#mutedLabel {
    color: #8c95b0;
    font-size: 12px;
}

QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox {
    background-color: #1d2130;
    border: 1px solid #2e3448;
    border-radius: 6px;
    padding: 5px 9px;
    color: #eef1f8;
    selection-background-color: #5b6cf9;
}

QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus {
    border-color: #6373fa;
}

QComboBox::drop-down {
    border: none;
    width: 20px;
}

QComboBox QAbstractItemView {
    background-color: #1d2130;
    border: 1px solid #323952;
    selection-background-color: #3a4699;
    color: #eef1f8;
}

QPushButton {
    background-color: #212638;
    border: 1px solid #30374f;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 600;
    color: #e6e9f2;
}

QPushButton:hover {
    background-color: #2b3147;
    border-color: #414a6b;
}

QPushButton:pressed {
    background-color: #1a1e2c;
}

QPushButton:disabled {
    background-color: #181b26;
    border-color: #232838;
    color: #5b637a;
}

QPushButton#primaryBtn {
    background-color: #5865f2;
    border: 1px solid #6b77f8;
    color: #ffffff;
    padding: 7px 16px;
}

QPushButton#primaryBtn:hover {
    background-color: #6875fa;
}

QPushButton#primaryBtn:disabled {
    background-color: #2c3154;
    border-color: #353b61;
    color: #7c84a6;
}

QPushButton#dangerBtn {
    background-color: #2d1c22;
    border: 1px solid #592e3b;
    color: #ff8aa0;
}

QPushButton#dangerBtn:hover {
    background-color: #42222c;
    border-color: #803c4e;
}

QPushButton#favBtnActive {
    background-color: #3b3019;
    border: 1px solid #967222;
    color: #ffd166;
}

QTreeWidget, QListWidget {
    background-color: transparent;
    border: none;
    outline: 0;
}

QTreeWidget::item {
    padding: 7px 8px;
    border-radius: 6px;
    margin: 1px 2px;
}

QTreeWidget::item:hover {
    background-color: #202536;
}

QTreeWidget::item:selected {
    background-color: #2c3563;
    color: #ffffff;
    font-weight: 600;
}

QListWidget::item {
    background-color: #1a1e2b;
    border: 1px solid #262c3e;
    border-radius: 8px;
    margin: 3px 2px;
    padding: 0px;
}

QListWidget::item:hover {
    background-color: #212637;
    border-color: #3a4361;
}

QListWidget::item:selected {
    background-color: #252d52;
    border: 1px solid #6373fa;
}

QProgressBar {
    background-color: #1c202e;
    border: 1px solid #2a3042;
    border-radius: 5px;
    height: 12px;
    text-align: center;
    font-size: 10px;
    color: #e6e9f2;
}

QProgressBar::chunk {
    background-color: #5865f2;
    border-radius: 4px;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #272d40;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: #5865f2;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #f0f2fa;
    border: 2px solid #5865f2;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 7px;
}

QSplitter::handle {
    background-color: #0f1117;
    width: 6px;
}

QSplitter::handle:hover {
    background-color: #323a56;
}

QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 2px;
}

QScrollBar::handle:vertical {
    background: #2f364d;
    border-radius: 4px;
    min-height: 28px;
}

QScrollBar::handle:vertical:hover {
    background: #424c6b;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QTabWidget::pane {
    border: none;
    background-color: #0f1117;
}

QTabBar {
    background-color: #12151f;
}

QTabBar::tab {
    background-color: #161923;
    border: 1px solid #242938;
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 8px 18px;
    margin: 6px 2px 0px 6px;
    color: #8c95b0;
    font-weight: 600;
}

QTabBar::tab:hover {
    background-color: #1d2233;
    color: #dce2f2;
}

QTabBar::tab:selected {
    background-color: #252d52;
    border-color: #5865f2;
    color: #ffffff;
}

QCheckBox {
    spacing: 8px;
    color: #e6e9f2;
    padding: 2px 0px;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #3a425e;
    background-color: #1d2130;
}

QCheckBox::indicator:hover {
    border-color: #6373fa;
}

QCheckBox::indicator:checked {
    background-color: #5865f2;
    border-color: #6b77f8;
}
"""
