"""Modern studio obsidian/indigo QSS theme for FaceClip Slicer."""

DARK_THEME_QSS = """
* {
    font-family: "Segoe UI", "Inter", system-ui, sans-serif;
    font-size: 13px;
    color: #e8ecf5;
}

QMainWindow, QWidget#rootWidget, QDialog {
    background-color: #0b0e14;
}

/* Left Navigation Rail */
QFrame#navRail {
    background-color: #0f131d;
    border-right: 1px solid #1e2436;
}

QLabel#brandTitle {
    font-size: 15px;
    font-weight: 800;
    color: #f8faff;
    letter-spacing: 0.2px;
}

QLabel#brandSub {
    font-size: 10.5px;
    font-weight: 600;
    color: #6b7694;
    letter-spacing: 0.6px;
}

QPushButton#navBtn {
    background-color: transparent;
    border: none;
    border-left: 3px solid transparent;
    border-radius: 6px;
    padding: 11px 14px;
    text-align: left;
    font-weight: 600;
    font-size: 13px;
    color: #8c97b5;
}

QPushButton#navBtn:hover {
    background-color: #161b29;
    color: #dce3f5;
}

QPushButton#navBtn[active="true"] {
    background-color: #1c233a;
    border-left: 3px solid #6366f1;
    color: #ffffff;
}

/* Top bar & elevated panels */
QFrame#topBar {
    background-color: #111520;
    border-bottom: 1px solid #1f2538;
}

QFrame#panelCard {
    background-color: #121621;
    border: 1px solid #20263a;
    border-radius: 12px;
}

QFrame#statsCard {
    background-color: #171c2a;
    border: 1px solid #252c42;
    border-radius: 9px;
}

QFrame#dropZone {
    background-color: #141926;
    border: 2px dashed #2e3754;
    border-radius: 14px;
}

QFrame#gpuBannerOk {
    background-color: #102420;
    border: 1px solid #1f5c4d;
    border-radius: 9px;
}

QFrame#gpuBannerErr {
    background-color: #2a141b;
    border: 1px solid #6e283c;
    border-radius: 9px;
}

QFrame#queueBar {
    background-color: #131826;
    border: 1px solid #242c44;
    border-radius: 8px;
}

QLabel#sectionTitle {
    font-size: 10.5px;
    font-weight: 800;
    color: #707b9a;
    letter-spacing: 0.9px;
    padding: 3px 2px;
}

QLabel#appTitle {
    font-size: 17px;
    font-weight: 800;
    color: #f8faff;
}

QLabel#mutedLabel {
    color: #8892b0;
    font-size: 12px;
}

QLabel#badgeGreen {
    background-color: #132c26;
    color: #34d399;
    border: 1px solid #21614f;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 700;
}

QLabel#badgeRed {
    background-color: #2d161e;
    color: #fb7185;
    border: 1px solid #6b293e;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 700;
}

/* Inputs */
QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox {
    background-color: #181d2b;
    border: 1px solid #2a324a;
    border-radius: 7px;
    padding: 5px 9px;
    color: #f0f3fb;
    selection-background-color: #6366f1;
}

QLineEdit:hover, QDoubleSpinBox:hover, QSpinBox:hover, QComboBox:hover {
    border-color: #3c4768;
}

QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus {
    border-color: #6366f1;
    background-color: #1b2131;
}

QLineEdit:disabled, QDoubleSpinBox:disabled, QSpinBox:disabled, QComboBox:disabled {
    background-color: #121620;
    border-color: #1e2333;
    color: #555f7a;
}

QComboBox::drop-down {
    border: none;
    width: 20px;
}

QComboBox QAbstractItemView {
    background-color: #181d2b;
    border: 1px solid #303957;
    selection-background-color: #374299;
    color: #eef1f8;
    padding: 4px;
}

/* Buttons */
QPushButton {
    background-color: #1b2131;
    border: 1px solid #2c344d;
    border-radius: 7px;
    padding: 6px 12px;
    font-weight: 600;
    color: #e4e9f5;
}

QPushButton:hover {
    background-color: #252d42;
    border-color: #3f4a6b;
}

QPushButton:pressed {
    background-color: #151925;
}

QPushButton:disabled {
    background-color: #131722;
    border-color: #1e2433;
    color: #525c75;
}

QPushButton:checked {
    background-color: #2a2f59;
    border-color: #6366f1;
    color: #ffffff;
}

QPushButton#primaryBtn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6366f1, stop:1 #4f46e5);
    border: 1px solid #818cf8;
    color: #ffffff;
    font-weight: 700;
    padding: 7px 16px;
}

QPushButton#primaryBtn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7477ff, stop:1 #6366f1);
}

QPushButton#primaryBtn:disabled {
    background: #232842;
    border-color: #2f3556;
    color: #6f7796;
}

QPushButton#accentTealBtn {
    background-color: #12302d;
    border: 1px solid #1f6b62;
    color: #5eead4;
}

QPushButton#accentTealBtn:hover {
    background-color: #18423d;
    border-color: #2dd4bf;
}

QPushButton#dangerBtn {
    background-color: #29161d;
    border: 1px solid #572838;
    color: #fb7185;
}

QPushButton#dangerBtn:hover {
    background-color: #3d1e29;
    border-color: #88364e;
}

QPushButton#favBtnActive {
    background-color: #382d16;
    border: 1px solid #9e7720;
    color: #fcd34d;
}

/* Trees & Lists */
QTreeWidget, QListWidget {
    background-color: transparent;
    border: none;
    outline: 0;
}

QTreeWidget::item {
    padding: 7px 8px;
    border-radius: 7px;
    margin: 1px 2px;
}

QTreeWidget::item:hover {
    background-color: #1b2131;
}

QTreeWidget::item:selected {
    background-color: #252f59;
    color: #ffffff;
    font-weight: 700;
}

QListWidget::item {
    background-color: #161b28;
    border: 1px solid #22293d;
    border-radius: 9px;
    margin: 3px 2px;
    padding: 0px;
}

QListWidget::item:hover {
    background-color: #1d2334;
    border-color: #384366;
}

QListWidget::item:selected {
    background-color: #212a52;
    border: 1px solid #6366f1;
}

/* Progress & Sliders */
QProgressBar {
    background-color: #161b29;
    border: 1px solid #252d42;
    border-radius: 6px;
    height: 14px;
    text-align: center;
    font-size: 10px;
    font-weight: 700;
    color: #f0f3fb;
}

QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6366f1, stop:1 #2dd4bf);
    border-radius: 5px;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #232a3e;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: #6366f1;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #f8faff;
    border: 2px solid #6366f1;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 7px;
}

QSlider::handle:horizontal:hover {
    background: #ffffff;
    border-color: #818cf8;
}

QCheckBox {
    spacing: 8px;
    color: #e4e9f5;
    padding: 2px 0px;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #353e59;
    background-color: #181d2b;
}

QCheckBox::indicator:hover {
    border-color: #6366f1;
}

QCheckBox::indicator:checked {
    background-color: #6366f1;
    border-color: #818cf8;
}

QSplitter::handle {
    background-color: #0b0e14;
    width: 6px;
}

QSplitter::handle:hover {
    background-color: #2d3654;
}

QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 2px;
}

QScrollBar::handle:vertical {
    background: #293148;
    border-radius: 4px;
    min-height: 28px;
}

QScrollBar::handle:vertical:hover {
    background: #3e496b;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QScrollArea {
    background: transparent;
    border: none;
}

QScrollArea > QWidget > QWidget {
    background: transparent;
}
"""
