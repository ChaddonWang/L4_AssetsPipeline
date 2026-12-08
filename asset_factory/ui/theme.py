from PySide6.QtCore import QByteArray
from PySide6.QtGui import QColor, QIcon, QPixmap, QPainter
from PySide6.QtSvg import QSvgRenderer

BG = "#1b1d20"
ACCENT = "#e3a05b"

STYLE = """
* { font-family: 'Noto Sans CJK SC', 'Segoe UI', sans-serif; font-size: 12px; }
QMainWindow, QDialog { background: #222427; color: #d6d7d9; }
QWidget { color: #c8cace; }
QWidget#inspectorBody { background: #26292e; }
QWidget#header {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #2d2e30, stop:1 #252629);
    border-top: 1px solid #363638;
    border-bottom: 1px solid #18191b;
}
QWidget#moduleShelf { border-left: 1px solid #41454b; }
QLabel#moduleShelfLabel { color: #9ba3ad; font-size: 11px; }
QPushButton#moduleButton:checked {
    color: #e2bc94; background: #34302b; border-color: #95673e;
}
QPushButton#moduleButton:checked:hover { background: #42372b; }
QListWidget#projectVariables { background: #222830; border: 1px solid #3b4c65; border-radius: 4px; }
QListWidget#projectVariables::item { border-radius: 3px; background: #303c4d; color: #cadcf7; padding: 2px 7px; }
QListWidget#projectVariables::item:selected { background: #455a78; }
QWidget#projectPages { background: #202226; border-bottom: 1px solid #15171a; }
QTabBar#projectTabs { background: transparent; }
QTabBar#projectTabs::tab {
    min-width: 64px; max-width: 220px; padding: 4px 10px;
    background: #24272b; color: #a1a8b1; border: 1px solid #30343a;
    border-bottom: 2px solid transparent; border-top-left-radius: 4px; border-top-right-radius: 4px;
}
QTabBar#projectTabs::tab:hover { background: #2e3238; color: #dfe3e7; }
QTabBar#projectTabs::tab:selected {
    background: #303033; color: #edc599; border-bottom-color: #c4955c;
}
QToolButton#projectTabAction { background: transparent; border-color: transparent; padding: 0; }
QToolButton#projectTabAction:hover, QToolButton#projectTabAction:focus {
    background: #303338; border-color: #494e55;
}
QWidget#runControls { background: #25272b; border-bottom: 1px solid #141619; }
QLabel#brandName { color: #ede9e2; font-family: 'Noto Sans', sans-serif; font-size: 24px; font-weight: 600; }
QLabel#brandDescription { color: #a8a39b; font-size: 11px; font-weight: 400; }
QLabel#eyebrow { color: #777d85; font-size: 10px; letter-spacing: 1px; }
QLabel#panelTitle { color: #c7c9cd; font-size: 11px; font-weight: 600; letter-spacing: 1px; }
QLabel#muted { color: #777d86; }
QLabel#section { color: #9399a2; font-size: 10px; letter-spacing: 1px; padding-top: 10px; }
QLabel#notice { background: #302c26; color: #bfa889; border: 1px solid #484035; border-radius: 4px; padding: 9px; font-size: 11px; }
QLabel#info { color: #89909a; font-size: 11px; }
QLabel#projectCost { color: #efb65e; font-size: 12px; font-weight: 700; }
QPushButton, QToolButton { background: #303338; border: 1px solid #41454b; border-radius: 4px; padding: 6px 11px; color: #bec2c8; }
QPushButton:hover, QToolButton:hover { background: #3a3e44; border-color: #62666b; color: #eceeed; }
QPushButton:pressed { background: #202226; }
QPushButton:disabled, QToolButton:disabled { color: #5d636b; border-color: #30343a; }
QFrame#viewportToolbar { background: #292c30; border: 1px solid #3c4046; border-radius: 6px; }
QFrame#viewportToolbar QPushButton {
    background: transparent; border: 1px solid transparent; border-radius: 4px;
    color: #bac0c8; font-size: 11px; padding: 0 8px;
}
QFrame#viewportToolbar QPushButton:hover { background: #363a40; color: #e3e5e8; }
QFrame#viewportToolbar QPushButton:checked {
    background: #41362b; border-color: #806143; color: #edc599;
}
QFrame#viewportToolbar QPushButton:checked:hover { background: #4a3e31; }
QFrame#viewportToolbar QPushButton:focus { border-color: #987b59; }
QFrame#viewportToolbar QPushButton:disabled { color: #686f78; background: transparent; }
QPushButton#primary { background: #d99a58; color: #231e19; border: 1px solid #efb16e; font-weight: 700; padding: 7px 18px; }
QPushButton#primary:hover { background: #edab67; }
QPushButton#primary:disabled { background: #564533; color: #8c7962; border-color: #67503a; }
QPushButton#flat { background: transparent; border: none; color: #9ca2aa; padding: 5px 7px; }
QPushButton#flat:hover { background: #34373c; color: #e1e3e6; }
QPushButton#categoryButton { text-align: left; background: #25282c; color: #a6adb6; }
QPushButton#categoryButton:checked { background: #36312b; color: #e7bd8e; border-color: #624d37; }
QPushButton#categoryButton:hover { border-color: #8d6d49; }
QMenuBar { background: #202226; color: #9399a2; padding: 2px 10px; }
QMenuBar::item { padding: 3px 12px; }
QMenuBar::item:selected, QMenu::item:selected { background: #3d3d3a; }
QMenu { background: #2b2e33; color: #c7cbd1; border: 1px solid #4d5158; padding: 6px; }
QMenu::item { padding: 7px 22px; }
QMenu::separator { height: 1px; background: #44484d; margin: 4px; }
QSplitter::handle { background: #16181b; }
QSplitter::handle:horizontal { width: 3px; }
QSplitter::handle:vertical { height: 3px; }
QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox { background: #202226; color: #c9cdd3; border: 1px solid #3b3f46; border-radius: 4px; padding: 6px 8px; selection-background-color: #60503c; }
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: #9d794c; }
QComboBox { padding-right: 22px; }
QComboBox QAbstractItemView { background: #2d3036; color: #c9cdd3; selection-background-color: #514638; }
QComboBox::drop-down { border: none; width: 20px; }
QComboBox#networkViewMode { background: #22262c; border: 1px solid #4a525d; }
QComboBox#networkViewMode:hover { border-color: #8e7457; }
QComboBox#apiTemplatePicker { padding: 2px 20px 2px 6px; }
QComboBox#apiTemplatePicker:hover { border-color: #8e7457; }
QComboBox#apiTemplatePicker::down-arrow { image: none; }
QTreeWidget, QListWidget { background: transparent; border: none; outline: none; }
QTreeWidget::item { padding: 8px 5px; border-radius: 3px; }
QTreeWidget#nodeLibrary::item { padding: 4px 5px; }
QTreeWidget::item:selected { background: #39352f; color: #e7bf91; }
QTreeWidget::item:hover { background: #303338; }
QTreeWidget#inspectorValues { background: #202226; alternate-background-color: #272a2f; border: 1px solid #3b3f46; }
QTreeWidget#inspectorValues::item { padding: 3px 5px; border-radius: 0; }
QTreeWidget#inspectorValues QHeaderView::section { background: #30343a; color: #aeb6c1; border: 0; padding: 4px 5px; }
QListWidget::item { padding: 6px; }
QListWidget::item:selected { background: #423b32; color: #e1b581; }
QTabWidget::pane { border: none; border-top: 1px solid #15181b; }
QTabBar { background: #272a2e; }
QTabBar::tab { background: #272a2e; color: #777e88; padding: 8px 15px; border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #d6b28b; border-bottom: 2px solid #c4955c; }
QScrollArea { background: transparent; border: none; }
QScrollBar:vertical { background: #24272b; width: 8px; margin: 0; }
QScrollBar::handle:vertical { background: #4a4f56; border-radius: 3px; min-height: 24px; }
QScrollBar:horizontal { background: #24272b; height: 8px; }
QScrollBar::handle:horizontal { background: #4a4f56; border-radius: 3px; min-width: 24px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QCheckBox { spacing: 8px; }
QCheckBox::indicator { width: 14px; height: 14px; background: #202226; border: 1px solid #565c64; border-radius: 3px; }
QCheckBox::indicator:checked { background: #bc8a52; border: 1px solid #e0ad73; image: none; }
QWidget#nodeParameters QLabel { color: #b3bac4; font-size: 10px; }
QWidget#nodeParameters QLabel:disabled { color: #757e89; }
QWidget#nodeParameters QWidget[aiParameter="planned"] { background: #273d58; border-radius: 3px; }
QWidget#nodeParameters QWidget[aiParameter="applied"] { background: #355986; border-radius: 3px; }
QWidget#nodeParameters QLineEdit, QWidget#nodeParameters QPlainTextEdit,
QWidget#nodeParameters QSpinBox, QWidget#nodeParameters QDoubleSpinBox,
QWidget#nodeParameters QComboBox {
    font-size: 10px; border-radius: 3px; padding: 0 4px;
}
QWidget#nodeParameters QPlainTextEdit { padding: 0; }
QWidget#nodeParameters QComboBox { padding-right: 15px; }
QWidget#nodeParameters QComboBox::drop-down { width: 15px; }
QWidget#nodeParameters QComboBox::down-arrow { image: none; }
QWidget#nodeParameters QWidget[aiParameter="planned"] QAbstractSpinBox,
QWidget#nodeParameters QWidget[aiParameter="planned"] QComboBox {
    background: #22354d; border-color: #465f80;
}
QWidget#nodeParameters QWidget[aiParameter="applied"] QAbstractSpinBox,
QWidget#nodeParameters QWidget[aiParameter="applied"] QComboBox {
    background: #2a476d; border-color: #638ebd;
}
QWidget#nodeParameters QSpinBox:disabled, QWidget#nodeParameters QDoubleSpinBox:disabled,
QWidget#nodeParameters QLineEdit:disabled, QWidget#nodeParameters QPlainTextEdit:disabled,
QWidget#nodeParameters QComboBox:disabled { background: #26292d; color: #777f8a; }
QWidget#nodeParameters QCheckBox::indicator:disabled { border-color: #41464e; }
QWidget#nodeParameters QCheckBox::indicator:checked:disabled { background: #6c543a; }
QWidget#nodeParameters QToolButton {
    font-size: 10px; padding: 0 4px; border-radius: 3px;
}
QToolButton#nodeDisplayButton { background: transparent; border-color: transparent; padding: 0; }
QToolButton#nodeDisplayButton:hover, QToolButton#nodeDisplayButton:focus {
    background: #3a3e44; border-color: #62666b;
}
QProgressBar { background: #24272b; border: none; border-radius: 2px; max-height: 3px; }
QProgressBar::chunk { background: #c89761; }
QStatusBar { background: #22252a; color: #888f99; border-top: 1px solid #15171b; }
QStatusBar::item { border: none; }
QToolTip { background: #34373b; color: #e1e3e5; border: 1px solid #61656b; padding: 6px; }
"""


PATHS = {
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "play": '<path d="m8 5 11 7-11 7Z"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="1"/>',
    "save": '<path d="M5 3h12l4 4v14H3V3Zm3 0v7h8V3M7 21v-8h10v8"/>',
    "folder": '<path d="M3 6h7l2 3h9v11H3ZM3 6V4h7l2 2"/>',
    "settings": '<path d="M4 7h16M4 17h16M8 4v6M16 14v6"/>',
    "fit": '<path d="M9 3H3v6m12-6h6v6M3 15v6h6m12-6v6h-6"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8" cy="8" r="2"/><path d="m3 17 5-5 4 4 4-6 5 7"/>',
    "cube": '<path d="m12 2 10 6v9l-10 5L2 17V8Zm0 0v10m10-4-10 4L2 8m10 4v10"/>',
    "search": '<circle cx="10" cy="10" r="6"/><path d="m15 15 6 6"/>',
    "undo": '<path d="m8 4-5 5 5 5M3 9h11a6 6 0 0 1 0 12"/>',
    "reload": '<path d="M20 7v5h-5M4 17v-5h5M6 7a7 7 0 0 1 11-1l3 3M4 15l3 3a7 7 0 0 0 11-1"/>',
    "trash": '<path d="M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7"/>',
    "pin": '<path d="m16.5 3.5 4 4-3.8 1.7-1.9 4.5.4 2.7-1.5 1.5-7.6-7.6 1.5-1.5 2.7.4 4.5-1.9ZM10 14l-6 6"/>',
    "wireframe": '<path d="M12 3 2.8 19h18.4ZM12 3v10.7m-9.2 5.3 9.2-5.3 9.2 5.3"/>',
    "perspective": '<path d="M3 5h8v14H3ZM16 8h5v8h-5ZM11 5l5 3m-5 11 5-3"/>',
}


def application_stylesheet():
    return STYLE + "QDockWidget{color:#89929e;font-size:10px;} QDockWidget::title{background:#292c31;padding:8px 12px;} QToolBar{border:0;spacing:0;padding:0;}"


def icon(name, color="#aab0b8", size=20):
    return _svg_icon(PATHS.get(name, PATHS["cube"]), color, size)


def parameter_rows_icon(filled_rows):
    color = "#c7d0dc"
    rows = []
    for index, y in enumerate((2, 9.75, 17.5)):
        fill = color if index < filled_rows else "none"
        rows.append(f'<rect x="2" y="{y}" width="20" height="4.5" rx="1" fill="{fill}"/>')
    return _svg_icon("".join(rows), color, 18)


def _svg_icon(paths, color, size):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">{paths}</svg>'
    pix = QPixmap(size, size)
    pix.fill(QColor("transparent"))
    painter = QPainter(pix)
    QSvgRenderer(QByteArray(svg.encode())).render(painter)
    painter.end()
    return QIcon(pix)
