"""
The app's look: "soft cards", in a light and a dark version that follow
the computer's own setting (Windows, macOS and Linux), also when it is
switched while the app is open.

apply(app) is called once in main.py, right after QApplication is made:
  * the Fusion style, so every system draws the same widgets;
  * the palette for the system's mode: the window, raised cards a step
    apart from it, input boxes, one blue accent;
  * one app-wide style sheet: rounded corners, no hard outlines, pill tabs,
    thin scrollbars, rounded menus and tooltips, an accent default button.

Windows keep their own small style sheets for their special parts; they
use palette(...) colours, so they follow the mode. colours() gives the
current set for code that needs the values themselves. The chevrons and
the check mark are drawn here into small PNGs (plus @2x for sharp
screens), one set per mode: no SVG plugin needed in the packaged app.

SEGMENTME_THEME=light or =dark overrides the system (for screenshots and
for systems that do not say which they use).
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PyQt6.QtCore import QObject, QPointF, QStandardPaths, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPalette, QPen, QPixmap
from PyQt6.QtWidgets import QApplication, QStyleFactory

from services.logger import get_logger

logger = get_logger(__name__)

DARK, LIGHT = "dark", "light"
RADIUS = 8

# ------------------------------------------------------------------ colours
COLOURS = {
    DARK: {
        "window": "#0f1012",      # behind everything
        "card": "#18191d",        # raised panels (palette AlternateBase)
        "field": "#1f2025",       # input boxes, lists, tables (palette Base)
        "field_hover": "#23242a",
        "row_alt": "#1b1c21",     # every other table row
        "button": "#25262c",
        "hover": "#2d2f36",       # palette Midlight
        "line": "#2a2c33",        # dividers and quiet borders (palette Mid)
        "box_edge": "#3a3c44",    # check box outline
        "pressed": "#08090a",     # palette Dark
        "light": "#3a3c44",
        "text": "#e7e8ec",
        "muted": "#8a8d98",       # hints and captions (palette PlaceholderText)
        "disabled": "#555862",
        "accent": "#6c8cff",
        "accent_hover": "#8199ff",
        "accent_2": "#a07cff",    # the gradient's violet end
        "accent_2_hover": "#b393ff",
        "accent_soft": "rgba(108, 140, 255, 0.22)",
        "link": "#8199ff",
        "popup": "#23252b",       # menus, tooltips, drop-down lists
        "scroll": "rgba(255, 255, 255, 0.14)",
        "scroll_hover": "rgba(255, 255, 255, 0.26)",
    },
    LIGHT: {
        "window": "#eef0f3",
        "card": "#ffffff",
        "field": "#f5f6f8",
        "field_hover": "#eef0f4",
        "row_alt": "#f7f8fa",
        "button": "#ffffff",
        "hover": "#e9ebf0",
        "line": "#dde0e6",
        "box_edge": "#b9bdc7",
        "pressed": "#d5d9e0",
        "light": "#ffffff",
        "text": "#1b1d22",
        "muted": "#62666f",
        "disabled": "#a6aab3",
        "accent": "#4566f0",
        "accent_hover": "#5a78f5",
        "accent_2": "#7b55f0",
        "accent_2_hover": "#8c6af5",
        "accent_soft": "rgba(69, 102, 240, 0.14)",
        "link": "#3354e0",
        "popup": "#ffffff",
        "scroll": "rgba(0, 0, 0, 0.18)",
        "scroll_hover": "rgba(0, 0, 0, 0.32)",
    },
}

_mode = DARK


class _Notifier(QObject):
    changed = pyqtSignal(str)       # the new mode, after the app was restyled


notifier = None                     # made by apply(); windows built from colours listen to it


def gradient(which=None, hover=False, angle="horizontal") -> str:
    """The accent as a blue → violet style-sheet gradient."""
    c = colours(which)
    a, b = ((c["accent_hover"], c["accent_2_hover"]) if hover else (c["accent"], c["accent_2"]))
    end = "x2:1, y2:0" if angle == "horizontal" else "x2:1, y2:1"
    return f"qlineargradient(x1:0, y1:0, {end}, stop:0 {a}, stop:1 {b})"
_system_palette = None        # the system's own palette, before the theme replaced it
_watching = False


def mode() -> str:
    """The mode in use: DARK or LIGHT."""
    return _mode


def colours(which=None) -> dict:
    """The colour set of `which` mode (default: the one in use)."""
    return COLOURS[which or _mode]


def is_dark() -> bool:
    return _mode == DARK


# ---------------------------------------------------------- system's mode
def _linux_desktop_mode():
    """GNOME and friends keep it in gsettings; None when it cannot be read."""
    gtk = os.environ.get("GTK_THEME", "").lower()
    if gtk:
        return DARK if "dark" in gtk else LIGHT
    gsettings = shutil.which("gsettings")
    if not gsettings:
        return None
    for key in ("color-scheme", "gtk-theme"):
        try:
            out = subprocess.run([gsettings, "get", "org.gnome.desktop.interface", key],
                                 capture_output=True, text=True, timeout=2).stdout.lower()
        except (OSError, subprocess.SubprocessError):
            return None
        if "dark" in out:
            return DARK
        if key == "color-scheme" and ("light" in out or "default" in out):
            return LIGHT
    return None


def system_mode(app) -> str:
    """Light or dark, as the computer is set."""
    forced = os.environ.get("SEGMENTME_THEME", "").strip().lower()
    if forced in COLOURS:
        return forced
    scheme = app.styleHints().colorScheme()
    if scheme == Qt.ColorScheme.Dark:
        return DARK
    if scheme == Qt.ColorScheme.Light:
        return LIGHT
    if sys.platform.startswith("linux"):
        found = _linux_desktop_mode()
        if found:
            return found
    pal = _system_palette or app.palette()
    return DARK if pal.color(QPalette.ColorRole.Window).lightness() < 128 else LIGHT


# ----------------------------------------------------------------- palette
def palette(which=None) -> QPalette:
    c = colours(which)
    pal = QPalette()
    roles = {
        QPalette.ColorRole.Window: c["window"],
        QPalette.ColorRole.WindowText: c["text"],
        QPalette.ColorRole.Base: c["field"],
        QPalette.ColorRole.AlternateBase: c["card"],
        QPalette.ColorRole.Button: c["button"],
        QPalette.ColorRole.ButtonText: c["text"],
        QPalette.ColorRole.Text: c["text"],
        QPalette.ColorRole.BrightText: "#ffffff",
        QPalette.ColorRole.Light: c["light"],
        QPalette.ColorRole.Midlight: c["hover"],
        QPalette.ColorRole.Mid: c["line"],
        QPalette.ColorRole.Dark: c["pressed"],
        QPalette.ColorRole.Shadow: "#000000",
        QPalette.ColorRole.Highlight: c["accent"],
        QPalette.ColorRole.HighlightedText: "#ffffff",
        QPalette.ColorRole.Link: c["link"],
        QPalette.ColorRole.LinkVisited: "#8a63e8",
        QPalette.ColorRole.ToolTipBase: c["popup"],
        QPalette.ColorRole.ToolTipText: c["text"],
        QPalette.ColorRole.PlaceholderText: c["muted"],
    }
    for role, colour in roles.items():
        pal.setColor(role, QColor(colour))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text,
                 QPalette.ColorRole.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor(c["disabled"]))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor(c["line"]))
    return pal


# ------------------------------------------------------------------- icons
def _icon_dir(which) -> Path:
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericCacheLocation)
    folder = Path(base or tempfile.gettempdir()) / "segmentme" / "theme" / which
    try:
        folder.mkdir(parents=True, exist_ok=True)
        return folder
    except OSError:
        return Path(tempfile.mkdtemp(prefix=f"segmentme-theme-{which}-"))


def _draw(path: Path, size: int, paint):
    """Write `path` at `size` px and its @2x twin (Qt picks it on sharp screens)."""
    for scale, name in ((1, path.name), (2, path.stem + "@2x" + path.suffix)):
        pixmap = QPixmap(size * scale, size * scale)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(scale, scale)
        paint(painter, size)
        painter.end()
        if not pixmap.save(str(path.with_name(name)), "PNG"):
            raise OSError(f"could not write {path.with_name(name)}")


def _chevron(points, colour):
    def paint(painter, size):
        pen = QPen(QColor(colour), 1.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        path = QPainterPath(QPointF(*points[0]) * (size / 10))
        for p in points[1:]:
            path.lineTo(QPointF(*p) * (size / 10))
        painter.drawPath(path)
    return paint


def _check(painter, size):
    pen = QPen(QColor("#ffffff"), 2.0)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    k = size / 12
    path = QPainterPath(QPointF(2.5, 6.5) * k)
    path.lineTo(QPointF(5, 9) * k)
    path.lineTo(QPointF(9.5, 3.5) * k)
    painter.drawPath(path)


def _dot(painter, size):
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#ffffff"))
    painter.drawEllipse(QPointF(size / 2, size / 2), size / 5, size / 5)


ICON_NAMES = ("down", "up", "down_off", "up_off", "check", "dot")


def make_icons(folder: Path, which=None) -> dict:
    """The theme's little pictures for `which` mode, as {name: path with / separators}."""
    c = colours(which)
    down, up = [(2, 3.5), (5, 6.5), (8, 3.5)], [(2, 6.5), (5, 3.5), (8, 6.5)]
    icons = {
        "down": (10, _chevron(down, c["muted"])),
        "up": (10, _chevron(up, c["muted"])),
        "down_off": (10, _chevron(down, c["disabled"])),
        "up_off": (10, _chevron(up, c["disabled"])),
        "check": (12, _check),
        "dot": (12, _dot),
    }
    paths = {}
    for name, (size, paint) in icons.items():
        path = folder / f"{name}.png"
        _draw(path, size, paint)
        paths[name] = path.as_posix()
    return paths


# -------------------------------------------------------------- style sheet
def style_sheet(icons: dict, which=None) -> str:
    c = colours(which)
    return f"""
QToolTip {{ background: {c['popup']}; color: {c['text']}; border: 1px solid {c['line']};
           border-radius: {RADIUS}px; padding: 6px 8px; }}

/* buttons */
QPushButton {{ background: {c['button']}; color: {c['text']}; border: 1px solid {c['line']};
              border-radius: {RADIUS}px; padding: 6px 14px; min-height: 18px; }}
QPushButton:hover {{ background: {c['hover']}; }}
QPushButton:pressed {{ background: {c['pressed']}; }}
QPushButton:checked {{ background: {c['accent_soft']}; border-color: {c['accent']}; }}
QPushButton:default, QPushButton[variant="primary"] {{ background: {gradient(which)};
    border: none; color: #ffffff; font-weight: 600; padding: 7px 16px; }}
QPushButton:default:hover, QPushButton[variant="primary"]:hover {{
    background: {gradient(which, hover=True)}; }}
QPushButton:disabled {{ background: {c['card']}; color: {c['disabled']}; border-color: {c['line']}; }}
QPushButton::menu-indicator {{ image: url({icons['down']}); subcontrol-position: right center;
                              right: 8px; }}
QToolButton {{ border-radius: 6px; padding: 3px; }}
QToolButton:hover {{ background: {c['hover']}; }}

/* input boxes */
QLineEdit, QAbstractSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {c['field']}; color: {c['text']}; border: 1px solid {c['line']};
    border-radius: {RADIUS}px; padding: 4px 8px; min-height: 18px;
    selection-background-color: {c['accent']}; selection-color: #ffffff; }}
QLineEdit:hover, QAbstractSpinBox:hover, QComboBox:hover {{ border-color: {c['box_edge']};
    background: {c['field_hover']}; }}
QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus,
QTextEdit:focus {{ border: 1px solid {c['accent']}; }}
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled {{ color: {c['disabled']};
    background: {c['card']}; }}
QTextBrowser {{ padding: 8px; }}
QAbstractSpinBox {{ padding-right: 20px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{
    subcontrol-origin: border; width: 20px; border: none; background: transparent; }}
QAbstractSpinBox::up-button {{ subcontrol-position: top right;
                              border-top-right-radius: {RADIUS}px; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right;
                                border-bottom-right-radius: {RADIUS}px; }}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{
    background: {c['hover']}; }}
QAbstractSpinBox::up-arrow {{ image: url({icons['up']}); width: 10px; height: 10px; }}
QAbstractSpinBox::down-arrow {{ image: url({icons['down']}); width: 10px; height: 10px; }}
QAbstractSpinBox::up-arrow:disabled, QAbstractSpinBox::up-arrow:off {{
    image: url({icons['up_off']}); }}
QAbstractSpinBox::down-arrow:disabled, QAbstractSpinBox::down-arrow:off {{
    image: url({icons['down_off']}); }}
QComboBox {{ padding-right: 26px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right;
                       width: 24px; border: none; }}
QComboBox::down-arrow {{ image: url({icons['down']}); width: 10px; height: 10px; }}
QComboBox QAbstractItemView {{ background: {c['popup']}; border: 1px solid {c['line']};
    border-radius: {RADIUS}px; padding: 4px; outline: 0;
    selection-background-color: {c['accent_soft']}; selection-color: {c['text']}; }}

/* check boxes and radio buttons */
QCheckBox, QRadioButton {{ spacing: 8px; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 16px; height: 16px;
    background: {c['field']}; border: 1px solid {c['box_edge']}; }}
QCheckBox::indicator {{ border-radius: 5px; }}
QRadioButton::indicator {{ border-radius: 9px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {c['accent']}; }}
QCheckBox::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']};
                               image: url({icons['check']}); }}
QRadioButton::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']};
                                  image: url({icons['dot']}); }}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{
    background: {c['card']}; border-color: {c['line']}; }}

/* tabs: pills */
QTabWidget::pane {{ border: none; }}
QTabBar {{ qproperty-drawBase: 0; }}
QTabBar::tab {{ background: transparent; color: {c['muted']}; padding: 7px 16px;
               margin: 0 4px 6px 0; border-radius: {RADIUS}px; }}
QTabBar::tab:selected {{ background: {c['button']}; color: {c['text']}; font-weight: 600; }}
QTabBar::tab:hover:!selected {{ background: {c['card']}; color: {c['text']}; }}

/* lists, trees, tables */
QListView, QTreeView, QTableView {{ background: {c['field']};
    alternate-background-color: {c['row_alt']}; border: 1px solid {c['line']};
    border-radius: {RADIUS}px; outline: 0; gridline-color: {c['line']};
    selection-background-color: {c['accent_soft']}; selection-color: {c['text']}; }}
QHeaderView {{ background: transparent; border: none; }}
QHeaderView::section {{ background: {c['card']}; color: {c['muted']}; border: none;
    border-bottom: 1px solid {c['line']}; padding: 6px 8px; font-weight: 600; }}
QTableCornerButton::section {{ background: {c['card']}; border: none; }}

/* scroll bars: thin, no arrows */
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {c['scroll']}; border-radius: 3px; }}
QScrollBar::handle:hover {{ background: {c['scroll_hover']}; }}
QScrollBar::handle:vertical {{ min-height: 32px; }}
QScrollBar::handle:horizontal {{ min-width: 32px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; border: none; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
QAbstractScrollArea::corner {{ background: transparent; }}

/* menus */
QMenuBar {{ background: {c['window']}; padding: 3px 6px; }}
QMenuBar::item {{ background: transparent; padding: 5px 10px; border-radius: 6px; }}
QMenuBar::item:selected, QMenuBar::item:pressed {{ background: {c['hover']}; }}
QMenu {{ background: {c['popup']}; border: 1px solid {c['line']}; border-radius: 10px;
        padding: 6px; }}
QMenu::item {{ padding: 6px 24px 6px 12px; border-radius: 6px; }}
QMenu::item:selected {{ background: {c['accent_soft']}; color: {c['text']}; }}
QMenu::item:disabled {{ color: {c['disabled']}; }}
QMenu::separator {{ height: 1px; background: {c['line']}; margin: 5px 8px; }}

/* progress, sliders */
QProgressBar {{ background: {c['field']}; border: none; border-radius: 6px;
               text-align: center; min-height: 12px; color: {c['text']}; }}
QProgressBar::chunk {{ background: {gradient(which)}; border-radius: 6px; }}
QSlider::groove:horizontal {{ height: 4px; background: {c['line']}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {gradient(which)}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: #ffffff; border: 1px solid {c['box_edge']};
    width: 14px; height: 14px; margin: -6px 0; border-radius: 8px; }}
QSlider::groove:vertical {{ width: 4px; background: {c['line']}; border-radius: 2px; }}
QSlider::add-page:vertical {{ background: {c['accent']}; border-radius: 2px; }}
QSlider::handle:vertical {{ background: #ffffff; border: 1px solid {c['box_edge']};
    width: 14px; height: 14px; margin: 0 -6px; border-radius: 8px; }}

/* group boxes as cards */
QGroupBox {{ background: {c['card']}; border: none; border-radius: 12px; margin-top: 22px;
            padding: 14px 12px 12px 12px; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 4px;
                   padding: 0 4px; font-weight: 600; }}

/* docks, splitters, status bar */
QDockWidget::title {{ background: {c['window']}; padding: 6px 8px; }}
QSplitter::handle {{ background: {c['line']}; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QSplitter::handle:vertical {{ height: 1px; }}
QStatusBar {{ color: {c['muted']}; }}
QStatusBar::item {{ border: none; }}
"""


# ------------------------------------------------------------------- apply
def apply(app: QApplication, which=None) -> bool:
    """Give `app` the SegmentME look in `which` mode (default: the system's).
    False when only the colours could be set."""
    global _mode, _system_palette, _watching, notifier
    if notifier is None:
        notifier = _Notifier()
    if _system_palette is None:
        _system_palette = QPalette(app.palette())
    _mode = which or system_mode(app)
    fusion = QStyleFactory.create("Fusion")
    if fusion is not None:
        app.setStyle(fusion)
    app.setPalette(palette())
    if not _watching:
        # The user switches the system between light and dark: follow it.
        app.styleHints().colorSchemeChanged.connect(lambda _scheme: _follow(app))
        _watching = True
    try:
        icons = make_icons(_icon_dir(_mode))
    except Exception:
        logger.exception("Theme: the small pictures could not be drawn; colours only")
        app.setStyleSheet("")
        return False
    app.setStyleSheet(style_sheet(icons))
    notifier.changed.emit(_mode)
    logger.info("Theme applied: %s (Fusion; system scheme %s)", _mode,
                app.styleHints().colorScheme().name)
    return True


def _follow(app):
    new = system_mode(app)
    if new != _mode:
        logger.info("System switched to %s mode", new)
        apply(app, new)
