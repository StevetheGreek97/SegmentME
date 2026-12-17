"""
The "Make extra training images" card of Train Custom Model → Augmentation.

AugmentPipelineEditor:
  * left, every Albumentations transform that works on 2-D images
    (core.trainer.augment.catalogue()), grouped and searchable;
  * right, the pipeline: one tile per step, in the order they are applied.
    Drag a transform from the list onto it (or double-click it);
    drag a tile by its grip (⠿) to reorder. Each tile holds the step's
    chance and every one of its arguments (folded away behind the arrow,
    with a line saying what differs from the defaults), with the library's
    own description as tooltip. Values the library refuses turn the tile red
    at once (and training does not start with them).

AugmentPreviewDialog: an annotated image of the project and a few copies
made with the current steps, masks outlined, so the user sees what the
model will be trained on before waiting for a training.
"""
import ast
import re

import numpy as np
from PyQt6.QtCore import QMimeData, QPoint, QPointF, QRect, QSize, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor, QDrag, QFont, QIcon, QImage, QPainter, QPalette, QPen, QPixmap, QPolygonF,
)
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QBoxLayout, QCheckBox, QComboBox, QDialog,
    QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QLayout, QLineEdit, QMessageBox,
    QPushButton, QScrollArea, QSizePolicy, QSpinBox, QToolButton, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from core.trainer import augment
from services.logger import get_logger

logger = get_logger(__name__)

MIME = "application/x-segmentme-augmentation"          # transforms from the library
STEP_MIME = "application/x-segmentme-augmentation-step"  # a tile being moved
NUMBER_WIDTH = 120            # the training window's width for every number box
BIG = 1_000_000               # number boxes without a stated limit

# One colour per group, used for the tile's edge, its number and the list's dots:
# readable on the dark and the light theme.
GROUP_COLORS = {augment.SPATIAL: "#3d9df3", augment.PIXEL: "#b07ce8"}
GROUP_SHORT = {augment.SPATIAL: "Position and shape", augment.PIXEL: "Colour and light"}
DANGER = "#e5484d"
WARNING = "#d58a00"

STYLE = f"""
QFrame#stepTile {{ border: none; border-left: 3px solid {GROUP_COLORS[augment.PIXEL]};
                  border-radius: 10px; background: palette(base); }}
QFrame#stepTile[group="spatial"] {{ border-left-color: {GROUP_COLORS[augment.SPATIAL]}; }}
QFrame#stepTile[bad="true"] {{ border: 1px solid {DANGER}; border-left: 3px solid {DANGER}; }}
QFrame#stepTile QLabel {{ background: transparent; border: none; }}
QFrame#stepTile QLabel#stepBadge {{ color: white; font-weight: 700; border-radius: 11px;
                                   background: {GROUP_COLORS[augment.PIXEL]}; }}
QFrame#stepTile[group="spatial"] QLabel#stepBadge {{ background: {GROUP_COLORS[augment.SPATIAL]}; }}
QFrame#stepTile[bad="true"] QLabel#stepBadge {{ background: {DANGER}; }}
QFrame#stepTile QFrame#tileRule {{ border: none; border-top: 1px solid palette(mid); }}
QFrame#stepTile QToolButton {{ border: none; border-radius: 5px; padding: 0;
                              min-width: 24px; min-height: 24px; background: transparent; }}
QFrame#stepTile QToolButton:hover {{ background: palette(midlight); }}
QFrame#stepTile QToolButton:disabled {{ color: palette(mid); }}
QFrame#stepTile QToolButton#removeStep:hover {{ background: {DANGER}; color: white; }}
QLabel#countPill {{ border-radius: 9px; padding: 1px 9px; background: palette(base);
                    border: none; }}
QLabel#emptyHint {{ border: 2px dashed palette(mid); border-radius: 10px; padding: 18px; }}
QLabel#libraryInfo {{ border: none; border-radius: 10px; padding: 10px;
                     background: palette(base); }}
QTreeWidget#library {{ border: none; border-radius: 10px; padding: 6px; }}
QTreeWidget#library::item {{ padding: 3px 2px; border-radius: 6px; }}
QTreeWidget#library::item:hover {{ background: palette(midlight); }}
QTreeWidget#library::item:selected {{ background: palette(highlight);
                                      color: palette(highlighted-text); }}
"""


def _human(name):
    """An argument's name for the label: border_mode → Border mode."""
    text = name.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def _dot(color, size=10):
    """A small round icon in `color`."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color))
    painter.drawEllipse(1, 1, size - 2, size - 2)
    painter.end()
    return QIcon(pixmap)


class _FlowLayout(QLayout):
    """Widgets left to right, wrapping onto the next line like words."""

    def __init__(self, parent=None, spacing=6):
        super().__init__(parent)
        self._items = []
        self._gap = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, index):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._arrange(QRect(0, 0, width, 0), move=False)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._arrange(rect, move=True)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        return size

    def _arrange(self, rect, move):
        x, y, line = rect.x(), rect.y(), 0
        for item in self._items:
            hint = item.sizeHint()
            if x > rect.x() and x + hint.width() > rect.right() + 1:
                x, y, line = rect.x(), y + line + self._gap, 0
            if move:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self._gap
            line = max(line, hint.height())
        return y + line - rect.y()


def _muted(label):
    label.setForegroundRole(QPalette.ColorRole.PlaceholderText)
    label.setWordWrap(True)
    return label


def _tool(text, tip, slot):
    button = QToolButton()
    button.setText(text)
    button.setToolTip(tip)
    button.setAutoRaise(True)
    button.clicked.connect(slot)
    return button


def _decimals(values):
    """Enough decimals for the default values (1–4)."""
    places = 0
    for v in values:
        text = f"{float(v):g}"
        if "e-" in text:
            places = max(places, int(text.split("e-")[1]))
        elif "." in text:
            places = max(places, len(text.split(".")[1]))
    return max(1, min(4, places + 1 if places else 1))


def _tooltip(transform):
    note = f"<p style='color:{WARNING}'>{transform.note}</p>" if transform.note else ""
    return f"<p style='margin:0'><b>{transform.name}</b></p><p>{transform.doc}</p>{note}"


# --------------------------------------------------------------- library
class _Library(QTreeWidget):
    """The transforms by group; dragging one gives its name (MIME)."""

    def __init__(self):
        super().__init__(objectName="library")
        self.setHeaderHidden(True)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.setRootIsDecorated(True)
        self.setUniformRowHeights(True)
        self.setIndentation(14)
        self.setIconSize(QSize(10, 10))
        self.setMouseTracking(True)              # hover highlight
        self.groups = {}
        bold = QFont(self.font())
        bold.setBold(True)
        for group in augment.GROUPS:
            top = QTreeWidgetItem([group])
            top.setFlags(Qt.ItemFlag.ItemIsEnabled)
            top.setFont(0, bold)
            top.setForeground(0, QColor(GROUP_COLORS[group]))
            top.setToolTip(0, group)
            self.addTopLevelItem(top)
            self.groups[group] = top
        for transform in augment.catalogue().values():
            item = QTreeWidgetItem([transform.name + (" (slow)" if transform.note else "")])
            item.setData(0, Qt.ItemDataRole.UserRole, transform.name)
            item.setToolTip(0, _tooltip(transform))
            item.setIcon(0, _dot(GROUP_COLORS[transform.group]))
            if transform.note:
                item.setForeground(0, QColor(WARNING))
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                          | Qt.ItemFlag.ItemIsDragEnabled)
            self.groups[transform.group].addChild(item)
        self._count_groups()
        self.expandAll()

    def _count_groups(self):
        """Each group's heading says how many of its transforms are shown."""
        for group, top in self.groups.items():
            shown = sum(not top.child(i).isHidden() for i in range(top.childCount()))
            top.setText(0, f"{GROUP_SHORT[group]}  ({shown})")

    def mimeData(self, items):
        names = [i.data(0, Qt.ItemDataRole.UserRole) for i in items
                 if i.data(0, Qt.ItemDataRole.UserRole)]
        data = QMimeData()
        data.setData(MIME, "\n".join(names).encode("utf-8"))
        data.setText(", ".join(names))
        return data

    def mimeTypes(self):
        return [MIME]

    def filter(self, text):
        """Show the transforms whose name or description contains every word."""
        words = text.lower().split()
        shown = 0
        for top in self.groups.values():
            visible = 0
            for i in range(top.childCount()):
                item = top.child(i)
                name = item.data(0, Qt.ItemDataRole.UserRole)
                transform = augment.catalogue()[name]
                haystack = f"{name} {transform.doc}".lower()
                match = all(w in haystack for w in words)
                item.setHidden(not match)
                visible += match
            top.setHidden(not visible)
            shown += visible
        self._count_groups()
        return shown

    def selected_name(self):
        item = self.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item else None


# ------------------------------------------------------------- arguments
class _ArgEditor:
    """One argument's input box(es): .widget, .value(), .set(value)."""

    def __init__(self, arg, value, on_change):
        self.arg, self.on_change = arg, on_change
        self.error = None
        kind = arg.kind
        if kind == "bool":
            self.box = QCheckBox()
            self.box.setChecked(bool(value))
            self.box.toggled.connect(lambda _v: on_change())
            self.widget = self.box
        elif kind == "choice":
            self.box = QComboBox()
            names = next((n for key, n in augment.FLAG_NAMES.items()
                          if arg.name.endswith(key)), {})
            for choice in arg.choices:
                self.box.addItem(names.get(choice, str(choice)), choice)
            index = self.box.findData(value)
            self.box.setCurrentIndex(max(0, index))
            self.box.currentIndexChanged.connect(lambda _i: on_change())
            self.widget = self.box
        elif kind in ("int", "float"):
            self.box = self._number(kind == "int", value, [arg.default])
            self.widget = self.box
        elif kind in ("range", "intrange"):
            whole = kind == "intrange"
            low, high = (list(value) + [0, 0])[:2] if isinstance(value, list) else (value, value)
            self.boxes = (self._number(whole, low, arg.default),
                          self._number(whole, high, arg.default))
            self.widget = QWidget()
            row = QHBoxLayout(self.widget)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            row.addWidget(self.boxes[0])
            row.addWidget(QLabel("to"))
            row.addWidget(self.boxes[1])
            row.addStretch(1)
        else:                                   # anything else: a Python value
            self.box = QLineEdit(repr(augment._python(value)))
            self.box.setPlaceholderText("a value, e.g. 0, (0, 255), None, 'random'")
            self.box.editingFinished.connect(on_change)
            self.widget = self.box
        self.widget.setToolTip(arg.help or arg.name)

    def _number(self, whole, value, defaults):
        box = QSpinBox() if whole else QDoubleSpinBox()
        lo = self.arg.lo if self.arg.lo is not None else -BIG
        hi = self.arg.hi if self.arg.hi is not None else BIG
        if whole:
            box.setRange(int(lo), int(hi))
        else:
            box.setDecimals(_decimals(defaults if isinstance(defaults, list) else [defaults]))
            box.setRange(float(lo), float(hi))
            box.setStepType(QDoubleSpinBox.StepType.AdaptiveDecimalStepType)
        try:
            box.setValue(int(value) if whole else float(value))
        except (TypeError, ValueError):
            pass
        box.setKeyboardTracking(False)
        box.setFixedWidth(NUMBER_WIDTH)
        box.valueChanged.connect(lambda _v: self.on_change())
        return box

    def value(self):
        """The value in JSON form; raises ValueError when it cannot be read."""
        kind = self.arg.kind
        if kind == "bool":
            return self.box.isChecked()
        if kind == "choice":
            return self.box.currentData()
        if kind in ("int", "float"):
            return self.box.value()
        if kind in ("range", "intrange"):
            return [b.value() for b in self.boxes]
        text = self.box.text().strip()
        try:
            return augment._json(ast.literal_eval(text))
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"{self.arg.name}: {text!r} is not a value") from exc


# ----------------------------------------------------------------- tiles
class _Handle(QLabel):
    """The grip of a tile: dragging it moves the step."""

    def __init__(self, tile):
        super().__init__("⠿")
        self.tile = tile
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Drag to move this step up or down")
        self._start = None

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._start = event.position().toPoint()

    def mouseMoveEvent(self, event):
        if self._start is None or (event.position().toPoint() - self._start).manhattanLength() \
                < QApplication.startDragDistance():
            return
        self._start = None
        data = QMimeData()
        data.setData(STEP_MIME, str(self.tile.index).encode())
        drag = QDrag(self)
        drag.setMimeData(data)
        drag.setPixmap(self.tile.grab().scaledToWidth(min(320, self.tile.width())))
        drag.exec(Qt.DropAction.MoveAction)

    def mouseReleaseEvent(self, event):
        self._start = None


class StepTile(QFrame):
    """One step: its transform, chance, buttons and every argument."""

    TWO_COLUMNS_FROM = 640       # tile width from which the arguments sit in two columns

    def __init__(self, editor, index, step, expanded=False):
        super().__init__(objectName="stepTile")
        self.editor, self.index = editor, index
        transform = augment.catalogue()[step["op"]]
        self.setProperty("group", "spatial" if transform.group == augment.SPATIAL else "pixel")
        self.setToolTip(_tooltip(transform))
        box = QVBoxLayout(self)
        box.setContentsMargins(8, 8, 10, 10)
        box.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(8)
        # Left column: the fold arrow on top of the grip (⠿).
        self.handle = _Handle(self)
        self.handle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.fold = QToolButton()
        self.fold.setCheckable(True)
        self.fold.setToolTip("Show or hide this step's arguments")
        self.fold.setText("▸")
        # A step without arguments keeps the arrow's room, so every tile's
        # badge, name and chance line up with the others.
        policy = self.fold.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.fold.setSizePolicy(policy)
        self.fold.setVisible(bool(transform.args))
        self.grip_column = QWidget()
        self.grip_column.setFixedWidth(26)
        grip = QVBoxLayout(self.grip_column)
        grip.setContentsMargins(0, 0, 0, 0)
        grip.setSpacing(0)
        grip.addWidget(self.fold, 0, Qt.AlignmentFlag.AlignHCenter)
        grip.addWidget(self.handle, 0, Qt.AlignmentFlag.AlignHCenter)
        head.addWidget(self.grip_column)
        # The step's number in a round badge of its group's colour.
        self.badge = QLabel(str(index + 1), objectName="stepBadge")
        self.badge.setFixedSize(22, 22)
        self.badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.badge.setToolTip(f"Step {index + 1}: applied after the steps above it")
        head.addWidget(self.badge, 0, Qt.AlignmentFlag.AlignTop)
        # Zero-width spaces between the words of the name, so a narrow tile
        # can wrap "RandomBrightnessContrast" instead of cutting it off.
        breakable = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "\u200b", transform.name)
        self.title = QLabel(f"<b>{breakable}</b>"
                            + (f" <span style='color:{WARNING}'>(slow)</span>"
                               if transform.note else ""))
        self.title.setToolTip(_tooltip(transform))
        self.title.setWordWrap(True)             # long names wrap in a narrow window
        self.title.setMinimumWidth(60)
        self.subtitle = QLabel(GROUP_SHORT[transform.group])
        self.subtitle.setStyleSheet(f"color: {GROUP_COLORS[transform.group]}; font-size: 11px;")
        self.subtitle.setToolTip(transform.group)
        names = QVBoxLayout()
        names.setContentsMargins(0, 0, 0, 0)
        names.setSpacing(0)
        names.addWidget(self.title)
        names.addWidget(self.subtitle)
        head.addLayout(names, 1)
        head.addWidget(_muted(QLabel("Chance:")))
        self.chance = QDoubleSpinBox()
        self.chance.setRange(0.0, 1.0)
        self.chance.setDecimals(2)
        self.chance.setSingleStep(0.05)
        self.chance.setFixedWidth(NUMBER_WIDTH)
        self.chance.setKeyboardTracking(False)
        self.chance.setValue(step["p"])
        self.chance.setToolTip("How likely this step changes a copy: 0 = never, 1 = always")
        self.chance.valueChanged.connect(lambda v: editor._chance_changed(self.index, v))
        head.addWidget(self.chance)
        last = len(editor._steps) - 1
        self.up = _tool("▲", "Apply this step earlier", lambda: editor.move(self.index, -1))
        self.up.setEnabled(index > 0)
        self.down = _tool("▼", "Apply this step later", lambda: editor.move(self.index, 1))
        self.down.setEnabled(index < last)
        self.reset = _tool("↺", "Put this step's arguments back to Albumentations' defaults",
                           lambda: editor._reset_args(self.index))
        self.reset.setEnabled(bool(transform.args))
        self.remove = _tool("✕", "Remove this step", lambda: editor.remove(self.index))
        self.remove.setObjectName("removeStep")
        buttons = QHBoxLayout()
        buttons.setSpacing(2)
        for b in (self.up, self.down, self.reset, self.remove):
            buttons.addWidget(b)
        head.addLayout(buttons)
        box.addLayout(head)

        self.arg_editors = {}
        self._pairs = []
        for arg in transform.args:
            value = step["params"].get(arg.name, arg.default)
            arg_editor = _ArgEditor(arg, value, lambda n=arg.name: editor._arg_changed(self.index, n))
            label = QLabel(f"{_human(arg.name)}:")
            label.setToolTip(f"<b>{arg.name}</b><br>{arg.help}" if arg.help else arg.name)
            label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.arg_editors[arg.name] = arg_editor
            self._pairs.append((label, arg_editor.widget))
        # The arguments fold away; folded, one line says what differs from the defaults.
        # Both sit under the name, past the grip and the badge.
        indent = 64
        self.changed_summary = _muted(QLabel())
        self.changed_summary.setContentsMargins(indent, 0, 0, 0)
        box.addWidget(self.changed_summary)
        self.rule = QFrame(objectName="tileRule")
        self.rule.setFixedHeight(1)
        box.addWidget(self.rule)
        self.body = QWidget()
        self.args_grid = QGridLayout(self.body)
        self.args_grid.setContentsMargins(indent - 40, 0, 0, 0)
        self.args_grid.setHorizontalSpacing(10)
        self.args_grid.setVerticalSpacing(8)
        box.addWidget(self.body)
        self._columns = None
        self._place(1)
        self.update_summary(step)
        self.fold.toggled.connect(self._folded)
        self.fold.toggled.connect(lambda on: editor._set_expanded(self.index, on))
        self.set_expanded(expanded and bool(transform.args))

        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet(f"color: {DANGER}")
        box.addWidget(self.error)
        self.show_error(augment.step_error(step))

    def _place(self, columns):
        if columns == self._columns:
            return
        self._columns = columns
        while self.args_grid.count():
            self.args_grid.takeAt(0)
        for i, (label, widget) in enumerate(self._pairs):
            row, col = divmod(i, columns)
            self.args_grid.addWidget(label, row, 2 * col)
            self.args_grid.addWidget(widget, row, 2 * col + 1, Qt.AlignmentFlag.AlignLeft)
        for c in range(4):
            self.args_grid.setColumnStretch(c, 1 if c % 2 and c < 2 * columns else 0)

    def resizeEvent(self, event):
        self._place(2 if event.size().width() >= self.TWO_COLUMNS_FROM else 1)
        super().resizeEvent(event)

    def set_expanded(self, on):
        if self.fold.isChecked() != on:
            self.fold.setChecked(on)             # → _folded
        else:
            self._folded(on)

    def is_expanded(self):
        return self.fold.isChecked()

    def _folded(self, on):
        self.fold.setText("▾" if on else "▸")
        self.body.setVisible(on and bool(self._pairs))
        self.rule.setVisible(on and bool(self._pairs))
        self.changed_summary.setVisible(not on and bool(self._pairs))

    def update_summary(self, step):
        values = ", ".join(f"{k}={augment._value_text(v)}"
                           for k, v in augment.changed_params(step).items())
        count = len(self._pairs)
        self.changed_summary.setText(
            values or f"{count} argument{'s' if count != 1 else ''}, all at their defaults")

    def show_error(self, message):
        self.error.setText(f"Albumentations does not accept these values: {message}"
                           if message else "")
        self.error.setVisible(bool(message))
        self.setProperty("bad", bool(message))
        self.style().unpolish(self)
        self.style().polish(self)


class _TileArea(QWidget):
    """The pipeline: the tiles top to bottom. Takes transforms dropped from
    the library and tiles dragged by their grip."""

    dropped = pyqtSignal(list, int)          # transform names, row to insert at
    moved = pyqtSignal(int, int)             # tile index, row to put it at

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.column = QVBoxLayout(self)
        self.column.setContentsMargins(0, 0, 0, 0)
        self.column.setSpacing(8)
        self.indicator = QFrame()
        self.indicator.setFixedHeight(3)
        self.indicator.setStyleSheet("background: palette(highlight); border: none;")
        self.indicator.hide()
        self.tiles = []

    def set_tiles(self, tiles, empty):
        while self.column.count():
            widget = self.column.takeAt(0).widget()
            if widget is not None and widget is not self.indicator:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
        self.tiles = tiles
        for tile in tiles:
            self.column.addWidget(tile)
        self.column.addWidget(empty)
        self.column.addStretch(1)

    def row_at(self, y):
        """The row a drop at height `y` goes to."""
        for i, tile in enumerate(self.tiles):
            if y < tile.geometry().center().y():
                return i
        return len(self.tiles)

    def _accepts(self, event):
        return event.mimeData().hasFormat(MIME) or event.mimeData().hasFormat(STEP_MIME)

    def dragEnterEvent(self, event):
        if self._accepts(event):
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if not self._accepts(event):
            return
        event.acceptProposedAction()
        row = self.row_at(event.position().toPoint().y())
        self.column.removeWidget(self.indicator)
        self.column.insertWidget(row, self.indicator)
        self.indicator.show()

    def dragLeaveEvent(self, event):
        self._hide_indicator()

    def _hide_indicator(self):
        self.column.removeWidget(self.indicator)
        self.indicator.hide()

    def dropEvent(self, event):
        self._hide_indicator()
        y = event.position().toPoint().y()
        row = self.row_at(y)
        data = event.mimeData()
        if data.hasFormat(STEP_MIME):
            index = int(bytes(data.data(STEP_MIME)).decode())
            event.acceptProposedAction()
            self.moved.emit(index, row)
        elif data.hasFormat(MIME):
            names = [n for n in bytes(data.data(MIME)).decode("utf-8").split("\n") if n]
            event.acceptProposedAction()
            self.dropped.emit(names, row)


class AugmentPipelineEditor(QWidget):
    """Library beside the pipeline of tiles; steps() / set_steps() as plain dicts."""

    changed = pyqtSignal()
    SIDE_BY_SIDE_FROM = 760          # width from which the library sits left of the tiles

    def __init__(self, parent=None):
        super().__init__(parent)
        self._steps = []
        self._open = set()               # id() of the steps whose arguments are shown
        self.setStyleSheet(STYLE)

        # library
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText(f"Search {len(augment.catalogue())} augmentations…")
        self.library = _Library()
        self.library.setFixedHeight(380)
        self.library.itemDoubleClicked.connect(self._library_double_clicked)
        self.library.currentItemChanged.connect(self._show_summary)
        self.search.textChanged.connect(self._search)
        self.summary = _muted(QLabel("Drag an augmentation onto the pipeline, or "
                                     "double-click it."))
        self.summary.setObjectName("libraryInfo")
        self.summary.setMinimumHeight(self.summary.fontMetrics().lineSpacing() * 3 + 18)
        self.summary.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.library_panel = QWidget()
        left = QVBoxLayout(self.library_panel)
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(6)
        left.addLayout(self._heading("Albumentations", f"{len(augment.catalogue())} available"))
        left.addWidget(self.search)
        left.addWidget(self.library)
        left.addWidget(self.summary)
        left.addStretch(1)
        self.library_panel.setMinimumWidth(240)
        self.library_panel.setMaximumWidth(340)

        # pipeline
        self.tiles_area = _TileArea()
        self.tiles_area.dropped.connect(self._dropped)
        self.tiles_area.moved.connect(self._moved)
        self.empty_hint = QLabel("<p style='font-size:15px'><b>Drag augmentations here</b></p>"
                                 "<p>or double-click one in the list</p>", objectName="emptyHint")
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_hint.setMinimumHeight(140)
        self.empty_hint.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        pipeline_panel = QWidget()
        right = QVBoxLayout(pipeline_panel)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(6)
        heading = self._heading("Pipeline", "runs top to bottom · drag ⠿ to reorder")
        self.count_pill = QLabel(objectName="countPill")
        heading.insertWidget(1, self.count_pill)
        right.addLayout(heading)
        right.addWidget(self.tiles_area, 1)

        self.main = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.main.setSpacing(16)
        self.main.addWidget(self.library_panel)
        self.main.addWidget(pipeline_panel, 1)

        self.buttons = QHBoxLayout()           # the window adds its Preview button here
        self.buttons.addStretch(1)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(10)
        outer.addLayout(self.main)
        outer.addLayout(self.buttons)
        self._refresh()

    @staticmethod
    def _heading(title, note):
        """A panel's bold title with a muted note beside it."""
        row = QHBoxLayout()
        row.setSpacing(8)
        label = QLabel(title)
        label.setStyleSheet("font-weight: 600; font-size: 14px;")
        row.addWidget(label)
        hint = _muted(QLabel(note))
        row.addWidget(hint, 1)
        return row

    # Library left of the tiles when there is room, above them when narrow,
    # so the page never needs a sideways scrollbar.
    def resizeEvent(self, event):
        wide = event.size().width() >= self.SIDE_BY_SIDE_FROM
        direction = QBoxLayout.Direction.LeftToRight if wide else QBoxLayout.Direction.TopToBottom
        if self.main.direction() != direction:
            self.main.setDirection(direction)
            self.library_panel.setMaximumWidth(340 if wide else BIG)
            self.library.setFixedHeight(380 if wide else 240)
        super().resizeEvent(event)

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        widest = max([self.library_panel.minimumSizeHint().width()]
                     + [t.minimumSizeHint().width() for t in self.tiles_area.tiles])
        hint.setWidth(widest)
        return hint

    @property
    def tiles(self):
        return self.tiles_area.tiles

    # -------------------------------------------------------------- model
    def steps(self):
        return [dict(s, params=dict(s["params"])) for s in self._steps]

    def set_steps(self, steps, user=False):
        self._steps = augment.clean_steps(steps)
        if user:
            logger.info("Augmentation pipeline set to: %s", augment.describe(self._steps))
        self._refresh()
        self.changed.emit()

    def errors(self):
        """[(index, step, message)] of the steps the library refuses."""
        found = []
        for i, step in enumerate(self._steps):
            message = augment.step_error(step)
            if message:
                found.append((i, step, message))
        return found

    def add(self, name, row=None):
        row = len(self._steps) if row is None else max(0, min(row, len(self._steps)))
        self._steps.insert(row, augment.new_step(name))
        self._open.add(id(self._steps[row]))            # a new step opens to be set
        logger.info("Augmentation step added: %s at %d", name, row + 1)
        self._refresh()
        self.changed.emit()

    def move(self, index, delta):
        target = index + delta
        if 0 <= index < len(self._steps) and 0 <= target < len(self._steps):
            self._steps[index], self._steps[target] = self._steps[target], self._steps[index]
            self._refresh()
            self.changed.emit()

    def move_to(self, index, row):
        """Tile `index` dropped before row `row` (rows counted before the move)."""
        if not 0 <= index < len(self._steps):
            return
        target = row - 1 if row > index else row
        target = max(0, min(target, len(self._steps) - 1))
        if target == index:
            return
        self._steps.insert(target, self._steps.pop(index))
        logger.info("Augmentation step %d moved to %d", index + 1, target + 1)
        self._refresh()
        self.changed.emit()

    def remove(self, index):
        if 0 <= index < len(self._steps):
            removed = self._steps.pop(index)
            logger.info("Augmentation step removed: %s", removed["op"])
            self._refresh()
            self.changed.emit()

    def _set_expanded(self, index, on):
        if 0 <= index < len(self._steps):
            (self._open.add if on else self._open.discard)(id(self._steps[index]))

    def select(self, index):
        """Bring tile `index` into view, arguments open, and give it the focus."""
        if 0 <= index < len(self.tiles):
            tile = self.tiles[index]
            tile.set_expanded(True)
            scroll = self.parent()
            while scroll is not None and not isinstance(scroll, QScrollArea):
                scroll = scroll.parent()
            if scroll is not None:
                scroll.ensureWidgetVisible(tile)
            tile.chance.setFocus()

    # --------------------------------------------------------------- slots
    def _search(self, text):
        shown = self.library.filter(text)
        if not shown:
            self.summary.setText(f"No augmentation matches “{text}”.")
        elif text:
            self.summary.setText(f"{shown} match{'es' if shown != 1 else ''}.")

    def _show_summary(self, item, _previous=None):
        name = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        if name:
            t = augment.catalogue()[name]
            self.summary.setText(f"<b>{name}</b>: {t.summary} {t.note}".strip())

    def _library_double_clicked(self, item, _column=0):
        name = item.data(0, Qt.ItemDataRole.UserRole)
        if name:
            self.add(name)

    def _dropped(self, names, row):
        for offset, name in enumerate(names):
            if name in augment.catalogue():
                self.add(name, row + offset)

    def _moved(self, index, row):
        self.move_to(index, row)

    def _chance_changed(self, index, value):
        if 0 <= index < len(self._steps):
            self._steps[index]["p"] = round(value, 3)
            self.changed.emit()

    def _arg_changed(self, index, name):
        if not 0 <= index < len(self._steps):
            return
        step, tile = self._steps[index], self.tiles[index]
        try:
            value = tile.arg_editors[name].value()
        except ValueError as exc:
            tile.show_error(str(exc))
            return
        if value == augment.catalogue()[step["op"]].arg(name).default:
            step["params"].pop(name, None)
        else:
            step["params"][name] = value
        tile.show_error(augment.step_error(step))
        tile.update_summary(step)
        self.changed.emit()

    def _reset_args(self, index):
        if 0 <= index < len(self._steps):
            self._steps[index]["params"] = dict(augment.STARTING.get(self._steps[index]["op"], {}))
            self._refresh()
            self.changed.emit()

    # ---------------------------------------------------------------- view
    def _refresh(self):
        self._open &= {id(step) for step in self._steps}
        tiles = [StepTile(self, i, step,
                          expanded=id(step) in self._open or bool(augment.step_error(step)))
                 for i, step in enumerate(self._steps)]
        self.tiles_area.set_tiles(tiles, self.empty_hint)
        self.empty_hint.setVisible(not self._steps)
        count = len(self._steps)
        self.count_pill.setText(f"{count} step{'s' if count != 1 else ''}")
        self.count_pill.setVisible(bool(count))
        self.updateGeometry()


# ------------------------------------------------------------------ preview
PREVIEW_STYLE = f"""
QFrame#previewCard {{ border: none; border-radius: 12px;
                     background: palette(alternate-base); }}
QFrame#previewCard[original="true"] {{ border: 2px solid palette(highlight); }}
QFrame#previewCard QLabel {{ background: transparent; border: none; }}
QLabel#chip {{ border: none; border-radius: 11px; padding: 3px 10px;
              background: palette(alternate-base); }}
QLabel#previewTitle {{ font-weight: 600; font-size: 15px; }}
"""


def _pixmap(rgb, labels, colors, side=640):
    """The image with its masks outlined, at most `side` px."""
    h, w = rgb.shape[:2]
    rgb = np.ascontiguousarray(rgb)
    image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    pixmap = QPixmap.fromImage(image).scaled(
        side, side, Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    sx, sy = pixmap.width(), pixmap.height()
    width = max(2.0, max(sx, sy) / 220)        # about 2 px once shrunk into its card
    for cls, pts in labels:
        color = QColor(colors.get(cls, "#ff3030"))
        fill = QColor(color)
        fill.setAlpha(55)
        painter.setPen(QPen(color, width))
        painter.setBrush(fill)
        painter.drawPolygon(QPolygonF([QPointF(x * sx, y * sy) for x, y in pts]))
    painter.end()
    return pixmap


class _ImageView(QWidget):
    """A picture that grows and shrinks with its card, keeping its shape."""

    def __init__(self):
        super().__init__()
        self._pixmap = QPixmap()
        self.setMinimumSize(180, 140)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def setPixmap(self, pixmap):
        self._pixmap = pixmap
        self.update()

    def pixmap(self):
        return self._pixmap

    def paintEvent(self, event):
        if self._pixmap.isNull():
            return
        shown = self._pixmap.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        target = QRect(QPoint((self.width() - shown.width()) // 2,
                              (self.height() - shown.height()) // 2), shown)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawPixmap(target, self._pixmap)
        painter.end()


class AugmentPreviewDialog(QDialog):
    """An annotated image and COPIES copies made with `steps`.

    samples: [(name, rgb image, [(class id, polygon in pixels)])], already
    shrunk to the training size; colors: {class id: colour}."""

    COPIES = 5

    def __init__(self, samples, steps, colors, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Preview of the Augmented Copies")
        self.setStyleSheet(PREVIEW_STYLE)
        self.samples, self.steps, self.colors = samples, steps, colors
        self.index = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        top = QHBoxLayout()
        self.caption = QLabel(objectName="previewTitle")
        self.caption.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        top.addWidget(self.caption, 1)
        self.position = _muted(QLabel())
        self.position.setWordWrap(False)
        top.addWidget(self.position)
        layout.addLayout(top)

        # The steps as chips, in order.
        chips = QWidget()
        flow = _FlowLayout(chips)
        for n, step in enumerate(steps):
            if n:
                arrow = QLabel("→")
                arrow.setForegroundRole(QPalette.ColorRole.PlaceholderText)
                flow.addWidget(arrow)
            flow.addWidget(self._chip(step))
        layout.addWidget(chips)
        layout.addWidget(_muted(QLabel(
            "Each copy rolls every step's chance again, so the copies differ. Filled "
            "outlines are the masks the model learns from.")))

        self.grid = QGridLayout()
        self.grid.setSpacing(10)
        self.tiles, self.cards = [], []
        for n in range(self.COPIES + 1):
            card = QFrame(objectName="previewCard")
            card.setProperty("original", n == 0)
            inner = QVBoxLayout(card)
            inner.setContentsMargins(8, 6, 8, 8)
            inner.setSpacing(4)
            title = QLabel("<b>Original</b>" if n == 0 else f"<b>Copy {n}</b>")
            inner.addWidget(title)
            tile = _ImageView()
            inner.addWidget(tile, 1)
            self.grid.addWidget(card, n // 3, n % 3)
            self.tiles.append(tile)
            self.cards.append(card)
        layout.addLayout(self.grid, 1)

        buttons = QHBoxLayout()
        self.again_button = QPushButton("↻  Make new copies")
        self.again_button.setToolTip("Roll the chances again for the same image")
        self.again_button.setAutoDefault(False)
        self.again_button.clicked.connect(self.render)
        buttons.addWidget(self.again_button)
        self.next_button = QPushButton("Next image  →")
        self.next_button.setToolTip("Show the copies of another annotated image")
        self.next_button.setAutoDefault(False)
        self.next_button.setEnabled(len(samples) > 1)
        self.next_button.clicked.connect(self.next_image)
        buttons.addWidget(self.next_button)
        buttons.addStretch(1)
        close = QPushButton("Close")
        close.setDefault(True)
        close.clicked.connect(self.accept)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.resize(1000, 760)
        self.render()

    @staticmethod
    def _chip(step):
        transform = augment.catalogue().get(step["op"])
        color = GROUP_COLORS.get(transform.group if transform else None, "#888888")
        params = ", ".join(f"{k} {augment._value_text(v)}"
                           for k, v in augment.changed_params(step).items())
        chip = QLabel(f"<span style='color:{color}'>●</span> {step['op']} "
                      f"<b>{round(step['p'] * 100)}%</b>"
                      + (f" <span style='color:gray'>· {params}</span>" if params else ""),
                      objectName="chip")
        if transform:
            chip.setToolTip(_tooltip(transform))
        return chip

    def next_image(self):
        self.index = (self.index + 1) % len(self.samples)
        self.render()

    def render(self):
        name, rgb, objects = self.samples[self.index]
        h, w = rgb.shape[:2]
        pipeline = augment.build_pipeline(self.steps)
        self.caption.setText(name)
        self.position.setText(f"Image {self.index + 1} of {len(self.samples)}")
        self.tiles[0].setPixmap(_pixmap(
            rgb, [(c, p / np.array([w, h], np.float32)) for c, p in objects], self.colors))
        for tile in self.tiles[1:]:
            image, labels = augment.augment_image(rgb, objects, pipeline)
            tile.setPixmap(_pixmap(image, labels, self.colors))


def show_preview(parent, samples, steps, colors):
    """Open the preview, or explain why there is nothing to show."""
    if not steps:
        QMessageBox.information(parent, "No Steps", "Add at least one step to preview.")
        return None
    if not samples:
        QMessageBox.information(parent, "Nothing to Preview",
                                "Draw some masks first: the preview uses your annotated images.")
        return None
    problem = augment.available()
    if problem:
        QMessageBox.warning(parent, "Albumentations Missing", problem)
        return None
    try:
        dialog = AugmentPreviewDialog(samples, steps, colors, parent)
    except Exception as exc:
        logger.exception("Augmentation preview failed")
        QMessageBox.warning(parent, "Preview Failed", f"Could not make the copies: {exc}")
        return None
    logger.info("Augmentation preview opened (%d images)", len(samples))
    dialog.exec()
    return dialog
