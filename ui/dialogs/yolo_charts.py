"""The standard validation's curves, drawn in the window (the "Curves" tab
of ui/dialogs/evaluation_dialog.py) from the numbers that
core/trainer/evaluate.yolo_validation stores in evaluation.json:

* CurveGrid: YOLO's four curves (precision-recall, F1-, precision- and
  recall-confidence) for masks or boxes, one thin line per class and the
  thick "all classes" line, labelled as YOLO labels them. Hover for values.
"""
from __future__ import annotations

import re

import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import (
    QButtonGroup, QGridLayout, QHBoxLayout, QLabel, QToolButton, QToolTip, QVBoxLayout,
    QWidget,
)

from services.logger import get_logger

logger = get_logger(__name__)

ALL_COLOUR = "#4f6bed"           # YOLO draws "all classes" thick and blue
# One colour per class line (thin), distinct in light and dark.
CLASS_COLOURS = ["#1baf7a", "#eb6834", "#a07cff", "#eda100", "#e5484d", "#2bb3c0",
                 "#d45fa6", "#8a9a2b", "#6b8afd", "#b07a4f"]
CURVE_ORDER = ("PR", "F1", "P", "R")


def _muted(widget):
    return widget.palette().color(QPalette.ColorRole.PlaceholderText)


def _segmented(options, parent):
    """A row of checkable buttons where one is on; returns (row, group)."""
    row = QHBoxLayout()
    row.setSpacing(0)
    group = QButtonGroup(parent)
    group.setExclusive(True)
    for n, text in enumerate(options):
        button = QToolButton(objectName="segment")
        button.setText(text)
        button.setCheckable(True)
        button.setChecked(n == 0)
        button.setProperty("pos", "first" if n == 0 else "last" if n == len(options) - 1 else "")
        group.addButton(button, n)
        row.addWidget(button)
    return row, group


class CurvePlot(pg.PlotWidget):
    """One of YOLO's curves: classes thin, "all classes" thick with YOLO's
    label for it in the title (the class colours are in CurveGrid's legend),
    and the values under the mouse in a tooltip."""

    def __init__(self, parent=None):
        pal = (parent or QWidget()).palette()
        super().__init__(parent, background=pal.color(QPalette.ColorRole.Base))
        muted = pal.color(QPalette.ColorRole.PlaceholderText)
        self.setAntialiasing(True)
        self.showGrid(x=True, y=True, alpha=0.13)
        # A little room past 1 so a curve along the top stays visible.
        self.setXRange(-0.01, 1.01, padding=0)
        self.setYRange(-0.01, 1.05, padding=0)
        self.setMouseEnabled(x=False, y=False)
        self.setMenuEnabled(False)
        self.hideButtons()
        ticks = [[(v / 5, f"{v / 5:.1f}") for v in range(6)]]   # 0.0 … 1.0, 1 included
        axis_pen = QColor(muted)
        axis_pen.setAlpha(110)
        for axis in ("left", "bottom"):
            ax = self.getAxis(axis)
            ax.setPen(pg.mkPen(axis_pen))
            ax.setTextPen(pg.mkPen(muted))
            ax.setStyle(tickLength=4)
            ax.setTicks(ticks)
        self.setStyleSheet("border: none;")
        self.title_text = ""
        self.curve = None
        self.marks = {}                 # "best": (x, y) of the best F1, "conf": the line
        self.lines = []                 # (name, x, y) as drawn, for the tooltip
        self.scene().sigMouseMoved.connect(self._hover)
        from ui.dialogs import plot_export
        plot_export.attach(
            self, lambda: f"{self.curve['kind']}_{self.curve['title']}".lower().replace(" ", "_"),
            lambda: plot_export.curve_frame(self.curve),
            lambda: plot_export.curve_figure(self.curve, CLASS_COLOURS, ALL_COLOUR,
                                             self.marks.get("conf"), self.marks.get("best")))

    def set_curve(self, curve, conf=None):
        """Draw `curve`; `conf`: the chosen confidence, a dashed line on the
        confidence curves."""
        self.clear()
        self.lines = []
        self.marks = {}
        self.curve = curve
        muted = _muted(self).name()
        self.title_text = f"{curve['title']}: {curve['all']['label']}"
        self.setTitle(f"<span style='color:{muted}'>{curve['title']}</span>&nbsp;&nbsp;"
                      f"<span style='color:{ALL_COLOUR}'><b>{curve['all']['label']}</b></span>",
                      size="9pt")
        self.setLabel("bottom", curve["x_label"], color=muted)
        self.setLabel("left", curve["y_label"], color=muted)
        x = curve["x"]
        for n, cls in enumerate(curve["classes"]):
            colour = CLASS_COLOURS[n % len(CLASS_COLOURS)]
            self.plot(x, cls["y"], pen=pg.mkPen(colour, width=1.8))
            name = f"{cls['name']} ({cls['value']} mAP50)" if cls["value"] else cls["name"]
            self.lines.append((name, x, cls["y"]))
        ys = curve["all"]["y"]
        # The "all classes" line, the area under it shaded (on PR: its AP).
        shade = QColor(ALL_COLOUR)
        shade.setAlpha(38)
        self.plot(x, ys, pen=pg.mkPen(ALL_COLOUR, width=3.2), fillLevel=0, brush=shade)
        self.lines.append(("all classes", x, ys))
        if curve["key"] == "F1" and ys:
            # The best F1 and its confidence, as YOLO reports it.
            # At the confidence the title gives (the full curve's), else the
            # highest point of the drawn (thinned) curve.
            i = max(range(len(ys)), key=lambda k: ys[k])
            best_x, best_y = x[i], ys[i]
            found = re.search(r"([\d.]+) at ([\d.]+)", curve["all"]["label"])
            if found:
                best_y, best_x = float(found.group(1)), float(found.group(2))
            self._guide(best_x, best_y, f"best F1 {best_y:.2f} at {best_x:.3f}")
            self.marks["best"] = (best_x, best_y)
        if curve["key"] in ("F1", "P", "R") and conf is not None and x:
            line = pg.InfiniteLine(pos=conf, angle=90, pen=pg.mkPen(
                _muted(self), width=1.2, style=Qt.PenStyle.DashLine),
                label=f"chosen {conf:g}", labelOpts={"position": 0.08, "color": _muted(self),
                                                     "anchors": [(0, 0), (0, 0)]})
            self.addItem(line)
            self.marks["conf"] = conf

    def _guide(self, x, y, text):
        """A dot at (x, y) with dashed lines to both axes and a label."""
        pen = pg.mkPen(ALL_COLOUR, width=1, style=Qt.PenStyle.DotLine)
        self.plot([x, x], [0, y], pen=pen)
        self.plot([0, x], [y, y], pen=pen)
        self.plot([x], [y], pen=None, symbol="o", symbolSize=9, symbolBrush=ALL_COLOUR,
                  symbolPen=pg.mkPen(self.backgroundBrush().color(), width=2))
        # Below the point: above it the title would cover it near 1.0.
        label = pg.TextItem(text, color=ALL_COLOUR, anchor=(1.05 if x > 0.5 else -0.05, -0.3))
        label.setPos(x, y)
        self.addItem(label)

    def values_at(self, x_value):
        """[(line name, y)] at `x_value` (nearest point), for the tooltip."""
        out = []
        for name, xs, ys in self.lines:
            if not xs:
                continue
            i = min(range(len(xs)), key=lambda k: abs(xs[k] - x_value))
            out.append((name, ys[i]))
        return out

    def _hover(self, pos):
        if not self.lines or not self.plotItem.vb.sceneBoundingRect().contains(pos):
            return
        point = self.plotItem.vb.mapSceneToView(pos)
        x = min(1.0, max(0.0, point.x()))
        label = self.getAxis("bottom").labelText or "x"
        rows = "".join(f"<tr><td>{name}</td><td align='right'>&nbsp;{y:.3f}</td></tr>"
                       for name, y in self.values_at(x))
        # mapFromScene gives a QPoint (view pixels) already.
        QToolTip.showText(self.mapToGlobal(self.mapFromScene(pos)),
                          f"<b>{label} {x:.3f}</b><table>{rows}</table>", self)


class CurveGrid(QWidget):
    """YOLO's four curves for masks or boxes (in one row when wide, else two
    by two), with a Mask / Box switch above them."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.curves = []
        self.conf = None
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        head = QHBoxLayout()
        title = QLabel("<b>Curves</b>")
        head.addWidget(title)
        self.legend = QLabel("")
        self.legend.setTextFormat(Qt.TextFormat.RichText)
        self.legend.setWordWrap(True)
        head.addWidget(self.legend, 1)
        switch, self.kind_group = _segmented(("Mask", "Box"), self)
        head.addLayout(switch)
        box.addLayout(head)
        self.grid = QGridLayout()
        self.grid.setSpacing(10)
        self.plots = {}
        for key in CURVE_ORDER:
            plot = CurvePlot(self)
            plot.setMinimumSize(260, 250)
            self.plots[key] = plot
        self.columns = 0
        self._arrange(2)
        box.addLayout(self.grid, 1)
        self.kind_group.idClicked.connect(lambda _i: self._draw())

    WIDE = 1180                      # from this width the four curves sit in one row

    def _arrange(self, columns):
        """Put the plots in `columns` columns (4: one row, 2: two by two)."""
        if columns == self.columns:
            return
        for plot in self.plots.values():
            self.grid.removeWidget(plot)
        for n, key in enumerate(CURVE_ORDER):
            self.grid.addWidget(self.plots[key], n // columns, n % columns)
        for c in range(4):
            self.grid.setColumnStretch(c, 1 if c < columns else 0)
        self.columns = columns

    def resizeEvent(self, event):
        super().resizeEvent(event)
        size = event.size()
        # One row when there is width to spare, two by two when it is tall.
        self._arrange(4 if size.width() >= self.WIDE and size.width() >= 3.2 * size.height()
                      else 2)

    def kind(self) -> str:
        return "Box" if self.kind_group.checkedId() == 1 else "Mask"

    def set_kind(self, kind):
        self.kind_group.button(1 if kind == "Box" else 0).setChecked(True)
        self._draw()

    def set_curves(self, curves, conf=None):
        self.curves = curves or []
        self.conf = conf
        names = [c["name"] for c in self.curves[0]["classes"]] if self.curves else []
        chips = [(ALL_COLOUR, "all classes", 4)] + [
            (CLASS_COLOURS[n % len(CLASS_COLOURS)], name, 2) for n, name in enumerate(names)]
        self.legend.setText("&nbsp;&nbsp;&nbsp;".join(
            f"<span style='color:{colour}; font-size:{size + 8}px'>━</span>&nbsp;{name}"
            for colour, name, size in chips))
        self._draw()

    def _draw(self):
        kind = self.kind()
        shown = {c["key"]: c for c in self.curves if c["kind"] == kind}
        for key, plot in self.plots.items():
            if key in shown:
                plot.set_curve(shown[key], self.conf)
            else:
                plot.clear()
                plot.lines = []
                plot.curve = None
        logger.debug("YOLO curves drawn for %s (%d)", kind, len(shown))
