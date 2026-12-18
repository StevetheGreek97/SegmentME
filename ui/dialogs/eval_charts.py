"""Charts of the Test Trained Model window (ui/dialogs/evaluation_dialog.py)
drawn from its own matching at the chosen thresholds:

* class_counts(result): TP / FP / FN / wrong class / extra per class, from the
  stored confusion counts.
* MetricBars: precision, recall, F1, mask mAP50 and mAP50-95 per class as
  grouped bars (the "Metrics" tab). Hover a bar for its value.
* ErrorBreakdown: per class, one bar of what happened to its annotated
  objects (TP, wrong class, FN) followed by its extra predictions (FP with
  background) -- the "Confusion" tab, beside the matrix.
"""
from __future__ import annotations

import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPalette
from PyQt6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QScrollArea, QSizePolicy, QToolTip, QVBoxLayout, QWidget,
)

from services.logger import get_logger

logger = get_logger(__name__)

# Metric -> colour, in the order of the bars.
METRIC_COLOURS = {"Precision": "#4f6bed", "Recall": "#2bb3c0", "F1": "#a07cff",
                  "Mask mAP50": "#eb6834", "Mask mAP50-95": "#eda100"}
# Parts of an ErrorBreakdown bar.
PARTS = (("tp", "TP", "#1baf7a"), ("wrong", "wrong class", "#eb6834"),
         ("fn", "FN (missed)", "#eda100"), ("extra", "FP (background)", "#e5484d"))


def class_counts(result) -> dict:
    """{class name: {"tp", "wrong", "fn", "extra", "fp", "objects"}} at the
    chosen thresholds. FN here is only "not found"; an object found with the
    wrong class is "wrong" (it is also an FN of its class in the table)."""
    pairs = {(c["true"], c["said"]): c["count"] for c in result.get("confusion") or []}
    out = {}
    for row in result["classes"]:
        name = row["name"]
        tp = pairs.get((name, name), 0)
        wrong = sum(n for (t, s), n in pairs.items()
                    if t == name and s not in (name, "missed"))
        out[name] = {"tp": tp, "wrong": wrong, "fn": pairs.get((name, "missed"), 0),
                     "extra": pairs.get(("nothing", name), 0),
                     "fp": max(0, (row.get("predicted") or 0) - tp),
                     "objects": row["objects"]}
    return out


def _legend(items) -> str:
    return "&nbsp;&nbsp;&nbsp;".join(
        f"<span style='color:{colour}; font-size:15px'>■</span>&nbsp;{name}"
        for name, colour in items)


class MetricBars(QWidget):
    """Grouped bars: one group per class (and "all"), one bar per metric."""

    def __init__(self, parent=None):
        super().__init__(parent)
        pal = self.palette()
        muted = pal.color(QPalette.ColorRole.PlaceholderText)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(6)
        head = QHBoxLayout()
        head.addWidget(QLabel("<b>Per-class metrics</b>"))
        self.legend = QLabel(_legend(METRIC_COLOURS.items()))
        self.legend.setTextFormat(Qt.TextFormat.RichText)
        head.addWidget(self.legend, 1, Qt.AlignmentFlag.AlignRight)
        box.addLayout(head)
        self.plot = pg.PlotWidget(background=pal.color(QPalette.ColorRole.Base))
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.plot.showGrid(x=False, y=True, alpha=0.12)
        self.plot.setYRange(0, 1.08, padding=0)
        axis_pen = QColor(muted)
        axis_pen.setAlpha(110)
        for name in ("left", "bottom"):
            ax = self.plot.getAxis(name)
            ax.setPen(pg.mkPen(axis_pen))
            ax.setTextPen(pg.mkPen(muted))
        self.plot.getAxis("left").setTicks([[(v / 5, f"{v / 5:.1f}") for v in range(6)]])
        self.plot.setMinimumHeight(220)
        # Many classes: each keeps GROUP_WIDTH pixels and the chart scrolls sideways.
        self.scroll = QScrollArea()
        self.scroll.setWidget(self.plot)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        box.addWidget(self.scroll, 1)
        self.bars = []                    # (x0, x1, top, text) for the tooltip
        self.groups = []
        self.rows = []
        self.plot.scene().sigMouseMoved.connect(self._hover)
        from ui.dialogs import plot_export
        plot_export.attach(self.plot, "metrics_per_class",
                           lambda: plot_export.bars_frame(self.rows, list(METRIC_COLOURS)),
                           lambda: plot_export.bars_figure(self.rows, METRIC_COLOURS))

    GROUP_WIDTH = 120             # pixels per class when they do not all fit
    LABELS_UP_TO = 6              # values printed on the bars up to this many classes
    NAME_CHARS = 14               # longer class names are shortened under the axis

    def set_rows(self, rows):
        """rows: [(group name, {metric: value or None})]."""
        self.plot.clear()
        self.rows = list(rows)
        self.bars, self.groups = [], [name for name, _v in rows]
        n = len(METRIC_COLOURS)
        width = 0.8 / n
        for m, (metric, colour) in enumerate(METRIC_COLOURS.items()):
            xs, heights = [], []
            for g, (name, values) in enumerate(rows):
                value = values.get(metric)
                if value is None:
                    continue
                x = g - 0.4 + width * (m + 0.5)
                xs.append(x)
                heights.append(value)
                self.bars.append((x - width / 2, x + width / 2, value,
                                  f"{name} · {metric}: {value:.3f}"))
            if xs:
                fill = QColor(colour)
                fill.setAlpha(215)
                self.plot.addItem(pg.BarGraphItem(x=xs, height=heights, width=width * 0.86,
                                                  brush=fill, pen=pg.mkPen(None)))
                if len(rows) <= self.LABELS_UP_TO:     # values on top while there is room
                    for x, h in zip(xs, heights):
                        label = pg.TextItem(f"{h:.2f}", anchor=(0.5, 1.0),
                                            color=self.palette().color(
                                                QPalette.ColorRole.PlaceholderText))
                        label.setFont(QFont(self.font().family(), 7))
                        label.setPos(x, h + 0.005)
                        self.plot.addItem(label)
        self.plot.getAxis("bottom").setTicks([[
            (g, name if len(name) <= self.NAME_CHARS else name[:self.NAME_CHARS - 1] + "…")
            for g, name in enumerate(self.groups)]])
        self.plot.setMinimumWidth(60 + self.GROUP_WIDTH * len(rows)
                                  if len(rows) > self.LABELS_UP_TO else 0)
        self.plot.setXRange(-0.6, max(len(rows), 1) - 0.4, padding=0)
        logger.debug("Metric bars drawn for %d groups", len(rows))

    def bar_at(self, x, y):
        """The tooltip text of the bar under (x, y) in data units, or None."""
        for x0, x1, top, text in self.bars:
            if x0 <= x <= x1 and 0 <= y <= max(top, 0.03):
                return text
        return None

    def _hover(self, pos):
        vb = self.plot.plotItem.vb
        if not vb.sceneBoundingRect().contains(pos):
            return
        point = vb.mapSceneToView(pos)
        text = self.bar_at(point.x(), point.y())
        if text:
            QToolTip.showText(self.plot.mapToGlobal(self.plot.mapFromScene(pos)), text,
                              self.plot)
        else:
            QToolTip.hideText()


class ErrorBreakdown(QWidget):
    """Per class: what became of its annotated objects (TP, wrong class, FN)
    and, after a gap, its extra predictions; all on one scale."""

    ROW_MIN, ROW_MAX, LABEL_GAP, TOP = 46, 110, 14, 34

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows = []                    # (name, counts)
        self._hover = None
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        from ui.dialogs import plot_export
        plot_export.attach(self, "errors_per_class",
                           lambda: plot_export.breakdown_frame(self.rows, PARTS),
                           lambda: plot_export.breakdown_figure(self.rows, PARTS))

    def set_result(self, result):
        counts = class_counts(result)
        self.rows = [(name, c) for name, c in counts.items() if c["objects"] or c["extra"]]
        self.updateGeometry()
        self.update()

    def sizeHint(self):
        return QSize(420, self.TOP + 70 * max(len(self.rows), 1))

    def minimumSizeHint(self):
        return QSize(260, self.TOP + self.ROW_MIN * max(len(self.rows), 1))

    def _row_height(self):
        n = max(len(self.rows), 1)
        return max(self.ROW_MIN, min(self.ROW_MAX, (self.height() - self.TOP) / n))

    def _bar_box(self, r):
        """(y, height) of row `r`'s bar; its caption is under it."""
        row_h = self._row_height()
        h = min(30.0, row_h * 0.42)
        return self.TOP + r * row_h + (row_h - h - 18) / 2, h

    def _left(self):
        bold = QFont(self.font())
        bold.setBold(True)
        metrics = QFontMetrics(bold)
        return max([metrics.horizontalAdvance(n) for n, _c in self.rows] + [60]) + self.LABEL_GAP

    def _scale(self):
        return max([c["tp"] + c["wrong"] + c["fn"] + c["extra"] for _n, c in self.rows] + [1])

    def segments(self, r):
        """[(QRectF, key, n)] of row `r`, as drawn."""
        _name, c = self.rows[r]
        left = self._left()
        width = max(10.0, self.width() - left - 8 - 8)       # 8: the gap before FP
        unit = width / self._scale()
        y, h = self._bar_box(r)
        out, x = [], float(left)
        for key, _label, _colour in PARTS:
            n = c[key]
            if key == "extra":
                x += 8
            if n:
                out.append((QRectF(x, y, n * unit, h), key, n))
            x += n * unit
        return out

    def part_at(self, pos):
        for r in range(len(self.rows)):
            for rect, key, n in self.segments(r):
                if rect.adjusted(-1, -2, 1, 2).contains(QPointF(pos)):
                    return r, key, n
        return None

    def paintEvent(self, event):
        if not self.rows:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.palette()
        text = pal.color(QPalette.ColorRole.WindowText)
        muted = pal.color(QPalette.ColorRole.PlaceholderText)
        small = QFont(self.font())
        small.setPointSizeF(max(7.0, self.font().pointSizeF() * 0.85))
        bold = QFont(self.font())
        bold.setBold(True)
        # legend
        painter.setFont(small)
        x = 0.0
        for _key, label, colour in PARTS:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(colour))
            painter.drawRoundedRect(QRectF(x, 8, 10, 10), 2, 2)
            painter.setPen(muted)
            w = QFontMetrics(small).horizontalAdvance(label)
            painter.drawText(QRectF(x + 14, 2, w + 4, 22), Qt.AlignmentFlag.AlignVCenter, label)
            x += w + 30
        left = self._left()
        for r, (name, c) in enumerate(self.rows):
            segs = self.segments(r)
            if not segs:
                continue
            row_rect = segs[0][0]
            painter.setFont(bold)
            painter.setPen(text)
            painter.drawText(QRectF(0, row_rect.y() - 6, left - self.LABEL_GAP,
                                    row_rect.height() + 12),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, name)
            caption = (f"{c['tp']} TP · {c['wrong']} wrong class · {c['fn']} FN · "
                       f"{c['extra']} FP on background · of {c['objects']} annotated")
            painter.setFont(small)
            painter.setPen(muted)
            painter.drawText(QRectF(left, row_rect.bottom() + 3, self.width() - left, 16),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                             QFontMetrics(small).elidedText(caption, Qt.TextElideMode.ElideRight,
                                                            int(self.width() - left)))
            for rect, key, n in segs:
                colour = QColor(dict((k, col) for k, _l, col in PARTS)[key])
                colour.setAlpha(255 if self._hover == (r, key) else 205)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(colour)
                painter.drawRoundedRect(rect, 4, 4)
                label = str(n)
                painter.setFont(small)
                if QFontMetrics(small).horizontalAdvance(label) + 8 < rect.width():
                    painter.setPen(QColor("white"))
                    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
        painter.end()

    def mouseMoveEvent(self, event):
        hit = self.part_at(event.position().toPoint())
        key = (hit[0], hit[1]) if hit else None
        if key != self._hover:
            self._hover = key
            self.update()
        if not hit:
            QToolTip.hideText()
            return
        r, part, n = hit
        name, c = self.rows[r]
        words = {"tp": f"{n} of {c['objects']} “{name}” found as “{name}”",
                 "wrong": f"{n} of {c['objects']} “{name}” found but given another class",
                 "fn": f"{n} of {c['objects']} “{name}” not found",
                 "extra": f"{n} “{name}” predicted on background (nothing annotated there)"}[part]
        QToolTip.showText(event.globalPosition().toPoint(), words, self)

    def leaveEvent(self, event):
        self._hover = None
        self.update()
        super().leaveEvent(event)
