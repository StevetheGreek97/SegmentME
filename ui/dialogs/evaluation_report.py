"""Pieces of the Test Trained Model window (ui/dialogs/evaluation_dialog.py):

* MixupChart: the "Mix-ups" grid, painted: what each object was annotated as
  (rows) against what the model said (columns), with the share of the row in
  each cell, colour for right / mixed up / missed / extra, and a tooltip in
  plain words.
* save_report: the results as one PNG page (scores, classes,
  mix-ups and the worst images) to share or put in a report.
"""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPalette, QPixmap
from PyQt6.QtWidgets import (
    QFrame, QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QToolTip, QVBoxLayout, QWidget,
)

from services.logger import get_logger

logger = get_logger(__name__)

GOOD, OK, BAD = "#1baf7a", "#eda100", "#e5484d"
NOTHING, MISSED = "nothing", "missed"


# ------------------------------------------------------------------ the data
def mixup_data(result):
    """(rows, cols, counts) of an evaluation.json dict: rows are the classes
    objects were annotated as plus "nothing" (extra masks), cols what the
    model said plus "missed"; counts maps (row, col) to a number."""
    cells = result.get("confusion") or []
    counts = {(c["true"], c["said"]): c["count"] for c in cells}
    classes = [row["name"] for row in result.get("classes", []) if row.get("objects")]
    said = {c["said"] for c in cells} - {MISSED}
    true = {c["true"] for c in cells} - {NOTHING}
    order = classes + sorted((said | true) - set(classes))
    rows = [n for n in order if n in true] + [NOTHING]
    cols = [n for n in order if n in said or n in true] + [MISSED]
    return rows, cols, counts


def kind(true, said):
    """'right', 'missed', 'extra' or 'mixup' for one cell."""
    if true == NOTHING:
        return "extra"
    if said == MISSED:
        return "missed"
    return "right" if said == true else "mixup"


def describe(true, said, n, row_total):
    """One cell in plain words."""
    share = f" ({n / row_total:.0%})" if row_total else ""
    what = kind(true, said)
    if what == "extra":
        return f"{n} extra mask{'s' * (n != 1)} said “{said}” on something that is not an " \
               "annotated object."
    if what == "missed":
        return f"{n} of {row_total} “{true}”{share} were missed."
    if what == "right":
        return f"{n} of {row_total} “{true}”{share} were found as “{true}”."
    return f"{n} of {row_total} “{true}”{share} were called “{said}”."


# --------------------------------------------------------------- the chart
class MixupChart(QWidget):
    """The mix-up grid, painted. Hover a cell for what it means."""

    CELL_MIN, CELL_MAX = QSize(70, 42), QSize(150, 64)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows, self.cols, self.counts = [], [], {}
        self.setMouseTracking(True)
        self._hover = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_result(self, result):
        self.rows, self.cols, self.counts = mixup_data(result)
        self.updateGeometry()
        self.update()

    def heads(self) -> list[str]:
        """The column titles, as drawn."""
        return [MISSED if c == MISSED else f"“{c}”" for c in self.cols] + ["Total"]

    def row_label(self, row):
        return "nothing (extra)" if row == NOTHING else row

    def row_total(self, row):
        return sum(self.counts.get((row, c), 0) for c in self.cols)

    # geometry
    def _bold(self):
        font = QFont(self.font())
        font.setBold(True)
        return font

    def _left(self):
        metrics = QFontMetrics(self._bold())
        return max([metrics.horizontalAdvance(self.row_label(r)) for r in self.rows] + [80]) + 28

    TOP = 58

    def _cell(self):
        n_cols, n_rows = len(self.cols) + 1, max(len(self.rows), 1)
        w = (self.width() - self._left() - 8) / max(n_cols, 1)
        h = (self.height() - self.TOP - 8) / n_rows
        return (max(self.CELL_MIN.width(), min(self.CELL_MAX.width(), w)),
                max(self.CELL_MIN.height(), min(self.CELL_MAX.height(), h)))

    def sizeHint(self):
        return QSize(self._left() + (len(self.cols) + 1) * 110 + 8,
                     self.TOP + max(len(self.rows), 1) * 54 + 8)

    def minimumSizeHint(self):
        return QSize(self._left() + (len(self.cols) + 1) * self.CELL_MIN.width() + 8,
                     self.TOP + max(len(self.rows), 1) * self.CELL_MIN.height() + 8)

    def _x0(self):
        """Left edge of the row labels: the grid is centred in the widget."""
        w, _h = self._cell()
        return max(0.0, (self.width() - self._left() - (len(self.cols) + 1) * w) / 2)

    def cell_rect(self, r, c) -> QRectF:
        w, h = self._cell()
        return QRectF(self._x0() + self._left() + c * w, self.TOP + r * h, w,
                      h).adjusted(2, 2, -2, -2)

    def cell_at(self, pos):
        for r in range(len(self.rows)):
            for c in range(len(self.cols)):
                if self.cell_rect(r, c).contains(QPointF(pos)):
                    return r, c
        return None

    # painting
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.palette()
        text, muted = pal.color(QPalette.ColorRole.WindowText), pal.color(
            QPalette.ColorRole.PlaceholderText)
        empty = pal.color(QPalette.ColorRole.AlternateBase)
        if not self.rows:
            return
        w, h = self._cell()
        x0 = self._x0()
        left = x0 + self._left()
        small = QFont(self.font())
        small.setPointSizeF(max(7.0, self.font().pointSizeF() * 0.85))
        bold = self._bold()

        # titles
        painter.setFont(small)
        painter.setPen(muted)
        painter.drawText(QRectF(x0, 0, left - x0 - 8, 26), Qt.AlignmentFlag.AlignLeft
                         | Qt.AlignmentFlag.AlignVCenter, "Annotated as ↓")
        painter.drawText(QRectF(left, 0, w * len(self.cols), 26),
                         Qt.AlignmentFlag.AlignCenter, "The model said →")
        painter.setFont(bold)
        for c, head in enumerate(self.heads()):
            rect = QRectF(left + c * w, 26, w, self.TOP - 28)
            painter.setPen(muted if c >= len(self.cols) - 1 else text)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter,
                             QFontMetrics(bold).elidedText(head, Qt.TextElideMode.ElideMiddle,
                                                           int(w) - 6))

        for r, true in enumerate(self.rows):
            total = self.row_total(true)
            y = self.TOP + r * h
            painter.setFont(bold)
            painter.setPen(muted if true == NOTHING else text)
            painter.drawText(QRectF(x0, y, left - x0 - 12, h), Qt.AlignmentFlag.AlignRight
                             | Qt.AlignmentFlag.AlignVCenter, self.row_label(true))
            for c, said in enumerate(self.cols):
                rect = self.cell_rect(r, c)
                n = self.counts.get((true, said), 0)
                what = kind(true, said)
                if not n and what == "right" and total:
                    # none of them found as themselves: say so, it is the key cell
                    outline = QColor(BAD)
                    painter.setPen(outline)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 7, 7)
                    self._two_lines(painter, rect, "0", "0%", bold, small, text, muted)
                    continue
                if not n:
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(empty)
                    painter.drawRoundedRect(rect, 7, 7)
                    continue
                colour = QColor({"right": GOOD, "missed": OK}.get(what, BAD))
                share = n / total if total else 0
                fill = QColor(colour)
                fill.setAlphaF(0.14 + 0.5 * share)
                painter.setBrush(fill)
                pen = QColor(colour)
                pen.setAlphaF(0.9 if (r, c) == self._hover else 0.0)
                painter.setPen(pen)
                painter.drawRoundedRect(rect, 7, 7)
                self._two_lines(painter, rect, str(n),
                                f"{share:.0%}" if true != NOTHING else "",
                                bold, small, text, muted)
            painter.setFont(bold)
            painter.setPen(muted)
            painter.drawText(QRectF(left + len(self.cols) * w, y, w, h),
                             Qt.AlignmentFlag.AlignCenter, str(total))

    @staticmethod
    def _two_lines(painter, rect, top, bottom, big_font, small_font, colour, muted):
        """`top` (bold) over `bottom` (small), centred together in `rect`."""
        big_h = QFontMetrics(big_font).height()
        small_h = QFontMetrics(small_font).height() if bottom else 0
        y = rect.y() + (rect.height() - big_h - small_h) / 2
        painter.setFont(big_font)
        painter.setPen(colour)
        painter.drawText(QRectF(rect.x(), y, rect.width(), big_h),
                         Qt.AlignmentFlag.AlignCenter, top)
        if bottom:
            painter.setFont(small_font)
            painter.setPen(muted)
            painter.drawText(QRectF(rect.x(), y + big_h, rect.width(), small_h),
                             Qt.AlignmentFlag.AlignCenter, bottom)

    def mouseMoveEvent(self, event):
        hit = self.cell_at(event.position().toPoint())
        if hit != self._hover:
            self._hover = hit
            self.update()
        if hit is None:
            QToolTip.hideText()
            return
        true, said = self.rows[hit[0]], self.cols[hit[1]]
        n = self.counts.get((true, said), 0)
        if n or (kind(true, said) == "right" and self.row_total(true)):
            QToolTip.showText(event.globalPosition().toPoint(),
                              describe(true, said, n, self.row_total(true)), self)
        else:
            QToolTip.hideText()

    def leaveEvent(self, event):
        self._hover = None
        self.update()
        super().leaveEvent(event)


# ------------------------------------------------------------------ the PNG
def _label(text, name=None, muted=False, wrap=True):
    label = QLabel(text)
    if name:
        label.setObjectName(name)
    label.setWordWrap(wrap)
    if muted:
        label.setForegroundRole(QPalette.ColorRole.PlaceholderText)
    return label


def _card(name="card"):
    frame = QFrame(objectName=name)
    box = QVBoxLayout(frame)
    box.setContentsMargins(18, 14, 18, 14)
    box.setSpacing(8)
    return frame, box


def build_page(dialog, width=1400) -> QWidget:
    """A widget laid out as the one-page report of `dialog`'s result."""
    from ui.dialogs.evaluation_dialog import (
        STYLE, TILE_LOOK, _level_colour, _percent, _score, _tint,
    )
    from ui.dialogs.training_monitor import _Stat

    result, out = dialog.result, Path(dialog.result_dir)
    page = QWidget()
    page.setObjectName("reportPage")
    page.setStyleSheet(STYLE + "QWidget#reportPage { background: palette(window); }")
    page.setFixedWidth(width)
    lay = QVBoxLayout(page)
    lay.setContentsMargins(28, 24, 28, 24)
    lay.setSpacing(14)

    split = "test" if result["split"] == "test" else "validation"
    lay.addWidget(_label("Model evaluation report", "title"))
    lay.addWidget(_label(
        f"{Path(result['model']).name}  ·  {result['when']}  ·  {result['images']} annotated "
        f"{split} images  ·  confidence {result['conf']:g}, found when overlapping "
        f"{result['iou_match']:.0%}, image size {result.get('imgsz', '?')}", muted=True))

    tiles = QHBoxLayout()
    tiles.setSpacing(10)
    overall, counts = result["overall"], result["counts"]
    objects = sum(r["objects"] for r in result["per_image"])
    said = counts["correct"] + counts["wrong_class"] + counts["extra"]
    values = {"Objects found": (_percent(overall["recall"]), f"{counts['correct']} of {objects}"),
              "Masks that were right": (_percent(overall["precision"]),
                                        f"{counts['correct']} of {said}"),
              "Mask score (mAP50-95)": (_score(overall["map"]), "0 to 1, higher is better"),
              "mAP50": (_score(overall["map50"]), "outlines roughly right")}
    for caption in TILE_LOOK:
        tile = _Stat(caption)
        icon_name, colour = TILE_LOOK[caption]
        try:
            import qtawesome as qta
            icon = tile.findChild(QLabel, "statIcon")
            icon.setPixmap(qta.icon(icon_name, color=colour).pixmap(22, 22))
            icon.setStyleSheet(f"background: {_tint(colour, 0.16)};")
        except Exception:
            pass
        tile.set(*values[caption])
        tiles.addWidget(tile, 1)
    lay.addLayout(tiles)


    middle = QHBoxLayout()
    middle.setSpacing(14)
    classes, cbox = _card()
    cbox.addWidget(_label("Per class", "chartTitle"))
    grid = QGridLayout()
    grid.setHorizontalSpacing(18)
    grid.setVerticalSpacing(6)
    for c, head in enumerate(("Class", "Objects", "Found", "Masks right", "mAP50", "mAP50-95")):
        grid.addWidget(_label(head, muted=True, wrap=False), 0, c)
    r = 1
    for row in result["classes"]:
        if not row["objects"]:
            continue
        cells = (row["name"], str(row["objects"]), _percent(row["recall"]),
                 _percent(row["precision"]), _score(row["map50"]), _score(row["map"]))
        tint = {2: _level_colour(row["recall"]), 3: _level_colour(row["precision"]),
                4: _level_colour(row["map50"])}
        for c, value in enumerate(cells):
            label = _label(value, wrap=False)
            if tint.get(c):
                label.setStyleSheet(f"color: {tint[c]}; font-weight: 700;")
            grid.addWidget(label, r, c)
        r += 1
    if result.get("not_scored"):
        grid.addWidget(_label("Not scored (unknown to the model): "
                              + ", ".join(result["not_scored"]), muted=True), r, 0, 1, 6)
    cbox.addLayout(grid)
    cbox.addStretch(1)
    middle.addWidget(classes, 1)
    mix, mbox = _card()
    mbox.addWidget(_label("Mix-ups", "chartTitle"))
    chart = MixupChart()
    chart.set_result(result)
    chart.setMinimumSize(chart.sizeHint())
    mbox.addWidget(chart, 1)
    middle.addWidget(mix, 1)
    lay.addLayout(middle)

    worst = [row for row in result["per_image"]
             if row.get("picture") and (out / row["picture"]).is_file()][:3]
    if worst:
        pics, pbox = _card()
        pbox.addWidget(_label("Images with the most mistakes", "chartTitle"))
        row_box = QHBoxLayout()
        row_box.setSpacing(12)
        side = (width - 56 - 36 - 24) // 3
        for row in worst:
            col = QVBoxLayout()
            picture = QLabel()
            pixmap = QPixmap(str(out / row["picture"]))
            picture.setPixmap(pixmap.scaled(side, side, Qt.AspectRatioMode.KeepAspectRatio,
                                            Qt.TransformationMode.SmoothTransformation))
            picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
            col.addWidget(picture)
            col.addWidget(_label(
                f"<b>{Path(row['image']).name}</b><br>{row['correct']} found · "
                f"{row['missed']} missed · {row['extra']} extra · "
                f"{row['wrong_class']} wrong class", muted=False))
            row_box.addLayout(col, 1)
        pbox.addLayout(row_box)
        legend = QHBoxLayout()
        for text, colour in (("found", GOOD), ("wrong class", "#eb6834"), ("extra", BAD),
                             ("missed (shaded)", OK)):
            chip = _label(text, "legendChip", wrap=False)
            chip.setStyleSheet(f"background: {_tint(colour, 0.16)}; color: {colour};")
            legend.addWidget(chip)
        legend.addStretch(1)
        pbox.addLayout(legend)
        lay.addWidget(pics)

    lay.addWidget(_label("Made with SegmentME", muted=True))
    return page


def render_report(dialog, scale=2.0) -> QPixmap:
    """The report page as a sharp pixmap (`scale` x the screen pixels)."""
    page = build_page(dialog)
    page.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    page.show()
    page.adjustSize()
    page.resize(page.width(), page.layout().totalHeightForWidth(page.width())
                if page.layout().hasHeightForWidth() else page.sizeHint().height())
    size = page.size()
    pixmap = QPixmap(int(size.width() * scale), int(size.height() * scale))
    pixmap.setDevicePixelRatio(scale)
    pixmap.fill(page.palette().color(QPalette.ColorRole.Window))
    page.render(pixmap)
    page.hide()
    page.deleteLater()
    return pixmap


def save_report(dialog, path) -> bool:
    """Write `dialog`'s results as one PNG page to `path`."""
    path = Path(path)
    if path.suffix.lower() != ".png":
        path = path.with_suffix(".png")
    pixmap = render_report(dialog)
    ok = pixmap.save(str(path), "PNG")
    logger.info("Test Trained Model: report %s %s (%dx%d px)", "saved to" if ok else
                "could NOT be saved to", path, pixmap.width(), pixmap.height())
    return ok
