"""Right-click on a chart or table of the Test Trained Model window:

* Export data…  -- the numbers behind it, as CSV (pandas);
* Export image… -- the same figure drawn with plotnine (ggplot2 for
  Python: the ggplot grammar and look), as PNG (300 dpi), SVG or PDF.

attach(widget, name, data, figure) adds the menu: `data()` returns a pandas
DataFrame, `figure()` a plotnine ggplot. The builders below make both for
each chart (ui/dialogs/yolo_charts.CurvePlot, eval_charts.MetricBars and
ErrorBreakdown, evaluation_report.MixupChart) and for a QTableWidget.
plotnine is imported only when an image is exported (it is slow to load).
"""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import QFileDialog, QMenu, QMessageBox

from services.logger import get_logger

logger = get_logger(__name__)

IMAGE_FILTERS = "PNG image, 300 dpi (*.png);;SVG vector (*.svg);;PDF (*.pdf)"
DPI = 300


# ------------------------------------------------------------- the menu
def attach(widget, name, data, figure):
    """Right-click on `widget` offers Export data… and Export image…;
    `name` (a callable or text) is the default file name."""
    widget._export = (name, data, figure)
    widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
    widget.customContextMenuRequested.connect(lambda _pos: _menu(widget))


def _menu(widget):
    menu = QMenu(widget)
    try:
        import qtawesome as qta
        colour = widget.palette().windowText().color()
        icons = (qta.icon("mdi6.table-arrow-down", color=colour),
                 qta.icon("mdi6.image-move", color=colour))
    except Exception:                     # an icon is a nicety, never a failure
        icons = (None, None)
    data_action = menu.addAction("Export data…")
    image_action = menu.addAction("Export image…")
    for action in (data_action, image_action):
        action.setEnabled(has_data(widget))           # nothing drawn yet: nothing to export
    for action, icon in zip((data_action, image_action), icons):
        if icon is not None:
            action.setIcon(icon)
    data_action.triggered.connect(lambda: ask_and_export(widget, "data"))
    image_action.triggered.connect(lambda: ask_and_export(widget, "image"))
    menu.exec(QCursor.pos())


def has_data(widget) -> bool:
    try:
        return not widget._export[1]().empty
    except Exception:                     # no result shown yet
        return False


def _name(widget):
    name = widget._export[0]
    return name() if callable(name) else name


def _folder(widget):
    folder = getattr(widget.window(), "result_dir", None)
    return Path(folder) if folder and Path(folder).is_dir() else Path.home()


def ask_and_export(widget, what):
    """Ask where, then export the data (CSV) or the image."""
    stem = _folder(widget) / _name(widget)
    if what == "data":
        path, _ = QFileDialog.getSaveFileName(widget, "Export the data", str(stem) + ".csv",
                                              "CSV table (*.csv)")
    else:
        path, _ = QFileDialog.getSaveFileName(widget, "Export the image", str(stem) + ".png",
                                              IMAGE_FILTERS)
    if not path:
        return None
    try:
        return (export_data if what == "data" else export_image)(widget, path)
    except Exception as exc:              # e.g. a read-only folder: say so, keep going
        logger.exception("Export of %s to %s failed", _name(widget), path)
        QMessageBox.warning(widget, "Export failed", export_error_text(path, exc))
        return None


def export_error_text(path, exc):
    """What the user reads when an export fails. A missing plotting package is
    an install problem, not a file problem, so say that plainly."""
    if isinstance(exc, ImportError):
        missing = getattr(exc, "name", None) or "plotnine"
        return (f"Images are drawn with the '{missing}' package, which is not installed "
                f"in this Python.\nInstall it with:  pip install plotnine==0.15.9\n\n"
                f"Export data… (CSV) works without it.")
    return f"Could not write {path}:\n{exc}"


def export_data(widget, path):
    """Write `widget`'s data as CSV to `path`; returns the path."""
    path = Path(path)
    if path.suffix.lower() != ".csv":
        path = path.with_suffix(".csv")
    frame = widget._export[1]()
    frame.to_csv(path, index=False)
    logger.info("Exported the data of %s to %s (%d rows)", _name(widget), path, len(frame))
    return path


def export_image(widget, path, width=None, height=None):
    """Draw `widget`'s figure with plotnine and save it (PNG / SVG / PDF by
    the suffix, PNG when there is none); returns the path."""
    path = Path(path)
    if path.suffix.lower() not in (".png", ".svg", ".pdf"):
        path = path.with_suffix(".png")
    plot, size = _figure(widget)
    w, h = width or size[0], height or size[1]
    plot.save(str(path), width=w, height=h, dpi=DPI, verbose=False)
    logger.info("Exported the image of %s to %s (%.1f x %.1f in)", _name(widget), path, w, h)
    return path


def _figure(widget):
    """(ggplot, (width, height) in inches) of `widget`."""
    out = widget._export[2]()
    return out if isinstance(out, tuple) else (out, (7.0, 4.5))


# ---------------------------------------------------------- the pieces
def _gg():
    import plotnine as p9
    return p9


def _theme(p9, base=11):
    """ggplot's own look, a little larger text."""
    return p9.theme_gray(base_size=base) + p9.theme(
        plot_title=p9.element_text(weight="bold"), legend_position="right")


# --- a curve (ui/dialogs/yolo_charts.CurvePlot)
def curve_frame(curve):
    import pandas as pd
    frame = pd.DataFrame({curve["x_label"]: curve["x"]})
    for cls in curve["classes"]:
        frame[cls["name"]] = cls["y"]
    frame["all classes"] = curve["all"]["y"]
    return frame


def curve_figure(curve, colours, all_colour, conf=None, best=None):
    import pandas as pd
    p9 = _gg()
    frame = curve_frame(curve)
    x_name = curve["x_label"]
    series = [c["name"] for c in curve["classes"]] + ["all classes"]
    long = frame.melt(id_vars=x_name, var_name="series", value_name="y")
    long["series"] = pd.Categorical(long["series"], categories=series)
    long = long.rename(columns={x_name: "x"})
    every = long[long["series"] == "all classes"]
    palette = dict(zip(series, list(colours[:len(series) - 1]) + [all_colour]))
    plot = (p9.ggplot(long, p9.aes("x", "y", colour="series"))
            + p9.geom_area(p9.aes("x", "y"), data=every, fill=all_colour, alpha=0.12,
                           inherit_aes=False)
            + p9.geom_line(p9.aes(size="series"))
            + p9.scale_size_manual(values={s: 1.4 if s == "all classes" else 0.6
                                           for s in series}, guide=None)
            + p9.scale_colour_manual(values=palette)
            + p9.coord_cartesian(xlim=(0, 1), ylim=(0, 1.02))
            + p9.labs(x=x_name, y=curve["y_label"], colour="",
                      title=f"{curve['kind']} {curve['title']}",
                      subtitle=curve["all"]["label"])
            + _theme(p9))
    if conf is not None and curve["key"] in ("F1", "P", "R"):
        plot += p9.geom_vline(xintercept=conf, linetype="dashed", colour="grey")
        plot += p9.annotate("text", x=conf + 0.01, y=0.04, label=f"chosen {conf:g}",
                            ha="left", size=8, colour="grey")
    if best is not None:
        bx, by = best
        plot += p9.annotate("point", x=bx, y=by, colour=all_colour, size=3)
        plot += p9.annotate("text", x=bx, y=by - 0.06, label=f"best F1 {by:.2f} at {bx:.3f}",
                            size=8, colour=all_colour, ha="right" if bx > 0.5 else "left")
    return plot, (7.0, 4.6)


# --- grouped metric bars (eval_charts.MetricBars)
def bars_frame(rows, metrics):
    import pandas as pd
    return pd.DataFrame([{"Class": name, **{m: values.get(m) for m in metrics}}
                         for name, values in rows])


def bars_figure(rows, metric_colours):
    import pandas as pd
    p9 = _gg()
    metrics = list(metric_colours)
    long = bars_frame(rows, metrics).melt(id_vars="Class", var_name="Metric",
                                          value_name="Value").dropna()
    long["Metric"] = pd.Categorical(long["Metric"], categories=metrics)
    long["Class"] = pd.Categorical(long["Class"], categories=[n for n, _v in rows])
    long["label"] = long["Value"].map(lambda v: f"{v:.2f}")
    many = len(rows) > 6
    dodge = p9.position_dodge(width=0.85)
    plot = (p9.ggplot(long, p9.aes("Class", "Value", fill="Metric"))
            + p9.geom_col(position=dodge, width=0.8)
            + p9.scale_fill_manual(values=metric_colours)
            + p9.scale_y_continuous(limits=(0, 1.08), breaks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
            + p9.labs(x="", y="Score", fill="", title="Metrics per class")
            + _theme(p9))
    if many:                             # many classes: names slanted, no values on bars
        plot += p9.theme(axis_text_x=p9.element_text(rotation=45, ha="right"))
    else:
        plot += p9.geom_text(p9.aes(label="label", group="Metric"),
                             position=p9.position_dodge(width=0.85), va="bottom", size=7)
    return plot, (min(40.0, max(6.0, (1.1 if many else 1.9) * len(rows) + 2.5)),
                  5.0 if many else 4.4)


# --- the confusion matrix (evaluation_report.MixupChart)
def mixup_frame(chart):
    import pandas as pd
    rows = []
    for true in chart.rows:
        row = {"Annotated \\ predicted": chart.row_label(true)}
        for said in chart.cols:
            row[said] = chart.counts.get((true, said), 0)
        row["Total"] = chart.row_total(true)
        rows.append(row)
    return pd.DataFrame(rows)


def mixup_figure(chart):
    import pandas as pd
    p9 = _gg()
    cells = []
    for true in chart.rows:
        total = chart.row_total(true)
        for said in chart.cols:
            n = chart.counts.get((true, said), 0)
            cells.append({"Annotated": chart.row_label(true), "Predicted": said, "n": n,
                          "share": n / total if total else 0.0,
                          "label": f"{n}\n{n / total:.0%}" if n and total else (str(n) if n
                                                                               else "")})
    frame = pd.DataFrame(cells)
    frame["Annotated"] = pd.Categorical(
        frame["Annotated"], categories=[chart.row_label(r) for r in reversed(chart.rows)])
    frame["Predicted"] = pd.Categorical(frame["Predicted"], categories=list(chart.cols))
    plot = (p9.ggplot(frame, p9.aes("Predicted", "Annotated", fill="share"))
            + p9.geom_tile(colour="white", size=0.8)
            + p9.geom_text(p9.aes(label="label"), size=9)
            + p9.scale_fill_gradient(low="#f7fbff", high="#2b6cb0", limits=(0, 1),
                                     labels=lambda v: [f"{x:.0%}" for x in v])
            + p9.labs(x="Predicted", y="Annotated", fill="Share\nof row",
                      title="Confusion matrix")
            + _theme(p9) + p9.theme(panel_grid=p9.element_blank()))
    side = 1.3 * max(len(chart.cols), len(chart.rows)) + 2.5
    return plot, (side + 1.0, side * 0.8)


# --- errors per class (eval_charts.ErrorBreakdown)
def breakdown_frame(rows, parts):
    import pandas as pd
    return pd.DataFrame([{"Class": name, "Instances": c["objects"],
                          **{label: c[key] for key, label, _colour in parts}}
                         for name, c in rows])


def breakdown_figure(rows, parts):
    import pandas as pd
    p9 = _gg()
    labels = [label for _k, label, _c in parts]
    long = breakdown_frame(rows, parts).drop(columns="Instances").melt(
        id_vars="Class", var_name="Part", value_name="Count")
    long["Part"] = pd.Categorical(long["Part"], categories=list(reversed(labels)))
    long["Class"] = pd.Categorical(long["Class"], categories=[n for n, _c in reversed(rows)])
    plot = (p9.ggplot(long, p9.aes("Class", "Count", fill="Part"))
            + p9.geom_col(width=0.6)
            + p9.coord_flip()
            + p9.scale_fill_manual(values={label: colour for _k, label, colour in parts},
                                   breaks=labels)
            + p9.labs(x="", y="Objects", fill="", title="Errors per class")
            + _theme(p9))
    return plot, (7.5, max(2.6, 0.7 * len(rows) + 1.8))


# --- a table (QTableWidget)
def table_frame(table):
    """The visible columns of `table` as shown; numbers as numbers."""
    import pandas as pd
    cols = [c for c in range(table.columnCount())
            if not table.isColumnHidden(c) and table.horizontalHeaderItem(c)
            and table.horizontalHeaderItem(c).text()]
    rows = []
    for r in range(table.rowCount()):
        row = {}
        for c in cols:
            item = table.item(r, c)
            raw = item.data(Qt.ItemDataRole.UserRole) if item else None
            # The unrounded value where the table keeps one, else the text.
            row[table.horizontalHeaderItem(c).text()] = (
                raw if raw is not None else _number(item.text() if item else ""))
        rows.append(row)
    return pd.DataFrame(rows, columns=[table.horizontalHeaderItem(c).text() for c in cols])


def _number(text):
    if text in ("", "–"):
        return None
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def table_figure(table, title):
    """The table drawn as a ggplot: one text per cell, the header bold."""
    import pandas as pd
    p9 = _gg()
    frame = table_frame(table)
    heads = list(frame.columns)
    cells = []
    for c, head in enumerate(heads):
        cells.append({"col": c, "row": 0, "label": head, "head": True})
        for r, value in enumerate(frame[head], start=1):
            label = "" if value is None or value != value else (
                f"{value:.3f}" if isinstance(value, float) else str(value))
            cells.append({"col": c, "row": r, "label": label, "head": False})
    cells = pd.DataFrame(cells)
    n_rows = len(frame) + 1
    widths = [max(len(str(x)) for x in [h] + list(cells[cells["col"] == c]["label"]))
              for c, h in enumerate(heads)]
    # Columns placed by their text widths, the first left-aligned.
    x, xs = 0.0, []
    for w in widths:
        xs.append(x)
        x += w + 4
    cells["x"] = cells["col"].map(lambda c: xs[c] + (0 if c == 0 else widths[c]))
    cells["y"] = -cells["row"]
    stripes = pd.DataFrame({"row": [r for r in range(1, n_rows) if r % 2 == 0]})
    stripes["ymin"], stripes["ymax"] = -stripes["row"] - 0.5, -stripes["row"] + 0.5
    plot = p9.ggplot(cells) + p9.geom_hline(yintercept=-0.5, colour="#555555")
    if len(stripes):                      # every other row shaded
        plot += p9.geom_rect(p9.aes(ymin="ymin", ymax="ymax"), data=stripes,
                             xmin=-1, xmax=x, fill="#ebebeb", inherit_aes=False)
    # Text alignment and weight are settings, not mappings: one layer each.
    for head in (True, False):
        for first in (True, False):
            part = cells[(cells["head"] == head) & ((cells["col"] == 0) == first)]
            if len(part):
                plot += p9.geom_text(p9.aes("x", "y", label="label"), data=part, size=9,
                                     ha="left" if first else "right", va="center",
                                     fontweight="bold" if head else "normal")
    plot = (plot
            + p9.coord_cartesian(xlim=(-1, x), ylim=(-n_rows + 0.4, 0.6))
            + p9.labs(title=title)
            + p9.theme_void(base_size=10)
            + p9.theme(plot_title=p9.element_text(weight="bold"),
                       plot_background=p9.element_rect(fill="white", colour="white")))
    return plot, (max(4.0, x * 0.085 + 0.6), 0.32 * n_rows + 1.0)
