"""
Training progress window.

Top: what is training, a status chip (Starting / Training / Finished /
Stopped / Failed), the epoch progress, elapsed time, time left and the best
score so far. Middle: the loss and score curves from results.csv (YOLO
writes one row per epoch; the file is re-read only when it changed).
Bottom: the training log (folded away until wanted, opened by itself on a
failure) and Stop, which becomes Close plus "Open results folder" when the
training ends.
"""
import os
import time
from pathlib import Path

import pandas as pd
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, Qt, QTimer, QUrl
from PyQt6.QtGui import QBrush, QColor, QDesktopServices, QFont, QLinearGradient, QPalette
from PyQt6.QtWidgets import (
    QDialog, QFrame, QHBoxLayout, QLabel, QPlainTextEdit, QProgressBar, QPushButton,
    QSplitter, QToolButton, QVBoxLayout, QWidget,
)

from services.logger import get_logger

logger = get_logger(__name__)

POLL_MS = 1000              # clock and file check; the file is re-read only when it changed
MAX_LOG_LINES = 5000

# Series colours, in a fixed order (the app's validated categorical palette).
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
LOSSES = [("train/seg_loss", "mask", BLUE), ("train/box_loss", "box", ORANGE),
          ("train/cls_loss", "class", AQUA), ("train/dfl_loss", "edges (dfl)", YELLOW)]
VAL_LOSS = ("val/seg_loss", "mask (validation)", BLUE)
SCORES = [("mAP50-95", "mAP50-95", BLUE), ("mAP50", "mAP50", ORANGE),
          ("precision", "precision", AQUA), ("recall", "recall", YELLOW)]

STATES = {   # status chip: text, colour
    "starting": ("Starting…", "#52514e"),
    "training": ("Training", "#2a78d6"),
    "finished": ("Finished", "#0ca30c"),
    "stopped": ("Stopped", "#c98500"),
    "failed": ("Failed", "#d03b3b"),
}

STYLE = """
QFrame#hero, QFrame#stat, QFrame#chartCard, QFrame#logCard {
    border: none; border-radius: 14px; background: palette(alternate-base); }
QFrame#hero QLabel, QFrame#stat QLabel, QFrame#chartCard QLabel, QFrame#logCard QLabel {
    background: transparent; }
QLabel#title { font-size: 19px; font-weight: 700; }
QLabel#epoch { font-size: 26px; font-weight: 700; }
QLabel#percent { font-size: 15px; font-weight: 600; color: palette(placeholder-text); }
QLabel#chip { border-radius: 11px; padding: 3px 12px 3px 10px; font-weight: 600; }
QLabel#chartTitle { font-weight: 600; font-size: 13px; }
QLabel#legend { color: palette(placeholder-text); font-size: 11px; }
QProgressBar { border: none; border-radius: 4px; min-height: 8px; max-height: 8px;
               background: palette(base); }
QFrame#stat QLabel[role="value"] { font-size: 22px; font-weight: 700; }
QFrame#stat QLabel#statIcon { border-radius: 10px; }
QToolButton#logToggle { border: none; font-weight: 600; padding: 2px 0; background: transparent; }
QPushButton#stopButton { background: rgba(229, 72, 77, 0.16); color: #e5484d; border: none;
                         font-weight: 600; }
QPushButton#stopButton:hover { background: #e5484d; color: white; }
QPushButton#stopButton:disabled { background: palette(alternate-base); color: palette(placeholder-text); }
"""

# Each tile: icon (qtawesome) and its colour.
TILE_LOOK = {"Elapsed": ("mdi6.timer-outline", "#3d9df3"),
             "Time left": ("mdi6.timer-sand", "#a07cff"),
             "Best mask score (mAP50-95)": ("mdi6.trophy-outline", "#1baf7a"),
             "Mask loss": ("mdi6.chart-bell-curve-cumulative", "#eb6834")}


def _duration(seconds) -> str:
    seconds = int(max(0, seconds))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def score_column(df, name):
    """Mask (M) score when YOLO wrote one, else the box (B) score."""
    for suffix in ("(M)", "(B)"):
        column = f"metrics/{name}{suffix}"
        if column in df.columns:
            return column
    return None


def _tint(colour, alpha):
    c = QColor(colour)
    return f"rgba({c.red()}, {c.green()}, {c.blue()}, {alpha})"


class _Stat(QFrame):
    """A tile: a coloured icon, the caption, a big value and a detail line."""

    def __init__(self, caption):
        super().__init__(objectName="stat")
        icon_name, colour = TILE_LOOK.get(caption, ("mdi6.information-outline", "#6c8cff"))
        self.colour = colour
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 12, 14, 12)
        row.setSpacing(12)
        icon = QLabel(objectName="statIcon")
        icon.setFixedSize(40, 40)
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setStyleSheet(f"background: {_tint(colour, 0.16)};")
        try:
            import qtawesome as qta
            icon.setPixmap(qta.icon(icon_name, color=colour).pixmap(22, 22))
        except Exception:                 # an icon is a nicety, never a failure
            pass
        row.addWidget(icon, 0, Qt.AlignmentFlag.AlignTop)
        box = QVBoxLayout()
        box.setSpacing(0)
        cap = QLabel(caption)
        cap.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        cap.setWordWrap(True)
        self.value = QLabel("–")
        self.value.setProperty("role", "value")
        self.detail = QLabel("")
        self.detail.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        for w in (cap, self.value, self.detail):
            box.addWidget(w)
        row.addLayout(box, 1)

    def set(self, value, detail=""):
        self.value.setText(value)
        self.detail.setText(detail)
        good, bad = "#1baf7a", "#e5484d"
        colour = good if detail.startswith("↓") else bad if detail.startswith("↑") else ""
        self.detail.setStyleSheet(f"color: {colour}; font-weight: 600;" if colour else "")


class _PulseDot(QWidget):
    """The status chip's dot: glows in and out while training runs."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(14, 14)
        self.colour = QColor("#888888")
        self.phase = 0.0
        self.timer = QTimer(self)
        self.timer.setInterval(60)
        self.timer.timeout.connect(self._step)

    def set(self, colour, pulsing):
        self.colour = QColor(colour)
        self.phase = 0.0
        (self.timer.start if pulsing else self.timer.stop)()
        self.update()

    def _step(self):
        self.phase = (self.phase + 0.05) % 1.0
        self.update()

    def paintEvent(self, event):
        from PyQt6.QtGui import QPainter
        import math
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        if self.timer.isActive():
            halo = QColor(self.colour)
            halo.setAlphaF(0.35 * (1 - self.phase))
            painter.setBrush(halo)
            r = 3 + 4 * self.phase
            painter.drawEllipse(QPointF(7, 7), r, r)
        painter.setBrush(self.colour)
        painter.drawEllipse(QPointF(7, 7), 3.5, 3.5)
        painter.end()


class TrainingMonitor(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Training Monitor")
        self.setStyleSheet(STYLE)
        self.setMinimumSize(760, 560)
        self.resize(1080, 760)
        self.thread = None
        self.results_csv = None
        self.output_dir = None
        self.total_epochs = None
        self.stop_callback = None
        self._stop_requested = False
        self._state = None
        self._started = time.monotonic()
        self._csv_mtime = None
        self._epochs_done = 0
        self._train_seconds = None
        self._curves = {}
        self._fills = {}                  # id(curve) → colour of the glow under it

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(10)

        # --- hero card: name, what trains, status; the epoch and a slim bar
        hero = QFrame(objectName="hero")
        hero_box = QVBoxLayout(hero)
        hero_box.setContentsMargins(18, 14, 18, 16)
        hero_box.setSpacing(6)
        top = QHBoxLayout()
        names = QVBoxLayout()
        names.setSpacing(0)
        self.title = QLabel("Training", objectName="title")
        self.subtitle = QLabel("")
        self.subtitle.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        names.addWidget(self.title)
        names.addWidget(self.subtitle)
        top.addLayout(names, 1)
        chip_box = QFrame(objectName="chipBox")
        chip_row = QHBoxLayout(chip_box)
        chip_row.setContentsMargins(0, 0, 0, 0)
        chip_row.setSpacing(0)
        self.chip = QLabel(objectName="chip")
        self.dot = _PulseDot()
        chip_row.addWidget(self.dot)
        chip_row.addWidget(self.chip)
        top.addWidget(chip_box, 0, Qt.AlignmentFlag.AlignTop)
        hero_box.addLayout(top)
        hero_box.addSpacing(6)
        epoch_row = QHBoxLayout()
        self.epoch_label = QLabel("", objectName="epoch")
        self.percent_label = QLabel("", objectName="percent")
        epoch_row.addWidget(self.epoch_label, 1, Qt.AlignmentFlag.AlignBottom)
        epoch_row.addWidget(self.percent_label, 0, Qt.AlignmentFlag.AlignBottom)
        hero_box.addLayout(epoch_row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)       # the big label above says it
        self.progress.valueChanged.connect(lambda _v: self._show_progress())
        self._set_format("Waiting for the first epoch…")
        hero_box.addWidget(self.progress)
        layout.addWidget(hero)

        tiles = QHBoxLayout()
        tiles.setSpacing(10)
        self.elapsed_tile = _Stat("Elapsed")
        self.left_tile = _Stat("Time left")
        self.best_tile = _Stat("Best mask score (mAP50-95)")
        self.loss_tile = _Stat("Mask loss")
        for tile in (self.elapsed_tile, self.left_tile, self.best_tile, self.loss_tile):
            tiles.addWidget(tile, 1)
        layout.addLayout(tiles)

        # --- charts, each in a card with its legend as a row above it
        self.metrics_plot = self._plot("loss")
        self.trainval_plot = self._plot("score")
        self.trainval_plot.setYRange(0, 1)
        for n, (column, label, colour) in enumerate(LOSSES):
            self._curves[column] = self.metrics_plot.plot(
                [], [], name=label, pen=pg.mkPen(colour, width=2.5))
            if n == 0:
                self._fill(self._curves[column], colour)
        column, label, colour = VAL_LOSS
        self._curves[column] = self.metrics_plot.plot(
            [], [], name=label, pen=pg.mkPen(colour, width=2, style=Qt.PenStyle.DashLine))
        for n, (key, label, colour) in enumerate(SCORES):
            self._curves["score:" + key] = self.trainval_plot.plot(
                [], [], name=label, pen=pg.mkPen(colour, width=2.5),
                symbol="o", symbolSize=6, symbolBrush=colour, symbolPen=None)
            if n == 0:
                self._fill(self._curves["score:" + key], colour)

        plots = QWidget()
        row = QHBoxLayout(plots)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        row.addWidget(self._chart_card("Loss", "lower is better", self.metrics_plot,
                                       [(l, c, False) for _k, l, c in LOSSES]
                                       + [(VAL_LOSS[1], VAL_LOSS[2], True)]), 1)
        row.addWidget(self._chart_card("Scores on the validation images", "higher is better",
                                       self.trainval_plot,
                                       [(l, c, False) for _k, l, c in SCORES]), 1)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(MAX_LOG_LINES)
        self.log_view.setPlaceholderText("Training messages appear here…")
        mono = QFont("monospace")
        mono.setStyleHint(QFont.StyleHint.TypeWriter)
        mono.setPointSizeF(max(8.0, self.font().pointSizeF() - 1))
        self.log_view.setFont(mono)
        self.log_view.setVisible(False)

        log_box = QFrame(objectName="logCard")
        log_layout = QVBoxLayout(log_box)
        log_layout.setContentsMargins(14, 8, 14, 10)
        log_layout.setSpacing(6)
        self.log_toggle = QToolButton(objectName="logToggle")
        self.log_toggle.setText("▸  Training log")
        self.log_toggle.setCheckable(True)
        self.log_toggle.toggled.connect(self.show_log)
        self.last_line = QLabel("")
        self.last_line.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        self.last_line.setTextFormat(Qt.TextFormat.PlainText)
        head = QHBoxLayout()
        head.addWidget(self.log_toggle)
        head.addWidget(self.last_line, 1)
        log_layout.addLayout(head)
        log_layout.addWidget(self.log_view, 1)

        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setHandleWidth(10)
        self.splitter.setStyleSheet("QSplitter::handle { background: transparent; }")
        self.splitter.addWidget(plots)
        self.splitter.addWidget(log_box)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setChildrenCollapsible(False)
        layout.addWidget(self.splitter, 1)

        # --- buttons
        buttons = QHBoxLayout()
        self.open_btn = QPushButton("Open results folder")
        self.open_btn.setAutoDefault(False)
        self.open_btn.clicked.connect(self.open_results_folder)
        self.open_btn.setVisible(False)
        buttons.addWidget(self.open_btn)
        # After a finished training: close and score the new model on the test
        # images (Model → Evaluate Model (Test Set)…); see TrainingRun.
        self.test_btn = QPushButton("Test this model")
        self.test_btn.setAutoDefault(False)
        self.test_btn.setToolTip("See how well the new model does on test images it never "
                                 "learned from, and what it gets right and wrong.")
        self.test_btn.clicked.connect(self._test_model)
        self.test_btn.setVisible(False)
        self.test_callback = None
        buttons.addWidget(self.test_btn)
        buttons.addStretch(1)
        self.stop_btn = QPushButton("Stop Training", objectName="stopButton")
        self.stop_btn.setAutoDefault(False)   # Enter must not stop hours of training
        self.stop_btn.clicked.connect(self._ask_stop)
        buttons.addWidget(self.stop_btn)
        layout.addLayout(buttons)

        self._set_state("starting")

        self.timer = QTimer(self)
        self.timer.setInterval(POLL_MS)
        self.timer.timeout.connect(self._tick)
        self.timer.start()

    # ------------------------------------------------------------- setup
    def _plot(self, left):
        """A chart without frame: the card is its background, soft grid, muted ticks."""
        pal = self.palette()
        card = pal.color(QPalette.ColorRole.AlternateBase)
        muted = pal.color(QPalette.ColorRole.PlaceholderText)
        plot = pg.PlotWidget(background=card)
        plot.setAntialiasing(True)
        plot.setLabel("left", left, color=muted.name())
        plot.setLabel("bottom", "epoch", color=muted.name())
        plot.showGrid(x=True, y=True, alpha=0.08)
        for axis in ("left", "bottom"):
            ax = plot.getAxis(axis)
            ax.setPen(pg.mkPen(QColor(0, 0, 0, 0)))          # no axis line, just ticks
            ax.setTextPen(pg.mkPen(muted))
            ax.setStyle(tickLength=0)
        plot.setMenuEnabled(False)
        plot.setStyleSheet("border: none;")
        return plot

    def _fill(self, curve, colour):
        """A soft glow under the main curve (shaped in _shade once data is in)."""
        self._fills[id(curve)] = colour
        curve.setFillLevel(0)
        self._shade(curve, 1.0)

    def _shade(self, curve, top_value):
        """Fade from the curve's highest value (strong) down to 0 (nothing);
        the gradient is in data units, so it follows the curve."""
        colour = self._fills.get(id(curve))
        if colour is None:
            return
        gradient = QLinearGradient(0, float(top_value), 0, 0)
        strong, clear = QColor(colour), QColor(colour)
        strong.setAlpha(95)
        clear.setAlpha(0)
        gradient.setColorAt(0, strong)
        gradient.setColorAt(1, clear)
        curve.setBrush(QBrush(gradient))

    def _chart_card(self, title, note, plot, legend):
        card = QFrame(objectName="chartCard")
        box = QVBoxLayout(card)
        box.setContentsMargins(14, 12, 10, 8)
        box.setSpacing(6)
        head = QHBoxLayout()
        head.addWidget(QLabel(title, objectName="chartTitle"))
        hint = QLabel(note)
        hint.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        head.addWidget(hint)
        head.addStretch(1)
        box.addLayout(head)
        keys = QHBoxLayout()
        keys.setSpacing(12)
        for label, colour, dashed in legend:
            mark = "╌" if dashed else "●"
            keys.addWidget(QLabel(f"<span style='color:{colour}'>{mark}</span> {label}",
                                  objectName="legend"))
        keys.addStretch(1)
        box.addLayout(keys)
        box.addWidget(plot, 1)
        return card

    def _set_format(self, text):
        """The progress text: kept on the bar (format()) and shown big above it."""
        self.progress.setFormat(text)
        self._show_progress()

    def _show_progress(self):
        text = self.progress.format()
        epoch, _sep, rest = text.partition("  ·  ")
        self.epoch_label.setText(epoch)
        value = self.progress.value()
        finished = rest or ""
        self.percent_label.setText(finished if finished else (f"{value}%" if value else ""))

    def set_run(self, settings):
        """What is being trained: name, number of epochs, output folder."""
        self.output_dir = getattr(settings, "output_dir", None)
        if self.output_dir:
            self.results_csv = str(Path(self.output_dir) / "results.csv")
            out = Path(self.output_dir)
            self.title.setText(f"Training {out.parent.name}/{out.name}")
        facts = []
        model = getattr(settings, "model", None)
        if model:
            facts.append(Path(str(model)).stem)
        device = str(getattr(settings, "device", "") or "")
        if device:
            facts.append("CPU" if device.lower() == "cpu" else f"GPU {device}")
        imgsz = getattr(settings, "imgsz", None)
        if imgsz:
            facts.append(f"{imgsz} px images")
        self.subtitle.setText("  ·  ".join(facts))
        epochs = getattr(settings, "epochs", None)
        self.total_epochs = int(epochs) if isinstance(epochs, (int, float)) and epochs > 0 else None
        self._update_progress()

    def set_thread(self, thread):
        self.thread = thread

    def set_stop_callback(self, callback):
        self.stop_callback = callback

    def set_test_callback(self, callback):
        """`callback(best.pt path)`: "Test this model" closes the monitor and calls it."""
        self.test_callback = callback

    def best_weights(self):
        """The run's best.pt, or None (no run folder, or nothing saved yet)."""
        if not self.output_dir:
            return None
        best = Path(self.output_dir) / "weights" / "best.pt"
        return best if best.is_file() else None

    def _test_model(self):
        best = self.best_weights()
        logger.info("Training monitor: test the new model %s", best)
        if best is not None and self.test_callback is not None:
            self.test_callback(str(best))
        self.accept()

    # ------------------------------------------------------------- state
    def _set_state(self, state):
        self._state = state
        text, colour = STATES[state]
        self.chip.setText(text)
        self.chip.setStyleSheet(f"color: {colour};")
        self.chip.parentWidget().setStyleSheet(
            f"QFrame#chipBox {{ background: {_tint(colour, 0.16)}; border-radius: 10px;"
            " padding-left: 8px; }")
        self.dot.set(colour, pulsing=state == "training")

    def set_finished(self, outcome="finished"):
        """Training ended: finished, stopped or failed. Stop becomes Close."""
        outcome = outcome if outcome in ("finished", "stopped", "failed") else "finished"
        if self._stop_requested and outcome == "finished":
            outcome = "stopped"
        self._read_results(force=True)
        self._set_state(outcome)
        self.timer.stop()
        self._update_clock()
        self.left_tile.set("Done" if outcome == "finished" else "–", "")
        done, total = self._epochs_done, self.total_epochs
        ending = STATES[outcome][0]
        if outcome == "finished":
            self.progress.setRange(0, 100)
            self.progress.setValue(100)
            if total and 0 < done < total:      # patience or the time limit ended it
                ending = "Finished early: the score stopped improving (or the time limit)"
            self.append_log("✅ Training finished.")
        elif outcome == "failed":
            self.append_log("❌ Training failed: see the messages above.")
            self.log_toggle.setChecked(True)
        self._set_format(self.progress.format() + f"  ·  {ending}")
        try:
            self.stop_btn.clicked.disconnect()
        except TypeError:
            pass
        self.stop_btn.setText("Close")
        self.stop_btn.setObjectName("closeButton")      # no longer the red Stop look
        self.stop_btn.style().unpolish(self.stop_btn)
        self.stop_btn.style().polish(self.stop_btn)
        self.stop_btn.setEnabled(True)
        self.stop_btn.clicked.connect(self.accept)
        self.stop_btn.setDefault(True)
        self.open_btn.setVisible(bool(self.output_dir) and Path(self.output_dir).is_dir())
        self.test_btn.setVisible(self.test_callback is not None and self.best_weights() is not None)
        logger.info("Training monitor: %s after %d epoch(s)", outcome, self._epochs_done)

    def training(self) -> bool:
        try:
            return (not self._stop_requested and self.thread is not None
                    and self.thread.isRunning())
        except RuntimeError:              # thread already deleted
            return False

    # ------------------------------------------------------------ updates
    def _tick(self):
        self._update_clock()
        self._read_results()

    def _update_clock(self):
        self.elapsed_tile.set(_duration(time.monotonic() - self._started))

    def _read_results(self, force=False):
        path = self.results_csv
        if not path or not os.path.exists(path):
            return
        try:
            mtime = os.path.getmtime(path)
            if not force and mtime == self._csv_mtime:
                return
            self._csv_mtime = mtime
            df = pd.read_csv(path)
        except Exception as e:
            logger.warning("Failed to read training results %s: %s", path, e)
            return
        df.columns = [c.strip() for c in df.columns]
        if df.empty or "epoch" not in df.columns:
            return
        logger.debug("Read %d epoch row(s) from %s", len(df), path)
        self.show_results(df)

    def show_results(self, df):
        """Curves, progress and tiles from YOLO's results table."""
        epochs = pd.to_numeric(df["epoch"], errors="coerce")
        if self._state == "starting":
            self._set_state("training")
        for column in [c for c, _l, _col in LOSSES] + [VAL_LOSS[0]]:
            self._set_curve(column, epochs, df.get(column))
        best_column = None
        for key, _label, _colour in SCORES:
            column = score_column(df, key)
            self._set_curve("score:" + key, epochs, df[column] if column else None)
            if key == "mAP50-95":
                best_column = column

        self._epochs_done = int(epochs.max()) if epochs.notna().any() else len(df)
        if "time" in df.columns:
            seconds = pd.to_numeric(df["time"], errors="coerce").dropna()
            self._train_seconds = float(seconds.iloc[-1]) if len(seconds) else None
        self._update_progress()

        if best_column:
            scores = pd.to_numeric(df[best_column], errors="coerce")
            if scores.notna().any():
                i = scores.idxmax()
                self.best_tile.set(f"{scores[i]:.3f}", f"epoch {int(epochs[i])}")
        if "train/seg_loss" in df.columns:
            losses = pd.to_numeric(df["train/seg_loss"], errors="coerce").dropna()
            if len(losses):
                trend = ""
                if len(losses) > 1:
                    trend = "↓ falling" if losses.iloc[-1] < losses.iloc[-2] else "↑ rising"
                self.loss_tile.set(f"{losses.iloc[-1]:.3f}", trend)

    def _set_curve(self, key, x, y):
        curve = self._curves[key]
        if y is None:
            curve.setData([], [])
            return
        y = pd.to_numeric(y, errors="coerce")
        ok = x.notna() & y.notna()
        curve.setData(x[ok].to_numpy(), y[ok].to_numpy())
        if ok.any():
            self._shade(curve, float(y[ok].max()) or 1.0)

    def _update_progress(self):
        done, total = self._epochs_done, self.total_epochs
        if not total:                          # number of epochs unknown
            if done:
                self._set_format(f"Epoch {done}")
            return
        self.progress.setRange(0, 100)
        self.progress.setValue(int(100 * min(done, total) / total))
        self._set_format(f"Epoch {done} of {total}" if done else "Waiting for the first epoch…")
        if done and self._state in ("starting", "training"):
            seconds = self._train_seconds or (time.monotonic() - self._started)
            per_epoch = seconds / done
            self.left_tile.set(f"about {_duration(per_epoch * (total - done))}",
                               f"{_duration(per_epoch)} per epoch")

    # ---------------------------------------------------------------- log
    def append_log(self, message: str):
        self.log_view.appendPlainText(message)
        last = message.strip().splitlines()[-1] if message.strip() else ""
        self.last_line.setText(last[:160])

    def show_log(self, on=True):
        self.log_view.setVisible(on)
        self.log_toggle.setText(("▾" if on else "▸") + "  Training log")
        if on:
            bar = self.log_view.verticalScrollBar()
            bar.setValue(bar.maximum())

    def open_results_folder(self):
        if self.output_dir:
            logger.info("Opening training folder %s", self.output_dir)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output_dir)))

    # --------------------------------------------------------------- stop
    def confirm_stop(self) -> bool:
        from ui.dialogs.confirm import ask_to_stop
        return ask_to_stop(
            self, "Stop Training?",
            "Training is still running. Stop it now?\n\nThe best model so far is kept "
            "(in the project's trainings folder).", stop_label="Stop Training")

    def _ask_stop(self):
        if self.training() and not self.confirm_stop():
            return
        self._on_stop()

    def reject(self):
        """Esc: same as the close button (it used to hide the window while
        training went on unseen)."""
        self.close()

    def _on_stop(self):
        self._stop_requested = True
        self.stop_btn.setText("Stopping…")
        self.stop_btn.setEnabled(False)

        if self.stop_callback:
            try:
                self.stop_callback()
            except RuntimeError as e:
                logger.debug("Stop callback skipped (worker already deleted): %s", e)

        self.append_log("🛑 Training stopped manually.")

    def closeEvent(self, event):
        if self.training() and not self.confirm_stop():
            event.ignore()
            return
        if not self._stop_requested and self._state in ("starting", "training"):
            self._on_stop()

        if self.thread is not None:
            try:
                if self.thread.isRunning():
                    logger.debug("Waiting for training thread to stop")
                    self.thread.quit()
                    self.thread.wait()
            except RuntimeError:          # thread already deleted
                pass

        self.timer.stop()
        self.hide()
        event.ignore()
