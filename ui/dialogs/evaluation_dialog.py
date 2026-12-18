"""Model -> Evaluate Model (Test Set)… and Validate Model (Validation Set)…

One window, two kinds of run, kept apart everywhere (MODES):

* evaluation: the held-out test set, never seen in training: the score to
  report;
* validation: the validation set, which picked the best epoch during
  training, so its score is a little optimistic.

The chosen set sets the window's title, badge, button and wording, and each
has its own result folder (evaluate.output_dir_for). Pick a trained model
(this project's trainings, or browse), press Evaluate / Validate: the model is
scored in the helper process (core.trainer.evaluate) on the annotated images
of that set, then the window shows

* one line on what was tested and how, and the summary metrics (precision,
  recall, F1, mask mAP50 and mAP50-95);
* tabs: "Metrics" (per class at the chosen thresholds, and the standard
  validation's box and mask table), "Curves" (the standard validation's
  curves, ui/dialogs/yolo_charts.py), "Confusion" (one matrix, at the chosen
  thresholds: ui/dialogs/evaluation_report.MixupChart), "Images" (worst
  first, with a picture of the TP / FP / FN; "Show in SegmentME" jumps
  there) and "Log";
* Settings: confidence, IoU match, NMS IoU and image size, in one row (the
  explanations are tooltips);

Results are saved next to the training run (evaluation_<model>/ or
validation_<model>/), and shown
again when the same model is picked later. Non-modal: the main window stays
usable, e.g. to fix a mask the test pointed out.
"""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QSettings, QSize, QThread, Qt, QUrl
from PyQt6.QtGui import QColor, QDesktopServices, QIcon, QPalette, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFrame,
    QHBoxLayout, QHeaderView, QLabel, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QSpinBox, QSizePolicy, QSplitter, QStackedWidget, QTableWidget,
    QTableWidgetItem, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from core.trainer import evaluate
from core.trainer.worker import EvaluationWorker
from ui.dialogs.evaluation_report import MixupChart
from ui.dialogs.eval_charts import ErrorBreakdown, MetricBars, class_counts
from ui.dialogs.yolo_charts import CurveGrid
from services import model_store
from services.logger import get_logger
from ui.dialogs.training_monitor import STYLE as MONITOR_STYLE, _tint

logger = get_logger(__name__)

BROWSE = "__browse__"
FEW_OBJECTS = 10            # a class with fewer test objects gets a rough score

STYLE = MONITOR_STYLE + """
QFrame#card { border: none; border-radius: 14px; background: palette(alternate-base); }
QFrame#card QLabel { background: transparent; }
QLabel#badge { border-radius: 12px; }
QLabel#emptyTitle { font-size: 15px; font-weight: 600; }
QLabel#problem { color: #e5484d; font-weight: 600; background: rgba(229, 72, 77, 0.10);
                 border-radius: 10px; padding: 8px 12px; }
QFrame#pictureCard { border: none; border-radius: 12px; background: palette(base); }
QFrame#pictureCard QLabel { background: transparent; }
QToolButton#segment { border: none; padding: 4px 14px; background: palette(alternate-base); }
QToolButton#segment[pos="first"] { border-top-left-radius: 8px; border-bottom-left-radius: 8px; }
QToolButton#segment[pos="last"] { border-top-right-radius: 8px; border-bottom-right-radius: 8px; }
QToolButton#segment:checked { background: palette(highlight); color: palette(highlighted-text); }
QLabel#legendChip { border-radius: 9px; padding: 2px 9px; font-size: 11px; font-weight: 600; }
QLabel#meta { font-size: 11px; }
QFrame#metrics { border: none; border-radius: 12px; background: palette(alternate-base); }
QFrame#metrics QLabel { background: transparent; }
QLabel#metricCaption { font-size: 11px; font-weight: 600; }
QLabel#metricValue { font-size: 22px; font-weight: 700; }
QLabel#metricDetail { font-size: 11px; }
QLabel#settingLabel { font-size: 12px; }
QLabel#splitBadge { border-radius: 9px; padding: 2px 10px; font-size: 11px; font-weight: 700; }
QLabel#splitNote { font-size: 11px; font-weight: 600; border-radius: 8px; padding: 5px 10px; }
"""

GOOD, OK, BAD, WARN = "#1baf7a", "#eda100", "#e5484d", "#eb6834"

# Evaluation (test set) and validation (validation set): the words and the
# colour of each, so the two are never mistaken for each other.
MODES = {
    "test": {"title": "Model evaluation", "window": "Model Evaluation: Test Set",
             "set": "Test set", "badge": "TEST SET", "verb": "Evaluate",
             "doing": "Evaluating", "done": "Not evaluated yet", "colour": "#3d9df3",
             "tip": "Held-out test images, never used in training: the score to report."},
    "val": {"title": "Model validation", "window": "Model Validation: Validation Set",
            "set": "Validation set", "badge": "VALIDATION SET", "verb": "Validate",
            "doing": "Validating", "done": "Not validated yet", "colour": WARN,
            "tip": "Validation images: they chose the best epoch during training, so "
                   "this score is a little optimistic. Report the test set."},
}
VAL_NOTE = ("Validation set: these images chose the best epoch during training, so the "
            "scores are a little optimistic.")


def mode(split) -> dict:
    """The words of `split` ("test" or "val")."""
    return MODES["test" if split == "test" else "val"]

# The test settings: (key, label, default, minimum, maximum, step, tooltip).
SETTINGS = (
    ("conf", "Confidence", evaluate.DEFAULT_CONF, 0.001, 0.99, 0.05,
     "Minimum confidence of a prediction to be counted. Use the confidence you use "
     "in Run Inference."),
    ("iou_match", "IoU match", evaluate.IOU_MATCH, 0.1, 0.95, 0.05,
     "Minimum mask IoU with an annotated object for a true positive (0.50 is usual)."),
    ("nms_iou", "NMS IoU", evaluate.NMS_IOU, 0.05, 0.95, 0.05,
     "Masks overlapping more than this are merged (non-maximum suppression), as in "
     "Run Inference."),
    ("imgsz", "Image size", 0, 0, 4096, 32,
     "Inference image size in pixels. “As trained” uses the training size."),
)
# The defaults are Ultralytics val's (0.001 / 0.50 / 0.70); the group's name
# changed with them, so values kept from the older defaults are not reused.
SETTINGS_GROUP = "evaluation_val"
SETTINGS_ORG = "SegmentME"

LEGEND = (("TP", "#1baf7a"), ("wrong class", "#eb6834"),
          ("FP", "#e5484d"), ("FN (shaded)", "#eda100"))

# The Metrics table: headers, their tooltips, the column of notes.
CLASS_HEADS = ["Class", "Images", "Instances", "TP", "FP", "FN", "Precision", "Recall",
               "F1", "Mask mAP50", "Mask mAP50-95", "Note"]
NOTE = len(CLASS_HEADS) - 1
CLASS_TIPS = {1: "Images with this class annotated", 2: "Annotated objects",
              3: "True positives: found with the right class",
              4: "False positives: predictions of this class that are not right",
              5: "False negatives: annotated, not found with the right class"}

# The summary row: caption -> tooltip.
METRICS = {"Precision": "True positives / all predictions, at the chosen confidence.",
           "Recall": "True positives / all annotated objects, at the chosen confidence.",
           "F1": "Harmonic mean of precision and recall.",
           "Mask mAP50": "Mean average precision of the masks at IoU 0.50.",
           "Mask mAP50-95": "Mean average precision of the masks over IoU 0.50 to 0.95."}


def summary(result) -> dict:
    """{caption: (value, detail)} of the summary row (also used by the report)."""
    overall, counts = result["overall"], result["counts"]
    objects = sum(r["objects"] for r in result["per_image"])
    said = counts["correct"] + counts["wrong_class"] + counts["extra"]
    p, r = overall["precision"], overall["recall"]
    f1 = evaluate.f1(p, r) if p is not None and r is not None else None
    return {"Precision": (_score(p), f"{counts['correct']} TP / {said} predictions"),
            "Recall": (_score(r), f"{counts['correct']} TP / {objects} annotated"),
            "F1": (_score(f1), f"confidence ≥ {result['conf']:g}"),
            "Mask mAP50": (_score(overall["map50"]), "IoU 0.50"),
            "Mask mAP50-95": (_score(overall["map"]), "IoU 0.50–0.95")}


def meta_line(result) -> str:
    """One line on what was tested and how (also used by the report)."""
    split = mode(result["split"])["set"].lower()
    skipped = f", {result['skipped']} unannotated left out" if result["skipped"] else ""
    return "  ·  ".join((
        Path(result["model"]).name, f"{split}, {result['images']} images{skipped}",
        f"confidence ≥ {result['conf']:g}", f"IoU match ≥ {result['iou_match']:.2f}",
        f"NMS IoU {result.get('nms_iou', evaluate.NMS_IOU):.2f}",
        f"image size {result.get('imgsz', '?')}", f"tested {result['when']}"))


class MetricStrip(QFrame):
    """The summary metrics side by side in one card, divided by thin lines."""

    def __init__(self, parent=None):
        super().__init__(parent, objectName="metrics")
        row = QHBoxLayout(self)
        row.setContentsMargins(6, 10, 6, 10)
        row.setSpacing(0)
        self.cells = {}
        for n, (caption, tip) in enumerate(METRICS.items()):
            if n:
                line = QFrame()
                line.setFrameShape(QFrame.Shape.VLine)
                line.setFixedWidth(1)
                line.setStyleSheet("background: palette(mid); border: none;")
                row.addWidget(line)
            cell = QWidget()
            cell.setToolTip(tip)
            box = QVBoxLayout(cell)
            box.setContentsMargins(16, 0, 16, 0)
            box.setSpacing(1)
            cap = QLabel(caption.upper(), objectName="metricCaption")
            cap.setForegroundRole(QPalette.ColorRole.PlaceholderText)
            cell.value = QLabel("–", objectName="metricValue")
            cell.detail = QLabel("", objectName="metricDetail")
            cell.detail.setForegroundRole(QPalette.ColorRole.PlaceholderText)
            for w in (cap, cell.value, cell.detail):
                box.addWidget(w)
            row.addWidget(cell, 1)
            self.cells[caption] = cell
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def set_result(self, result):
        for caption, (value, detail) in summary(result).items():
            self.cells[caption].value.setText(value)
            self.cells[caption].detail.setText(detail)


def _tab_style(widget) -> str:
    """Flat tabs with an underline under the open one."""
    pal = widget.palette()
    muted = pal.color(QPalette.ColorRole.PlaceholderText).name()
    text = pal.color(QPalette.ColorRole.WindowText)
    accent = pal.color(QPalette.ColorRole.Highlight).name()
    return f"""
QTabWidget::pane {{ border: none; border-top: 1px solid {_tint(text, 0.12)}; top: -1px; }}
QTabBar {{ qproperty-drawBase: 0; }}
QTabBar::tab {{ background: transparent; border: none; border-radius: 0;
               border-bottom: 2px solid transparent; padding: 7px 14px; margin-right: 6px;
               color: {muted}; }}
QTabBar::tab:selected {{ color: {text.name()}; border-bottom: 2px solid {accent};
                        font-weight: 600; background: transparent; }}
QTabBar::tab:hover:!selected {{ color: {text.name()}; background: transparent; }}
"""


def _score(value):
    return "–" if value is None else f"{value:.3f}"


def _level_colour(value):
    """Green / amber / red for a 0..1 share (None: no colour)."""
    if value is None:
        return None
    return GOOD if value >= 0.8 else OK if value >= 0.5 else BAD


def _icon(name, colour, size=18):
    try:
        import qtawesome as qta
        return qta.icon(name, color=colour).pixmap(size, size)
    except Exception:                     # an icon is a nicety, never a failure
        return QPixmap()


class _Picture(QLabel):
    """An image that keeps its aspect ratio as the label resizes."""

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(240, 180)
        self._pixmap = QPixmap()

    def set_file(self, path):
        self._pixmap = QPixmap(str(path)) if path else QPixmap()
        self._rescale()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self):
        if self._pixmap.isNull():
            self.clear()
            return
        self.setPixmap(self._pixmap.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                           Qt.TransformationMode.SmoothTransformation))


def _table(headers, stretch=0):
    """A read-only table. `stretch`: the column that takes the free width
    (None: an empty last column does, so the numbers stay close to the names)."""
    table = QTableWidget(0, len(headers) + (stretch is None))
    table.setHorizontalHeaderLabels(list(headers) + ([""] if stretch is None else []))
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(table.columnCount() - 1 if stretch is None else stretch,
                                QHeaderView.ResizeMode.Stretch)
    header.setMinimumSectionSize(64)
    header.setDefaultAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    table.horizontalHeaderItem(0).setTextAlignment(Qt.AlignmentFlag.AlignLeft
                                                   | Qt.AlignmentFlag.AlignVCenter)
    table.setShowGrid(False)
    table.setAlternatingRowColors(True)
    table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    table.verticalHeader().setDefaultSectionSize(30)
    table.setIconSize(QSize(16, 16))
    return table


def _item(value, align_right=True, colour=None, bold=False):
    item = QTableWidgetItem("–" if value is None else str(value))
    if align_right:
        item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    if colour:
        item.setForeground(QColor(colour))
    if bold:
        font = item.font()
        font.setBold(True)
        item.setFont(font)
    return item


class EvaluationDialog(QDialog):
    def __init__(self, main_window, model_path=None, split=None):
        """`split`: "test" (evaluation) or "val" (validation); None picks the
        test set, or the validation set when there are no test images."""
        super().__init__(main_window)
        self.main = main_window
        self.setWindowTitle(MODES["test"]["window"])
        wanted_split = split            # (`split` names a splitter further down)
        self.setStyleSheet(STYLE)
        self.setMinimumSize(820, 600)
        self.resize(1100, 800)
        self.project_root = Path(self._project_root() or ".")
        self.result = None
        self.result_dir = None
        self.thread = None
        self.worker = None
        self._custom_path = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(10)

        # --- what to test
        setup = QFrame(objectName="card")
        box = QVBoxLayout(setup)
        box.setContentsMargins(16, 12, 16, 12)
        box.setSpacing(10)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.title_label = QLabel(MODES["test"]["title"], objectName="title")
        row.addWidget(self.title_label)
        self.split_badge = QLabel("", objectName="splitBadge")
        row.addWidget(self.split_badge)
        row.addSpacing(14)
        self.model_box = QComboBox()
        self.model_box.setMinimumContentsLength(24)
        self.split_box = QComboBox()
        self.test_button = QPushButton("  Test")
        self.test_button.setDefault(True)
        self.test_button.setMinimumWidth(110)
        try:
            import qtawesome as qta
            self.test_button.setIcon(qta.icon("mdi6.play", color="white"))
        except Exception:
            pass
        self.test_button.clicked.connect(self.start)
        row.addWidget(QLabel("Model"))
        row.addWidget(self.model_box, 1)
        row.addSpacing(6)
        row.addWidget(QLabel("Set"))
        row.addWidget(self.split_box)
        self.settings_toggle = QToolButton()
        self.settings_toggle.setText(" Settings")
        self.settings_toggle.setCheckable(True)
        self.settings_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.settings_toggle.setToolTip("Confidence, IoU thresholds and image size of the test")
        try:
            import qtawesome as qta
            self.settings_toggle.setIcon(qta.icon("mdi6.tune-variant",
                                                  color=self.palette().buttonText().color()))
        except Exception:
            pass
        row.addWidget(self.settings_toggle)
        row.addWidget(self.test_button)
        box.addLayout(row)
        box.addWidget(self._build_settings())
        self.settings_toggle.toggled.connect(self.settings_panel.setVisible)
        self.notice = QLabel("")
        self.notice.setWordWrap(True)
        self.notice.setObjectName("problem")
        self.notice.setVisible(False)
        box.addWidget(self.notice)
        # Never taller than its content: the free space goes to the results.
        setup.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        layout.addWidget(setup)

        # --- while it runs
        self.running_card = QFrame(objectName="card")
        run_box = QVBoxLayout(self.running_card)
        run_box.setContentsMargins(18, 14, 18, 14)
        run_box.setSpacing(8)
        self.running_title = QLabel("", objectName="chartTitle")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        self.last_line = QLabel("")
        self.last_line.setTextFormat(Qt.TextFormat.PlainText)
        self.last_line.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(2000)
        self.log_view.setVisible(False)
        for w in (self.running_title, self.progress, self.last_line):
            run_box.addWidget(w)
        self.running_card.setSizePolicy(QSizePolicy.Policy.Preferred,
                                        QSizePolicy.Policy.Maximum)
        layout.addWidget(self.running_card)
        self.running_card.setVisible(False)
        self.last_line.setVisible(False)

        # --- nothing to show yet
        self.empty = QFrame(objectName="card")
        empty_box = QVBoxLayout(self.empty)
        empty_box.addStretch(1)
        big = QLabel()
        big.setAlignment(Qt.AlignmentFlag.AlignCenter)
        big.setPixmap(_icon("mdi6.chart-box-outline", "#8a8f98", 56))
        self.empty_title = empty_title = QLabel("", objectName="emptyTitle")
        empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_text = empty_text = QLabel("")
        empty_text.setWordWrap(True)
        empty_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_text.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        for w in (big, empty_title, empty_text):
            empty_box.addWidget(w)
        empty_box.addStretch(1)
        layout.addWidget(self.empty, 1)

        # --- results
        self.results = QWidget()
        rbox = QVBoxLayout(self.results)
        rbox.setContentsMargins(0, 0, 0, 0)
        rbox.setSpacing(8)
        self.about = QLabel("", objectName="meta")
        self.about.setWordWrap(True)
        self.about.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        rbox.addWidget(self.about)
        self.split_note = QLabel(VAL_NOTE, objectName="splitNote")
        self.split_note.setWordWrap(True)
        self.split_note.setStyleSheet(f"color: {WARN}; background: {_tint(WARN, 0.12)};")
        self.split_note.setVisible(False)
        rbox.addWidget(self.split_note)
        self.metrics = MetricStrip()
        self.tiles = self.metrics.cells
        rbox.addWidget(self.metrics)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tabs.tabBar().setExpanding(False)
        self.tabs.setStyleSheet(_tab_style(self))
        self.images = _table(["Image", "Instances", "TP", "FN", "FP", "Wrong class"])
        for c, tip in enumerate(("Sorted by the number of errors, worst first",
                                 "Annotated objects", "True positives: found, right class",
                                 "False negatives: annotated but not found",
                                 "False positives: predicted where nothing was annotated",
                                 "Found, but given the wrong class")):
            self.images.horizontalHeaderItem(c).setToolTip(tip)
        self.images.currentCellChanged.connect(lambda r, *_: self._show_picture(r))
        self.images.cellDoubleClicked.connect(lambda r, _c: self.show_in_app(r))
        self.picture = _Picture()
        self.show_button = QPushButton("Show in SegmentME")
        self.show_button.setAutoDefault(False)
        self.show_button.setToolTip("Open this image in the main window, e.g. to fix a mask "
                                    "(or double-click the row)")
        try:
            import qtawesome as qta
            self.show_button.setIcon(qta.icon("mdi6.open-in-app",
                                              color=self.palette().buttonText().color()))
        except Exception:
            pass
        self.show_button.clicked.connect(lambda: self.show_in_app(self.images.currentRow()))
        right = QFrame(objectName="pictureCard")
        rlay = QVBoxLayout(right)
        rlay.setContentsMargins(10, 10, 10, 10)
        rlay.setSpacing(8)
        rlay.addWidget(self.picture, 1)
        foot = QHBoxLayout()
        foot.setSpacing(6)
        for text, colour in LEGEND:
            chip = QLabel(text, objectName="legendChip")
            chip.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            chip.setStyleSheet(f"background: {_tint(colour, 0.16)}; color: {colour};")
            foot.addWidget(chip, 0, Qt.AlignmentFlag.AlignVCenter)
        foot.addStretch(1)
        foot.addWidget(self.show_button)
        rlay.addLayout(foot)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.images)
        split.addWidget(right)
        split.setChildrenCollapsible(False)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        split.setSizes([600, 500])
        self.images.setMinimumWidth(420)
        header = self.images.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.images.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.images.setWordWrap(False)
        self.classes = _table(CLASS_HEADS, stretch=NOTE)
        for c, tip in CLASS_TIPS.items():
            self.classes.horizontalHeaderItem(c).setToolTip(tip)
        self.classes.horizontalHeaderItem(NOTE).setTextAlignment(Qt.AlignmentFlag.AlignLeft
                                                              | Qt.AlignmentFlag.AlignVCenter)
        self.classes.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.mixups = MixupChart()
        from ui.dialogs import plot_export
        for table, name, title in ((self.classes, "metrics_per_class_table", "Metrics per class"),
                                   (self.images, "images_table", "Images")):
            plot_export.attach(table, name,
                               lambda t=table: plot_export.table_frame(t),
                               lambda t=table, ti=title: plot_export.table_figure(t, ti))
        self._build_result_pages()
        self.images_page = split
        for page, text, tip in (
                (self.metrics_page, "Metrics", "Precision, recall, F1 and mAP per class"),
                (self.curves_page, "Curves", "Precision-recall and confidence curves"),
                (self.confusion_page, "Confusion", "Which classes are mistaken for which"),
                (split, "Images", "Every image, the one with the most errors first"),
                (self.log_view, "Log", "What the test printed")):
            self.tabs.addTab(page, text)
            self.tabs.setTabToolTip(self.tabs.count() - 1, tip)
        rbox.addWidget(self.tabs, 1)
        layout.addWidget(self.results, 1)
        self.results.setVisible(False)

        buttons = QHBoxLayout()
        self.folder_button = QPushButton("Open results folder")
        try:
            import qtawesome as qta
            self.folder_button.setIcon(qta.icon("mdi6.folder-open-outline",
                                                color=self.palette().buttonText().color()))
        except Exception:
            pass
        self.folder_button.setAutoDefault(False)
        self.folder_button.clicked.connect(self.open_folder)
        self.folder_button.setEnabled(False)
        buttons.addWidget(self.folder_button)
        buttons.addStretch(1)
        self.close_button = QPushButton("Close")
        self.close_button.setAutoDefault(False)
        self.close_button.clicked.connect(self.close)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)

        self._fill_models(model_path)
        self._fill_splits(wanted_split)
        self._apply_mode()
        self.model_box.activated.connect(self._model_activated)
        self.model_box.currentIndexChanged.connect(lambda _i: self._load_saved())
        self.split_box.currentIndexChanged.connect(lambda _i: self._split_changed())
        self._check_export()
        self._load_saved()

    # ------------------------------------------------------------- setup
    @staticmethod
    def _section(title, note=None):
        """A bold section title over a small grey note."""
        box = QVBoxLayout()
        box.setSpacing(2)
        box.addWidget(QLabel(title, objectName="chartTitle"))
        if note is not None:
            box.addWidget(note)
        return box

    @staticmethod
    def _chart_card(*widgets):
        card = QFrame(objectName="pictureCard")
        box = QVBoxLayout(card)
        box.setContentsMargins(14, 10, 14, 10)
        box.setSpacing(6)
        for widget in widgets:
            box.addWidget(widget, 1 if isinstance(widget, (MixupChart, CurveGrid, MetricBars,
                                                            ErrorBreakdown)) else 0)
        return card

    def _build_result_pages(self):
        """The Metrics, Curves and Confusion tabs. The standard validation
        (core/trainer/evaluate.yolo_validation) fills the second table, the
        curves."""
        def note():
            label = QLabel("", objectName="meta")
            label.setWordWrap(True)
            label.setForegroundRole(QPalette.ColorRole.PlaceholderText)
            return label

        # --- Metrics: one table at the chosen thresholds, and its bars
        self.classes_note = note()
        self.metric_bars = MetricBars()
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 12, 0, 0)
        box.setSpacing(8)
        box.addLayout(self._section("Metrics per class", self.classes_note))
        box.addWidget(self.classes)
        box.addSpacing(4)
        box.addWidget(self._chart_card(self.metric_bars), 1)
        self.metrics_page = self.classes_page = page

        # --- Curves (or why there are none)
        self.yolo_curves = CurveGrid()
        self.yolo_missing = QLabel("")
        self.yolo_missing.setWordWrap(True)
        self.yolo_missing.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.yolo_missing.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        self.yolo_note = note()
        scroll = QScrollArea()
        scroll.setWidget(self._chart_card(self.yolo_curves, self.yolo_note))
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.yolo_stack = QStackedWidget()
        self.yolo_stack.addWidget(scroll)
        self.yolo_stack.addWidget(self.yolo_missing)
        self.yolo_stack.setContentsMargins(0, 8, 0, 0)
        self.curves_page = self.yolo_page = QWidget()
        wrap = QVBoxLayout(self.curves_page)
        wrap.setContentsMargins(0, 10, 0, 0)
        wrap.addWidget(self.yolo_stack)

        # --- Confusion: at the chosen thresholds (as the summary and Metrics), so
        # one matrix; the standard validation's one (all predictions down to
        # confidence 0.001) would disagree with it and is not shown.
        self.confusion_note = note()
        mix_hint = QLabel("Rows: annotated class · columns: predicted class · % of the row "
                          "&nbsp;&nbsp;<span style='color:#1baf7a'>■</span> correct &nbsp;"
                          "<span style='color:#e5484d'>■</span> confused or FP &nbsp;"
                          "<span style='color:#eda100'>■</span> FN")
        mix_hint.setToolTip("Point at a cell for what it means.")
        mix_hint.setTextFormat(Qt.TextFormat.RichText)
        mix_hint.setWordWrap(True)
        mix_hint.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        self.confusion_page = QWidget()
        row = QVBoxLayout(self.confusion_page)
        row.setContentsMargins(0, 12, 0, 0)
        row.setSpacing(8)
        row.addWidget(self.confusion_note)
        self.breakdown = ErrorBreakdown()
        charts = QHBoxLayout()
        charts.setSpacing(10)
        mix_title = QLabel("<b>Confusion matrix</b>")
        charts.addWidget(self._chart_card(mix_title, mix_hint, self.mixups), 3)
        charts.addWidget(self._chart_card(QLabel("<b>Errors per class</b>"), self.breakdown), 2)
        row.addLayout(charts, 1)
        self.mix_page = self.confusion_page

    def _fill_yolo(self, result):
        yolo = result.get("yolo") or {}
        if not yolo.get("table") or "curves" not in yolo:
            self.yolo_missing.setText(
                f"The curves could not be computed: {yolo['error']}" if yolo.get("error") else
                f"No curves for this run yet: press {mode(result.get('split'))['verb']} to "
                "compute them (precision-recall and confidence curves).")
            self.yolo_stack.setCurrentIndex(1)
            self.yolo_curves.set_curves([])
            return
        self.yolo_stack.setCurrentIndex(0)
        speed = yolo.get("speed") or {}
        self.yolo_note.setText("  ·  ".join(
            ["Ultralytics val on the same images: all predictions (confidence ≥ 0.001)",
             "NMS IoU 0.70"]
            + ([f"{speed.get('preprocess', 0):.1f} ms preprocess, "
                f"{speed.get('inference', 0):.1f} ms inference, "
                f"{speed.get('postprocess', 0):.1f} ms postprocess per image"]
               if speed else [])))
        self.yolo_note.setToolTip("A curve runs over every confidence; the dashed line is "
                                  "the confidence you chose.")
        self.yolo_curves.set_curves(yolo.get("curves"), conf=result.get("conf"))

    def _build_settings(self):
        """The hidden panel with the test settings (remembered between uses)."""
        self.settings_panel = QWidget()
        grid = QHBoxLayout(self.settings_panel)
        grid.setContentsMargins(0, 2, 0, 0)
        grid.setSpacing(6)
        stored = QSettings(SETTINGS_ORG, SETTINGS_ORG)
        self.setting_boxes = {}
        for key, label, default, low, high, step, help_text in SETTINGS:
            if isinstance(default, float):
                spin = QDoubleSpinBox()
                spin.setDecimals(3 if key == "conf" else 2)     # conf goes down to 0.001
            else:
                spin = QSpinBox()
                spin.setSpecialValueText("As trained")
            spin.setRange(low, high)
            spin.setSingleStep(step)
            spin.setMinimumWidth(96)
            try:
                value = type(default)(stored.value(f"{SETTINGS_GROUP}/{key}", default))
            except (TypeError, ValueError):
                value = default
            spin.setValue(value)
            spin.setToolTip(help_text)
            spin.valueChanged.connect(lambda v, k=key: self._remember(k, v))
            name = QLabel(label, objectName="settingLabel")
            name.setToolTip(help_text)
            name.setForegroundRole(QPalette.ColorRole.PlaceholderText)
            grid.addWidget(name)
            grid.addWidget(spin)
            grid.addSpacing(16)
            self.setting_boxes[key] = spin
        grid.addStretch(1)
        self.settings_panel.setVisible(False)
        return self.settings_panel

    @staticmethod
    def _remember(key, value):
        QSettings(SETTINGS_ORG, SETTINGS_ORG).setValue(f"{SETTINGS_GROUP}/{key}", value)

    def settings(self) -> dict:
        """The test settings as request keys (imgsz 0: as trained)."""
        return {key: self.setting_boxes[key].value() for key, *_rest in SETTINGS}

    def _project_root(self):
        return (getattr(self.main, "project_root", None)
                or getattr(getattr(self.main, "state_manager", None), "project_root", None))

    def _fill_models(self, chosen=None):
        self.model_box.clear()
        for weights in model_store.trained_models(self.project_root):
            run = weights.parent.parent
            self.model_box.addItem(f"{run.parent.name} / {run.name}", str(weights))
            self.model_box.setItemData(self.model_box.count() - 1, str(weights),
                                       Qt.ItemDataRole.ToolTipRole)
        if chosen and self.model_box.findData(str(chosen)) < 0:
            self.model_box.insertItem(0, f"Custom: {Path(chosen).name}", str(chosen))
        self.model_box.insertSeparator(self.model_box.count())
        self.model_box.addItem("Browse for a model (.pt)…", BROWSE)
        index = self.model_box.findData(str(chosen)) if chosen else 0
        self.model_box.setCurrentIndex(max(index, 0))

    def _fill_splits(self, split=None):
        self.split_box.clear()
        self.split_counts = {}
        for key in ("test", "val"):
            images, skipped = evaluate.split_images(self.project_root, key)
            self.split_counts[key] = len(images)
            self.split_box.addItem(f"{MODES[key]['set']} ({len(images)} annotated)", key)
            self.split_box.setItemData(
                self.split_box.count() - 1,
                f"{MODES[key]['tip']}\n{len(images)} annotated, {skipped} not annotated "
                "yet (left out).", Qt.ItemDataRole.ToolTipRole)
        if split is None:               # no choice made: the test set, if it has images
            split = "test" if self.split_counts["test"] else "val"
        self.split_box.setCurrentIndex(max(self.split_box.findData(split), 0))

    def split(self) -> str:
        """"test" (evaluation) or "val" (validation)."""
        return self.split_box.currentData() or "test"

    def _apply_mode(self):
        """Title, badge, button and wording of the chosen set."""
        words = mode(self.split())
        self.setWindowTitle(words["window"])
        self.title_label.setText(words["title"])
        self.title_label.setToolTip(words["tip"])
        self.split_badge.setText(words["badge"])
        self.split_badge.setToolTip(words["tip"])
        self.split_badge.setStyleSheet(f"color: {words['colour']}; "
                                       f"background: {_tint(words['colour'], 0.16)};")
        self.test_button.setText(f"  {words['verb']}")
        self.test_button.setToolTip(f"{words['verb']} the model on the "
                                    f"{words['set'].lower()}")
        self.empty_title.setText(words["done"])
        self.empty_text.setText(
            f"Choose a model and press <b>{words['verb']}</b>. It takes from seconds to "
            "a few minutes, and the results are kept for next time.")

    def _split_changed(self):
        logger.info("Test Trained Model: switched to the %s", mode(self.split())["set"])
        self._apply_mode()
        self._check_export()
        self._load_saved()

    def _model_activated(self, index):
        if self.model_box.itemData(index) != BROWSE:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Choose a trained model",
                                              str(self.project_root), "YOLO model (*.pt)")
        if path:
            logger.info("Test Trained Model: browsed to %s", path)
            self._fill_models(path)
        else:
            self.model_box.setCurrentIndex(0)

    def model_path(self):
        data = self.model_box.currentData()
        return None if data in (None, BROWSE) else data

    def _check_export(self):
        """Say what stops a test (no export) or makes it stale."""
        problems = []
        if not (self.project_root / "data.yaml").is_file():
            problems.append("Export the annotations first (File → Export Annotations, "
                            "format YOLO): the test reads the exported masks.")
        elif self._export_outdated():
            problems.append("Your masks changed since the last export; the test uses the "
                            "exported ones. Export again to test on the current masks.")
        elif not getattr(self, "split_counts", {}).get(self.split()):
            words = mode(self.split())
            problems.append(f"The {words['set'].lower()} has no annotated images. Export "
                            "again with a share for it (File → Export Annotations), or "
                            "choose the other set.")
        if not self.model_box.count() or self.model_path() is None:
            problems.append("No trained model in this project yet (Model → Train Custom "
                            "Model), or browse for one.")
        self.notice.setText("\n".join(problems))
        self.notice.setVisible(bool(problems))

    def _export_outdated(self) -> bool:
        exported = self.project_root / "data.yaml"
        try:
            db = Path(self.main.state_manager.db.db_path)
            changed = max(p.stat().st_mtime for p in (db, db.with_name(db.name + "-wal"))
                          if p.exists())
            return changed > exported.stat().st_mtime + 5
        except (AttributeError, OSError, ValueError):
            return False

    def _show_state(self, state):
        """'empty' (nothing tested), 'running' or 'results'."""
        self.empty.setVisible(state == "empty")
        self.running_card.setVisible(state == "running")
        self.results.setVisible(state == "results")

    def _load_saved(self):
        """Show the last results of the chosen model, if it was tested before."""
        path = self.model_path()
        self._show_state("empty")
        self.folder_button.setEnabled(False)
        if not path:
            return
        result, out = evaluate.saved_result_for(path, self.project_root, self.split())
        if result:
            logger.info("Showing the saved %s results of %s from %s",
                        mode(self.split())["set"].lower(), path, out)
            self.show_result(result, out)

    # -------------------------------------------------------------- run
    def running(self) -> bool:
        try:
            return self.thread is not None and self.thread.isRunning()
        except RuntimeError:
            return False

    def start(self):
        path = self.model_path()
        if (path is None or not (self.project_root / "data.yaml").is_file()
                or not self.split_counts.get(self.split()) or self.running()):
            self._check_export()
            return
        out = evaluate.output_dir_for(path, self.project_root, self.split())
        request = {"model": path, "data": str(self.project_root / "data.yaml"),
                   "split": self.split(), "output_dir": str(out),
                   "device": "auto", **self.settings()}
        logger.info("Test Trained Model: %s on the %s images -> %s (settings %s)", path,
                    request["split"], out, self.settings())
        self.result_dir = out
        self.log_view.clear()
        self._show_state("running")
        self.running_title.setText(f"{mode(self.split())['doing']} "
                                   f"{self.model_box.currentText()} on the "
                                   f"{mode(self.split())['set'].lower()}…")
        self.progress.setVisible(True)
        self.last_line.setText("Starting…")
        self.last_line.setVisible(True)
        self.test_button.setEnabled(False)
        self.model_box.setEnabled(False)
        self.split_box.setEnabled(False)

        self.thread = QThread(self)
        self.worker = EvaluationWorker(request)
        self.worker.moveToThread(self.thread)
        self.worker.log_signal.connect(self._log)
        self.worker.finished_signal.connect(self._finished)
        self.worker.finished_signal.connect(self.thread.quit)
        self.worker.finished_signal.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.started.connect(self.worker.run)
        self.thread.start()

    def _log(self, line):
        self.log_view.appendPlainText(line)
        self.last_line.setText(line.strip()[:160])
        self.last_line.setVisible(True)

    def _finished(self):
        outcome = getattr(self.worker, "outcome", None)
        self.progress.setVisible(False)
        self.test_button.setEnabled(True)
        self.model_box.setEnabled(True)
        self.split_box.setEnabled(True)
        result = evaluate.load_result(self.result_dir) if outcome == "finished" else None
        logger.info("Test Trained Model ended: %s", outcome)
        if result:
            self.last_line.setVisible(False)
            self.show_result(result, self.result_dir)
            return
        reason = next((line for line in reversed(self.log_view.toPlainText().splitlines())
                       if "failed" in line.lower()), "")
        self.notice.setText(("Stopped." if outcome == "stopped" else "The run did not finish. ")
                            + reason.replace("Evaluation failed: ", ""))
        self.notice.setVisible(True)
        self._show_state("results")
        self.tabs.setCurrentWidget(self.log_view)
        self.about.setText("")

    def stop(self):
        if self.running() and self.worker is not None:
            try:
                self.worker.stop()
            except RuntimeError:
                pass
            self.thread.quit()
            self.thread.wait(10000)

    def closeEvent(self, event):
        self.stop()
        super().closeEvent(event)

    # ---------------------------------------------------------- results
    def show_result(self, result, out):
        self.result, self.result_dir = result, Path(out)
        self.metrics.set_result(result)
        self.about.setText(meta_line(result))
        self.split_note.setVisible(result.get("split", "test") != "test")
        self._fill_images(result)
        self._fill_classes(result)
        self._fill_mixups(result)
        self._fill_yolo(result)
        self._show_state("results")
        self.folder_button.setEnabled(True)
        self.tabs.setCurrentWidget(self.metrics_page)
        if self.images.rowCount():
            self.images.selectRow(0)

    def _fill_images(self, result):
        rows = result["per_image"]
        self.images.setRowCount(len(rows))
        looks = {"correct": GOOD, "missed": OK, "extra": BAD, "wrong_class": WARN}
        for r, row in enumerate(rows):
            wrong = row.get("missed", 0) + row.get("extra", 0) + row.get("wrong_class", 0)
            name = _item(Path(row["image"]).name, align_right=False)
            name.setIcon(QIcon(_icon("mdi6.check-circle" if not wrong else "mdi6.alert-circle",
                                     GOOD if not wrong else BAD if wrong > 2 else OK, 16)))
            self.images.setItem(r, 0, name)
            for c, key in enumerate(("objects", "correct", "missed", "extra", "wrong_class"),
                                    start=1):
                n = row.get(key, 0) or 0
                self.images.setItem(r, c, _item(n, colour=looks.get(key) if n else None,
                                                bold=bool(n) and key != "objects"))

    def _fill_classes(self, result):
        """One row per class and "all" first: counts and metrics at the chosen
        thresholds; and the same as bars."""
        counts = class_counts(result)
        overall, totals = result["overall"], result["counts"]
        objects = sum(r["objects"] for r in result["per_image"])
        said = totals["correct"] + totals["wrong_class"] + totals["extra"]
        rows = [{"name": "all", "images": result["images"], "objects": objects,
                 "tp": totals["correct"], "fp": said - totals["correct"],
                 "fn": objects - totals["correct"], "precision": overall["precision"],
                 "recall": overall["recall"], "map50": overall["map50"],
                 "map": overall["map"], "note": ""}]
        for row in result["classes"]:
            c = counts[row["name"]]
            note = ("no instances in these images" if not row["objects"] else
                    f"n < {FEW_OBJECTS}: uncertain" if row["objects"] < FEW_OBJECTS else "")
            rows.append({"name": row["name"], "images": row.get("images"),
                         "objects": row["objects"], "tp": c["tp"], "fp": c["fp"],
                         "fn": row["objects"] - c["tp"], "precision": row["precision"],
                         "recall": row["recall"], "map50": row["map50"], "map": row["map"],
                         "note": note})
        for name in result.get("not_scored") or []:
            rows.append({"name": name, "note": "not scored: not a class of the model"})
        self.classes.setRowCount(len(rows))
        bars = []
        for r, row in enumerate(rows):
            p, rec = row.get("precision"), row.get("recall")
            f1 = evaluate.f1(p, rec) if p is not None and rec is not None else None
            values = [row["name"], row.get("images"), row.get("objects"), row.get("tp"),
                      row.get("fp"), row.get("fn"), _score(p), _score(rec), _score(f1),
                      _score(row.get("map50")), _score(row.get("map")), row["note"]]
            raw = {6: p, 7: rec, 8: f1, 9: row.get("map50"), 10: row.get("map")}
            for c, value in enumerate(values):
                item = _item(value, align_right=c not in (0, NOTE), bold=r == 0)
                if raw.get(c) is not None:       # unrounded, for Export data…
                    item.setData(Qt.ItemDataRole.UserRole, float(raw[c]))
                self.classes.setItem(r, c, item)
            if "tp" in row and row["objects"]:
                bars.append((row["name"], {"Precision": p, "Recall": rec, "F1": f1,
                                           "Mask mAP50": row["map50"],
                                           "Mask mAP50-95": row["map"]}))
        self.classes.setColumnHidden(NOTE, not any(row["note"] for row in rows))
        self._fit_height(self.classes, 10)
        self.metric_bars.set_rows(bars)
        self.classes_note.setText(
            f"Masks · confidence ≥ {result['conf']:g} · IoU match ≥ "
            f"{result['iou_match']:.2f} · NMS IoU "
            f"{result.get('nms_iou', evaluate.NMS_IOU):.2f} · mAP over all confidences, "
            f"as COCO (101 points, IoU 0.50–0.95)")

    @staticmethod
    def _fit_height(table, most):
        """As tall as its rows (at most `most`, then it scrolls)."""
        header = table.horizontalHeader().sizeHint().height() or 32
        rows = max(1, min(table.rowCount(), most))
        table.setFixedHeight(header + rows * table.verticalHeader().defaultSectionSize() + 4)

    def _fill_mixups(self, result):
        self.mixups.set_result(result)
        self.breakdown.set_result(result)
        self.confusion_note.setText(
            f"Matched objects · confidence ≥ {result['conf']:g} · IoU match ≥ "
            f"{result['iou_match']:.2f} · NMS IoU "
            f"{result.get('nms_iou', evaluate.NMS_IOU):.2f}")

    def _show_picture(self, row):
        if self.result is None or not 0 <= row < len(self.result["per_image"]):
            self.picture.set_file(None)
            return
        self.picture.set_file(self.result_dir / self.result["per_image"][row]["picture"])

    def show_in_app(self, row):
        """Jump the main window to the image of `row` (to look at or fix it)."""
        if self.result is None or not 0 <= row < len(self.result["per_image"]):
            return
        target = Path(self.result["per_image"][row]["image"])
        paths = list(getattr(self.main.state_manager, "image_paths", []) or [])
        index = next((i for i, p in enumerate(paths) if Path(p).name == target.name), -1)
        if index < 0:
            self.notice.setText(f"{target.name} is not in the open project.")
            self.notice.setVisible(True)
            return
        logger.info("Test Trained Model: showing %s in the main window", target.name)
        self.main.go_to_image(index)
        self.main.raise_()
        self.main.activateWindow()

    def open_folder(self):
        if self.result_dir and Path(self.result_dir).is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result_dir)))
