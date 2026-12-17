"""Model -> Test Trained Model…: how good is a model, on images it never saw?

Pick a trained model (this project's trainings, or browse), press Test: the
model is scored in the helper process (core.trainer.evaluate) on the
annotated test images, then the window shows

* four tiles: objects found, masks that were right, mask score (mAP50-95), mAP50;
* per class, the images worst first with a picture of what was right and
  wrong ("Show in SegmentME" jumps there), and which classes are mixed up
  (a painted grid, ui/dialogs/evaluation_report.py);
* Settings: confidence, overlap to count as found, merging, image size;
* Save as PNG…: the results as one page (evaluation_report.save_report).

Results are saved next to the training run (evaluation_<model>/), and shown
again when the same model is picked later. Non-modal: the main window stays
usable, e.g. to fix a mask the test pointed out.
"""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QSettings, QSize, QThread, Qt, QUrl
from PyQt6.QtGui import QColor, QDesktopServices, QIcon, QPalette, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QHeaderView, QLabel, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox,
    QSizePolicy, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from core.trainer import evaluate
from core.trainer.worker import EvaluationWorker
from ui.dialogs.evaluation_report import MixupChart, save_report
from services import model_store
from services.logger import get_logger
from ui.dialogs.training_monitor import STYLE as MONITOR_STYLE, _Stat, _tint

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
QLabel#legendChip { border-radius: 9px; padding: 2px 9px; font-size: 11px; font-weight: 600; }
"""

GOOD, OK, BAD, WARN = "#1baf7a", "#eda100", "#e5484d", "#eb6834"

# The test settings: (key, label, default, minimum, maximum, step, help).
SETTINGS = (
    ("conf", "Confidence", evaluate.DEFAULT_CONF, 0.01, 0.99, 0.05,
     "Masks the model is less sure of than this are not counted. Higher: fewer extra "
     "masks, more missed objects. Use the confidence you use in Run Inference."),
    ("iou_match", "Overlap to count as found", evaluate.IOU_MATCH, 0.1, 0.95, 0.05,
     "How much a mask must overlap the annotated object to count as finding it "
     "(0.5 = half, the usual choice). Higher asks for tighter outlines."),
    ("nms_iou", "Merge overlapping masks above", evaluate.NMS_IOU, 0.05, 0.95, 0.05,
     "Two masks of the model overlapping more than this are one object: the less "
     "sure one is dropped, as in Run Inference. Lower merges more."),
    ("imgsz", "Image size", 0, 0, 4096, 32,
     "The size the images are shrunk to for the model. “As trained” (the lowest "
     "value) uses the size it learned at, usually best. Larger finds smaller objects "
     "but is slower."),
)
SETTINGS_GROUP = "evaluation"
SETTINGS_ORG = "SegmentME"

LEGEND = (("found", "#1baf7a"), ("wrong class", "#eb6834"),
          ("extra", "#e5484d"), ("missed (shaded)", "#eda100"))

TILE_LOOK = {"Objects found": ("mdi6.magnify-scan", "#1baf7a"),
             "Masks that were right": ("mdi6.check-decagram-outline", "#2a78d6"),
             "Mask score (mAP50-95)": ("mdi6.trophy-outline", "#a07cff"),
             "mAP50": ("mdi6.target", "#eb6834")}


def _percent(value):
    return "–" if value is None else f"{100 * value:.0f}%"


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


def _badge(name, colour, box=44, size=24):
    """A rounded, tinted square with an icon (as the tiles have)."""
    badge = QLabel(objectName="badge")
    badge.setFixedSize(box, box)
    badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
    badge.setStyleSheet(f"background: {_tint(colour, 0.16)};")
    badge.setPixmap(_icon(name, colour, size))
    return badge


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


def _table(headers):
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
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
    def __init__(self, main_window, model_path=None):
        super().__init__(main_window)
        self.main = main_window
        self.setWindowTitle("Test Trained Model")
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
        box.setContentsMargins(18, 16, 18, 16)
        box.setSpacing(12)
        head = QHBoxLayout()
        head.setSpacing(14)
        head.addWidget(_badge("mdi6.clipboard-check-outline", "#a07cff"), 0,
                       Qt.AlignmentFlag.AlignTop)
        words = QVBoxLayout()
        words.setSpacing(2)
        title = QLabel("Model evaluation", objectName="title")
        intro = QLabel("Instance segmentation metrics on held-out annotated images (the test "
                       "split of your export): recall, precision, mask mAP50 and mAP50-95.")
        intro.setWordWrap(True)
        intro.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        words.addWidget(title)
        words.addWidget(intro)
        head.addLayout(words, 1)
        box.addLayout(head)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.model_box = QComboBox()
        self.model_box.setMinimumContentsLength(30)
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
        row.addWidget(QLabel("Model:"))
        row.addWidget(self.model_box, 1)
        row.addWidget(QLabel("Images:"))
        row.addWidget(self.split_box)
        self.settings_toggle = QToolButton()
        self.settings_toggle.setText(" Settings")
        self.settings_toggle.setCheckable(True)
        self.settings_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.settings_toggle.setToolTip("Confidence, overlap and image size of the test")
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
        self.running_title = QLabel("Testing…", objectName="chartTitle")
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
        empty_title = QLabel("Not tested yet", objectName="emptyTitle")
        empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_text = QLabel("Choose a model and press <b>Test</b>. It takes from seconds to "
                            "a few minutes, and the results are kept for next time.")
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
        rbox.setSpacing(10)
        tiles = QHBoxLayout()
        tiles.setSpacing(10)
        self.tiles = {}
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
            self.tiles[caption] = tile
            tiles.addWidget(tile, 1)
        rbox.addLayout(tiles)
        self.about = QLabel("")
        self.about.setWordWrap(True)
        self.about.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        rbox.addWidget(self.about)

        self.tabs = QTabWidget()
        self.images = _table(["Image", "Objects", "Found", "Missed", "Extra", "Wrong class"])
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
        self.classes = _table(["Class", "Objects", "Found", "Masks right", "mAP50",
                               "mAP50-95", "Note"])
        self.mixups = MixupChart()
        mix_page = QWidget()
        mix_row = QHBoxLayout(mix_page)
        mix_row.setContentsMargins(0, 6, 0, 0)
        mix_row.setSpacing(12)
        chart_card = QFrame(objectName="card")
        chart_box = QVBoxLayout(chart_card)
        chart_box.setContentsMargins(16, 12, 16, 12)
        mix_hint = QLabel("Each row is what objects were annotated as, each column what the "
                          "model said; the % is of the row. <span style='color:#1baf7a'>"
                          "■</span> right &nbsp; <span style='color:#e5484d'>■</span> mixed up "
                          "or extra &nbsp; <span style='color:#eda100'>■</span> missed. "
                          "Point at a cell for what it means.")
        mix_hint.setTextFormat(Qt.TextFormat.RichText)
        mix_hint.setWordWrap(True)
        mix_hint.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        chart_box.addWidget(mix_hint)
        chart_box.addWidget(self.mixups, 1)
        mix_row.addWidget(chart_card, 1)
        self.mix_page = mix_page
        for page, text, icon in ((split, "Images (worst first)", "mdi6.image-multiple-outline"),
                                 (self.classes, "Per class", "mdi6.shape-outline"),
                                 (mix_page, "Mix-ups", "mdi6.swap-horizontal"),
                                 (self.log_view, "Log", "mdi6.text-box-outline")):
            self.tabs.addTab(page, text)
            try:
                import qtawesome as qta
                self.tabs.setTabIcon(self.tabs.count() - 1, qta.icon(
                    icon, color=self.palette().windowText().color()))
            except Exception:
                pass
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
        self.png_button = QPushButton("Save as PNG…")
        self.png_button.setToolTip("Save the results as one picture (scores, classes, "
                                   "mix-ups and the worst images) to share or print")
        try:
            import qtawesome as qta
            self.png_button.setIcon(qta.icon("mdi6.image-outline",
                                             color=self.palette().buttonText().color()))
        except Exception:
            pass
        self.png_button.setAutoDefault(False)
        self.png_button.clicked.connect(self.save_png)
        self.png_button.setEnabled(False)
        buttons.addWidget(self.png_button)
        buttons.addStretch(1)
        self.close_button = QPushButton("Close")
        self.close_button.setAutoDefault(False)
        self.close_button.clicked.connect(self.close)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)

        self._fill_models(model_path)
        self._fill_splits()
        self.model_box.activated.connect(self._model_activated)
        self.model_box.currentIndexChanged.connect(lambda _i: self._load_saved())
        self._check_export()
        self._load_saved()

    # ------------------------------------------------------------- setup
    def _build_settings(self):
        """The hidden panel with the test settings (remembered between uses)."""
        self.settings_panel = QWidget()
        grid = QGridLayout(self.settings_panel)
        grid.setContentsMargins(0, 4, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)
        stored = QSettings(SETTINGS_ORG, SETTINGS_ORG)
        self.setting_boxes = {}
        for r, (key, label, default, low, high, step, help_text) in enumerate(SETTINGS):
            if isinstance(default, float):
                spin = QDoubleSpinBox()
                spin.setDecimals(2)
            else:
                spin = QSpinBox()
                spin.setSpecialValueText("As trained")
            spin.setRange(low, high)
            spin.setSingleStep(step)
            spin.setMinimumWidth(110)
            try:
                value = type(default)(stored.value(f"{SETTINGS_GROUP}/{key}", default))
            except (TypeError, ValueError):
                value = default
            spin.setValue(value)
            spin.setToolTip(help_text)
            spin.valueChanged.connect(lambda v, k=key: self._remember(k, v))
            note = QLabel(help_text)
            note.setWordWrap(True)
            note.setForegroundRole(QPalette.ColorRole.PlaceholderText)
            grid.addWidget(QLabel(label + ":"), r, 0)
            grid.addWidget(spin, r, 1)
            grid.addWidget(note, r, 2)
            self.setting_boxes[key] = spin
        reset = QPushButton("Defaults")
        reset.setAutoDefault(False)
        reset.clicked.connect(self.reset_settings)
        grid.addWidget(reset, len(SETTINGS), 1)
        grid.setColumnStretch(2, 1)
        self.settings_panel.setVisible(False)
        return self.settings_panel

    @staticmethod
    def _remember(key, value):
        QSettings(SETTINGS_ORG, SETTINGS_ORG).setValue(f"{SETTINGS_GROUP}/{key}", value)

    def reset_settings(self):
        for key, _label, default, *_rest in SETTINGS:
            self.setting_boxes[key].setValue(default)
        logger.info("Test Trained Model: settings back to the defaults")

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

    def _fill_splits(self):
        self.split_box.clear()
        for split, word in (("test", "Test images"), ("val", "Validation images")):
            images, skipped = evaluate.split_images(self.project_root, split)
            text = f"{word} ({len(images)} annotated)"
            self.split_box.addItem(text, split)
            self.split_box.setItemData(
                self.split_box.count() - 1,
                f"{len(images)} annotated, {skipped} not annotated yet (left out)."
                + ("" if split == "test" else "\nThe validation images chose the best epoch "
                   "during training, so the score on them is a little too good."),
                Qt.ItemDataRole.ToolTipRole)
        if not evaluate.split_images(self.project_root, "test")[0]:
            self.split_box.setCurrentIndex(1)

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
        self.png_button.setEnabled(False)
        if not path:
            return
        out = evaluate.output_dir_for(path, self.project_root)
        result = evaluate.load_result(out)
        if result:
            logger.info("Showing the saved test results of %s from %s", path, out)
            self.show_result(result, out)

    # -------------------------------------------------------------- run
    def running(self) -> bool:
        try:
            return self.thread is not None and self.thread.isRunning()
        except RuntimeError:
            return False

    def start(self):
        path = self.model_path()
        if path is None or not (self.project_root / "data.yaml").is_file() or self.running():
            self._check_export()
            return
        out = evaluate.output_dir_for(path, self.project_root)
        request = {"model": path, "data": str(self.project_root / "data.yaml"),
                   "split": self.split_box.currentData(), "output_dir": str(out),
                   "device": "auto", **self.settings()}
        logger.info("Test Trained Model: %s on the %s images -> %s (settings %s)", path,
                    request["split"], out, self.settings())
        self.result_dir = out
        self.log_view.clear()
        self._show_state("running")
        self.running_title.setText(f"Testing {self.model_box.currentText()}…")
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
        self.notice.setText(("Stopped." if outcome == "stopped" else "The test did not finish. ")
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
        overall, counts = result["overall"], result["counts"]
        objects = sum(r["objects"] for r in result["per_image"])
        said = counts["correct"] + counts["wrong_class"] + counts["extra"]
        self.tiles["Objects found"].set(_percent(overall["recall"]),
                                        f"{counts['correct']} of {objects}")
        self.tiles["Masks that were right"].set(_percent(overall["precision"]),
                                                f"{counts['correct']} of {said}")
        self.tiles["Mask score (mAP50-95)"].set(_score(overall["map"]), "0 to 1, higher is better")
        self.tiles["mAP50"].set(_score(overall["map50"]), "outlines roughly right")
        split = "test" if result["split"] == "test" else "validation"
        self.about.setText(
            f"{Path(result['model']).name}, tested {result['when']} on {result['images']} "
            f"annotated {split} images ({result['skipped']} not annotated, left out). "
            f"A mask counts as found when it overlaps the annotated object by "
            f"{result['iou_match']:.0%} or more and scores at least {result['conf']:g}; "
            f"masks overlapping more than {result.get('nms_iou', evaluate.NMS_IOU):.0%} "
            f"were merged; image size {result.get('imgsz', '?')}.")
        self._fill_images(result)
        self._fill_classes(result)
        self._fill_mixups(result)
        self._show_state("results")
        self.folder_button.setEnabled(True)
        self.png_button.setEnabled(True)
        self.tabs.setCurrentIndex(0)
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
        rows = result["classes"]
        self.classes.setRowCount(len(rows))
        for r, row in enumerate(rows):
            note = ""
            if not row["objects"]:
                note = "none in the test images"
            elif row["objects"] < FEW_OBJECTS:
                note = "few objects: rough score"
            values = [row["name"], row["objects"], _percent(row["recall"]),
                      _percent(row["precision"]), _score(row["map50"]), _score(row["map"]), note]
            colours = {2: _level_colour(row["recall"]), 3: _level_colour(row["precision"]),
                       4: _level_colour(row["map50"])}
            for c, value in enumerate(values):
                self.classes.setItem(r, c, _item(value, align_right=c not in (0, 6),
                                                 colour=colours.get(c), bold=c in colours))
        for name in result.get("not_scored") or []:
            r = self.classes.rowCount()
            self.classes.insertRow(r)
            self.classes.setItem(r, 0, _item(name, align_right=False))
            self.classes.setItem(r, 6, _item("not scored: the model does not know it",
                                             align_right=False))

    def _fill_mixups(self, result):
        self.mixups.set_result(result)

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

    def save_png(self, path=None):
        """Save the results as one PNG page (asks where, unless `path`)."""
        if self.result is None:
            return False
        if path is None:
            default = Path(self.result_dir) / f"test_report_{Path(self.result['model']).stem}.png"
            path, _ = QFileDialog.getSaveFileName(self, "Save the results as a picture",
                                                  str(default), "PNG picture (*.png)")
            if not path:
                return False
        if save_report(self, path):
            return True
        self.notice.setText(f"Could not save {path}: is the folder writable?")
        self.notice.setVisible(True)
        return False

    def open_folder(self):
        if self.result_dir and Path(self.result_dir).is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result_dir)))
