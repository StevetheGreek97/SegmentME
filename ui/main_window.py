import os

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QFrame, QHBoxLayout, QApplication, QVBoxLayout, QMessageBox, QDialog,
    QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit, QComboBox, QDockWidget,
)
from PyQt6.QtCore import Qt, QCoreApplication, QEvent, pyqtSignal, QTimer
from PyQt6.QtGui import QIcon

from core.managers.tool_manager import ToolManager
from core.measure.scale import ProjectScale
from core.state import StateManager
from services import backups, session_state
from ui import diagnostics
from ui.tour import tour_running
from services.file_handlers import get_resource_path
from services.logger import get_logger, log_memory_usage
from ui.dialogs.class_colors_dialog import ClassColorsDialog
from ui.dialogs.instance_count import MaskStatisticsDock
from ui.dialogs.results_dialog import SaveResultsDialog, run_results_export
from ui.dialogs.scale_dialog import ScaleDialog
from ui.dialogs.table import MaskResultsDock
from ui.dialogs.update_dialog import Updater
from ui.elements.image_display.image_display import ImageDisplay
from ui.elements.menubar import MenuBar
from ui.elements.sidebar import NO_TOOL_KEY, TOOL_KEYS, Sidebar
from ui.elements.slider import ImageSlider
from ui.flows import data_io
from ui.flows.runs import InferenceRun, TrainingRun

logger = get_logger(__name__)

BACKUP_EVERY_MS = 20 * 60 * 1000


class MainApp(QMainWindow):
    image_changed = pyqtSignal(str, object)

    def __init__(self, db_path="masks.db"):
        super().__init__()
        self.setWindowTitle("SegmentME")
        self.resize(1000, 600)
        self.db_path = db_path
        icon_path = get_resource_path("resources/icons/desktop.png")
        self.setWindowIcon(QIcon(icon_path))

        # Core state / managers
        self.state_manager = StateManager(db_path=db_path)
        self.tool_manager = ToolManager(self)
        self.inference = InferenceRun(self)     # Run Inference (ui/flows/runs.py)
        self.training = TrainingRun(self)       # Train Custom Model
        self.updater = Updater(self)            # new versions (ui/dialogs/update_dialog.py)
        self.tour = None                        # guided tour on screen (ui/tour.py)

        # How masks and the image look (Settings > Display…); read by the renderer
        from ui.display_settings import DisplaySettings
        self.display_settings = DisplaySettings(self)

        # UI widgets
        self.image_display = ImageDisplay(self)
        self.sidebar = Sidebar(self)
        self.menu_bar = MenuBar(self)
        self.setMenuBar(self.menu_bar)
        self.slider = ImageSlider(self)

        # Layout (sidebar | [slider above image])
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # Right: the image picker and slider in a top bar, the image in a
        # canvas card; both soft raised cards like the sidebar (ui/theme.py).
        image_layout = QVBoxLayout()
        image_layout.setSpacing(8)
        top_bar = QFrame(objectName="topBar")
        bar = QVBoxLayout(top_bar)
        bar.setContentsMargins(12, 6, 12, 4)
        bar.addWidget(self.slider)
        self.canvas_card = QFrame(objectName="canvasCard")
        canvas = QVBoxLayout(self.canvas_card)
        canvas.setContentsMargins(6, 6, 6, 6)
        canvas.addWidget(self.image_display)
        image_layout.addWidget(top_bar)
        image_layout.addWidget(self.canvas_card, 1)
        central_widget.setStyleSheet(
            "QFrame#topBar, QFrame#canvasCard { background: palette(alternate-base);"
            " border: none; border-radius: 14px; }"
            " QFrame#topBar QLabel { background: transparent; }"
            " QFrame#canvasCard QGraphicsView { border: none; border-radius: 10px;"
            " background: palette(base); }")

        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)
        main_layout.addWidget(self.sidebar, stretch=1)
        main_layout.addLayout(image_layout, stretch=4)

        # Docks are created lazily
        self.annotations = None
        self.statistics = None

        # Connect image change -> slider sync
        self.state_manager.image_changed.connect(self.slider.update_slider)

        # Requests from the image view to the rest of the window
        self.image_display.select_in_table.connect(self._select_in_table)
        self.image_display.table_selection_cleared.connect(self._clear_table_selection)
        self.image_display.status_message.connect(self._show_status)

        # Throttled UI refresher for heavy widgets (table + stats)
        self._ui_update_timer = QTimer(self)
        self._ui_update_timer.setSingleShot(True)
        self._ui_update_timer.timeout.connect(self._refresh_results_and_stats)

        # Any time masks change, schedule a coalesced refresh
        self.state_manager.masks_updated.connect(self._schedule_results_refresh)
        self.state_manager.classes_changed.connect(self._schedule_results_refresh)

        # Global key handling
        QApplication.instance().installEventFilter(self)

        # Remember the image, tool and class for the next time the project opens
        self._setup_place_memory()

        # Display settings: redraw on change, "Hidden: …" note, (V key below)
        from ui import display_settings
        display_settings.connect_window(self, self.display_settings)

        # The quiet daily update check, once the window is up (packaged app only)
        QTimer.singleShot(5000, self.updater.check_on_start)

        # Automatic database backups (services/backups.py): one when the
        # project opens, then every 20 minutes while something changed.
        self._changed_since_backup = False
        self.state_manager.masks_updated.connect(self._note_change)
        self.state_manager.classes_changed.connect(self._note_change)
        self._backup_timer = QTimer(self)
        self._backup_timer.setInterval(BACKUP_EVERY_MS)
        self._backup_timer.timeout.connect(self._backup_if_changed)
        self._backup_timer.start()
        QTimer.singleShot(0, lambda: self.backup_in_background("opened"))

    # ---------- Import / export (see ui/flows/data_io.py) ----------
    def import_images(self):
        data_io.import_images(self)

    def import_annotations(self):
        data_io.import_annotations(self)

    def _refresh_after_annotation_import(self):
        data_io.refresh_after_annotation_import(self)

    def _export_results(self):
        data_io.export_annotations_dataset(self)

    def go_to_image(self, index):
        """Show the image at `index` (slider, search box): read in the
        background; the table and statistics follow image_changed."""
        state = self.state_manager
        if not 0 <= index < len(state.image_paths):
            return
        state.image_index = index
        path = state.current_image_path
        logger.debug("Showing image %d/%d %s", index + 1, len(state.image_paths), os.path.basename(path))
        self.image_display.show_image(path)
        state.image_changed.emit(path)

    def next_image(self):
        path_ = self.state_manager.next_image()
        if path_:
            self.image_display.show_image(path_)   # read in the background
            logger.debug("Showing image %d/%d", self.state_manager.current_image_index + 1,
                         len(self.state_manager.image_paths))
            log_memory_usage()
        else:
            logger.debug("Already at the last image")

    def previous_image(self):
        path_ = self.state_manager.previous_image()
        if path_:
            self.image_display.show_image(path_)   # read in the background
            logger.debug("Showing image %d/%d", self.state_manager.current_image_index + 1,
                         len(self.state_manager.image_paths))
        else:
            logger.debug("Already at the first image")

    # ---------- Reopen where you left off (services/session_state.py) ----------
    def _setup_place_memory(self):
        self._place_ready = False        # nothing is saved before the last place is restored
        self._place_timer = QTimer(self)
        self._place_timer.setSingleShot(True)
        self._place_timer.setInterval(1000)
        self._place_timer.timeout.connect(self.remember_place)
        # Bound methods, not lambdas: PyQt drops these connections when the
        # window is destroyed (a lambda kept firing into a half-deleted window)
        self.state_manager.image_changed.connect(self._place_changed)
        self.sidebar.class_dropdown.currentTextChanged.connect(self._place_changed)
        for button in self.sidebar._tool_buttons.values():
            button.toggled.connect(self._place_changed)

    def _place_changed(self, *_args):
        if getattr(self, "_place_ready", False):
            self._place_timer.start()    # one write per burst of changes

    def current_place(self) -> dict:
        state = self.state_manager
        tool = next((name for name, b in self.sidebar._tool_buttons.items() if b.isChecked()), None)
        path = state.current_image_path
        return {"image": os.path.basename(path) if path else None,
                "tool": tool,
                "class": self.sidebar.class_dropdown.currentText() or None}

    def remember_place(self):
        root = getattr(self, "project_root", None) or self.state_manager.project_root
        if not root or not self._place_ready:
            return False
        self._place_timer.stop()
        return session_state.save(root, self.current_place())

    def restore_place(self, place):
        """The class right away; the tool once the window is up (SAM and
        DEXTR load a model). A tool whose model is not installed is skipped
        rather than greeting the user with a download question."""
        name = place.get("class")
        if name and self.sidebar.class_dropdown.findText(name) >= 0:
            self.sidebar.class_dropdown.setCurrentText(name)
        tool = place.get("tool")
        if tool in self.sidebar._tool_buttons and self._tool_model_installed(tool):
            # A timer owned by the window: it dies with it, so it never fires
            # into a window that was closed and deleted meanwhile
            self._restore_tool_name = tool
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self._restore_tool)
            timer.start(300)
            self._restore_tool_timer = timer
        self._place_ready = True

    def _restore_tool(self):
        tool = self._restore_tool_name
        if self.tool_manager.current_tool is None:          # the user picked nothing meanwhile
            logger.info("Reopening with tool %s", tool)
            self.sidebar.select_tool(tool)

    @staticmethod
    def _tool_model_installed(tool) -> bool:
        from core.tools import sam_registry
        from services import model_store
        try:
            if tool == "sam":
                return model_store.is_available(sam_registry.get_selected_variant())
            if tool == "dextr":
                return model_store.is_available(model_store.MODELS["dextr"])
        except Exception:
            return False
        return True

    # ---------- Backups (services/backups.py) ----------
    def _note_change(self):
        self._changed_since_backup = True

    def _backup_if_changed(self):
        if self._changed_since_backup:
            self._changed_since_backup = False
            self.backup_in_background("automatic")

    def backup_in_background(self, reason):
        """Copy the database on a worker thread (its own connection)."""
        import threading
        db_path = self.state_manager.db.db_path
        thread = threading.Thread(target=backups.make_backup, args=(db_path, reason),
                                  name="backup", daemon=True)
        thread.start()
        return thread

    def backup_now(self, reason):
        """A copy before a risky action, made before it starts."""
        return backups.make_backup(self.state_manager.db.db_path, reason)

    def restore_backup(self):
        """File > Restore Backup…"""
        from ui.dialogs.restore_dialog import RestoreBackupDialog
        dialog = RestoreBackupDialog(self)
        dialog.exec()
        return dialog

    def after_restore(self):
        """The database was replaced by a backup: everything shows it."""
        self.image_display.clear_selection()
        self.sidebar._sync_classes_to_seproj()
        self.state_manager.classes_changed.emit()
        self.state_manager.masks_updated.emit()

    # ---------- Classes ----------
    def edit_class_colors(self):
        """Project > Class Colours…"""
        ClassColorsDialog(self).exec()

    def change_class_color(self, class_name, color):
        """New colour for a class: the database (everything that shows class
        colours follows classes_changed) and the project file."""
        self.state_manager.class_manager.set_class_color(class_name, color)
        self.sidebar._sync_classes_to_seproj()

    # ---------- Inference / training (see ui/flows/runs.py) ----------
    def popup_inference_dialog(self, display_text):
        self.inference.start(display_text)

    def popup_training_dialog(self):
        self.training.start()

    def evaluate_model(self):
        """Model → Evaluate Model (Test Set)…: the held-out test images."""
        return self.test_trained_model(split="test")

    def validate_model(self):
        """Model → Validate Model (Validation Set)…: the validation images."""
        return self.test_trained_model(split="val")

    def test_trained_model(self, model_path=None, start=False, split=None):
        """Score a model on the test (`split` "test") or validation ("val")
        images (ui/dialogs/evaluation_dialog.py); None: the test set, if it
        has images. One window, kept open beside the main window; `start`
        runs it right away (from the Training Monitor's "Test this model")."""
        from ui.dialogs.evaluation_dialog import EvaluationDialog
        dialog = getattr(self, "_evaluation_dialog", None)
        if dialog is not None and dialog.running():
            dialog.raise_()
            dialog.activateWindow()
            return dialog
        if dialog is not None:
            dialog.deleteLater()
        logger.info("Opening the evaluation window (model %s, split %s, start %s)",
                    model_path, split, start)
        dialog = self._evaluation_dialog = EvaluationDialog(self, model_path, split)
        dialog.show()
        if start:
            dialog.start()
        return dialog

    # ---------- Docks / Results ----------
    def show_results(self):
        # Create docks lazily
        if self.annotations is None:
            self.annotations = MaskResultsDock(self)
            self.annotations.masks_selected.connect(self.image_display.set_highlighted_masks)
            # (The table refreshes itself on image/mask changes, merged by its timer.)
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.annotations)

        if self.statistics is None:
            self.statistics = MaskStatisticsDock(self)
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.statistics)
            # One delayed refresh per burst of changes (masks_updated is already
            # routed through _schedule_results_refresh); was also connected
            # directly, which recomputed the plots twice per change.
            self.state_manager.image_changed.connect(lambda _path: self._schedule_results_refresh())

        # Show docks first so the initial refresh's isVisible() checks pass
        self.annotations.show()
        self.statistics.show()
        self._refresh_results_and_stats()

    def _select_in_table(self, mask_ids, skip_already_selected):
        """Masks clicked on the image: select their rows (opening the table)."""
        if self.annotations is None:
            self.show_results()
        self.annotations.select_mask_ids(mask_ids, skip_already_selected)

    def _clear_table_selection(self):
        if self.annotations is not None:
            self.annotations.table.clearSelection()

    def _show_status(self, text, ms):
        if text:
            self.statusBar().showMessage(text, ms)
        else:
            self.statusBar().clearMessage()

    def _schedule_results_refresh(self, delay_ms: int = 50):
        """Coalesce many mask updates into a single UI refresh."""
        # If a refresh is already pending, restarting the timer continues coalescing
        self._ui_update_timer.start(delay_ms)

    def _refresh_results_and_stats(self):
        """Refresh heavy widgets only if they exist and are visible."""
        if self.annotations and self.annotations.isVisible():
            self.annotations.refresh_table()
        if self.statistics and self.statistics.isVisible():
            self.statistics.refresh_plot()

    # ---------- Events ----------
    # Widgets that need Left/Right/Delete/H themselves (moving the text
    # cursor, deleting a character, typing "h").
    _TEXT_INPUTS = (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)

    def _shortcut_target(self, source) -> bool:
        """True if a key press sent to `source` should act as an app shortcut:
        it is in this window (or one of its docks, even floating) and not in
        a text or number box. Dialogs and popups keep their keys."""
        widget = source if isinstance(source, QWidget) else QApplication.focusWidget()
        if widget is None:
            return False
        window = widget.window()
        if window is not self and not (isinstance(window, QDockWidget) and window.parent() is self):
            return False
        if isinstance(widget, self._TEXT_INPUTS):
            return False
        if isinstance(widget, QComboBox) and widget.isEditable():
            return False
        return True

    # Tool keys (as in Inkscape): P manual, I scissors, A SAM, D DEXTR, Q none
    _TOOL_BY_KEY = {getattr(Qt.Key, f"Key_{k}"): name for name, k in TOOL_KEYS.items()}
    _TOOL_BY_KEY[getattr(Qt.Key, f"Key_{NO_TOOL_KEY}")] = None

    def show_display_settings(self):
        """Settings > Display… (one window, kept open beside the image)."""
        from ui.display_settings import DisplayDialog
        dialog = getattr(self, "_display_dialog", None)
        if dialog is None:
            dialog = DisplayDialog(self)
            self._display_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    @staticmethod
    def _plain_key(event) -> bool:
        """No Ctrl / Alt / Shift held (Ctrl+V etc. stay free)."""
        return not (event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier)

    def _tool_key(self, event) -> bool:
        """Plain P / I / A / D / Q switch the tool (Ctrl+letter etc. stay free).
        Not while a split / brush edit is open: those use the keyboard."""
        if event.key() not in self._TOOL_BY_KEY:
            return False
        if event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier:
            return False
        if self.image_display._edit_mode is not None:
            return False
        diagnostics.action("Key %s: tool %s", event.text().upper(), self._TOOL_BY_KEY[event.key()])
        self.sidebar.select_tool(self._TOOL_BY_KEY[event.key()])
        return True

    def eventFilter(self, source, event):
        if QCoreApplication.closingDown():
            return False                  # objects are being destroyed: don't touch them
        if event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and tour_running(self):
            return super().eventFilter(source, event)   # the tour gets the keys (→ ← Esc)
        if event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and not self._shortcut_target(source):
            if event.type() == QEvent.Type.KeyRelease and event.key() == Qt.Key.Key_H:
                self.image_display.set_peeking(False)   # never leave masks hidden
            return super().eventFilter(source, event)
        if event.type() == QEvent.Type.KeyPress and not event.isAutoRepeat():
            if event.key() == Qt.Key.Key_Delete:
                diagnostics.action("Key Delete: delete %d selected mask(s) on %s",
                                   len(self.image_display.highlighted_mask_ids),
                                   self.state_manager.current_image_name)
                self.image_display.delete_selected_masks()
                self._schedule_results_refresh()
                return True
            elif event.key() == Qt.Key.Key_Right:
                diagnostics.action("Key Right: next image")
                self.next_image()
                return True
            elif event.key() == Qt.Key.Key_Left:
                diagnostics.action("Key Left: previous image")
                self.previous_image()
                return True
            elif event.key() == Qt.Key.Key_H:
                self.image_display.set_peeking(True)
                return True
            elif event.key() == Qt.Key.Key_V and self._plain_key(event):
                diagnostics.action("Key V: outlines only %s",
                                   "off" if self.display_settings.outlines_only else "on")
                self.display_settings.toggle_outlines_only()
                return True
            elif self._tool_key(event):
                return True
        elif event.type() == QEvent.Type.KeyRelease and not event.isAutoRepeat():
            if event.key() == Qt.Key.Key_H:
                self.image_display.set_peeking(False)
                return True
        return super().eventFilter(source, event)

    def closeEvent(self, event):
        busy = []
        if self.inference.running:
            busy.append(f"Inference is running ({self.inference.manager.progress_text()}; "
                        "masks found so far are kept).")
        if self.training.running:
            busy.append("A model is training (the best model so far is kept).")
        evaluation = getattr(self, "_evaluation_dialog", None)
        if evaluation is not None and evaluation.running():
            busy.append("A model is being tested.")
        if busy:
            from ui.dialogs.confirm import ask_to_stop
            if not ask_to_stop(self, "Close SegmentME?",
                               "\n\n".join(busy) + "\n\nClosing stops it. Close anyway?",
                               stop_label="Stop and Close", keep_label="Keep Working"):
                event.ignore()
                return
        self.remember_place()
        self.inference.stop()
        self.training.stop()
        if getattr(self, "_evaluation_dialog", None) is not None:
            self._evaluation_dialog.stop()
        self.updater.stop()
        # Stop watching the whole app's keys: a closed window must not get
        # events of other objects (or of its own children while Qt deletes them)
        QApplication.instance().removeEventFilter(self)
        event.accept()

    # ---------- Scale (real-world units) ----------
    @property
    def project_scale(self) -> ProjectScale:
        """The project's scale settings (core/measure/scale.py), loaded once."""
        if getattr(self, "_project_scale", None) is None:
            root = getattr(self, "project_root", None) or self.state_manager.project_root
            self._project_scale = ProjectScale.load(root) if root else ProjectScale()
        return self._project_scale

    def set_scale(self):
        """Project > Set Scale…

        The window is opened without exec(): "Draw on the image…" hides it
        while the user drags the ruler, and hiding a dialog inside exec() ends
        exec() as if Cancel was pressed. The scale is applied on OK instead.
        """
        dialog = getattr(self, "_scale_dialog", None)
        if dialog is not None:
            dialog.show()
            dialog.raise_()
            return dialog
        dialog = ScaleDialog(self, self.project_scale)
        dialog.accepted.connect(lambda: self._apply_scale(dialog))
        dialog.finished.connect(lambda _result: setattr(self, "_scale_dialog", None))
        self._scale_dialog = dialog
        dialog.open()   # modal to this window, but does not block
        return dialog

    def _apply_scale(self, dialog):
        dialog.scale(self.project_scale)
        self._save_scale()
        logger.info("Scale set: %s", self.project_scale.to_dict())
        self._scale_changed()

    def set_scale_bar_visible(self, visible):
        logger.debug("Scale bar %s", "shown" if visible else "hidden")
        if self.project_scale.show_bar != bool(visible):
            self.project_scale.show_bar = bool(visible)
            self._save_scale()
        self.image_display.update_scale()

    def _save_scale(self):
        root = getattr(self, "project_root", None) or self.state_manager.project_root
        try:
            self.project_scale.save(root)
        except OSError as exc:
            QMessageBox.warning(self, "Set Scale", f"Could not save the scale in the project file:\n{exc}")

    def _scale_changed(self):
        """Show the new scale everywhere: scale bar, table, statistics."""
        action = self.menu_bar.scale_bar_action
        action.blockSignals(True)
        action.setChecked(self.project_scale.show_bar)
        action.blockSignals(False)
        self.image_display.update_scale()
        self.state_manager.masks_updated.emit()

    def current_image_scale(self):
        """(micrometres per pixel or None, unit name, micrometres per unit)
        for the image on screen."""
        scale = self.project_scale
        um, _ = scale.for_image(self.state_manager.current_image_path)
        return um, scale.unit, scale.unit_um

    def save_results_csv(self):
        """File > Export Morphometrics…: measurements of every mask as CSV."""
        if not self.state_manager.mask_manager.count():
            QMessageBox.information(self, "Export Morphometrics", "There are no masks to export yet.")
            return
        classes = self.state_manager.class_manager.get_all_class_names()
        dialog = SaveResultsDialog(self, self.project_scale, classes,
                                   self.state_manager.current_image_name)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        options = dialog.options()
        logger.info("Export Morphometrics: %s", {k: v for k, v in options.items() if k != "image_names"}
                    | {"images": options["image_names"] or "all"})
        run_results_export(self, options)
