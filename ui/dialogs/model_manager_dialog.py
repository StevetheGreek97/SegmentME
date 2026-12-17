"""Settings -> Models: see which model checkpoints are installed, download
or import the missing ones, and choose which variant the SAM tool uses.

Also home to `ensure_model_available()`, the "this tool needs a model that
is not installed yet -- download it now?" prompt ToolManager shows the
first time SAM or DEXTR is enabled on a fresh install, and to
`choose_custom_sam_model()`, which lets the user bring their own SAM model
(checked by core.tools.sam_custom before it is saved).
"""
from pathlib import Path

from PyQt6.QtCore import Qt, QEventLoop, QThread, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QHBoxLayout, QHeaderView, QLabel, QMessageBox, QProgressBar,
    QProgressDialog, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QWidget,
)

from core.tools import sam_registry, sam_custom
from services import model_store
from services.logger import get_logger

logger = get_logger(__name__)

_FILE_FILTER = "PyTorch checkpoint (*.pt *.pth);;All files (*)"
_CUSTOM_FILTER = "SAM model (*.pt *.pth *.ckpt *.torch);;All files (*)"


def _type_label(spec) -> str:
    if spec.family == "sam2":
        return "SAM2.1" if spec.key.startswith("sam2.1") else "SAM2"
    return {"sam3": "SAM3", "dextr": "DEXTR"}.get(spec.family, spec.family)


class TransferThread(QThread):
    """Downloads a model, or copies in a user-supplied file, off the GUI thread."""

    # Byte counts can exceed a C int (SAM3 is 3.4 GB): pass them as objects.
    progress = pyqtSignal(object, object)   # bytes done, bytes total (0 = unknown)
    succeeded = pyqtSignal(str)             # installed path
    failed = pyqtSignal(str)                # error text; "" when cancelled

    def __init__(self, spec, source=None, parent=None):
        super().__init__(parent)
        self.spec = spec
        self.source = source
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            if self.source:
                path = model_store.import_checkpoint(
                    self.source, self.spec,
                    progress=self.progress.emit, should_cancel=lambda: self._cancelled)
            else:
                path = model_store.download(
                    self.spec,
                    progress=self.progress.emit, should_cancel=lambda: self._cancelled)
        except model_store.DownloadCancelled:
            self.failed.emit("")
        except Exception as exc:
            logger.exception("Model transfer failed for %s", self.spec.key)
            self.failed.emit(str(exc))
        else:
            self.succeeded.emit(str(path))


def _progress_text(action, spec, done, total):
    total_text = model_store.format_size(total) if total else "?"
    return f"{action} {spec.label}...\n{model_store.format_size(done)} of {total_text}"


def run_transfer_modal(parent, spec, source=None):
    """Download `spec` (or import `source` as it) behind a modal progress
    dialog. Returns the installed path, or None if cancelled or failed
    (failures are shown to the user)."""
    action = "Importing" if source else "Downloading"
    dialog = QProgressDialog(f"{action} {spec.label} ({spec.size_label})...",
                             "Cancel", 0, 1000, parent)
    dialog.setWindowTitle("Models")
    dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
    dialog.setMinimumDuration(0)
    dialog.setAutoClose(False)
    dialog.setAutoReset(False)
    dialog.setMinimumWidth(420)

    thread = TransferThread(spec, source, parent)
    outcome = {}

    def on_progress(done, total):
        if total:
            dialog.setRange(0, 1000)
            dialog.setValue(int(done * 1000 / total))
        else:
            dialog.setRange(0, 0)
        dialog.setLabelText(_progress_text(action, spec, done, total))

    thread.progress.connect(on_progress)
    thread.succeeded.connect(lambda path: outcome.update(path=path))
    thread.failed.connect(lambda error: outcome.update(error=error))
    dialog.canceled.connect(thread.cancel)

    loop = QEventLoop()
    thread.finished.connect(loop.quit)
    thread.start()
    dialog.show()
    loop.exec()
    dialog.close()
    dialog.deleteLater()
    thread.deleteLater()

    if "path" in outcome:
        logger.info("Installed %s at %s", spec.label, outcome["path"])
        return Path(outcome["path"])
    error = outcome.get("error")
    if error:
        QMessageBox.critical(parent, "Models", f"Could not install {spec.label}:\n\n{error}")
    else:
        logger.info("%s of %s cancelled", action, spec.label)
    return None


class CheckThread(QThread):
    """Runs sam_custom.check_custom_model off the GUI thread."""

    succeeded = pyqtSignal(object)     # CustomModelInfo
    failed = pyqtSignal(str)           # message for the user

    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.path = path

    def run(self):
        try:
            info = sam_custom.check_custom_model(self.path)
        except sam_custom.CustomModelError as exc:
            logger.warning("Custom SAM model %s refused: %s", self.path, exc)
            self.failed.emit(str(exc))
        except Exception as exc:        # unexpected: keep the trace in the log
            logger.exception("Checking custom SAM model %s failed", self.path)
            self.failed.emit(f"The model could not be checked:\n\n{exc}")
        else:
            self.succeeded.emit(info)


def check_custom_model_modal(parent, path):
    """Check `path` behind a small "Checking..." window. Returns the
    CustomModelInfo, or None after telling the user why it cannot be used."""
    dialog = QProgressDialog(f"Checking {Path(path).name}...\n"
                             "Making sure the SAM tool can run it (a few seconds).",
                             "", 0, 0, parent)
    dialog.setCancelButton(None)        # the check cannot be interrupted; it is short
    dialog.setWindowTitle("Custom SAM model")
    dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
    dialog.setMinimumDuration(0)
    dialog.setMinimumWidth(420)

    thread = CheckThread(path, parent)
    outcome = {}
    thread.succeeded.connect(lambda info: outcome.update(info=info))
    thread.failed.connect(lambda error: outcome.update(error=error))
    loop = QEventLoop()
    thread.finished.connect(loop.quit)
    thread.start()
    dialog.show()
    loop.exec()
    dialog.close()
    dialog.deleteLater()
    thread.deleteLater()

    if "info" in outcome:
        return outcome["info"]
    QMessageBox.warning(parent, "Custom SAM model",
                        f"This file cannot be used as a SAM model.\n\n{outcome.get('error', '')}")
    return None


def choose_custom_sam_model(parent):
    """Ask for a model file, check it, and remember it as the custom SAM
    model. Returns its ModelSpec, or None if cancelled or refused (the
    previous custom model, if any, is kept then)."""
    current = sam_registry.custom_variant()
    start = str(Path(current.checkpoint).parent) if current else ""
    source, _ = QFileDialog.getOpenFileName(parent, "Choose your SAM model", start, _CUSTOM_FILTER)
    if not source:
        return None
    info = check_custom_model_modal(parent, source)
    if info is None:
        return None
    sam_registry.set_custom_model(source, info.family, info.config, info.kind)
    logger.info("Custom SAM model set to %s (%s)", source, info.kind)
    return sam_registry.custom_variant()


def _ensure_custom_available(parent, spec) -> bool:
    """The custom model's file is gone: say so, offer to choose it again."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("Custom SAM model not found")
    box.setText("Your custom SAM model is not where it was.")
    box.setInformativeText(
        f"{spec.checkpoint}\n\nIt may have been moved, renamed or deleted, or it is on "
        "a drive that is not connected. Choose the file again, or pick another "
        "model in Settings → Models.")
    choose_button = box.addButton("Choose file...", QMessageBox.ButtonRole.AcceptRole)
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.exec()
    if box.clickedButton() is not choose_button:
        return False
    new_spec = choose_custom_sam_model(parent)
    return new_spec is not None and model_store.is_available(new_spec)


def ensure_model_available(parent, spec) -> bool:
    """True once `spec`'s checkpoint is installed, offering to download it
    (or, for gated models, to import a hand-downloaded file) if it is not."""
    if model_store.is_available(spec):
        return True

    if spec.key == sam_registry.CUSTOM_KEY:
        return _ensure_custom_available(parent, spec)

    if spec.gated:
        box = QMessageBox(parent)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle("Model not installed")
        box.setText(f"{spec.label} is not installed.")
        box.setInformativeText(
            f"{spec.label} ({spec.size_label}) has to be downloaded by hand:\n\n"
            f"1. Request access at {spec.download_url}\n"
            f"2. Download {spec.checkpoint}\n"
            "3. Click Import and select the downloaded file."
        )
        import_button = box.addButton("Import file...", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is not import_button:
            return False
        source, _ = QFileDialog.getOpenFileName(parent, f"Select {spec.checkpoint}", "", _FILE_FILTER)
        if not source:
            return False
        run_transfer_modal(parent, spec, source)
    else:
        try:
            target_dir = model_store.writable_models_dir()
        except OSError as exc:
            QMessageBox.critical(parent, "Models", str(exc))
            return False
        reply = QMessageBox.question(
            parent, "Model not installed",
            f"{spec.label} is not installed yet.\n\n"
            f"Download it now ({spec.size_label})?\nIt will be saved to:\n{target_dir}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return False
        run_transfer_modal(parent, spec)

    return model_store.is_available(spec)


class ModelManagerDialog(QDialog):
    """Table of every known model with Download / Import buttons, plus the
    SAM-tool variant picker. `selected_key()` tells the caller which SAM
    variant was chosen when the dialog is accepted."""

    _COL_MODEL, _COL_TYPE, _COL_SIZE, _COL_STATUS, _COL_ACTION = range(5)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Models")
        self.setMinimumSize(760, 560)
        self._thread = None
        self._active_spec = None
        self._action = ""
        self.custom_changed = False     # the custom SAM model was chosen/removed

        layout = QVBoxLayout(self)

        # Where models live
        folder_row = QHBoxLayout()
        folder_row.addWidget(QLabel("Models folder:"))
        self.folder_label = QLabel()
        self.folder_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        folder_row.addWidget(self.folder_label, 1)
        open_button = QPushButton("Open folder")
        open_button.setAutoDefault(False)          # Enter means OK, not this
        open_button.clicked.connect(self._open_folder)
        folder_row.addWidget(open_button)
        layout.addLayout(folder_row)

        hint = QLabel(
            "Downloaded and imported models are stored in this folder; you can also copy "
            "checkpoint files into it by hand. YOLO weights for Run Inference go in a "
            f"\"yolo\" subfolder. Set the {model_store.ENV_MODELS_DIR} environment "
            "variable to use a different folder."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: palette(placeholder-text); font-size: 11px;")
        layout.addWidget(hint)

        # Which SAM variant the sidebar tool runs
        sam_row = QHBoxLayout()
        sam_row.addWidget(QLabel("SAM tool uses:"))
        self.sam_combo = QComboBox()
        self.sam_combo.setToolTip("The model behind the sidebar's SAM button. "
                                  "A model that is not installed is downloaded when the tool is enabled.\n"
                                  "Your own model: \"Choose file...\" in the Custom SAM model row.")
        sam_row.addWidget(self.sam_combo, 1)
        layout.addLayout(sam_row)

        # Model table
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Model", "Type", "Size", "Status", ""])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(self._COL_MODEL, QHeaderView.ResizeMode.Stretch)
        for col in (self._COL_TYPE, self._COL_SIZE, self._COL_STATUS):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        # Sized by refresh() from the buttons in it: ResizeToContents misses
        # buttons added after the window is shown (they got cut off).
        header.setSectionResizeMode(self._COL_ACTION, QHeaderView.ResizeMode.Fixed)
        layout.addWidget(self.table, 1)

        # Transfer progress
        self.progress_label = QLabel()
        self.progress_bar = QProgressBar()
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._cancel_transfer)
        progress_row = QHBoxLayout()
        progress_row.addWidget(self.progress_label, 1)
        progress_row.addWidget(self.progress_bar, 2)
        progress_row.addWidget(self.cancel_button)
        layout.addLayout(progress_row)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self._set_busy(False)
        self.refresh()

    # ------------------------------------------------------------------ state
    def refresh(self):
        """Re-read the disk: fills the folder label, SAM combo and table."""
        primary = model_store.models_dir()
        try:
            writable = model_store.writable_models_dir()
        except OSError:
            writable = None
        text = str(primary)
        if writable is not None and writable != primary:
            text += f"   (read-only; downloads go to {writable})"
        self.folder_label.setText(text)

        current_key = self.sam_combo.currentData() or sam_registry.get_selected_key()
        self.sam_combo.blockSignals(True)
        self.sam_combo.clear()
        for spec in sam_registry.SAM_VARIANTS.values():
            suffix = "" if model_store.is_available(spec) else "  (not installed)"
            self.sam_combo.addItem(spec.label + suffix, spec.key)
        custom = sam_registry.custom_variant()
        if custom is not None:
            suffix = "" if model_store.is_available(custom) else "  (file not found)"
            self.sam_combo.addItem(f"{custom.label}  ({sam_registry.custom_kind()}){suffix}",
                                   sam_registry.CUSTOM_KEY)
        index = self.sam_combo.findData(current_key)
        self.sam_combo.setCurrentIndex(max(index, 0))
        self.sam_combo.blockSignals(False)

        self.table.setRowCount(0)
        for spec in model_store.MODELS.values():
            self._add_row(spec)
        self._add_custom_row()
        self.table.resizeRowsToContents()
        widest = max((self.table.cellWidget(row, self._COL_ACTION).sizeHint().width()
                      for row in range(self.table.rowCount())
                      if self.table.cellWidget(row, self._COL_ACTION) is not None), default=0)
        self.table.setColumnWidth(self._COL_ACTION, widest + 8)

    def _add_custom_row(self):
        """The user's own SAM model: choose a file, change it, or remove it."""
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.custom_row = row
        spec = sam_registry.custom_variant()

        if spec is None:
            model_item = QTableWidgetItem("Custom SAM model")
            model_item.setToolTip(
                "Use your own SAM model, e.g. one you fine-tuned on your images.\n"
                "Original SAM (ViT-B/L/H), MobileSAM, SAM2, SAM2.1 and SAM3 models work,\n"
                "also fine-tuned ones such as MedSAM or the SAM inside CellSAM. The file is\n"
                "checked when you choose it and used from where it is (not copied).")
            kind, size = "SAM, SAM2, SAM3", "—"
            status = QTableWidgetItem("Not set")
        else:
            model_item = QTableWidgetItem(spec.label)
            model_item.setToolTip(spec.description)
            kind = f"{sam_registry.custom_kind()} (custom)"
            if model_store.is_available(spec):
                size = spec.size_label
                status = QTableWidgetItem("Ready")
            else:
                size = "—"
                status = QTableWidgetItem("File not found")
            status.setToolTip(spec.checkpoint)
        self.table.setItem(row, self._COL_MODEL, model_item)
        self.table.setItem(row, self._COL_TYPE, QTableWidgetItem(kind))
        self.table.setItem(row, self._COL_SIZE, QTableWidgetItem(size))
        self.table.setItem(row, self._COL_STATUS, status)

        cell = QWidget()
        buttons = QHBoxLayout(cell)
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(4)
        self.custom_choose_button = QPushButton("Choose file..." if spec is None else "Change...")
        self.custom_choose_button.setAutoDefault(False)
        self.custom_choose_button.setToolTip("Pick a SAM, MobileSAM, SAM2, SAM2.1 or SAM3 model file (.pt / .pth)")
        self.custom_choose_button.clicked.connect(self._choose_custom)
        buttons.addWidget(self.custom_choose_button)
        self.custom_remove_button = None
        if spec is not None:
            self.custom_remove_button = QPushButton("Remove")
            self.custom_remove_button.setAutoDefault(False)
            self.custom_remove_button.setToolTip("Stop offering this model (the file itself is kept)")
            self.custom_remove_button.clicked.connect(self._remove_custom)
            buttons.addWidget(self.custom_remove_button)
        self.table.setCellWidget(row, self._COL_ACTION, cell)

    def _choose_custom(self):
        spec = choose_custom_sam_model(self)
        if spec is None:
            return
        self.custom_changed = True
        self.refresh()
        # Choosing a model means wanting to use it: select it for the SAM tool.
        self.sam_combo.setCurrentIndex(self.sam_combo.findData(sam_registry.CUSTOM_KEY))

    def _remove_custom(self):
        spec = sam_registry.custom_variant()
        if spec is None:
            return
        was_selected = self.sam_combo.currentData() == sam_registry.CUSTOM_KEY
        sam_registry.clear_custom_model()
        logger.info("Custom SAM model %s removed", spec.checkpoint)
        self.custom_changed = True
        self.refresh()
        if was_selected:
            self.sam_combo.setCurrentIndex(
                max(self.sam_combo.findData(sam_registry.DEFAULT_KEY), 0))

    def _add_row(self, spec):
        row = self.table.rowCount()
        self.table.insertRow(row)
        path = model_store.find_checkpoint(spec.checkpoint)

        model_item = QTableWidgetItem(spec.label)
        model_item.setToolTip(f"{spec.description}\nFile: {spec.checkpoint}")
        self.table.setItem(row, self._COL_MODEL, model_item)
        self.table.setItem(row, self._COL_TYPE, QTableWidgetItem(_type_label(spec)))
        self.table.setItem(row, self._COL_SIZE, QTableWidgetItem(spec.size_label))

        if path is not None:
            status = QTableWidgetItem("Installed")
            status.setToolTip(str(path))
            button = None
        elif spec.gated:
            status = QTableWidgetItem("Not installed (manual download)")
            status.setToolTip(spec.description)
            button = QPushButton("Import file...")
        else:
            status = QTableWidgetItem("Not installed")
            button = QPushButton("Download")
        self.table.setItem(row, self._COL_STATUS, status)
        if button is not None:
            button.clicked.connect(lambda _checked=False, s=spec: self._start_transfer(s))
            self.table.setCellWidget(row, self._COL_ACTION, button)

    def selected_key(self):
        """Key of the SAM variant chosen in the combo, or None."""
        return self.sam_combo.currentData()

    # -------------------------------------------------------------- transfers
    def _start_transfer(self, spec):
        if self._thread is not None:
            return
        source = None
        if spec.gated:
            source, _ = QFileDialog.getOpenFileName(self, f"Select {spec.checkpoint}", "", _FILE_FILTER)
            if not source:
                return
        self._active_spec = spec
        self._action = "Importing" if source else "Downloading"
        self._thread = TransferThread(spec, source, self)
        self._thread.progress.connect(self._on_progress)
        self._thread.succeeded.connect(self._on_succeeded)
        self._thread.failed.connect(self._on_failed)
        self._set_busy(True, f"{self._action} {spec.label}...")
        self._thread.start()

    def _on_progress(self, done, total):
        if total:
            self.progress_bar.setRange(0, 1000)
            self.progress_bar.setValue(int(done * 1000 / total))
        else:
            self.progress_bar.setRange(0, 0)
        self.progress_label.setText(
            _progress_text(self._action, self._active_spec, done, total).replace("\n", "  "))

    def _on_succeeded(self, path):
        logger.info("Installed %s at %s", self._active_spec.label, path)
        self._finish_transfer()

    def _on_failed(self, error):
        spec = self._active_spec
        self._finish_transfer()
        if error:
            QMessageBox.critical(self, "Models", f"Could not install {spec.label}:\n\n{error}")
        else:
            logger.info("Transfer of %s cancelled", spec.label)

    def _finish_transfer(self):
        if self._thread is not None:
            self._thread.deleteLater()
            self._thread = None
        self._active_spec = None
        self._set_busy(False)
        self.refresh()

    def _cancel_transfer(self):
        if self._thread is not None:
            self._thread.cancel()
            self.progress_label.setText("Cancelling...")

    def _set_busy(self, busy, text=""):
        self.progress_label.setText(text)
        self.progress_label.setVisible(busy)
        self.progress_bar.setVisible(busy)
        self.progress_bar.setRange(0, 0 if busy else 1)
        self.progress_bar.setValue(0)
        self.cancel_button.setVisible(busy)
        for row in range(self.table.rowCount()):
            widget = self.table.cellWidget(row, self._COL_ACTION)
            if widget is not None:
                widget.setEnabled(not busy)

    def _open_folder(self):
        try:
            folder = model_store.writable_models_dir()
        except OSError:
            folder = model_store.models_dir()
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def done(self, result):
        # Closing mid-transfer: stop the thread first (a partial download is
        # kept on disk and resumes next time).
        if self._thread is not None:
            self._thread.cancel()
            self._thread.wait(10_000)
        super().done(result)
