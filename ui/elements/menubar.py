"""The main window's menu bar (MENUS lists every entry)."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QMenuBar, QDialog, QMessageBox, QVBoxLayout, QPushButton, QTextBrowser
from PyQt6.QtGui import QAction, QFont, QKeySequence
from ui.dialogs.model_manager_dialog import ModelManagerDialog

from core.tools import sam_registry
from services.file_handlers import get_resource_path
from services.logger import get_logger

logger = get_logger(__name__)


# The menus, in order. Each entry: (text, callback name on the menu bar or
# the window, icon, shortcut); None is a separator. Callbacks are looked up
# by name so a missing one fails loudly in the tests, not silently in use.
#   File     -- what goes in and out of the project, and backups
#   Project  -- this project's annotations table, scale and class colours
#   Model    -- run, train and test models
#   View     -- what the image shows, full screen
#   Settings -- app-wide preferences
#   Help     -- tours, guide, updates, troubleshooting
MENUS = {
    "File": [
        ("Import Images…", "import_images", "mdi6.image-plus-outline", "Ctrl+I"),
        ("Import Annotations…", "import_annotations", "mdi6.file-import-outline", None),
        None,
        ("Export Annotations…", "_export_results", "mdi6.export", "Ctrl+E"),
        ("Export Morphometrics…", "save_results_csv", "mdi6.table-arrow-right", None),
        None,
        ("Open Project Folder", "open_project_folder", "mdi6.folder-open-outline", None),
        ("Restore Backup…", "restore_backup", "mdi6.backup-restore", None),
        None,
        ("Exit", "close", "mdi6.exit-to-app", "Ctrl+Q"),
    ],
    "Project": [
        ("Annotations Table", "show_results", "mdi6.table", "Ctrl+T"),
        None,
        ("Set Scale…", "set_scale", "mdi6.ruler", None),
        ("Class Colours…", "edit_class_colors", "mdi6.palette-outline", None),
    ],
    "Model": [
        ("Run Inference…", "run_inference", "mdi6.play-circle-outline", "Ctrl+R"),
        None,
        ("Train Custom Model…", "popup_training_dialog", "mdi6.school-outline", None),
        ("Evaluate Model (Test Set)…", "evaluate_model", "mdi6.clipboard-check-outline", None),
        ("Validate Model (Validation Set)…", "validate_model", "mdi6.clipboard-search-outline",
         None),
    ],
    "View": [],          # check boxes, made in _init_view_menu
    "Settings": [
        ("Display…", "show_display_settings", "mdi6.tune-variant", None),
        ("Models…", "show_models_dialog", "mdi6.cube-outline", None),
    ],
    "Help": [
        ("Documentation", "show_documentation", "mdi6.book-open-variant", "F1"),
        None,
        ("Check for Updates…", "check_for_updates", "mdi6.update", None),
        None,
        ("Open Log Folder", "open_log_folder", "mdi6.folder-text-outline", None),
        ("Save Diagnostic Report…", "save_diagnostic_report", "mdi6.bug-outline", None),
        None,
        ("About SegmentME", "show_about", "mdi6.information-outline", None),
    ],
}
ICON_COLOUR = "#8a8f98"      # mid grey: readable on the light and the dark menu


def _icon(name):
    try:
        import qtawesome as qta
        return qta.icon(name, color=ICON_COLOUR)
    except Exception:                      # an icon is a nicety, never a failure
        return None


class MenuBar(QMenuBar):
    """The menu bar: File, Project, Model, View, Settings, Help (see MENUS).

    `menus` maps each title to its QMenu and `actions_by_text` each entry's
    text to its QAction (also used by the tests and the tours)."""

    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.setNativeMenuBar(False)  # For cross-platform consistency
        self.menus = {}
        self.actions_by_text = {}
        for title, entries in MENUS.items():
            menu = self.addMenu(title)
            menu.setToolTipsVisible(True)
            self.menus[title] = menu
            self._add_entries(menu, entries)
        self._init_view_menu()
        self._init_settings_extras()
        self._init_tours()

    def menu(self, title):
        """The QMenu titled `title` (File, Project, Model, View, Settings, Help)."""
        return self.menus[title]

    def _callback(self, name):
        """A MENUS callback: a method of the menu bar, else of the window."""
        return getattr(self, name, None) or getattr(self.parent, name)

    def _add_entries(self, menu, entries):
        for entry in entries:
            if entry is None:
                menu.addSeparator()
                continue
            text, name, icon_name, shortcut = entry
            action = QAction(text, self.parent)
            icon = _icon(icon_name)
            if icon is not None:
                action.setIcon(icon)
            if shortcut:
                action.setShortcut(QKeySequence(shortcut))
                action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            callback = self._callback(name)
            action.triggered.connect(lambda _checked=False, t=text, c=callback: self._run(t, c))
            menu.addAction(action)
            self.actions_by_text[text] = action

    @staticmethod
    def _run(text, callback):
        logger.debug("Menu entry %r", text)
        callback()

    def run_inference(self):
        """Model > Run Inference…"""
        self.parent.popup_inference_dialog("Running inference...")

    def check_for_updates(self):
        """Help > Check for Updates…"""
        self.parent.updater.check_now()

    def _init_view_menu(self):
        """View: show masks, show the scale bar, full screen."""
        view_menu = self.menus["View"]

        self.toggle_masks_action = QAction("Show Masks", self.parent)
        self.toggle_masks_action.setCheckable(True)
        self.toggle_masks_action.setChecked(True)
        self.toggle_masks_action.setToolTip("Mask overlay on or off (hold H to peek under it)")
        self.toggle_masks_action.toggled.connect(
            lambda checked: self.parent.image_display.set_masks_visible(checked)
        )
        view_menu.addAction(self.toggle_masks_action)

        self.scale_bar_action = QAction("Show Scale Bar", self.parent)
        self.scale_bar_action.setCheckable(True)
        self.scale_bar_action.setChecked(True)
        self.scale_bar_action.setToolTip("Scale bar in the corner of the image "
                                         "(needs a scale: Project > Set Scale…)")
        self.scale_bar_action.toggled.connect(self.parent.set_scale_bar_visible)
        view_menu.addAction(self.scale_bar_action)

        view_menu.addSeparator()
        self.fullscreen_action = QAction("Full Screen", self.parent)
        self.fullscreen_action.setCheckable(True)
        self.fullscreen_action.setShortcut(QKeySequence("F11"))
        icon = _icon("mdi6.fullscreen")
        if icon is not None:
            self.fullscreen_action.setIcon(icon)
        self.fullscreen_action.toggled.connect(self.set_fullscreen)
        view_menu.addAction(self.fullscreen_action)
        self.actions_by_text["Full Screen"] = self.fullscreen_action

    def set_fullscreen(self, on):
        """View > Full Screen (F11): the window fills the screen, or comes back."""
        window = self.parent
        if on and not window.isFullScreen():
            self._was_maximized = window.isMaximized()
            window.showFullScreen()
        elif not on and window.isFullScreen():
            window.showMaximized() if getattr(self, "_was_maximized", False) else window.showNormal()
        logger.info("Full screen %s", "on" if on else "off")

    def _init_settings_extras(self):
        """Settings: the automatic update check, below the windows."""
        settings_menu = self.menus["Settings"]
        settings_menu.addSeparator()
        self.auto_update_action = QAction("Check for Updates Automatically", self.parent)
        self.auto_update_action.setCheckable(True)
        self.auto_update_action.setChecked(self.parent.updater.auto_check)
        self.auto_update_action.setToolTip("Once a day at start, ask GitHub whether a newer "
                                           "SegmentME is out")
        self.auto_update_action.toggled.connect(
            lambda on: setattr(self.parent.updater, "auto_check", on))
        settings_menu.addAction(self.auto_update_action)

    def show_models_dialog(self):
        """
        Manage model checkpoints and pick the model behind the SAM tool; if
        the tool is currently active, reload it with the new model right away.
        """
        was_custom = sam_registry.get_selected_key() == sam_registry.CUSTOM_KEY
        dialog = ModelManagerDialog(self.parent)
        accepted = dialog.exec()
        # Models may have been downloaded (or the custom model chosen or
        # removed) even if the dialog was cancelled.
        self.parent.sidebar.update_sam_tooltip()

        changed = False
        key = dialog.selected_key() if accepted else None
        if key is not None and key != sam_registry.get_selected_key():
            sam_registry.set_selected_key(key)
            logger.info("SAM model preference changed to %r", key)
            self.parent.sidebar.update_sam_tooltip()
            changed = True
        # A new custom file behind the "custom" choice also needs a reload.
        if dialog.custom_changed and (was_custom or
                                      sam_registry.get_selected_key() == sam_registry.CUSTOM_KEY):
            changed = True
        if not changed:
            return

        if self.parent.sidebar.sam.isChecked():
            if not self.parent.tool_manager.enable_tool("sam"):
                self.parent.sidebar.sam.setChecked(False)

    def _init_tours(self):
        """Help > Tours, first in Help: guided tours of the window (ui/tour.py)."""
        from ui import tour
        help_menu = self.menus["Help"]
        tours_menu = help_menu.addMenu("Tours")
        icon = _icon("mdi6.map-marker-path")
        if icon is not None:
            tours_menu.setIcon(icon)
        help_menu.insertMenu(help_menu.actions()[0], tours_menu)
        for key, (name, steps) in tour.TOURS.items():
            act = QAction(f"{name} ({len(steps)} steps)", self.parent)
            act.triggered.connect(lambda _checked=False, k=key: tour.start_tour(self.parent, k))
            tours_menu.addAction(act)
        self.tours_menu = tours_menu

    def project_folder(self):
        """The open project's folder, or None when there is none on disk."""
        from pathlib import Path
        root = (getattr(self.parent, "project_root", None)
                or getattr(getattr(self.parent, "state_manager", None), "project_root", None))
        if root and Path(root).is_dir():
            return Path(root)
        return None

    def open_project_folder(self, _checked=False):
        """File > Open Project Folder: show the project's files in the file manager."""
        from PyQt6.QtCore import QUrl
        from PyQt6.QtGui import QDesktopServices
        folder = self.project_folder()
        if folder is None:
            logger.warning("Open Project Folder: no project folder on disk")
            QMessageBox.warning(self.parent, "Open Project Folder",
                                "The project folder could not be found. It may have been "
                                "moved, deleted, or be on a drive that is not connected.")
            return False
        logger.info("Opening project folder %s", folder)
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            logger.warning("The file manager did not open %s", folder)
            QMessageBox.warning(self.parent, "Open Project Folder",
                                f"The folder could not be opened. It is here:\n{folder}")
            return False
        return True

    def open_log_folder(self):
        """Help > Open Log Folder"""
        from PyQt6.QtCore import QUrl
        from PyQt6.QtGui import QDesktopServices
        from services.logger import log_dir
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(log_dir())))

    def save_diagnostic_report(self):
        """Help > Save Diagnostic Report…: logs + system/project facts in one zip."""
        from datetime import datetime
        from pathlib import Path
        from PyQt6.QtWidgets import QFileDialog
        from ui import diagnostics
        name = f"SegmentME-report-{datetime.now():%Y%m%d-%H%M}.zip"
        path, _ = QFileDialog.getSaveFileName(self.parent, "Save Diagnostic Report",
                                              str(Path.home() / name), "Zip (*.zip)")
        if not path:
            return None
        try:
            diagnostics.save_report(path, self.parent)
        except Exception as exc:
            logger.exception("Saving the diagnostic report failed")
            QMessageBox.warning(self.parent, "Diagnostic Report",
                                f"The report could not be saved:\n{exc}")
            return None
        QMessageBox.information(
            self.parent, "Diagnostic Report",
            f"Saved:\n{path}\n\nSend this file to the SegmentME developer. It holds the "
            "app's log and facts about this computer and project, not your images or masks.")
        return path

    def show_about(self):
        """Help > About SegmentME: version and build."""
        from services import updates
        from version import __version__
        inst = self.parent.updater.installation
        build = ("running from source" if inst.kind == updates.SOURCE
                 else f"{inst.flavor.upper()} build, {inst.system} {inst.arch}")
        QMessageBox.about(
            self.parent, "About SegmentME",
            f"<h3>SegmentME {__version__}</h3><p>{build}</p>"
            f'<p><a href="https://github.com/{updates.REPOSITORY}">'
            f"github.com/{updates.REPOSITORY}</a></p>")

    def show_documentation(self):
        """
        Open the user guide in a resizable, styled dialog.
        """
        doc_dialog = QDialog(self.parent)
        doc_dialog.setWindowTitle("📖 SegmentME Documentation")
        doc_dialog.resize(700, 600)  # Optimal size for readability

        # Load the formatted documentation
        with open(get_resource_path("resources/docs/user_guide.txt"), "r", encoding="utf-8") as file:
            documentation_text = file.read()

        # Create a rich-text display with styling
        text_browser = QTextBrowser(doc_dialog)
        text_browser.setReadOnly(True)
        text_browser.setHtml(documentation_text.replace("\n", "<br>"))
        text_browser.setFont(QFont("Arial", 11))

        # Layout
        layout = QVBoxLayout()
        layout.addWidget(text_browser)

        # Close button
        close_button = QPushButton("Close", doc_dialog)
        close_button.clicked.connect(doc_dialog.close)
        layout.addWidget(close_button)

        doc_dialog.setLayout(layout)
        doc_dialog.exec()
