"""
The training settings window (what it sends to YOLO, what it remembers,
the dataset summary) and the training monitor (progress, time left, best
score, how a run ends).
"""
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtGui import QColor

from tests.conftest import make_image


@pytest.fixture(autouse=True)
def forget_training_settings():
    """Each test starts without remembered training settings (the test
    settings file is shared by the whole run)."""
    from PyQt6.QtCore import QSettings
    from ui.dialogs.training_dialog import SETTINGS_GROUP, SETTINGS_ORG
    settings = QSettings(SETTINGS_ORG, SETTINGS_ORG)
    settings.remove(SETTINGS_GROUP)
    settings.sync()
    yield
    settings.remove(SETTINGS_GROUP)
    settings.sync()


def _project(tmp_path, names=("a.png", "b.png", "c.png"), name="proj"):
    root = tmp_path / name
    (root / ".segmentme").mkdir(parents=True)
    for n in names:
        make_image(root / "images" / n)
    (root / f"{name}.SEproj").write_text(json.dumps({"name": name, "images": list(names)}))
    return root


def _square(x=5):
    return np.array([[x, x], [x + 10, x], [x + 10, x + 10], [x, x + 10]], dtype=np.float32)


@pytest.fixture
def window(qapp, tmp_path, no_popups):
    from ui.main_window import MainApp
    from services.recent_projects import initialize_project
    root = _project(tmp_path)
    db = str(root / ".segmentme" / "masks.db")
    win = MainApp(db_path=db)
    initialize_project(win, db)
    qapp.processEvents()
    yield win
    win.state_manager.db.conn.close()


@pytest.fixture
def dialog(window):
    from ui.dialogs.training_dialog import TrainingDialog
    d = TrainingDialog(window)
    yield d
    d.deleteLater()


def _export(root):
    for f in ("autosplit_train.txt", "autosplit_val.txt", "autosplit_test.txt", "data.yaml"):
        (root / f).write_text("x")
    (root / "labels").mkdir(exist_ok=True)


# ---------------------------------------------------------------- settings
def test_small_numbers_reach_yolo_unrounded(dialog):
    """The old window rounded every number to 2 decimals: weight decay 0.0005
    was sent as 0, hue 0.015 as 0.02."""
    s = dialog.get_settings()
    assert s.weight_decay == pytest.approx(0.0005)
    assert s.hsv_h == pytest.approx(0.015)
    assert s.lr0 == pytest.approx(0.01) and s.momentum == pytest.approx(0.937)
    dialog.perspective.setValue(0.0003)
    assert dialog.get_settings().perspective == pytest.approx(0.0003)


def test_defaults_match_yolo(dialog):
    from core.trainer.trainer_settings import TrainingSettings
    s = dialog.get_settings()
    for field in ("hsv_s", "hsv_v", "translate", "scale", "fliplr", "mosaic", "erasing", "patience"):
        assert getattr(s, field) == pytest.approx(getattr(TrainingSettings, field)), field
    assert s.epochs == 100 and s.imgsz == 640 and s.time is None
    assert s.model.endswith("yolo11n-seg.pt")


def test_yolo26_sizes_are_offered_first(dialog):
    """YOLO26 (Ultralytics 8.4) heads the list; the default stays YOLO11 Nano."""
    from ui.dialogs.training_dialog import MODELS
    offered = [dialog.model_selector.itemData(i) for i in range(dialog.model_selector.count())
               if dialog.model_selector.itemData(i)]
    assert offered[:5] == [f"yolo26{k}-seg.pt" for k in "nsmlx"]
    assert offered == [m[0] for m in MODELS if m]
    assert dialog.model_selector.currentData() == "yolo11n-seg.pt"
    dialog.model_selector.setCurrentIndex(dialog.model_selector.findData("yolo26s-seg.pt"))
    assert dialog.get_settings().model == str(Path(dialog.models_dir) / "yolo26s-seg.pt")


def test_every_listed_model_is_one_ultralytics_can_download():
    """A name Ultralytics does not know fails at the start of training."""
    downloads = pytest.importorskip("ultralytics.utils.downloads")
    from ui.dialogs.training_dialog import MODELS
    unknown = [m[0] for m in MODELS if m and m[0] not in downloads.GITHUB_ASSETS_NAMES]
    assert unknown == []


@pytest.mark.parametrize("model, version, refused", [
    ("/m/.models/yolo26n-seg.pt", "8.3.228", True),
    ("/m/.models/YOLO26x-seg.pt", "8.3.0", True),
    ("/m/.models/yolo26n-seg.pt", "8.4.202", False),
    ("/m/.models/yolo26n-seg.pt", "9.0.0", False),
    ("/m/.models/yolo11n-seg.pt", "8.3.0", False),
    ("/m/.models/yolo26n-seg.pt", "dev", False),
])
def test_worker_refuses_yolo26_on_an_old_ultralytics(model, version, refused):
    from core.trainer import training_worker
    message = training_worker._too_old_for(model, version)
    assert bool(message) is refused
    if refused:
        assert "YOLO26" in message and "8.4" in message and version in message


def test_auto_batch_is_sent_as_minus_one(dialog):
    assert dialog.batch_box.value() == 0
    assert dialog.batch_box.text().startswith("Auto")
    assert dialog.get_settings().batch == -1
    dialog.batch_box.setValue(8)
    assert dialog.get_settings().batch == 8


def test_image_size_snaps_to_a_multiple_of_32(dialog):
    dialog.imgsz_box.setValue(1000)
    dialog._snap_image_size()
    assert dialog.imgsz_box.value() == 992
    assert dialog.get_settings().imgsz % 32 == 0


def test_output_folder_never_overwrites_an_old_run(dialog):
    dialog.project_name.setText("daphnia")
    dialog.run_name.setText("run")
    first = dialog.get_settings().output_dir
    os.makedirs(first)
    second = dialog.get_settings()
    assert second.output_dir.endswith(os.path.join("daphnia", "run1"))
    assert second.name == "run1" and second.project == "daphnia"
    assert "run1" in dialog.output_dir_input.text()


def test_empty_names_fall_back_to_defaults(dialog):
    dialog.project_name.setText("")
    dialog.run_name.setText("  ")
    s = dialog.get_settings()
    assert s.project == "my-model" and s.name == "run"


def test_names_cannot_hold_folder_separators(dialog):
    from PyQt6.QtGui import QValidator
    validator = dialog.project_name.validator()
    assert validator.validate("my model-2", 0)[0] == QValidator.State.Acceptable
    assert validator.validate("../evil", 0)[0] != QValidator.State.Acceptable


def test_continue_from_an_earlier_training(window, tmp_path):
    from ui.dialogs.training_dialog import TrainingDialog
    weights = tmp_path / "proj" / "trainings" / "daphnia" / "run" / "weights" / "best.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"x")
    d = TrainingDialog(window)
    index = d.start_from.findData(str(weights))
    assert index == 1                                       # right after "A new model"
    assert "daphnia/run" in d.start_from.itemText(1)
    d.start_from.setCurrentIndex(1)
    assert not d.model_selector.isEnabled()                 # its size is fixed
    assert d.get_settings().model == str(weights)
    d.start_from.setCurrentIndex(0)
    assert d.model_selector.isEnabled()
    assert d.get_settings().model.endswith(".pt") and "trainings" not in d.get_settings().model


def _checkpoint(path, task):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train_args": {"task": task}}, str(path))
    return path


def test_start_from_does_not_list_the_models_folder(window, tmp_path, monkeypatch):
    """Only a new model, this project's trainings and Browse (the models
    folder also holds non-YOLO files such as FastSAM)."""
    from services import model_store
    from ui.dialogs.training_dialog import BROWSE, TrainingDialog
    mine = _checkpoint(tmp_path / "models" / "yolo" / "FastSAM-s.pt", "segment")
    monkeypatch.setattr(model_store, "installed_yolo_models", lambda: [mine])
    d = TrainingDialog(window)
    assert d.start_from.findData(str(mine)) < 0
    texts = [d.start_from.itemText(i) for i in range(d.start_from.count())]
    assert not any("Your model" in t for t in texts)
    assert d.start_from.itemData(d.start_from.count() - 1) == BROWSE


def test_browse_for_a_custom_model(window, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog
    from ui.dialogs.training_dialog import BROWSE, TrainingDialog
    custom = _checkpoint(tmp_path / "elsewhere" / "DaphnAI.pt", "segment")
    d = TrainingDialog(window)
    browse = d.start_from.findData(BROWSE)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(custom), ""))
    d.start_from.setCurrentIndex(browse)
    d._start_from_activated(browse)
    assert d.start_from.currentData() == str(custom)
    assert d.start_from.currentText() == "Custom: DaphnAI.pt"
    assert not d.model_selector.isEnabled()
    assert d.get_settings().model == str(custom)
    assert d.start_from.findData(BROWSE) == d.start_from.count() - 1   # browse stays last
    d.use_custom_model(str(custom))                                   # chosen again: not added twice
    assert sum(d.start_from.itemData(i) == str(custom) for i in range(d.start_from.count())) == 1


def test_browse_cancelled_keeps_the_previous_choice(dialog, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog
    from ui.dialogs.training_dialog import BROWSE
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    browse = dialog.start_from.findData(BROWSE)
    dialog.start_from.setCurrentIndex(browse)
    dialog._start_from_activated(browse)
    assert dialog.start_from.currentIndex() == 0
    assert dialog.get_settings().model.endswith("yolo11n-seg.pt")


def test_a_detection_model_is_refused(window, tmp_path, monkeypatch, no_popups):
    from ui.dialogs.training_dialog import TrainingDialog
    detect = _checkpoint(tmp_path / "yolo11n.pt", "detect")
    d = TrainingDialog(window)
    assert d.use_custom_model(str(detect)) is False
    assert no_popups and no_popups[-1][1] == "Not a Segmentation Model"
    assert d.start_from.findData(str(detect)) < 0
    assert d.start_from.currentIndex() == 0


def test_custom_model_is_remembered(window, tmp_path, monkeypatch):
    from ui.dialogs.training_dialog import TrainingDialog
    custom = _checkpoint(tmp_path / "elsewhere" / "DaphnAI.pt", "segment")
    d = TrainingDialog(window)
    d.use_custom_model(str(custom))
    d.remember()
    again = TrainingDialog(window)
    assert again.start_from.currentData() == str(custom)
    custom.unlink()                                          # moved away since
    assert TrainingDialog(window).start_from.currentIndex() == 0


def test_settings_are_remembered(window, monkeypatch):
    from ui.dialogs.training_dialog import TrainingDialog
    d = TrainingDialog(window)
    _export(d.project_root)
    monkeypatch.setattr(d, "export_is_outdated", lambda: False)
    d.epoch_box.setValue(250)
    d.imgsz_box.setValue(1024)
    d._set("model", "yolo11s-seg.pt")
    d.project_name.setText("daphnia")
    d.weight_decay.setValue(0.0007)
    d.degrees.setValue(180)
    d.flipud.setValue(0.5)
    d.validate_and_accept()
    assert d.result() == 1

    again = TrainingDialog(window)
    assert again.epoch_box.value() == 250 and again.imgsz_box.value() == 1024
    assert again.model_selector.currentData() == "yolo11s-seg.pt"
    assert again.project_name.text() == "daphnia"
    assert again.weight_decay.value() == pytest.approx(0.0007)
    assert again.degrees.value() == 180 and again.flipud.value() == pytest.approx(0.5)

    again.reset_to_defaults()
    assert again.epoch_box.value() == 100 and again.degrees.value() == 0
    assert again.flipud.value() == 0


def test_cancelled_settings_are_not_remembered(window):
    from ui.dialogs.training_dialog import TrainingDialog
    d = TrainingDialog(window)
    d.epoch_box.setValue(333)
    d.reject()
    assert TrainingDialog(window).epoch_box.value() == 100


def test_augmentation_has_no_preset_menu(dialog):
    from PyQt6.QtWidgets import QComboBox
    combos = [c for c in dialog.augment_tab.findChildren(QComboBox)
              if not dialog.aug_steps.isAncestorOf(c)]          # the steps' own lists
    assert set(combos) == {dialog.copy_paste_mode, dialog.auto_augment}
    dialog.mosaic.setValue(0.3)
    assert dialog.get_settings().mosaic == pytest.approx(0.3)


def test_summary_counts_images_and_masks_per_class(window):
    from ui.dialogs.training_dialog import TrainingDialog
    state = window.state_manager
    state.class_manager.add_class("pulex", QColor("#2a78d6"))
    state.class_manager.add_class("galeata", QColor("#eb6834"))
    state.class_manager.add_class("empty", QColor("#1baf7a"))
    for image, cls in (("a", "pulex"), ("a", "pulex"), ("b", "galeata")):
        state.mask_manager.save_mask(_square(), image, cls)
    d = TrainingDialog(window)
    annotated, total, classes = d.dataset_summary()
    assert annotated == 2 and total == 3
    counts = {name: n for name, _colour, n in classes}
    assert counts["pulex"] == 2 and counts["galeata"] == 1 and counts["empty"] == 0
    assert "2 of 3 images annotated" in d.summary_headline.text()
    assert "3 masks" in d.summary_headline.text()
    assert "empty" in d.summary_classes.text()             # listed as not learned
    assert "Not exported yet" in d.summary_export.text()


def test_summary_says_when_the_export_is_current(window):
    from ui.dialogs.training_dialog import TrainingDialog
    root = window.state_manager.project_root
    _export(root)
    future = time.time() + 60
    os.utime(root / "data.yaml", (future, future))
    assert "up to date" in TrainingDialog(window).summary_export.text()


def test_device_is_shown_without_a_popup(window, no_popups):
    from ui.dialogs.training_dialog import TrainingDialog
    d = TrainingDialog(window)
    assert no_popups == []                                 # the old window always popped one up
    assert d.device_info.label in d.device_label.text()
    assert d.get_settings().device == d.device_info.device


@pytest.mark.parametrize("power", [0.3, 0.5, 1.0])
def test_class_weights_match_ultralytics(power):
    """The preview uses Ultralytics' own formula (DetectionTrainer, >= 8.4)."""
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from ui.dialogs.training_dialog import TrainingDialog
    counts = np.array([8545, 192, 0, 152], np.float32)          # one class without masks
    theirs = DetectionTrainer.compute_class_weights(
        SimpleNamespace(args=SimpleNamespace(cls_pw=power)), counts)
    theirs = theirs / theirs.mean()
    assert TrainingDialog.class_weights(counts, power) == pytest.approx(list(theirs), rel=1e-5)


def test_class_balance_reaches_yolo_and_shows_the_weights(window):
    from ui.dialogs.training_dialog import TrainingDialog
    state = window.state_manager
    state.class_manager.add_class("object", QColor("#2a78d6"))
    state.class_manager.add_class("short", QColor("#eb6834"))
    for i in range(9):
        state.mask_manager.save_mask(_square(), "a", "object")
    state.mask_manager.save_mask(_square(), "b", "short")
    d = TrainingDialog(window)
    assert d.cls_pw.text() == "Off" and d.get_settings().cls_pw == 0
    assert "every class counts the same" in d.class_weights_label.text()
    assert d.get_settings().to_train_overrides()["cls_pw"] == 0
    d.cls_pw.setValue(0.5)
    text = d.class_weights_label.text()
    assert "object" in text and "short" in text and "×0.50" in text and "×1.50" in text
    s = d.get_settings()
    assert s.cls_pw == pytest.approx(0.5)
    assert s.to_train_overrides()["cls_pw"] == pytest.approx(0.5)
    d.remember()
    assert TrainingDialog(window).cls_pw.value() == pytest.approx(0.5)


def test_every_setting_has_the_ultralytics_tooltip(dialog):
    from PyQt6.QtWidgets import QFormLayout
    from ui.dialogs.training_dialog import DOCS
    for attr, (argument, _default, description) in DOCS.items():
        tip = getattr(dialog, attr).toolTip()
        assert f"<b>{argument}</b>" in tip and description[:40] in tip, attr
    labelled = 0
    for form in dialog._forms:                             # the labels carry it too
        for row in range(form.rowCount()):
            field = form.itemAt(row, QFormLayout.ItemRole.FieldRole)
            label = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
            if field and label and label.widget() and field.widget() in [getattr(dialog, a) for a in DOCS]:
                assert label.widget().toolTip() == field.widget().toolTip()
                labelled += 1
    assert labelled == len(DOCS)


def test_cards_use_two_columns_when_wide(dialog, qapp):
    from PyQt6.QtWidgets import QAbstractSpinBox
    grid = dialog.training_tab.widget()
    dialog.resize(1100, 700)
    dialog.show()
    qapp.processEvents()
    assert grid._columns == 2
    dialog.resize(600, 700)
    qapp.processEvents()
    assert grid._columns == 1
    widths = {box.width() for box in dialog.findChildren(QAbstractSpinBox)}
    assert len(widths) == 1                                  # every number box the same width


def test_cards_go_to_one_column_with_large_fonts(window, qapp):
    """With wide fonts (Windows) two cards side by side are wider than the
    two-column threshold; the grid must still drop to one column instead of
    staying wide behind a horizontal scrollbar."""
    from ui.dialogs.training_dialog import TWO_COLUMNS_FROM, TrainingDialog
    old = qapp.font()
    big = qapp.font()
    big.setPointSize(14)
    qapp.setFont(big)
    try:
        d = TrainingDialog(window)
        grid = d.training_tab.widget()
        d.resize(1600, 700)
        d.show()
        qapp.processEvents()
        assert grid._columns == 2
        d.resize(600, 700)
        qapp.processEvents()
        page = d.training_tab.viewport().width()
        m = grid._grid.contentsMargins()
        one_card = max(c.minimumSizeHint().width() for c, _ in grid._cards) + m.left() + m.right()
        if one_card >= TWO_COLUMNS_FROM or page >= TWO_COLUMNS_FROM:
            # Fonts so wide (this platform) that one card alone, or the
            # narrowest the dialog allows, is past the threshold: two
            # columns is right there, nothing to check.
            pytest.skip(f"one card {one_card}px, page {page}px")
        assert grid._columns == 1, f"page {page}px, grid {grid.width()}px, one card {one_card}px"
        assert grid.width() <= max(page, one_card)          # no needless horizontal scrolling
        d.close()
        d.deleteLater()
    finally:
        qapp.setFont(old)


def test_input_boxes_hold_only_the_value(dialog):
    from PyQt6.QtWidgets import QDoubleSpinBox, QSpinBox
    for box in dialog.findChildren((QSpinBox, QDoubleSpinBox)):
        assert box.suffix() == "" and box.prefix() == "", box
    assert dialog.epoch_box.text() == "100"
    assert dialog.patience_box.text() == "100"
    dialog.patience_box.setValue(0)
    assert dialog.patience_box.text() == "Off"
    assert dialog.batch_box.text() == "Auto"


def test_describe_device_on_a_cpu(monkeypatch):
    import torch
    from services import hardware
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    info = hardware.describe_device()
    assert info.device == "cpu" and not info.fast


@pytest.fixture
def not_a_mac(monkeypatch):
    from services import hardware
    monkeypatch.setattr(hardware.platform, "system", lambda: "Linux")


def test_why_no_gpu_names_the_cpu_build(monkeypatch, not_a_mac):
    import torch
    from services import hardware
    monkeypatch.setattr(torch.version, "cuda", None)
    assert hardware.why_no_gpu() == hardware.CPU_BUILD_REASON


def test_why_no_gpu_passes_on_the_cuda_error(monkeypatch, not_a_mac):
    import torch
    from services import hardware
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def init():
        raise RuntimeError("Found no NVIDIA driver on your system.")
    monkeypatch.setattr(torch.cuda, "init", init)
    reason = hardware.why_no_gpu()
    assert "CUDA 12.6" in reason and "Found no NVIDIA driver" in reason


def test_why_no_gpu_passes_on_the_driver_warning(monkeypatch, not_a_mac):
    import warnings
    import torch
    from services import hardware
    monkeypatch.setattr(torch.version, "cuda", "12.6")

    def is_available():
        warnings.warn("The NVIDIA driver on your system is too old (found version 11040).")
        return False
    monkeypatch.setattr(torch.cuda, "is_available", is_available)
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    assert "driver on your system is too old" in hardware.why_no_gpu()


def test_why_no_gpu_is_none_with_a_gpu_or_on_a_mac(monkeypatch):
    import torch
    from services import hardware
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert hardware.why_no_gpu() is None
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert hardware.why_no_gpu() is None


@pytest.mark.parametrize("built, machine, words", [
    (False, "arm64", "built without Apple GPU"),
    (True, "x86_64", "Apple Silicon Mac"),
    (True, "arm64", "macOS 12.3"),
])
def test_why_no_gpu_on_a_mac_without_mps(monkeypatch, built, machine, words):
    import torch
    from services import hardware
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware.platform, "machine", lambda: machine)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_built", lambda: built)
    assert words in hardware.why_no_gpu()


def test_mac_training_runs_on_apple_gpu(monkeypatch):
    import torch
    from services import hardware
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    info = hardware.describe_device()
    assert info.device == "mps" and info.fast


def test_training_dialog_says_why_there_is_no_gpu(window, qapp, monkeypatch):
    import torch
    from services import hardware
    from ui.dialogs.training_dialog import TrainingDialog
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", None)
    d = TrainingDialog(window)
    assert d.no_gpu_label.text() == hardware.CPU_BUILD_REASON
    d.deleteLater()


# ----------------------------------------------------------------- monitor
def _results(path, rows, epochs_total=10):
    lines = ["epoch,time,train/box_loss,train/seg_loss,train/cls_loss,train/dfl_loss,"
             "metrics/precision(M),metrics/recall(M),metrics/mAP50(M),metrics/mAP50-95(M),val/seg_loss"]
    for e in range(1, rows + 1):
        score = [0.2, 0.5, 0.4][min(e - 1, 2)]
        lines.append(f"{e},{60 * e},{1.0 / e},{2.0 / e},{0.5 / e},{0.3 / e},"
                     f"0.6,0.5,0.7,{score},{2.5 / e}")
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def monitor(qapp, tmp_path):
    from ui.dialogs.training_monitor import TrainingMonitor
    out = tmp_path / "trainings" / "daphnia" / "run"
    out.mkdir(parents=True)
    m = TrainingMonitor()
    m.set_run(SimpleNamespace(output_dir=str(out), epochs=10))
    yield m, out
    m.timer.stop()
    m.deleteLater()


def test_monitor_shows_progress_time_left_and_best_score(monitor):
    m, out = monitor
    assert m.chip.text() == "Starting…"
    assert "daphnia/run" in m.title.text()
    _results(out / "results.csv", 3)
    m._read_results()
    assert m.chip.text() == "Training"
    assert m.progress.value() == 30 and m.progress.format() == "Epoch 3 of 10"
    assert m.best_tile.value.text() == "0.500" and m.best_tile.detail.text() == "epoch 2"
    assert m.left_tile.value.text() == "about 7:00"         # 60 s per epoch, 7 to go
    assert m.loss_tile.detail.text() == "↓ falling"
    xs, ys = m._curves["score:mAP50-95"].getData()
    assert list(xs) == [1, 2, 3] and list(ys) == pytest.approx([0.2, 0.5, 0.4])
    assert len(m._curves["val/seg_loss"].getData()[0]) == 3


def test_monitor_rereads_only_a_changed_file(monitor, monkeypatch):
    import pandas as pd
    m, out = monitor
    _results(out / "results.csv", 2)
    reads = []
    real = pd.read_csv
    monkeypatch.setattr(pd, "read_csv", lambda *a, **k: reads.append(1) or real(*a, **k))
    m._read_results()
    m._read_results()
    m._read_results()
    assert reads == [1]


def test_monitor_curves_are_updated_not_duplicated(monitor):
    m, out = monitor
    for rows in (1, 2, 3):
        _results(out / "results.csv", rows)
        m._read_results(force=True)
    assert len(m.trainval_plot.listDataItems()) == 4
    assert len(m.metrics_plot.listDataItems()) == 5


def test_monitor_falls_back_to_box_scores(monitor):
    import pandas as pd
    m, _out = monitor
    m.show_results(pd.DataFrame({"epoch": [1, 2], "metrics/mAP50-95(B)": [0.1, 0.3]}))
    assert m.best_tile.value.text() == "0.300"


def test_monitor_finished_offers_close_and_the_folder(monitor, monkeypatch):
    from PyQt6.QtGui import QDesktopServices
    m, out = monitor
    _results(out / "results.csv", 10)
    m.set_finished("finished")
    assert m.chip.text() == "Finished" and m.progress.value() == 100
    assert m.stop_btn.text() == "Close" and m.stop_btn.isEnabled()
    assert not m.open_btn.isHidden()
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile()))
    m.open_btn.click()
    assert [Path(p) for p in opened] == [out]      # QUrl gives "/" even on Windows
    assert not m.timer.isActive()


def test_monitor_says_when_training_ended_early(monitor):
    m, out = monitor
    _results(out / "results.csv", 4)                       # 4 of 10: patience ended it
    m.set_finished("finished")
    assert "Finished early" in m.progress.format()
    assert m.left_tile.value.text() == "Done"


def test_monitor_failure_opens_the_log(monitor):
    m, _out = monitor
    m.append_log("Traceback: CUDA out of memory")
    m.set_finished("failed")
    assert m.chip.text() == "Failed"
    assert m.log_toggle.isChecked() and not m.log_view.isHidden()
    assert "out of memory" in m.log_view.toPlainText()


def test_monitor_stopped_by_the_user(monitor):
    m, _out = monitor
    stopped = []
    m.set_stop_callback(lambda: stopped.append(1))
    m._on_stop()
    assert stopped == [1] and m.stop_btn.text() == "Stopping…" and not m.stop_btn.isEnabled()
    m.set_finished("finished")                 # the worker ends normally after the stop
    assert m.chip.text() == "Stopped" and m.stop_btn.text() == "Close"


def test_monitor_log_shows_the_last_line_while_folded(monitor):
    m, _out = monitor
    assert m.log_view.isHidden()
    m.append_log("Epoch 3/10  seg_loss 1.2")
    assert m.last_line.text() == "Epoch 3/10  seg_loss 1.2"
    m.log_toggle.setChecked(True)
    assert not m.log_view.isHidden()


def test_monitor_header_says_what_trains_and_shows_the_epoch_big(monitor):
    m, out = monitor
    m.set_run(SimpleNamespace(output_dir=str(out), epochs=10, model="/x/yolo11n-seg.pt",
                              device="cpu", imgsz=640))
    assert m.subtitle.text() == "yolo11n-seg  ·  CPU  ·  640 px images"
    assert m.epoch_label.text() == "Waiting for the first epoch…"
    _results(out / "results.csv", 3)
    m._read_results()
    assert m.epoch_label.text() == "Epoch 3 of 10" and m.percent_label.text() == "30%"
    assert not m.progress.isTextVisible()                     # the big label says it


def test_monitor_status_dot_pulses_only_while_training(monitor):
    m, out = monitor
    assert not m.dot.timer.isActive()                         # starting
    _results(out / "results.csv", 2)
    m._read_results()
    assert m.chip.text() == "Training" and m.dot.timer.isActive()
    m.set_finished("finished")
    assert not m.dot.timer.isActive()


def test_monitor_stop_is_red_until_it_becomes_close(monitor):
    m, _out = monitor
    assert m.stop_btn.objectName() == "stopButton"
    m.set_finished("stopped")
    assert m.stop_btn.text() == "Close" and m.stop_btn.objectName() != "stopButton"


def test_monitor_tiles_colour_the_loss_trend(monitor):
    m, out = monitor
    _results(out / "results.csv", 3)
    m._read_results()
    assert m.loss_tile.detail.text() == "↓ falling"
    assert "#1baf7a" in m.loss_tile.detail.styleSheet()        # green: getting better
    m.loss_tile.set("1.0", "")
    assert m.loss_tile.detail.styleSheet() == ""


def test_monitor_shades_under_the_main_curves_only(monitor):
    m, out = monitor
    _results(out / "results.csv", 3)
    m._read_results()
    shaded = [k for k, c in m._curves.items() if id(c) in m._fills]
    assert sorted(shaded) == ["score:mAP50-95", "train/seg_loss"]


def test_windows_restyle_when_the_system_switches_light_dark(window, qapp):
    from PyQt6.QtGui import QPalette
    from ui import theme
    sheet, palette, mode = qapp.styleSheet(), QPalette(qapp.palette()), theme.mode()
    other = theme.LIGHT if mode == theme.DARK else theme.DARK
    try:
        theme.apply(qapp, other)
        assert theme.gradient(other) in window.sidebar.styleSheet()
    finally:
        theme.apply(qapp, mode)
        qapp.setPalette(palette)
        qapp.setStyleSheet(sheet)
    assert theme.gradient(mode) in window.sidebar.styleSheet()


def test_worker_reports_how_training_ended(monkeypatch):
    from core.trainer import worker as worker_module
    from core.trainer.worker import TrainingWorker

    class FakeProcess:
        def __init__(self, code):
            self.code = code
            self.stdin = SimpleNamespace(write=lambda b: None, close=lambda: None)

        def wait(self):
            return self.code

    settings = SimpleNamespace(to_train_overrides=lambda: {"model": "m.pt"})
    for code, stopping, expected in ((0, False, "finished"), (1, False, "failed"), (-15, True, "stopped")):
        w = TrainingWorker(settings)
        monkeypatch.setattr(worker_module.subprocess, "Popen", lambda *a, **k: FakeProcess(code))
        monkeypatch.setattr(w, "_pump_output", lambda: None)
        w._stopping = stopping
        w.run()
        assert w.outcome == expected


# ------------------------------------------- extra augmented copies (tab)
def _drop(area, mime, data, y):
    """Drop `data` (as `mime`) on the pipeline at height y, as a drag would."""
    from PyQt6.QtCore import QMimeData, QPointF, Qt
    from PyQt6.QtGui import QDropEvent
    payload = QMimeData()
    payload.setData(mime, data)
    event = QDropEvent(QPointF(10, y), Qt.DropAction.CopyAction | Qt.DropAction.MoveAction,
                       payload, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    area.dropEvent(event)


def _ops(editor):
    return [s["op"] for s in editor.steps()]


def test_extra_copies_are_off_by_default(dialog):
    from core.trainer import augment
    assert dialog.aug_copies.value() == 0 and dialog.aug_copies.text() == "Off"
    assert dialog.aug_steps.steps() == augment.clean_steps(augment.DEFAULT_STEPS)
    assert dialog.get_settings().offline_augment is None
    assert "Off" in dialog.aug_estimate.text()


def test_extra_copies_reach_the_training(dialog):
    editor = dialog.aug_steps
    dialog.aug_copies.setValue(4)
    editor.set_steps([])
    editor.add("ToGray")
    editor.add("Rotate")
    editor.tiles[1].chance.setValue(0.3)
    low, high = editor.tiles[1].arg_editors["limit"].boxes
    low.setValue(-15)
    high.setValue(15)
    offline = dialog.get_settings().offline_augment
    assert offline == {"copies": 4, "steps": [
        {"op": "ToGray", "p": 0.5, "params": {}},
        {"op": "Rotate", "p": 0.3, "params": {"limit": [-15.0, 15.0]}}]}
    assert dialog.get_settings().to_train_overrides()["offline_augment"] == offline


def test_every_argument_is_in_its_tile(dialog):
    from core.trainer import augment
    editor = dialog.aug_steps
    editor.set_steps([])
    editor.add("RandomBrightnessContrast")
    tile = editor.tiles[0]
    assert set(tile.arg_editors) == {a.name for a in augment.catalogue()[
        "RandomBrightnessContrast"].args}
    tile.arg_editors["brightness_by_max"].box.setChecked(False)
    assert editor.steps()[0]["params"] == {"brightness_by_max": False}
    tile.arg_editors["brightness_by_max"].box.setChecked(True)      # back to the default
    assert editor.steps()[0]["params"] == {}


def test_a_typed_value_and_a_refused_value(dialog):
    editor = dialog.aug_steps
    editor.set_steps([{"op": "CoarseDropout", "p": 1}])
    tile = editor.tiles[0]
    fill = tile.arg_editors["fill"].box                   # a free value: typed as Python
    fill.setText("'random'")
    fill.editingFinished.emit()
    assert editor.steps()[0]["params"]["fill"] == "random"
    fill.setText("not python(")
    fill.editingFinished.emit()
    assert "is not a value" in tile.error.text()
    low, high = tile.arg_editors["num_holes_range"].boxes
    high.setValue(1)
    low.setValue(5)                                        # 5 to 1: refused
    tile = editor.tiles[0]
    assert tile.error.isVisibleTo(tile) and "num_holes_range" in tile.error.text()
    assert editor.errors()[0][0] == 0


def test_refused_values_do_not_start_training(dialog, no_popups):
    dialog.aug_copies.setValue(2)
    dialog.aug_steps.set_steps([{"op": "HorizontalFlip", "p": 0.5},
                                {"op": "CoarseDropout", "p": 1,
                                 "params": {"num_holes_range": [5, 1]}}])
    dialog.validate_and_accept()
    assert dialog.result() == 0
    title, text = no_popups[-1][1:]
    assert title == "Extra Training Images" and text.startswith("Step 2 (CoarseDropout)")


def test_drag_from_the_library_into_the_pipeline(dialog, qapp):
    from ui.dialogs.augment_steps import MIME
    editor = dialog.aug_steps
    editor.set_steps([{"op": "HorizontalFlip"}, {"op": "VerticalFlip"}])
    dialog.resize(1000, 800)
    dialog.tabs.setCurrentWidget(dialog.augment_tab)
    dialog.show()
    qapp.processEvents()
    second = editor.tiles[1].geometry()
    _drop(editor.tiles_area, MIME, b"CLAHE", second.top() + 2)          # onto the 2nd tile
    assert _ops(editor) == ["HorizontalFlip", "CLAHE", "VerticalFlip"]
    _drop(editor.tiles_area, MIME, b"ToGray\nNoSuchThing", 10_000)     # below the last
    assert _ops(editor) == ["HorizontalFlip", "CLAHE", "VerticalFlip", "ToGray"]
    dialog.hide()


def test_drag_a_tile_to_reorder(dialog, qapp):
    from ui.dialogs.augment_steps import STEP_MIME
    editor = dialog.aug_steps
    editor.set_steps([{"op": "HorizontalFlip"}, {"op": "VerticalFlip"}, {"op": "ToGray"}])
    dialog.resize(1000, 800)
    dialog.tabs.setCurrentWidget(dialog.augment_tab)
    dialog.show()
    qapp.processEvents()
    _drop(editor.tiles_area, STEP_MIME, b"2", 0)                         # last to the top
    assert _ops(editor) == ["ToGray", "HorizontalFlip", "VerticalFlip"]
    _drop(editor.tiles_area, STEP_MIME, b"0", 10_000)                    # first to the end
    assert _ops(editor) == ["HorizontalFlip", "VerticalFlip", "ToGray"]
    dialog.hide()


def test_tile_buttons_move_reset_and_remove(dialog):
    editor = dialog.aug_steps
    editor.set_steps([{"op": "HorizontalFlip"}, {"op": "GaussianBlur", "p": 0.2},
                      {"op": "Rotate", "params": {"limit": [-5, 5]}}])
    assert not editor.tiles[0].up.isEnabled() and not editor.tiles[2].down.isEnabled()
    editor.tiles[2].up.click()
    assert _ops(editor) == ["HorizontalFlip", "Rotate", "GaussianBlur"]
    editor.tiles[1].reset.click()
    assert editor.steps()[1]["params"] == {}
    editor.tiles[0].remove.click()
    assert _ops(editor) == ["Rotate", "GaussianBlur"]
    assert editor.tiles[0].title.text().startswith("<b>Rotate")
    assert [t.badge.text() for t in editor.tiles] == ["1", "2"]      # numbered in order
    assert "Gaussian\u200bBlur" in editor.tiles[1].title.text()


def test_library_search_and_double_click(dialog):
    from core.trainer import augment
    editor = dialog.aug_steps
    library = editor.library
    every = [library.groups[g].child(i) for g in augment.GROUPS
             for i in range(library.groups[g].childCount())]
    assert len(every) == len(augment.catalogue())
    editor.search.setText("blur")
    shown = [i.data(0, 256) for i in every if not i.isHidden()]
    assert "GaussianBlur" in shown and "MotionBlur" in shown and "HorizontalFlip" not in shown
    editor.search.setText("zzzz nothing")
    assert "No augmentation matches" in editor.summary.text()
    editor.search.clear()
    editor.set_steps([])
    item = next(i for i in every if i.data(0, 256) == "Sharpen")
    library.itemDoubleClicked.emit(item, 0)
    assert _ops(editor) == ["Sharpen"]


def test_extra_copies_are_remembered_and_reset(window):
    from ui.dialogs.training_dialog import TrainingDialog
    from core.trainer import augment
    first = TrainingDialog(window)
    first.aug_copies.setValue(3)
    first.aug_steps.set_steps([{"op": "ElasticTransform", "p": 0.7, "params": {"alpha": 120}}])
    first.remember()
    second = TrainingDialog(window)
    assert second.aug_copies.value() == 3
    assert second.aug_steps.steps() == [
        {"op": "ElasticTransform", "p": 0.7, "params": {"alpha": 120}}]
    second.reset_button.click()
    assert second.aug_copies.value() == 0
    assert second.aug_steps.steps() == augment.clean_steps(augment.DEFAULT_STEPS)
    first.deleteLater()
    second.deleteLater()


def test_broken_remembered_steps_do_not_break_the_window(window):
    from PyQt6.QtCore import QSettings
    from ui.dialogs.training_dialog import SETTINGS_GROUP, SETTINGS_ORG, TrainingDialog
    s = QSettings(SETTINGS_ORG, SETTINGS_ORG)
    s.setValue(f"{SETTINGS_GROUP}/aug_steps", '[{"op": "gone"}, {"op": "ToGray", "p": 9}]')
    s.setValue(f"{SETTINGS_GROUP}/aug_copies", "many")
    s.sync()
    d = TrainingDialog(window)
    assert d.aug_steps.steps() == [{"op": "ToGray", "p": 1.0, "params": {}}]
    assert d.aug_copies.value() == 0
    d.deleteLater()


def test_copies_without_steps_do_not_start_training(dialog, no_popups):
    dialog.aug_copies.setValue(2)
    dialog.aug_steps.set_steps([])
    assert "Add at least one step" in dialog.aug_estimate.text()
    dialog.validate_and_accept()
    assert dialog.result() == 0
    assert no_popups[-1][1] == "Extra Training Images"
    assert dialog.tabs.currentWidget() is dialog.augment_tab


def test_estimate_counts_the_annotated_training_images(dialog, window):
    root = Path(window.state_manager.project_root)
    (root / "labels").mkdir(exist_ok=True)
    (root / "autosplit_train.txt").write_text("./images/a.png\n./images/b.png\n")
    (root / "labels" / "a.txt").write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n")
    (root / "labels" / "b.txt").write_text("")                   # no masks: not copied
    dialog.refresh_summary()
    dialog.aug_copies.setValue(5)
    assert dialog.aug_estimate.text() == "1 training images × 5 = 5 extra images"


def test_preview_shows_copies_of_an_annotated_image(dialog, window, monkeypatch):
    from PyQt6.QtWidgets import QDialog
    state = window.state_manager
    state.class_manager.add_class("object", QColor("#2a78d6"))
    state.mask_manager.save_mask(_square(), "a", "object")
    dialog.refresh_summary()
    monkeypatch.setattr(QDialog, "exec", lambda self: 0)
    preview = dialog.preview_augmentation()
    assert preview is not None
    assert [name for name, _rgb, _objects in preview.samples] == ["a"]
    assert all(not tile.pixmap().isNull() for tile in preview.tiles)
    preview.again_button.click()
    preview.deleteLater()


def test_preview_without_masks_explains(dialog, no_popups):
    assert dialog.preview_augmentation() is None
    assert no_popups[-1][1] == "Nothing to Preview"


def test_editor_never_needs_a_sideways_scrollbar(dialog, qapp):
    dialog.aug_steps.set_steps([{"op": "RandomSunFlare"}, {"op": "Affine"}])
    dialog.tabs.setCurrentWidget(dialog.augment_tab)
    dialog.resize(600, 800)
    dialog.show()
    qapp.processEvents()
    qapp.processEvents()
    assert not dialog.augment_tab.horizontalScrollBar().isVisible()
    dialog.hide()


def test_arguments_fold_away(dialog):
    editor = dialog.aug_steps
    editor.set_steps([{"op": "Rotate", "params": {"limit": [-5, 5]}}, {"op": "GaussianBlur"},
                      {"op": "HorizontalFlip"}])
    rotate, blur, flip = editor.tiles
    # remembered steps come folded, with what differs from the defaults
    assert not rotate.is_expanded() and not rotate.body.isVisibleTo(rotate)
    assert rotate.changed_summary.text() == "limit=(-5, 5)"
    assert blur.changed_summary.text().endswith("all at their defaults")
    assert not flip.fold.isVisibleTo(flip)                        # nothing to fold
    rotate.fold.click()
    assert rotate.body.isVisibleTo(rotate) and not rotate.changed_summary.isVisibleTo(rotate)
    editor.move(0, 1)                                             # stays open when moved
    assert editor.tiles[1].is_expanded() and not editor.tiles[0].is_expanded()
    editor.add("CLAHE")                                           # a new step opens
    assert editor.tiles[3].is_expanded()
    editor.tiles[3].fold.click()                                  # its one button folds it
    assert not editor.tiles[3].is_expanded()


def test_only_the_preview_button_under_the_pipeline(dialog):
    from PyQt6.QtWidgets import QPushButton
    texts = [b.text() for b in dialog.aug_steps.findChildren(QPushButton)]
    assert texts == ["Preview…"]


def test_a_step_with_refused_values_opens_itself(dialog):
    editor = dialog.aug_steps
    editor.set_steps([{"op": "CoarseDropout", "p": 1, "params": {"num_holes_range": [5, 1]}}])
    assert editor.tiles[0].is_expanded()


def test_folded_summary_follows_the_arguments(dialog):
    editor = dialog.aug_steps
    editor.set_steps([{"op": "Rotate"}])
    tile = editor.tiles[0]
    tile.arg_editors["crop_border"].box.setChecked(True)
    assert tile.changed_summary.text() == "crop_border=True"


def test_pipeline_tiles_show_their_group_and_the_step_count(dialog):
    from core.trainer import augment
    editor = dialog.aug_steps
    editor.set_steps([augment.new_step("Rotate"), augment.new_step("GaussianBlur")])
    rotate, blur = editor.tiles
    assert rotate.property("group") == "spatial" and blur.property("group") == "pixel"
    assert rotate.subtitle.text() == "Position and shape"
    assert editor.count_pill.text() == "2 steps"
    editor.set_steps([])
    assert editor.count_pill.isHidden() and not editor.empty_hint.isHidden()


def test_argument_labels_are_readable_and_tooltips_keep_the_real_name(dialog):
    from core.trainer import augment
    editor = dialog.aug_steps
    editor.set_steps([augment.new_step("Rotate")])
    labels = {label.text(): label.toolTip() for label, _w in editor.tiles[0]._pairs}
    assert "Border mode:" in labels and "border_mode" in labels["Border mode:"]


def test_library_groups_count_what_the_search_shows(dialog):
    library = dialog.aug_steps.library
    dialog.aug_steps.search.setText("blur")
    texts = [top.text(0) for top in library.groups.values() if not top.isHidden()]
    assert texts and all(t.endswith(")") for t in texts)
    shown = sum(int(t.rsplit("(", 1)[1][:-1]) for t in texts)
    assert f"{shown} match" in dialog.aug_steps.summary.text()


def test_preview_shows_the_steps_as_chips_and_scales_the_images(dialog, monkeypatch):
    from PyQt6.QtWidgets import QLabel
    from core.trainer import augment
    from ui.dialogs.augment_steps import AugmentPreviewDialog
    import numpy as np
    rgb = np.full((120, 160, 3), 200, np.uint8)
    square = np.array([[40, 30], [90, 30], [90, 80], [40, 80]], np.float32)
    samples = [("a", rgb, [(0, square)]), ("b", rgb, [(0, square)])]
    steps = [augment.new_step("HorizontalFlip"), augment.new_step("GaussianBlur")]
    preview = AugmentPreviewDialog(samples, steps, {0: "#ff0000"}, dialog)
    chips = [c.text() for c in preview.findChildren(QLabel, "chip")]
    assert len(chips) == 2 and "HorizontalFlip" in chips[0] and "50%" in chips[0]
    assert preview.position.text() == "Image 1 of 2"
    preview.next_button.click()
    assert preview.position.text() == "Image 2 of 2" and preview.caption.text() == "b"
    assert all(not t.pixmap().isNull() for t in preview.tiles)
    preview.close()


def test_tiles_line_up_with_and_without_arguments(dialog, qapp):
    """HorizontalFlip has no arguments (no fold arrow): its badge, name and
    chance must still sit where Rotate's do."""
    from core.trainer import augment
    editor = dialog.aug_steps
    editor.set_steps([augment.new_step("HorizontalFlip"), augment.new_step("Rotate"),
                      augment.new_step("D4")])
    dialog.tabs.setCurrentWidget(dialog.augment_tab)
    dialog.resize(920, 900)
    dialog.show()
    qapp.processEvents()
    for part in ("badge", "title", "chance", "remove"):
        xs = {getattr(t, part).mapTo(t, getattr(t, part).rect().topLeft()).x()
              for t in editor.tiles}
        assert len(xs) == 1, (part, xs)
    dialog.hide()
