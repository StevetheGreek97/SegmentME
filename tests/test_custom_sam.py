"""The user's own SAM model (Settings -> Models -> Custom SAM model):
the file is checked before it is saved, refused with a reason the user
understands when the SAM tool cannot run it, used from where it lies, and
reported clearly when it later goes missing."""
import os

import pytest
import torch

from core.tools import sam_custom, sam_registry
from core.tools.sam_custom import CustomModelError
from services import model_store


@pytest.fixture(autouse=True)
def fresh_choice():
    """Every test starts (and leaves) without a custom model or SAM choice."""
    from PyQt6.QtCore import QSettings
    settings = QSettings(sam_registry._SETTINGS_ORG, sam_registry._SETTINGS_ORG)

    def reset():
        sam_registry.clear_custom_model()
        settings.remove(sam_registry._SETTINGS_KEY)
    reset()
    yield
    reset()


def _big_file(path, data=b"x"):
    """A file over the minimum size, so the size check passes."""
    path.write_bytes(data + os.urandom(sam_custom.MIN_SIZE_BYTES))
    return path


def _sam2_state():
    return {"image_encoder.trunk.pos_embed": torch.zeros(1),
            "sam_prompt_encoder.point_embeddings.0.weight": torch.zeros(1),
            "sam_mask_decoder.iou_token.weight": torch.zeros(1)}


def _sam3_state():
    return {"detector.backbone.vision_backbone.trunk.pos_embed": torch.zeros(1),
            "tracker.sam_prompt_encoder.pe_layer": torch.zeros(1),
            "tracker.sam_mask_decoder.iou_token.weight": torch.zeros(1)}


# ------------------------------------------------------------- what is it?
def test_sam2_is_recognised_wrapped_or_bare():
    assert sam_custom.identify({"model": _sam2_state()}) == "sam2"   # official / sam2 training
    assert sam_custom.identify(_sam2_state()) == "sam2"              # torch.save(state_dict())


def test_sam3_is_recognised_wrapped_or_bare():
    assert sam_custom.identify(_sam3_state()) == "sam3"
    assert sam_custom.identify({"model": _sam3_state()}) == "sam3"


def test_sam3_without_the_parts_the_tool_needs_is_refused():
    # SAM3 loads leniently: missing weights would silently stay random.
    state = {k: v for k, v in _sam3_state().items() if not k.startswith("tracker.")}
    state["tracker.transformer.x"] = torch.zeros(1)
    with pytest.raises(CustomModelError, match="missing.*sam_prompt_encoder"):
        sam_custom.identify(state)


def test_sam2_without_a_mask_decoder_is_refused():
    state = {k: v for k, v in _sam2_state().items() if "decoder" not in k}
    with pytest.raises(CustomModelError, match="missing.*sam_mask_decoder"):
        sam_custom.identify(state)


@pytest.mark.parametrize("state, reason", [
    ({"image_encoder.neck.0.weight": 1, "prompt_encoder.pe_layer": 1, "mask_decoder.x": 1},
     "original SAM model, but its image encoder is not one"),
    ({"W2": 1, "encoder.pos_embed": 1, "out.weight": 1}, "Cellpose-SAM"),
    ({"downsample.down.res_down_0.conv.0.weight": 1, "upsample.up.res_up_0.conv.weight": 1,
      "output.0.weight": 1, "diam_mean": 1}, "Cellpose model \\(not SAM\\)"),
    ({"conv1.weight": 1, "fc.bias": 1}, "not a SAM model SegmentME knows"),
    ([1, 2, 3], "no model weights"),
])
def test_other_models_are_refused_with_the_reason(state, reason):
    with pytest.raises(CustomModelError, match=reason):
        sam_custom.identify(state)


# ------------------------------------------------------------ file checks
def test_missing_file_folder_and_tiny_file_are_refused(tmp_path):
    with pytest.raises(CustomModelError, match="does not exist"):
        sam_custom.check_custom_model(tmp_path / "gone.pt")
    with pytest.raises(CustomModelError, match="folder"):
        sam_custom.check_custom_model(tmp_path)
    small = tmp_path / "half.pt"
    small.write_bytes(b"x" * 1000)
    with pytest.raises(CustomModelError, match="too small"):
        sam_custom.check_custom_model(small)


def test_damaged_file_is_refused(tmp_path):
    with pytest.raises(CustomModelError, match="could not be read"):
        sam_custom.check_custom_model(_big_file(tmp_path / "junk.pt"))


class Pickled:
    """Stands for any saved program object."""


def test_file_with_program_objects_is_not_opened(tmp_path):
    # weights_only: a model file must not be able to run code when opened.
    path = tmp_path / "trainer_state.pt"
    torch.save({"state": Pickled(), "pad": torch.zeros(sam_custom.MIN_SIZE_BYTES // 4)}, path)
    with pytest.raises(CustomModelError, match="more than model weights"):
        sam_custom.check_custom_model(path)


def test_yolo_model_is_pointed_to_run_inference(tmp_path, monkeypatch):
    def fake_load(*args, **kwargs):
        raise RuntimeError("Weights only load failed ... GLOBAL "
                           "ultralytics.nn.tasks.SegmentationModel was not an allowed global")
    monkeypatch.setattr(torch, "load", fake_load)
    with pytest.raises(CustomModelError, match="YOLO model.*\n\n.*Run Inference"):
        sam_custom.check_custom_model(_big_file(tmp_path / "best.pt"))


def test_sam3_file_passes_without_building(tmp_path):
    path = tmp_path / "my_sam3.pt"
    torch.save({**_sam3_state(), "pad": torch.zeros(sam_custom.MIN_SIZE_BYTES // 4)}, path)
    info = sam_custom.check_custom_model(path)
    assert (info.family, info.kind, info.config) == ("sam3", "SAM3", "")


def test_sam2_file_that_fits_no_size_is_refused(tmp_path, monkeypatch):
    from core.tools import sam2_loader
    path = tmp_path / "odd.pt"
    torch.save({**_sam2_state(), "pad": torch.zeros(sam_custom.MIN_SIZE_BYTES // 4)}, path)

    def no_fit(*args, **kwargs):
        raise RuntimeError("no known architecture")
    monkeypatch.setattr(sam2_loader, "fit_sam2_custom_model", no_fit)
    with pytest.raises(CustomModelError, match="do not match any SAM2 or SAM2.1 size"):
        sam_custom.check_custom_model(path)


def test_a_real_fine_tuned_sam2_is_fitted_to_its_size(tmp_path):
    """A bare state dict with a name that gives nothing away -- how most
    fine-tuning scripts save -- is built and recognised as SAM2.1 Tiny."""
    pytest.importorskip("sam2")
    from core.tools import sam2_loader
    model = sam2_loader._build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", None, "cpu")
    path = tmp_path / "my_model.torch"
    torch.save(model.state_dict(), path)
    del model

    info = sam_custom.check_custom_model(path)
    assert (info.family, info.kind) == ("sam2", "SAM2.1 Tiny")
    assert info.config == "configs/sam2.1/sam2.1_hiera_t.yaml"

    # The remembered architecture is tried first when the tool loads it.
    tried = []
    real = sam2_loader._build_sam2
    sam2_loader_build = lambda c, ck, d: tried.append(c) or real(c, ck, d)  # noqa: E731
    import unittest.mock as mock
    with mock.patch.object(sam2_loader, "_build_sam2", sam2_loader_build):
        sam2_loader.load_sam2_custom_model("cpu", path, preferred=(info.config,))
    assert tried == [info.config]


# ------------------------------------------------------------- remembered
def test_custom_model_is_remembered_and_selectable(tmp_path, qapp):
    path = _big_file(tmp_path / "mine.pt")
    assert sam_registry.custom_variant() is None
    with pytest.raises(ValueError):
        sam_registry.set_selected_key(sam_registry.CUSTOM_KEY)   # nothing to select yet

    sam_registry.set_custom_model(path, "sam2", "configs/sam2.1/sam2.1_hiera_s.yaml", "SAM2.1 Small")
    spec = sam_registry.custom_variant()
    assert spec.label == "Custom: mine.pt"
    assert spec.family == "sam2" and spec.configs == ("configs/sam2.1/sam2.1_hiera_s.yaml",)
    assert model_store.is_available(spec)
    assert model_store.checkpoint_path(spec) == path.resolve()     # used where it lies
    assert sam_registry.custom_kind() == "SAM2.1 Small"

    sam_registry.set_selected_key(sam_registry.CUSTOM_KEY)
    assert sam_registry.get_selected_variant() == spec

    path.unlink()                                  # moved away / drive unplugged
    assert not model_store.is_available(sam_registry.custom_variant())

    sam_registry.clear_custom_model()
    assert sam_registry.get_selected_key() == sam_registry.DEFAULT_KEY


def test_sam2_custom_loads_through_the_custom_loader(tmp_path, monkeypatch, qapp):
    from core.tools import sam2_loader
    path = _big_file(tmp_path / "mine.pt")
    sam_registry.set_custom_model(path, "sam2", "configs/sam2/sam2_hiera_l.yaml", "SAM2 Large")
    calls = []
    monkeypatch.setattr(sam2_loader, "load_sam2_custom_model",
                        lambda device, ckpt, preferred=(): calls.append((ckpt, preferred)) or "model")
    assert sam2_loader.load_sam2_model("cpu", sam_registry.custom_variant()) == "model"
    assert calls == [(str(path.resolve()), ("configs/sam2/sam2_hiera_l.yaml",))]


def test_sam3_custom_is_given_to_the_sam3_loader(tmp_path, monkeypatch, qapp):
    from core.managers import tool_manager as tm
    path = _big_file(tmp_path / "my_sam3.pt")
    sam_registry.set_custom_model(path, "sam3", kind="SAM3")
    sam_registry.set_selected_key(sam_registry.CUSTOM_KEY)
    asked = []
    monkeypatch.setattr(tm.sam3_loader, "load_sam3_predictor",
                        lambda device, checkpoint=None: asked.append(checkpoint))

    class Parent:
        def statusBar(self):
            from PyQt6.QtWidgets import QStatusBar
            return QStatusBar()
    manager = tm.ToolManager(None)
    manager.parent = Parent()
    assert manager._start_loading("sam", sam_registry.get_selected_variant())
    manager._loading.thread.join(5)
    assert asked == [str(path.resolve())]
    manager._timer.stop()


def test_worker_recognises_a_bare_sam2_state_dict(tmp_path):
    from core import inference_worker
    path = tmp_path / "fine_tuned.torch"
    torch.save(_sam2_state(), path)
    assert inference_worker._detect_custom_family(str(path)) == "sam2"


# ------------------------------------------------------------------ dialog
def _custom_row(dialog):
    row = dialog.custom_row
    return [dialog.table.item(row, c).text() for c in range(4)]


def test_models_list_has_a_custom_row(qapp):
    from ui.dialogs.model_manager_dialog import ModelManagerDialog
    dialog = ModelManagerDialog()
    assert dialog.custom_row == dialog.table.rowCount() - 1
    assert _custom_row(dialog) == ["Custom SAM model", "SAM, SAM2, SAM3", "—", "Not set"]
    assert dialog.custom_choose_button.text() == "Choose file..."
    assert dialog.custom_remove_button is None
    assert dialog.sam_combo.findData(sam_registry.CUSTOM_KEY) == -1
    dialog.deleteLater()


def test_choosing_a_good_file_selects_it(tmp_path, qapp, monkeypatch):
    from ui.dialogs import model_manager_dialog as mmd
    path = _big_file(tmp_path / "leaves_sam.pt")
    monkeypatch.setattr(mmd.QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    monkeypatch.setattr(mmd.sam_custom, "check_custom_model",
                        lambda p: sam_custom.CustomModelInfo("sam2", "SAM2 Small",
                                                             "configs/sam2/sam2_hiera_s.yaml"))
    dialog = mmd.ModelManagerDialog()
    dialog.custom_choose_button.click()

    assert dialog.custom_changed
    assert _custom_row(dialog) == ["Custom: leaves_sam.pt", "SAM2 Small (custom)",
                                   model_store.format_size(path.stat().st_size), "Ready"]
    assert dialog.selected_key() == sam_registry.CUSTOM_KEY
    assert dialog.custom_choose_button.text() == "Change..."
    # Change... and Remove arrive after the window is built: not cut off.
    cell = dialog.table.cellWidget(dialog.custom_row, dialog._COL_ACTION)
    assert dialog.table.columnWidth(dialog._COL_ACTION) >= cell.sizeHint().width()
    assert sam_registry.custom_variant().configs == ("configs/sam2/sam2_hiera_s.yaml",)

    dialog.custom_remove_button.click()
    assert sam_registry.custom_variant() is None
    assert path.exists()                                      # the file itself is kept
    assert _custom_row(dialog)[3] == "Not set"
    assert dialog.selected_key() == sam_registry.DEFAULT_KEY
    dialog.deleteLater()


def test_a_refused_file_says_why_and_keeps_the_old_one(tmp_path, qapp, monkeypatch, no_popups):
    from ui.dialogs import model_manager_dialog as mmd
    old = _big_file(tmp_path / "old.pt")
    sam_registry.set_custom_model(old, "sam3", kind="SAM3")
    bad = _big_file(tmp_path / "yolo.pt")
    monkeypatch.setattr(mmd.QFileDialog, "getOpenFileName", lambda *a, **k: (str(bad), ""))

    def refuse(p):
        raise CustomModelError("yolo.pt is a YOLO model, not a SAM model.")
    monkeypatch.setattr(mmd.sam_custom, "check_custom_model", refuse)
    dialog = mmd.ModelManagerDialog()
    dialog.custom_choose_button.click()

    assert no_popups and no_popups[-1][0] == "warning"
    assert "YOLO model" in no_popups[-1][2]
    assert not dialog.custom_changed
    assert sam_registry.custom_variant().checkpoint == str(old.resolve())
    dialog.deleteLater()


def test_missing_custom_file_shows_as_not_found(tmp_path, qapp):
    from ui.dialogs.model_manager_dialog import ModelManagerDialog
    path = _big_file(tmp_path / "usb_stick.pt")
    sam_registry.set_custom_model(path, "sam2", kind="SAM2 Tiny")
    path.unlink()
    dialog = ModelManagerDialog()
    assert _custom_row(dialog)[3] == "File not found"
    custom_index = dialog.sam_combo.findData(sam_registry.CUSTOM_KEY)
    assert dialog.sam_combo.itemText(custom_index).endswith("(file not found)")
    dialog.deleteLater()


def test_missing_custom_file_offers_to_choose_it_again(tmp_path, qapp, monkeypatch):
    """Turning SAM on with the custom file gone does not offer a download:
    it says where the file was and lets the user pick it again."""
    from PyQt6.QtWidgets import QMessageBox
    from ui.dialogs import model_manager_dialog as mmd
    gone = tmp_path / "gone.pt"
    sam_registry.set_custom_model(gone, "sam2", kind="SAM2 Tiny")
    found = _big_file(tmp_path / "found.pt")

    texts = []

    def fake_exec(box):
        texts.append(box.informativeText())
        choose = next(b for b in box.buttons() if b.text() == "Choose file...")
        box.clickedButton = lambda: choose
        return 0
    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    monkeypatch.setattr(mmd.QFileDialog, "getOpenFileName", lambda *a, **k: (str(found), ""))
    monkeypatch.setattr(mmd.sam_custom, "check_custom_model",
                        lambda p: sam_custom.CustomModelInfo("sam2", "SAM2 Tiny", ""))

    assert mmd.ensure_model_available(None, sam_registry.custom_variant())
    assert str(gone) in texts[0]
    assert sam_registry.custom_variant().checkpoint == str(found.resolve())


def test_run_inference_offers_the_custom_sam2_model(tmp_path, qapp):
    from ui.dialogs.inference_dialog import InferenceDialog
    path = _big_file(tmp_path / "mine.pt")
    sam_registry.set_custom_model(path, "sam2", kind="SAM2 Tiny")
    sam_registry.set_selected_key(sam_registry.CUSTOM_KEY)
    dialog = InferenceDialog([])
    assert dialog.sam_variant_selector.currentText() == "Custom: mine.pt"
    assert dialog.get_sam_custom_path() == str(path.resolve())
    dialog.deleteLater()

    sam_registry.set_custom_model(path, "sam3", kind="SAM3")     # no automatic mode
    dialog = InferenceDialog([])
    labels = [dialog.sam_variant_selector.itemText(i)
              for i in range(dialog.sam_variant_selector.count())]
    assert "Custom: mine.pt" not in labels
    dialog.deleteLater()
