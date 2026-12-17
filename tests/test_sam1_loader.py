"""Original SAM / MobileSAM models the user brings (core/tools/sam1_loader.py):
recognised from their tensors -- also inside a bigger model such as CellSAM --
built strictly, the working copy picked when a file holds several, and run
through the same predictor interface the SAM tool uses for SAM2."""
import os

import numpy as np
import pytest
import torch

from core.tools import sam1_loader, sam_custom, sam_registry
from core.tools.sam1_loader import Sam1Error

pytest.importorskip("ultralytics.models.sam.build")


@pytest.fixture(autouse=True)
def fresh_choice():
    from PyQt6.QtCore import QSettings
    settings = QSettings(sam_registry._SETTINGS_ORG, sam_registry._SETTINGS_ORG)

    def reset():
        sam_registry.clear_custom_model()
        settings.remove(sam_registry._SETTINGS_KEY)
    reset()
    yield
    reset()


@pytest.fixture(scope="module")
def mobile_weights():
    """A MobileSAM (random weights; the smallest SAM 1, ~10 M parameters)."""
    from ultralytics.models.sam.build import build_mobile_sam
    return build_mobile_sam(None).state_dict()


def _vit_keys(width, prefix=""):
    return {f"{prefix}image_encoder.patch_embed.proj.weight": torch.zeros(width, 3, 16, 16),
            f"{prefix}image_encoder.blocks.0.attn.qkv.weight": torch.zeros(1),
            f"{prefix}prompt_encoder.pe_layer.positional_encoding_gaussian_matrix": torch.zeros(1),
            f"{prefix}mask_decoder.iou_token.weight": torch.zeros(1)}


# ------------------------------------------------------------ recognising
@pytest.mark.parametrize("width, arch, label", [
    (768, "vit_b", "SAM ViT-B"), (1024, "vit_l", "SAM ViT-L"), (1280, "vit_h", "SAM ViT-H")])
def test_vit_size_comes_from_the_patch_embedding(width, arch, label):
    found = sam1_loader.layout(_vit_keys(width))
    assert (found.arch, found.label, found.prefix, found.extra) == (arch, label, "", 0)


def test_an_unknown_vit_width_is_refused_with_the_reason():
    with pytest.raises(Sam1Error, match="width 512"):
        sam1_loader.layout(_vit_keys(512))


def test_mobile_sam_is_recognised(mobile_weights):
    assert sam1_loader.layout(mobile_weights).arch == "mobile"


def test_a_sam_inside_a_bigger_model_is_found_under_its_prefix():
    """CellSAM keeps its SAM under "model." next to its cell finder."""
    state = {**_vit_keys(768, "model."), "cellfinder.decode_head.w": torch.zeros(1),
             "cellfinder.decode_head.b": torch.zeros(1)}
    found = sam1_loader.layout(state)
    assert (found.prefix, found.arch, found.extra) == ("model.", "vit_b", 2)
    assert set(sam1_loader.sam_weights(state, "model.")) == set(_vit_keys(768))


def test_prefixes_usual_first_then_shallowest():
    keys = {**_vit_keys(768, "model_cp."), **_vit_keys(768, "model."),
            **_vit_keys(768, "a.b.")}
    assert sam1_loader.find_prefixes(keys) == ["model.", "model_cp.", "a.b."]
    assert sam1_loader.find_prefixes({"model": 1}) == []
    # A name that merely contains the part name is not a prefix.
    assert sam1_loader.find_prefixes({"xmage_encoder.a": 1}) == []


def test_sam2_and_sam3_are_not_taken_for_sam1():
    sam2 = {"image_encoder.trunk.pos_embed": 1, "sam_prompt_encoder.x": 1,
            "sam_mask_decoder.y": 1}
    assert sam1_loader.layout(sam2) is None
    assert sam_custom.identify(sam2) == "sam2"


def test_wrapped_state_dicts_are_unwrapped():
    assert sam1_loader.layout({"state_dict": _vit_keys(768)}).arch == "vit_b"
    assert sam1_loader.layout({"model": _vit_keys(1024)}).arch == "vit_l"


# --------------------------------------------------------------- building
def test_every_weight_must_fit(mobile_weights):
    weights = dict(mobile_weights)
    weights.pop("mask_decoder.iou_token.weight")
    with pytest.raises(Sam1Error, match="1 missing"):
        sam1_loader.build("mobile", weights)
    weights = dict(mobile_weights)
    weights["mask_decoder.iou_token.weight"] = torch.zeros(2, 2)
    with pytest.raises(Sam1Error, match="do not match MobileSAM"):
        sam1_loader.build("mobile", weights)


def test_the_copy_that_works_is_chosen(mobile_weights, monkeypatch):
    """CellSAM's general model holds two SAMs; only one outlines things by itself."""
    state = {**{"model." + k: v for k, v in mobile_weights.items()},
             **{"model_cp." + k: v for k, v in mobile_weights.items()}}
    scores = iter([0.05, 0.93])            # model. first, then model_cp.
    monkeypatch.setattr(sam1_loader, "self_test", lambda model: next(scores))
    found, model = sam1_loader.choose_layout(state)
    assert found.prefix == "model_cp."
    assert model is not None


def test_one_copy_is_used_without_a_test(mobile_weights, monkeypatch):
    monkeypatch.setattr(sam1_loader, "self_test",
                        lambda model: pytest.fail("one copy needs no test"))
    found, _model = sam1_loader.choose_layout(dict(mobile_weights))
    assert found.prefix == ""


def test_self_test_scores_a_perfect_answer_one(monkeypatch):
    _image, _box, truth = sam1_loader.test_picture()

    class Perfect:
        def __init__(self, model):
            pass

        def set_image(self, image):
            pass

        def predict(self, **kwargs):
            return truth[None], np.ones(1), None
    monkeypatch.setattr(sam1_loader, "Sam1Predictor", Perfect)
    assert sam1_loader.self_test(None) == pytest.approx(1.0)


# -------------------------------------------------------------- predicting
@pytest.fixture(scope="module")
def predictor(mobile_weights):
    return sam1_loader.Sam1Predictor(sam1_loader.build("mobile", dict(mobile_weights)))


def test_predictor_answers_like_sam2s(predictor):
    """Same shapes as SAM2ImagePredictor: masks at the image size, one score
    per mask, 256×256 logits -- what the SAM tool and F (find all) read."""
    image = np.zeros((300, 500, 3), np.uint8)
    predictor.set_image(image)
    masks, scores, low = predictor.predict(point_coords=np.array([[250, 150]], np.float32),
                                           point_labels=np.array([1]), multimask_output=True)
    assert masks.shape == (3, 300, 500) and masks.dtype == bool
    assert scores.shape == (3,) and low.shape == (3, 256, 256)
    masks, scores, low = predictor.predict(box=np.array([[10, 20, 200, 250]], np.float32),
                                           multimask_output=False)
    assert masks.shape == (1, 300, 500) and scores.shape == (1,)


def test_prompts_are_scaled_like_the_image(predictor, monkeypatch):
    """SAM 1 sees the image resized to 1024 px on its longest side: a 512×256
    image is doubled, so are the click and the box."""
    predictor.set_image(np.zeros((256, 512, 3), np.uint8))
    assert predictor.input_size == (512, 1024)
    seen = {}
    real = predictor.model.prompt_encoder.forward

    def spy(points, boxes, masks):
        seen["points"], seen["boxes"] = points, boxes
        return real(points, boxes, masks)
    monkeypatch.setattr(predictor.model.prompt_encoder, "forward", spy)
    predictor.predict(point_coords=np.array([[100, 50]], np.float32), point_labels=np.array([1]),
                      box=np.array([10, 20, 30, 40], np.float32), multimask_output=False)
    assert seen["points"][0].tolist() == [[[200.0, 100.0]]]
    assert seen["boxes"].tolist() == [[20.0, 40.0, 60.0, 80.0]]


def test_predict_before_set_image_says_so(mobile_weights):
    fresh = sam1_loader.Sam1Predictor(sam1_loader.build("mobile", dict(mobile_weights)))
    with pytest.raises(RuntimeError, match="set_image"):
        fresh.predict(point_coords=np.zeros((1, 2)), point_labels=np.ones(1))


# ------------------------------------------- the custom model, end to end
def _save(path, state):
    torch.save(state, path)
    if path.stat().st_size < sam_custom.MIN_SIZE_BYTES:
        pytest.skip("model file unexpectedly small")
    return path


def test_check_accepts_a_sam_part_of_a_bigger_model(tmp_path, mobile_weights):
    path = _save(tmp_path / "cellsam_like.pt",
                 {**{"model." + k: v for k, v in mobile_weights.items()},
                  "cellfinder.decode_head.w": torch.zeros(3)})
    info = sam_custom.check_custom_model(path)
    assert info.family == "sam1"
    assert info.kind == "MobileSAM (SAM part only)"
    assert info.config == sam_registry.PREFIX_TAG + "model."


def test_check_refuses_a_sam1_that_cannot_be_built(tmp_path, mobile_weights):
    broken = dict(mobile_weights)
    broken["mask_decoder.iou_token.weight"] = torch.zeros(2, 2)
    path = _save(tmp_path / "changed.pt", broken)
    with pytest.raises(sam_custom.CustomModelError, match="cannot be built"):
        sam_custom.check_custom_model(path)


def test_registry_remembers_where_the_sam_is(tmp_path, qapp):
    path = tmp_path / "mine.pt"
    path.write_bytes(os.urandom(10))
    sam_registry.set_custom_model(path, "sam1", sam_registry.PREFIX_TAG + "model_cp.",
                                  "SAM ViT-B (SAM part only)")
    spec = sam_registry.custom_variant()
    assert spec.family == "sam1"
    assert sam_registry.custom_prefix(spec) == "model_cp."
    sam_registry.set_custom_model(path, "sam1", sam_registry.PREFIX_TAG, "SAM ViT-B")
    assert sam_registry.custom_prefix(sam_registry.custom_variant()) == ""
    sam_registry.set_custom_model(path, "sam2", "configs/sam2/sam2_hiera_t.yaml", "SAM2 Tiny")
    assert sam_registry.custom_prefix(sam_registry.custom_variant()) is None


def test_sam_tool_loads_a_custom_sam1(tmp_path, mobile_weights, qapp):
    """Settings -> Models -> custom original SAM, then the SAM button: the
    model is built on the worker thread and SamMasker2 runs it."""
    from core.managers import tool_manager as tm
    path = _save(tmp_path / "medsam_like.pt", {"module." + k: v for k, v in mobile_weights.items()})
    info = sam_custom.check_custom_model(path)
    sam_registry.set_custom_model(path, info.family, info.config, info.kind)
    sam_registry.set_selected_key(sam_registry.CUSTOM_KEY)

    class Parent:
        def statusBar(self):
            from PyQt6.QtWidgets import QStatusBar
            return QStatusBar()
    manager = tm.ToolManager(None)
    manager.parent = Parent()
    assert manager._start_loading("sam", sam_registry.get_selected_variant())
    manager._loading.thread.join(60)
    manager._timer.stop()
    assert manager._loading.error is None
    assert isinstance(manager._loading.model, sam1_loader.Sam1Predictor)


def test_a_moved_sam1_file_says_where_to_choose_it_again(tmp_path):
    with pytest.raises(FileNotFoundError, match="Settings -> Models"):
        sam1_loader.load_sam1_predictor("cpu", tmp_path / "gone.pt")
