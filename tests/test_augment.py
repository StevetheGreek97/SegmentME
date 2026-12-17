"""
Extra augmented copies made with Albumentations before training
(core.trainer.augment): every step works and the masks follow the image,
only the training split is copied, the copies are reused while nothing
changes, and the training worker trains on them.
"""
import json
import warnings
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

pytest.importorskip("albumentations")

from core.trainer import augment  # noqa: E402


def _square(x, y, size=40):
    return np.array([[x, y], [x + size, y], [x + size, y + size], [x, y + size]], np.float32)


IMAGE = np.full((200, 300, 3), 50, np.uint8)
OBJECTS = [(0, _square(40, 40)), (1, _square(60, 60)), (0, _square(200, 120, 30))]


# ------------------------------------------------------------- the steps
CATALOGUE = sorted(augment.catalogue())


def test_the_whole_library_is_offered():
    names = set(CATALOGUE)
    assert len(names) > 80
    for expected in ("HorizontalFlip", "Rotate", "Affine", "ElasticTransform", "RandomCrop",
                     "RandomBrightnessContrast", "CLAHE", "GaussNoise", "CoarseDropout"):
        assert expected in names
    assert not names & augment.EXCLUDED
    assert {t.group for t in augment.catalogue().values()} == set(augment.GROUPS)


@pytest.mark.parametrize("name", CATALOGUE)
def test_every_transform_runs_as_dropped(name):
    """Dropped in the pipeline with its defaults (and starting values), every
    transform makes a valid copy with valid masks."""
    step = dict(augment.new_step(name), p=1.0)
    assert augment.step_error(step) is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                   # deprecation notes of the library
        image, labels = augment.augment_image(IMAGE, OBJECTS,
                                              augment.build_pipeline([step], seed=0))
    assert image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3
    for cls, pts in labels:
        assert cls in (0, 1) and len(pts) >= 3
        assert pts.min() >= 0 and pts.max() <= 1


def test_every_argument_has_an_editor_kind_and_a_json_default():
    for transform in augment.catalogue().values():
        assert transform.summary, transform.name
        for arg in transform.args:
            assert arg.name not in augment.HIDDEN
            assert arg.kind in ("bool", "choice", "int", "float", "range", "intrange", "value")
            json.dumps(arg.default)
            if arg.kind == "choice":
                assert arg.default in arg.choices, (transform.name, arg.name)


def test_masks_are_never_blended():
    """Whatever the user sets, masks (object numbers) move nearest-neighbour
    and the new border is "no object"."""
    transform = augment.make_transform({"op": "Rotate", "p": 1.0, "params": {}})
    assert transform.mask_interpolation == cv2.INTER_NEAREST
    assert transform.fill_mask == 0
    assert augment.catalogue()["Rotate"].arg("mask_interpolation") is None


def test_argument_help_comes_from_the_library():
    rotate = augment.catalogue()["Rotate"]
    assert rotate.arg("limit").kind == "range"
    assert "angle" in rotate.arg("limit").help
    assert rotate.arg("border_mode").kind == "choice"
    assert augment.catalogue()["HorizontalFlip"].args == ()


def test_bad_values_are_reported_not_raised():
    message = augment.step_error({"op": "CoarseDropout", "p": 1,
                                  "params": {"num_holes_range": [5, 1]}})
    assert "num_holes_range" in message
    message = augment.step_error({"op": "GaussianBlur", "p": 1, "params": {"blur_limit": "x"}})
    assert "blur_limit" in message
    assert augment.step_error({"op": "Rotate", "p": 1, "params": {"limit": [-10, 10]}}) is None


def test_masks_follow_a_flip():
    pipeline = augment.build_pipeline([{"op": "HorizontalFlip", "p": 1.0}])
    _image, labels = augment.augment_image(IMAGE, [(0, _square(40, 40))], pipeline)
    (cls, pts), = labels
    xs = pts[:, 0] * 300
    assert cls == 0
    assert xs.min() == pytest.approx(300 - 1 - 80, abs=1.5)
    assert xs.max() == pytest.approx(300 - 1 - 40, abs=1.5)


def test_masks_follow_a_rotation_by_90():
    image = IMAGE.copy()
    cv2.fillPoly(image, [_square(40, 40).astype(np.int32)], (255, 255, 255))
    pipeline = augment.build_pipeline([{"op": "RandomRotate90", "p": 1.0}], seed=3)
    for _ in range(4):
        out, labels = augment.augment_image(image, [(0, _square(40, 40))], pipeline)
        h, w = out.shape[:2]
        (_cls, pts), = labels
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [(pts * [w, h]).astype(np.int32)], 1)
        inside = out[mask == 1].mean()
        assert inside > 200, "the polygon must sit on the white square"


def test_overlapping_masks_both_survive():
    """Two masks over each other: the later one must not swallow the first."""
    big, small = _square(50, 50, 80), _square(70, 70, 20)
    pipeline = augment.build_pipeline([{"op": "HorizontalFlip", "p": 0.0}])   # no change
    _image, labels = augment.augment_image(IMAGE, [(0, big), (1, small)], pipeline)
    areas = {cls: cv2.contourArea((pts * [300, 200]).astype(np.float32)) for cls, pts in labels}
    assert areas[0] == pytest.approx(80 * 80, rel=0.05)
    assert areas[1] == pytest.approx(20 * 20, rel=0.15)


def test_an_object_moved_out_of_the_picture_is_dropped():
    pipeline = augment.build_pipeline(
        [{"op": "Affine", "p": 1.0, "params": {"translate_percent": [-0.5, 0.5]}}], seed=1)
    tiny = [(0, _square(2, 2, 10))]
    results = [len(augment.augment_image(IMAGE, tiny, pipeline)[1]) for _ in range(20)]
    assert 0 in results                     # gone when pushed out of the image


def test_image_without_masks_still_works():
    pipeline = augment.build_pipeline(augment.DEFAULT_STEPS, seed=0)
    image, labels = augment.augment_image(IMAGE, [], pipeline)
    assert image.shape == IMAGE.shape and labels == []


def test_clean_steps_repairs_remembered_values():
    steps = augment.clean_steps([
        {"op": "Rotate", "p": 7, "params": {"limit": (-20, 20), "no_such_arg": 1}},
        {"op": "NoSuchTransform", "p": 0.5},
        "rubbish",
        {"op": "GaussianBlur", "p": "x", "params": "y"},
        {"op": "HorizontalFlip"},
        {"op": "ToTensorV2", "p": 1},                        # exists, but not offered
    ])
    assert [s["op"] for s in steps] == ["Rotate", "GaussianBlur", "HorizontalFlip"]
    assert steps[0]["p"] == 1.0 and steps[0]["params"] == {"limit": [-20, 20]}
    assert steps[1]["p"] == 0.5 and steps[1]["params"] == {}
    assert steps[2]["params"] == {}
    assert augment.clean_steps(json.dumps(steps)) == steps
    assert augment.clean_steps("{not json") == augment.clean_steps(augment.DEFAULT_STEPS)


def test_steps_run_in_the_given_order():
    steps = [augment.new_step("ToGray"), augment.new_step("HorizontalFlip")]
    pipeline = augment.build_pipeline(steps)
    assert [type(t).__name__ for t in pipeline.transforms] == ["ToGray", "HorizontalFlip"]


def test_describe():
    text = augment.describe([{"op": "Rotate", "p": 0.25, "params": {"limit": [-15, 15]}},
                             {"op": "Rotate", "p": 1, "params": {"limit": [-90, 90]}}])
    assert text == "Rotate 25% (limit (-15, 15)) → Rotate 100%"      # defaults not repeated


# ---------------------------------------------------------- the dataset
def _write_image(path, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((120, 160, 3), color, np.uint8)
    cv2.imencode(path.suffix, image)[1].tofile(str(path))


def _exported(tmp_path, train=("a", "b", "c"), val=("d",), test=("e",)):
    """An exported YOLO dataset; c is in the training split without masks."""
    root = tmp_path / "proj"
    for i, name in enumerate([*train, *val, *test]):
        _write_image(root / "images" / f"{name}.png", 40 * i)
        if name != "c":
            (root / "labels").mkdir(parents=True, exist_ok=True)
            (root / "labels" / f"{name}.txt").write_text(
                "0 0.2 0.2 0.5 0.2 0.5 0.6 0.2 0.6\n1 0.6 0.6 0.9 0.6 0.9 0.9\n")
    for part, names in (("train", train), ("val", val), ("test", test)):
        (root / f"autosplit_{part}.txt").write_text(
            "".join(f"./images/{n}.png\n" for n in names))
    (root / "data.yaml").write_text(yaml.safe_dump({
        "path": "/somewhere/else", "test": "autosplit_test.txt", "train": "autosplit_train.txt",
        "val": "autosplit_val.txt", "nc": 2, "names": {0: "x", 1: "y"}}, sort_keys=False))
    return root


def test_only_the_annotated_training_images_are_copied(tmp_path):
    root = _exported(tmp_path)
    messages = []
    data = augment.make_copies(root, 3, augment.DEFAULT_STEPS, imgsz=64, seed=0,
                               report=lambda text, done, total: messages.append(text))
    out = root / augment.FOLDER
    images = sorted(p.name for p in (out / "images").iterdir())
    assert images == [f"{n}_aug{k:02d}.jpg" for n in ("a", "b") for k in (1, 2, 3)]
    assert sorted(p.stem for p in (out / "labels").iterdir()) == [Path(i).stem for i in images]
    listed = (out / "train.txt").read_text().split()
    assert listed == [f"./images/{i}" for i in images]
    assert "Made 6 augmented copies of 2 training images." in messages[-1]

    config = yaml.safe_load(data.read_text())
    assert config["path"] == str(root)
    assert config["train"] == ["autosplit_train.txt", "augmented/train.txt"]
    assert config["val"] == "autosplit_val.txt" and config["test"] == "autosplit_test.txt"
    assert config["names"] == {0: "x", 1: "y"}
    # validation and test are untouched
    assert (root / "autosplit_val.txt").read_text() == "./images/d.png\n"
    assert not any(n.startswith(("d_", "e_")) for n in images)


def test_copies_are_saved_at_training_size_with_valid_labels(tmp_path):
    root = _exported(tmp_path)
    augment.make_copies(root, 2, [augment.new_step("Rotate")], imgsz=64, seed=1)
    out = root / augment.FOLDER
    for image in (out / "images").iterdir():
        decoded = cv2.imdecode(np.fromfile(str(image), np.uint8), cv2.IMREAD_COLOR)
        assert max(decoded.shape[:2]) == 64
        for cls, pts in augment.read_labels(out / "labels" / f"{image.stem}.txt"):
            assert cls in (0, 1) and len(pts) >= 3 and 0 <= pts.min() and pts.max() <= 1


def test_copies_are_reused_until_something_changes(tmp_path):
    root = _exported(tmp_path)
    augment.make_copies(root, 2, augment.DEFAULT_STEPS, imgsz=64, seed=0)
    marker = root / augment.FOLDER / "images" / "a_aug01.jpg"
    stamp = marker.stat().st_mtime_ns
    messages = []
    augment.make_copies(root, 2, augment.DEFAULT_STEPS, imgsz=64, seed=0,
                        report=lambda text, *_: messages.append(text))
    assert messages == ["Reusing the 4 augmented copies made earlier (nothing changed)."]
    assert marker.stat().st_mtime_ns == stamp

    augment.make_copies(root, 1, augment.DEFAULT_STEPS, imgsz=64, seed=0)   # fewer copies
    assert not (root / augment.FOLDER / "images" / "a_aug02.jpg").exists()

    (root / "labels" / "a.txt").write_text("0 0.1 0.1 0.3 0.1 0.3 0.3\n")    # re-exported
    messages.clear()
    augment.make_copies(root, 1, augment.DEFAULT_STEPS, imgsz=64, seed=0,
                        report=lambda text, *_: messages.append(text))
    assert messages[-1].startswith("Made 2 augmented copies")


def test_nothing_to_copy_is_explained(tmp_path):
    root = _exported(tmp_path, train=("c",))           # only an image without masks
    with pytest.raises(ValueError, match="export the annotations"):
        augment.make_copies(root, 2, augment.DEFAULT_STEPS)
    with pytest.raises(ValueError, match="copies"):
        augment.make_copies(_exported(tmp_path / "b"), 0, augment.DEFAULT_STEPS)
    with pytest.raises(ValueError, match="steps"):
        augment.make_copies(_exported(tmp_path / "c"), 1, [])


def test_unreadable_image_is_skipped(tmp_path):
    root = _exported(tmp_path)
    (root / "images" / "a.png").write_bytes(b"not an image")
    messages = []
    augment.make_copies(root, 1, augment.DEFAULT_STEPS, imgsz=64,
                        report=lambda text, *_: messages.append(text))
    assert "Could not read 1: a.png" in messages[-1]
    assert [p.name for p in (root / augment.FOLDER / "images").iterdir()] == ["b_aug01.jpg"]


def test_folder_names_with_non_english_letters(tmp_path):
    root = _exported(tmp_path / "Δάφνια ø")
    augment.make_copies(root, 1, augment.DEFAULT_STEPS, imgsz=64)
    assert len(list((root / augment.FOLDER / "images").iterdir())) == 2


# -------------------------------------------------- settings and worker
def test_settings_carry_the_copies_to_the_worker():
    from core.trainer.trainer_settings import TrainingSettings
    s = TrainingSettings(model="m.pt", data="d.yaml", epochs=1, batch=-1, imgsz=64,
                         device="cpu", optimizer="auto", project="p", name="run",
                         output_dir="/x/p/run",
                         offline_augment={"copies": 2, "steps": augment.DEFAULT_STEPS})
    assert s.to_train_overrides()["offline_augment"]["copies"] == 2


def test_worker_makes_the_copies_and_trains_on_them(tmp_path, capsys):
    from core.trainer import training_worker
    root = _exported(tmp_path)
    overrides = {"data": str(root / "data.yaml"), "imgsz": 64}
    code = training_worker._make_augmented_copies(
        overrides, {"copies": 2, "steps": augment.DEFAULT_STEPS})
    assert code == 0
    assert overrides["data"] == str(root / augment.FOLDER / "data.yaml")
    out = capsys.readouterr().out
    assert "validation and test images are not copied" in out
    assert "Made 4 augmented copies of 2 training images." in out


def test_worker_reports_a_failure(tmp_path, capsys):
    from core.trainer import training_worker
    root = _exported(tmp_path, train=("c",))
    overrides = {"data": str(root / "data.yaml"), "imgsz": 64}
    assert training_worker._make_augmented_copies(
        overrides, {"copies": 2, "steps": augment.DEFAULT_STEPS}) == 1
    assert "Could not make the augmented copies" in capsys.readouterr().out
    assert overrides["data"] == str(root / "data.yaml")


def test_equivalent_command_lists_the_copies_but_not_as_a_yolo_argument():
    from core.trainer.worker import TrainingWorker
    text = TrainingWorker._describe({"epochs": 3, "offline_augment": {
        "copies": 2, "steps": [{"op": "HorizontalFlip", "p": 0.5}]}})
    first, second = text.split("\n")
    assert first == "yolo segment train epochs=3"
    assert "2 augmented copies" in second and "HorizontalFlip 50%" in second
    assert TrainingWorker._describe({"epochs": 3, "offline_augment": None}) == \
        "yolo segment train epochs=3"


def test_worker_drops_settings_an_older_ultralytics_does_not_know(capsys):
    """Ultralytics 8.3 has no cls_pw and refused the whole run over it."""
    from core.trainer import training_worker
    overrides = {"epochs": 3, "imgsz": 640, "cls_pw": 0.3}
    dropped = training_worker._drop_unknown_settings(overrides, {"epochs": 100, "imgsz": 640})
    assert dropped == {"cls_pw": 0.3}
    assert overrides == {"epochs": 3, "imgsz": 640}
    assert "cls_pw=0.3" in capsys.readouterr().out


def test_worker_keeps_every_setting_the_pinned_ultralytics_knows(capsys):
    """With the ultralytics in requirements.txt nothing the window sends is dropped."""
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from core.trainer import training_worker
    from core.trainer.trainer_settings import TrainingSettings
    sent = TrainingSettings(model="m.pt", data="d.yaml", epochs=1, batch=2, imgsz=640,
                            device="cpu", optimizer="auto", project="p", name="n",
                            output_dir="out/run").to_train_overrides()
    sent.pop("model"); sent.pop("offline_augment")
    overrides = dict(sent)
    assert training_worker._drop_unknown_settings(overrides, DEFAULT_CFG_DICT) == {}
    assert overrides == sent and capsys.readouterr().out == ""
