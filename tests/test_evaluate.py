"""Model -> Evaluate Model (Test Set)… / Validate Model (Validation Set)… (core/trainer/evaluate.py,
ui/dialogs/evaluation_dialog.py): a trained model scored on annotated test
images it never saw, with what it got right and wrong per image."""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core.trainer import evaluate


# ----------------------------------------------------------------- a project
def _disc(cx, cy, r, n=24):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1).astype(np.float32)


IMAGE_W, IMAGE_H = 200, 100
OBJECTS = {   # image -> [(class, centre x, centre y, radius)]
    "good": [(0, 40, 50, 15), (1, 120, 50, 15)],
    "bad": [(0, 40, 50, 15), (0, 120, 50, 15), (1, 170, 30, 10)],
}


def _project(tmp_path, names=("disc", "ring"), unannotated=1):
    root = tmp_path / "proj"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    lines = []
    for stem, objects in OBJECTS.items():
        image = np.full((IMAGE_H, IMAGE_W, 3), 30, np.uint8)
        label = []
        for cls, x, y, r in objects:
            cv2.circle(image, (x, y), r, (200, 200, 200), -1)
            poly = _disc(x, y, r) / [IMAGE_W, IMAGE_H]
            label.append(f"{cls} " + " ".join(f"{v:.5f}" for v in poly.flatten()))
        cv2.imwrite(str(root / "images" / f"{stem}.jpg"), image)
        (root / "labels" / f"{stem}.txt").write_text("\n".join(label) + "\n")
        lines.append(f"./images/{stem}.jpg")
    for i in range(unannotated):                      # in the split, never annotated
        cv2.imwrite(str(root / "images" / f"todo{i}.jpg"), np.zeros((50, 50, 3), np.uint8))
        lines.append(f"./images/todo{i}.jpg")
    (root / "autosplit_test.txt").write_text("\n".join(lines) + "\n")
    (root / "autosplit_val.txt").write_text("")
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: autosplit_train.txt\nval: autosplit_val.txt\n"
        "test: autosplit_test.txt\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    return root


class FakeYOLO:
    """Stands in for ultralytics.YOLO: on "good" it finds both objects right;
    on "bad" one right, one with the wrong class, misses the third and adds
    an extra mask."""
    names = {0: "disc", 1: "ring"}
    task = "segment"
    overrides = {"imgsz": 320}
    calls = []                                    # predict()'s keyword arguments

    def __init__(self, path):
        self.path = path

    def predict(self, source, **kwargs):
        import torch
        FakeYOLO.calls.append(kwargs)
        stem = Path(source).stem
        found = {"good": [(0, 40, 50, 15, 0.9), (1, 120, 50, 15, 0.8)],
                 "bad": [(0, 40, 50, 15, 0.9), (1, 120, 50, 15, 0.7), (1, 80, 80, 8, 0.6),
                         (0, 170, 30, 10, 0.1)]}[stem]       # last: below the score cut
        boxes = SimpleNamespace(cls=torch.tensor([float(f[0]) for f in found]),
                                conf=torch.tensor([f[4] for f in found]))
        masks = SimpleNamespace(xy=[_disc(x, y, r) for _c, x, y, r, _s in found])
        return [SimpleNamespace(boxes=boxes, masks=masks)]


class FakeMetrics:
    """What ultralytics' model.val() returns for a segmentation model, the
    parts yolo_validation reads."""

    def __init__(self, names):
        import numpy as np
        self.names = names
        self.ap_class_index = np.array([0, 1])
        self.nt_per_class = np.array([3, 2])
        self.nt_per_image = np.array([2, 1])
        self.speed = {"preprocess": 1.04, "inference": 40.0, "postprocess": 3.0}
        px = np.linspace(0, 1, 1000)
        curve = np.vstack([1 - px, px])
        self.box = SimpleNamespace(px=px, ap50=np.array([0.9, 0.5]))
        self.seg = SimpleNamespace(px=px, ap50=np.array([0.8, 0.4]))
        self.curves_results = [[px, curve, "Recall", "Precision"],
                               [px, curve, "Confidence", "F1"],
                               [px, curve, "Confidence", "Precision"],
                               [px, curve, "Confidence", "Recall"]] * 2
        self.confusion_matrix = SimpleNamespace(matrix=np.array(
            [[2, 0, 0], [1, 1, 0], [0, 1, 0]], float))

    def mean_results(self):
        return [0.8, 0.7, 0.7, 0.5, 0.75, 0.65, 0.6, 0.4]

    def class_result(self, i):
        return [0.9, 0.8, 0.9, 0.6, 0.85, 0.7, 0.8, 0.5] if i == 0 else \
            [0.7, 0.6, 0.5, 0.4, 0.65, 0.6, 0.4, 0.3]


def _fake_val(self, **kwargs):
    """FakeYOLO.val: records what it was given and what the copied dataset
    held at that moment."""
    import json as _json
    data = Path(kwargs["data"])
    FakeYOLO.val_calls.append({
        **kwargs, "yaml": _json.loads(data.read_text()),
        "labels": {f.name: f.read_text() for f in sorted((data.parent / "labels").glob("*.txt"))},
        "images": sorted(f.name for f in (data.parent / "images").iterdir())})
    if FakeYOLO.val_error:
        raise RuntimeError(FakeYOLO.val_error)
    return FakeMetrics(dict(self.names))


FakeYOLO.val = _fake_val


TEMP_BEFORE = [set()]


def _val_temp_dirs():
    import tempfile
    return set(Path(tempfile.gettempdir()).glob("segmentme-val-*"))


@pytest.fixture
def fake_yolo(monkeypatch):
    TEMP_BEFORE[0] = _val_temp_dirs()
    import ultralytics
    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    FakeYOLO.calls = []
    FakeYOLO.val_calls = []
    FakeYOLO.val_error = None


# The fake model's scenario is built for these (the defaults are val's 0.001 / 0.7).
SCENARIO = {"conf": 0.25, "nms_iou": 0.2}


def _run(root, tmp_path, **extra):
    request = {"model": str(tmp_path / "best.pt"), "data": str(root / "data.yaml"),
               "split": "test", "output_dir": str(tmp_path / "out"), "device": "cpu",
               **SCENARIO, **extra}
    return evaluate.run(request), tmp_path / "out"


# --------------------------------------------------------------- the pieces
def test_only_annotated_images_are_tested(tmp_path):
    root = _project(tmp_path, unannotated=2)
    (root / "labels" / "todo0.txt").write_text("")        # an empty label: not annotated
    images, skipped = evaluate.split_images(root, "test")
    assert [p.stem for p in images] == ["good", "bad"]
    assert skipped == 2
    assert evaluate.split_images(root, "val") == ([], 0)
    assert evaluate.split_images(tmp_path / "nowhere", "test") == ([], 0)


def test_polygon_iou():
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], np.float32)
    assert evaluate.polygon_iou(square, square) == pytest.approx(1.0)
    assert evaluate.polygon_iou(square, square + 50) == 0.0
    half = square + [5, 0]
    assert evaluate.polygon_iou(square, half) == pytest.approx(1 / 3, abs=0.05)


def test_matching_names_each_outcome():
    ious = np.array([[0.9, 0.0, 0.0],      # pred 0 -> true 0, same class
                     [0.0, 0.8, 0.0],      # pred 1 -> true 1, other class
                     [0.0, 0.0, 0.2]])     # pred 2 overlaps too little: extra
    pred_out, true_out, taken = evaluate.match([0, 0, 1], [0.9, 0.8, 0.7], ious, [0, 1, 1])
    assert pred_out == ["correct", "wrong_class", "extra"]
    assert true_out == ["correct", "wrong_class", "missed"]
    assert taken == [0, 1, -1]


def test_best_score_claims_the_object_first():
    ious = np.array([[0.6], [0.9]])
    pred_out, _true, _taken = evaluate.match([0, 0], [0.3, 0.95], ious, [0])
    assert pred_out == ["extra", "correct"]


def test_hits_depend_on_the_overlap_threshold():
    tp = evaluate.true_positives([0], [0.9], np.array([[0.72]]), [0])
    assert tp[:, 0].tolist() == [t <= 0.72 for t in evaluate.IOU_THRESHOLDS]


def test_average_precision():
    assert evaluate.average_precision([0.9, 0.8], [True, True], 2) == pytest.approx(1.0)
    assert evaluate.average_precision([], [], 3) == 0.0
    assert evaluate.average_precision([0.9], [True], 0) is None
    # A false mask scored above the true one halves the precision.
    assert evaluate.average_precision([0.9, 0.8], [False, True], 1) == pytest.approx(0.5)


def test_classes_are_matched_by_name():
    mapping, model_only, project_only = evaluate.class_mapping(
        {0: "long", 1: "short", 2: "object"},
        {0: "long", 1: "short", 2: "object", 3: "copepod"})
    assert mapping == {0: 0, 1: 1, 2: 2} and model_only == [] and project_only == ["copepod"]
    mapping, model_only, _p = evaluate.class_mapping({0: "b", 1: "zz"}, {0: "a", 1: "b"})
    assert mapping == {0: 1} and model_only == ["zz"]
    with pytest.raises(ValueError, match="none of this project's classes"):
        evaluate.class_mapping({0: "cat"}, {0: "dog"})


def test_results_go_next_to_the_training_run(tmp_path):
    run_best = tmp_path / "proj" / "trainings" / "t" / "run" / "weights" / "best.pt"
    assert evaluate.output_dir_for(run_best, tmp_path / "proj") == run_best.parents[1] / "evaluation_best"
    assert (evaluate.output_dir_for(tmp_path / "x" / "seeds.pt", tmp_path / "proj")
            == tmp_path / "proj" / "evaluations" / "seeds")
    # Validation has its own folder: it never overwrites the test results.
    assert (evaluate.output_dir_for(run_best, tmp_path / "proj", "val")
            == run_best.parents[1] / "validation_best")
    assert (evaluate.output_dir_for(tmp_path / "x" / "seeds.pt", tmp_path / "proj", "val")
            == tmp_path / "proj" / "evaluations" / "seeds_validation")


def test_saved_results_are_found_per_set(tmp_path):
    best = tmp_path / "proj" / "trainings" / "t" / "run" / "weights" / "best.pt"
    old = evaluate.output_dir_for(best, tmp_path)
    old.mkdir(parents=True)
    # An older validation run, saved in the evaluation folder before the split.
    (old / evaluate.RESULT_FILE).write_text(json.dumps({"split": "val", "images": 4}))
    assert evaluate.saved_result_for(best, tmp_path, "test") == (None, old)
    result, folder = evaluate.saved_result_for(best, tmp_path, "val")
    assert result["images"] == 4 and folder == old
    new = evaluate.output_dir_for(best, tmp_path, "val")
    new.mkdir()
    (new / evaluate.RESULT_FILE).write_text(json.dumps({"split": "val", "images": 9}))
    assert evaluate.saved_result_for(best, tmp_path, "val")[0]["images"] == 9


# --------------------------------------------------------------- end to end
def test_a_model_is_scored_on_the_test_images(tmp_path, fake_yolo, capsys):
    root = _project(tmp_path)
    code, out = _run(root, tmp_path)
    assert code == 0
    result = evaluate.load_result(out)
    assert result["images"] == 2 and result["skipped"] == 1
    assert result["counts"] == {"correct": 3, "wrong_class": 1, "missed": 1, "extra": 1}
    assert result["overall"]["recall"] == pytest.approx(3 / 5)
    assert result["overall"]["precision"] == pytest.approx(3 / 5)   # 5 masks at >= 0.25
    worst, best = result["per_image"]
    assert Path(worst["image"]).stem == "bad" and Path(best["image"]).stem == "good"
    assert (worst["correct"], worst["wrong_class"], worst["missed"], worst["extra"]) == (1, 1, 1, 1)
    assert (out / worst["picture"]).is_file() and (out / best["picture"]).is_file()
    by_name = {row["name"]: row for row in result["classes"]}
    assert by_name["disc"]["objects"] == 3 and by_name["ring"]["objects"] == 2
    assert by_name["ring"]["recall"] == pytest.approx(0.5)
    confusion = {(c["true"], c["said"]): c["count"] for c in result["confusion"]}
    assert confusion[("disc", "ring")] == 1 and confusion[("nothing", "ring")] == 1
    assert confusion[("ring", "missed")] == 1
    assert "Evaluation complete" in capsys.readouterr().out
    # Nothing written into the project (ultralytics' val would rewrite labels.cache).
    assert sorted(p.name for p in root.iterdir()) == [
        "autosplit_test.txt", "autosplit_val.txt", "data.yaml", "images", "labels"]


def test_the_settings_change_the_test(tmp_path, fake_yolo):
    """Confidence, overlap to count as found, merging and image size reach
    the scoring and the model, and are saved with the results."""
    root = _project(tmp_path)
    code, out = _run(root, tmp_path, conf=0.85, iou_match=0.3, nms_iou=0.6, imgsz=640)
    assert code == 0
    assert {c["iou"] for c in FakeYOLO.calls} == {0.6}
    assert {c["imgsz"] for c in FakeYOLO.calls} == {640}
    result = evaluate.load_result(out)
    assert (result["conf"], result["iou_match"], result["nms_iou"], result["imgsz"]) == (
        0.85, 0.3, 0.6, 640)
    # Only the 0.9 masks count now: 2 found, the rest missed, no extra.
    assert result["counts"] == {"correct": 2, "wrong_class": 0, "missed": 3, "extra": 0}


def test_without_settings_the_defaults_are_used(tmp_path, fake_yolo):
    root = _project(tmp_path)
    request = {"model": str(tmp_path / "best.pt"), "data": str(root / "data.yaml"),
               "split": "test", "output_dir": str(tmp_path / "out"), "device": "cpu",
               "imgsz": 0}                                # 0: as trained
    code, out = evaluate.run(request), tmp_path / "out"
    assert code == 0
    assert (evaluate.DEFAULT_CONF, evaluate.IOU_MATCH, evaluate.NMS_IOU) == (0.001, 0.5, 0.7)
    result = evaluate.load_result(out)
    assert (result["conf"], result["iou_match"], result["nms_iou"]) == (0.001, 0.5, 0.7)
    assert {c["iou"] for c in FakeYOLO.calls} == {evaluate.NMS_IOU}
    assert {c["imgsz"] for c in FakeYOLO.calls} == {320}
    result = evaluate.load_result(out)
    assert (result["conf"], result["iou_match"]) == (evaluate.DEFAULT_CONF, evaluate.IOU_MATCH)


def test_classes_added_after_training_are_named_not_scored(tmp_path, fake_yolo):
    root = _project(tmp_path, names=("disc", "ring", "copepod"))
    code, out = _run(root, tmp_path)
    assert code == 0
    assert evaluate.load_result(out)["not_scored"] == ["copepod"]


def test_no_annotated_test_images_says_how_to_get_them(tmp_path, fake_yolo, capsys):
    root = _project(tmp_path)
    (root / "autosplit_test.txt").write_text("./images/todo0.jpg\n")
    code, _out = _run(root, tmp_path)
    assert code == 1
    assert "no annotated test images" in capsys.readouterr().out


def test_a_model_of_another_project_is_refused(tmp_path, fake_yolo, capsys):
    root = _project(tmp_path, names=("seed", "sand"))
    code, _out = _run(root, tmp_path)
    assert code == 1
    assert "none of this project's classes" in capsys.readouterr().out


def test_the_worker_routes_an_evaluation(monkeypatch, capsys):
    import io
    from core.trainer import training_worker
    asked = []
    monkeypatch.setattr(evaluate, "run", lambda request: asked.append(request) or 0)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"evaluate": True, "model": "m.pt", "data": "d.yaml", "output_dir": "o"}) + "\n"))
    assert training_worker.main() == 0
    assert asked == [{"model": "m.pt", "data": "d.yaml", "output_dir": "o"}]


# -------------------------------------------------------------------- window
@pytest.fixture
def main_stub(qapp, tmp_path):
    from PyQt6.QtWidgets import QWidget
    root = _project(tmp_path)
    run = root / "trainings" / "seeds" / "run"
    (run / "weights").mkdir(parents=True)
    (run / "weights" / "best.pt").write_bytes(b"model")
    main = QWidget()
    main.project_root = str(root)
    main.state_manager = SimpleNamespace(image_paths=[str(root / "images" / n) for n in
                                                      ("todo0.jpg", "good.jpg", "bad.jpg")])
    main.shown = []
    main.go_to_image = main.shown.append
    yield main, root, run / "weights" / "best.pt"
    main.deleteLater()


def test_window_lists_trained_models_and_test_images(main_stub):
    from ui.dialogs.evaluation_dialog import BROWSE, EvaluationDialog
    main, root, best = main_stub
    d = EvaluationDialog(main)
    assert d.model_path() == str(best)
    assert d.model_box.itemText(0) == "seeds / run"
    assert d.model_box.itemData(d.model_box.count() - 1) == BROWSE
    assert d.split_box.itemText(0) == "Test set (2 annotated)"
    assert d.split_box.itemText(1) == "Validation set (0 annotated)"
    assert d.split() == "test" and d.split_badge.text() == "TEST SET"
    assert d.windowTitle() == "Model Evaluation: Test Set"
    assert d.test_button.text().strip() == "Evaluate"
    assert not d.notice.isVisibleTo(d)
    assert not d.results.isVisibleTo(d)                 # never tested yet
    assert d.empty.isVisibleTo(d)                       # says so, in the free space
    assert not d.settings_panel.isVisibleTo(d)          # settings folded away
    d.settings_toggle.setChecked(True)
    assert d.settings_panel.isVisibleTo(d)
    d.deleteLater()


def test_window_settings_go_into_the_request_and_are_remembered(main_stub, monkeypatch):
    from PyQt6.QtCore import QObject, pyqtSignal
    from ui.dialogs import evaluation_dialog
    main, _root, _best = main_stub
    asked = []

    class Worker(QObject):                      # records the request, ends at once
        log_signal = pyqtSignal(str)
        finished_signal = pyqtSignal()

        def __init__(self, request):
            super().__init__()
            asked.append(request)

        def run(self):
            self.finished_signal.emit()

    monkeypatch.setattr(evaluation_dialog, "EvaluationWorker", Worker)
    d = evaluation_dialog.EvaluationDialog(main)
    # Ultralytics val's values by default; no "Defaults" button.
    assert d.settings() == {"conf": 0.001, "iou_match": 0.5, "nms_iou": 0.7, "imgsz": 0}
    from PyQt6.QtWidgets import QPushButton
    assert "Defaults" not in [b.text() for b in d.settings_panel.findChildren(QPushButton)]
    d.setting_boxes["conf"].setValue(0.5)
    d.setting_boxes["imgsz"].setValue(1024)
    d.start()
    d.thread.wait(5000)
    assert asked[0]["conf"] == 0.5 and asked[0]["imgsz"] == 1024
    assert asked[0]["iou_match"] == 0.5 and asked[0]["nms_iou"] == 0.7
    d.deleteLater()
    again = evaluation_dialog.EvaluationDialog(main)       # remembered
    assert again.settings()["conf"] == 0.5 and again.settings()["imgsz"] == 1024
    again.deleteLater()


def test_window_says_to_export_first(main_stub):
    from ui.dialogs.evaluation_dialog import EvaluationDialog
    main, root, _best = main_stub
    (root / "data.yaml").unlink()
    d = EvaluationDialog(main)
    assert "Export the annotations first" in d.notice.text()
    d.start()                                            # refused: nothing runs
    assert not d.running()
    d.deleteLater()


def test_window_shows_saved_results_and_jumps_to_an_image(main_stub, tmp_path, fake_yolo):
    from ui.dialogs.evaluation_dialog import EvaluationDialog
    main, root, best = main_stub
    out = evaluate.output_dir_for(best, root)
    assert evaluate.run({"model": str(best), "data": str(root / "data.yaml"),
                         "output_dir": str(out), "device": "cpu", **SCENARIO}) == 0
    d = EvaluationDialog(main)                         # tested before: shown at once
    assert d.results.isVisibleTo(d)
    assert d.tiles["Recall"].value.text() == "0.600"
    assert d.tiles["Recall"].detail.text() == "3 TP / 5 annotated"
    assert list(d.tiles) == ["Precision", "Recall", "F1", "Mask mAP50", "Mask mAP50-95"]
    assert not hasattr(d, "verdict")                   # no comment card: numbers only
    assert "tested" in d.about.text() and "confidence ≥ 0.25" in d.about.text()
    assert "test set, 2 images" in d.about.text()
    assert not d.split_note.isVisibleTo(d)             # a test score: no warning
    assert not d.empty.isVisibleTo(d)
    heads = [d.images.horizontalHeaderItem(c).text() for c in range(d.images.columnCount())]
    assert heads == ["Image", "Instances", "TP", "FN", "FP", "Wrong class"]
    assert d.images.rowCount() == 2 and d.images.item(0, 0).text() == "bad.jpg"
    assert not d.picture._pixmap.isNull()               # the worst image's picture
    d.show_in_app(0)
    assert main.shown == [2]                            # bad.jpg is image 3 of the project
    assert d.mixups.heads() == ["“disc”", "“ring”", "missed", "Total"]
    assert d.mixups.rows == ["disc", "ring", "nothing"]
    assert not hasattr(d, "png_button") and not hasattr(d, "save_png")   # removed
    assert [d.classes.item(r, 0).text() for r in range(3)] == ["all", "disc", "ring"]
    d.deleteLater()


def test_a_failed_test_shows_why(main_stub):
    from ui.dialogs.evaluation_dialog import EvaluationDialog
    main, _root, _best = main_stub
    d = EvaluationDialog(main)
    d.worker = SimpleNamespace(outcome="failed")
    d.result_dir = Path("/nowhere")
    d._log("Evaluation failed: the model knows none of this project's classes.")
    d._finished()
    assert "none of this project's classes" in d.notice.text()
    assert d.tabs.currentWidget() is d.log_view
    d.deleteLater()


def test_monitor_offers_to_test_the_new_model(qapp, tmp_path):
    from ui.dialogs.training_monitor import TrainingMonitor
    out = tmp_path / "trainings" / "seeds" / "run"
    (out / "weights").mkdir(parents=True)
    monitor = TrainingMonitor()
    monitor.set_run(SimpleNamespace(output_dir=str(out), epochs=10))
    asked = []
    monitor.set_test_callback(asked.append)
    monitor.set_finished("failed")
    assert not monitor.test_btn.isVisibleTo(monitor)      # no best.pt: nothing to test
    (out / "weights" / "best.pt").write_bytes(b"model")
    monitor.set_finished("finished")
    assert monitor.test_btn.isVisibleTo(monitor)
    monitor.test_btn.click()
    assert asked == [str(out / "weights" / "best.pt")]
    monitor.timer.stop()
    monitor.deleteLater()


def test_actions_menu_opens_the_test_window(qapp, tmp_path, no_popups, monkeypatch):
    from services.recent_projects import initialize_project
    from ui.main_window import MainApp
    from tests.test_training_windows import _project as project
    root = project(tmp_path)
    db = str(root / ".segmentme" / "masks.db")
    win = MainApp(db_path=db)
    initialize_project(win, db)
    labels = [a.text() for a in win.menu_bar.menu("Model").actions()]
    at = labels.index("Train Custom Model…")
    assert labels[at + 1:at + 3] == ["Evaluate Model (Test Set)…",
                                     "Validate Model (Validation Set)…"]
    dialog = win.evaluate_model()
    assert dialog.isVisible() and dialog.split() == "test"
    again = win.validate_model()
    assert again is not dialog and again.split() == "val"          # a fresh window
    assert again.title_label.text() == "Model validation"
    win._evaluation_dialog.close()
    win.state_manager.db.conn.close()


# ------------------------------------------------------------------ mix-ups
def test_mixup_grid_and_its_words():
    from ui.dialogs.evaluation_report import describe, mixup_data
    result = {"classes": [{"name": "long", "objects": 44}, {"name": "object", "objects": 972},
                          {"name": "short", "objects": 0}],
              "confusion": [{"true": "long", "said": "object", "count": 15},
                            {"true": "long", "said": "missed", "count": 29},
                            {"true": "object", "said": "object", "count": 826},
                            {"true": "object", "said": "missed", "count": 146},
                            {"true": "nothing", "said": "object", "count": 155}]}
    rows, cols, counts = mixup_data(result)
    assert rows == ["long", "object", "nothing"]
    assert cols == ["long", "object", "missed"]        # "long" kept: the model never says it
    assert describe("long", "object", 15, 44) == "15 of 44 “long” (34%) were called “object”."
    assert describe("object", "missed", 146, 972) == "146 of 972 “object” (15%) were missed."


def test_mixup_chart_cells_and_tooltips(qapp):
    from ui.dialogs.evaluation_report import MixupChart
    chart = MixupChart()
    chart.set_result({"classes": [{"name": "a", "objects": 4}],
                      "confusion": [{"true": "a", "said": "a", "count": 3},
                                    {"true": "a", "said": "missed", "count": 1}]})
    chart.resize(chart.sizeHint())
    assert chart.row_total("a") == 4
    centre = chart.cell_rect(0, 1).center().toPoint()
    assert chart.cell_at(centre) == (0, 1)             # the "missed" cell
    assert chart.cell_at(chart.rect().topLeft()) is None
    chart.grab()                                       # paints without error
    chart.deleteLater()


# ------------------------------------------------- the standard validation
def test_standard_validation_tables_curves_and_matrix(tmp_path, fake_yolo):
    root = _project(tmp_path, names=("ring", "other", "disc"))   # other numbers than the model
    labels_before = {f.name: f.read_text() for f in (root / "labels").iterdir()}
    code, out = _run(root, tmp_path)
    assert code == 0
    call, = FakeYOLO.val_calls
    assert call["project"] == str(out) and call["name"] == evaluate.YOLO_DIR
    assert call["plots"] and call["workers"] == 0 and call["device"] == "cpu"
    assert call["yaml"]["names"] == {"0": "disc", "1": "ring"}        # the model's classes
    assert call["images"] == ["0001_good.jpg", "0002_bad.jpg"]
    # project ring (0) / disc (2) renumbered to the model's ring (1) / disc (0)
    project_good = labels_before["good.txt"].split()
    copied_good = call["labels"]["0001_good.txt"].split()
    assert {"0": "1", "2": "0"}[project_good[0]] == copied_good[0]
    assert copied_good[1:] == project_good[1:len(copied_good)]
    # the project is untouched, the copies are gone
    assert {f.name: f.read_text() for f in (root / "labels").iterdir()} == labels_before
    assert not (root / "labels.cache").exists()
    assert _val_temp_dirs() == TEMP_BEFORE[0]

    yolo = evaluate.load_result(out)["yolo"]
    assert [r["class"] for r in yolo["table"]] == ["all", "disc", "ring"]
    assert yolo["table"][0]["images"] == 2 and yolo["table"][0]["instances"] == 5
    assert yolo["table"][1]["Mask mAP50"] == 0.8 and yolo["table"][2]["Box P"] == 0.7
    assert yolo["table"][0]["Box F1"] == pytest.approx(
        (2 * 0.9 * 0.8 / 1.7 + 2 * 0.7 * 0.6 / 1.3) / 2)          # mean of the classes
    assert yolo["table"][2]["Mask F1"] == pytest.approx(2 * 0.65 * 0.6 / 1.25)
    assert [(c["kind"], c["key"]) for c in yolo["curves"]] == [
        (k, key) for k in ("Box", "Mask") for key in ("PR", "F1", "P", "R")]
    pr = yolo["curves"][4]
    assert len(pr["x"]) == evaluate.CURVE_POINTS
    assert pr["all"]["label"] == "all classes 0.600 mAP50"
    assert [c["value"] for c in pr["classes"]] == ["0.800", "0.400"]
    assert yolo["curves"][5]["all"]["label"].startswith("all classes ")
    assert "confusion" not in yolo                 # only the one at the chosen thresholds
    assert yolo["speed"]["inference"] == 40.0


def test_a_failed_standard_validation_keeps_the_rest(tmp_path, fake_yolo):
    root = _project(tmp_path)
    FakeYOLO.val_error = "out of memory"
    code, out = _run(root, tmp_path)
    result = evaluate.load_result(out)
    assert code == 0 and result["overall"]["recall"] > 0
    assert result["yolo"] == {"error": "out of memory"}
    assert _val_temp_dirs() == TEMP_BEFORE[0]


def test_standard_validation_can_be_left_out(tmp_path, fake_yolo):
    code, out = _run(_project(tmp_path), tmp_path, yolo_val=False)
    assert code == 0 and FakeYOLO.val_calls == []
    assert evaluate.load_result(out)["yolo"] is None


def test_window_draws_the_metrics_and_curves(main_stub, tmp_path, fake_yolo):
    from ui.dialogs.evaluation_dialog import EvaluationDialog
    main, root, _best = main_stub
    _code, out = _run(root, tmp_path)
    d = EvaluationDialog(main)
    d.show_result(evaluate.load_result(out), out)
    assert d.tabs.tabText(d.tabs.indexOf(d.curves_page)) == "Curves"
    assert d.yolo_stack.currentIndex() == 0
    assert not hasattr(d, "yolo_table")        # one table: at the chosen thresholds
    assert "0.001" in d.yolo_note.text() and "YOLO" not in d.yolo_note.text()
    grid = d.yolo_curves
    assert grid.kind() == "Mask"
    assert "0.600 mAP50" in grid.plots["PR"].title_text
    assert grid.plots["F1"].marks["conf"] == 0.25               # the chosen confidence
    assert "conf" not in grid.plots["PR"].marks                 # PR has no confidence axis
    best_x, best_y = grid.plots["F1"].marks["best"]             # where the title says
    assert f"{best_y:.2f} at {best_x:.3f}" in grid.plots["F1"].title_text
    assert [name for name, _x, _y in grid.plots["PR"].lines] == [
        "disc (0.800 mAP50)", "ring (0.400 mAP50)", "all classes"]
    grid.set_kind("Box")
    assert "0.700 mAP50" in grid.plots["PR"].title_text
    values = dict(grid.plots["F1"].values_at(0.0))
    assert values["disc"] == pytest.approx(1.0) and values["ring"] == pytest.approx(0.0)
    assert "disc" in grid.legend.text() and "all classes" in grid.legend.text()
    d.resize(1200, 900)
    d.show()
    assert "≥ 0.25" in d.confusion_note.text()        # one matrix: at the chosen thresholds
    d.close()
    d.deleteLater()


def test_window_without_curves_says_how_to_get_them(main_stub, tmp_path, fake_yolo):
    from ui.dialogs.evaluation_dialog import EvaluationDialog
    main, root, _best = main_stub
    _code, out = _run(root, tmp_path, yolo_val=False)
    d = EvaluationDialog(main)
    d.show_result(evaluate.load_result(out), out)
    assert d.yolo_stack.currentIndex() == 1 and "press Evaluate" in d.yolo_missing.text()
    result = evaluate.load_result(out)
    result["yolo"] = {"error": "out of memory"}
    d.show_result(result, out)
    assert "could not be computed: out of memory" in d.yolo_missing.text()
    d.deleteLater()


def test_f1():
    assert evaluate.f1(0.5, 0.5) == 0.5
    assert evaluate.f1(1.0, 0.0) == 0.0 and evaluate.f1(0.0, 0.0) == 0.0


def test_images_are_linked_and_the_originals_stay(tmp_path, fake_yolo, monkeypatch):
    root = _project(tmp_path)
    before = {f.name: f.read_bytes() for f in (root / "images").iterdir()}
    links = []
    real = evaluate.os.symlink
    monkeypatch.setattr(evaluate.os, "symlink", lambda s, t: links.append(s) or real(s, t))
    code, out = _run(root, tmp_path)
    assert code == 0 and len(links) == 2
    assert FakeYOLO.val_calls[0]["images"] == ["0001_good.jpg", "0002_bad.jpg"]
    temp = Path(FakeYOLO.val_calls[0]["data"]).parent
    assert not temp.exists() and not str(temp).startswith(str(out))  # links removed...
    assert {f.name: f.read_bytes() for f in (root / "images").iterdir()} == before  # ...not images


def test_link_falls_back_to_a_copy(tmp_path, monkeypatch):
    source = tmp_path / "a.jpg"
    source.write_bytes(b"jpeg")
    assert evaluate._link_or_copy(source, tmp_path / "linked.jpg") == "link"
    assert (tmp_path / "linked.jpg").is_symlink()
    assert (tmp_path / "linked.jpg").read_bytes() == b"jpeg"

    def no_links(*a):
        raise OSError(1314, "A required privilege is not held by the client")
    monkeypatch.setattr(evaluate.os, "symlink", no_links)
    assert evaluate._link_or_copy(source, tmp_path / "copied.jpg") == "copy"
    assert (tmp_path / "copied.jpg").read_bytes() == b"jpeg"


def test_an_unreachable_image_says_so(tmp_path, fake_yolo, monkeypatch):
    root = _project(tmp_path)

    def broken(source, target):
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(evaluate, "_link_or_copy", broken)
    code, out = _run(root, tmp_path)
    error = evaluate.load_result(out)["yolo"]["error"]
    assert code == 0 and "still connected" in error and "Input/output error" in error
    assert _val_temp_dirs() == TEMP_BEFORE[0]


def test_window_is_laid_out_for_reading(main_stub, tmp_path, fake_yolo):
    """Settings in one row without help text, flat tabs, metrics first, the
    curves in one row when wide and two by two when narrow."""
    from PyQt6.QtWidgets import QLabel
    from ui.dialogs.evaluation_dialog import SETTINGS, EvaluationDialog
    main, root, _best = main_stub
    _code, out = _run(root, tmp_path)
    d = EvaluationDialog(main)
    texts = [w.text() for w in d.settings_panel.findChildren(QLabel)]
    assert texts == [label for _k, label, *_r in SETTINGS]          # labels only
    assert all(d.setting_boxes[k].toolTip() for k, *_r in SETTINGS)  # help on hover
    d.show_result(evaluate.load_result(out), out)
    assert [d.tabs.tabText(i) for i in range(d.tabs.count())] == [
        "Metrics", "Curves", "Confusion", "Images", "Log"]
    assert d.tabs.currentWidget() is d.metrics_page          # the numbers first
    grid = d.yolo_curves
    grid.resize(1400, 400)
    grid._arrange(4 if grid.width() >= grid.WIDE else 2)
    assert grid.columns == 4
    grid._arrange(2)
    assert grid.grid.getItemPosition(grid.grid.indexOf(grid.plots["P"]))[:2] == (1, 0)
    d.deleteLater()


def test_curve_hover_shows_values_without_error(qapp, monkeypatch):
    from PyQt6.QtCore import QPointF
    from ui.dialogs import yolo_charts
    plot = yolo_charts.CurvePlot()
    plot.resize(400, 300)
    plot.show()
    plot.set_curve({"kind": "Mask", "key": "F1", "title": "F1-confidence",
                    "x_label": "Confidence", "y_label": "F1", "x": [0.0, 0.5, 1.0],
                    "classes": [{"name": "disc", "value": 0.9, "y": [0.1, 0.9, 0.2]}],
                    "all": {"label": "all classes 0.90 at 0.500", "y": [0.1, 0.9, 0.2]}})
    shown = []
    monkeypatch.setattr(yolo_charts.QToolTip, "showText", lambda *a: shown.append(a))
    centre = plot.plotItem.vb.sceneBoundingRect().center()
    plot._hover(QPointF(centre))
    assert shown and "disc" in shown[0][1]
    plot.close()


def test_metrics_table_counts_and_bars(main_stub, tmp_path, fake_yolo):
    """One table at the chosen thresholds: "all" first, TP / FP / FN that add
    up, and the same metrics as bars; the error breakdown beside the matrix."""
    from ui.dialogs.eval_charts import class_counts
    from ui.dialogs.evaluation_dialog import CLASS_HEADS, EvaluationDialog
    main, root, _best = main_stub
    _code, out = _run(root, tmp_path)
    result = evaluate.load_result(out)
    d = EvaluationDialog(main)
    d.show_result(result, out)
    col = {h: CLASS_HEADS.index(h) for h in CLASS_HEADS}
    cell = lambda r, h: d.classes.item(r, col[h]).text()
    assert cell(0, "Class") == "all" and d.classes.item(0, 0).font().bold()
    assert cell(0, "TP") == "3" and cell(0, "Instances") == "5" and cell(0, "FN") == "2"
    for r in (1, 2):                    # per class: TP + FN = instances
        assert int(cell(r, "TP")) + int(cell(r, "FN")) == int(cell(r, "Instances"))
    counts = class_counts(result)
    assert counts["disc"]["wrong"] == 1 and counts["ring"]["extra"] == 1
    assert counts["ring"]["fn"] == 1
    assert sum(int(cell(r, "FP")) for r in (1, 2)) == int(cell(0, "FP"))
    assert d.classes.isColumnHidden(col["Note"]) == (not any(
        cell(r, "Note") for r in range(d.classes.rowCount())))
    bars = d.metric_bars
    assert bars.groups == ["all", "disc", "ring"] and len(bars.bars) == 15
    x0, x1, top, text = bars.bars[0]
    assert bars.bar_at((x0 + x1) / 2, top / 2) == text and text.startswith("all · Precision")
    assert bars.bar_at(5.0, 0.5) is None
    d.resize(1300, 900)
    d.tabs.setCurrentWidget(d.confusion_page)
    d.show()
    breakdown = d.breakdown
    assert [name for name, _c in breakdown.rows] == ["disc", "ring"]
    rect, key, n = breakdown.segments(0)[0]
    assert key == "tp" and breakdown.part_at(rect.center().toPoint())[1:] == ("tp", n)
    d.close()
    d.deleteLater()


def test_right_click_exports_data_and_ggplot_images(main_stub, tmp_path, fake_yolo):
    """Every chart and table: Export data… (CSV) and Export image… (plotnine),
    both off until there is something to export."""
    from PyQt6.QtCore import Qt
    from ui.dialogs import plot_export
    from ui.dialogs.evaluation_dialog import EvaluationDialog
    main, root, _best = main_stub
    d = EvaluationDialog(main)
    widgets = {"curve": d.yolo_curves.plots["F1"], "bars": d.metric_bars.plot,
               "matrix": d.mixups, "errors": d.breakdown, "table": d.classes,
               "images": d.images}
    for w in widgets.values():
        assert w.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
        assert not plot_export.has_data(w)                 # nothing tested yet
    _code, out = _run(root, tmp_path)
    d.show_result(evaluate.load_result(out), out)
    folder = tmp_path / "exports"
    folder.mkdir()
    for name, w in widgets.items():
        assert plot_export.has_data(w), name
        csv = plot_export.export_data(w, folder / name)      # .csv added
        assert csv.suffix == ".csv" and csv.stat().st_size > 0
        png = plot_export.export_image(w, folder / f"{name}.png")
        assert png.stat().st_size > 5000, name
    import pandas as pd
    curve = pd.read_csv(folder / "curve.csv")
    assert list(curve.columns) == ["Confidence", "disc", "ring", "all classes"]
    table = pd.read_csv(folder / "table.csv")
    assert list(table["Class"]) == ["all", "disc", "ring"]
    precision = evaluate.load_result(out)["overall"]["precision"]
    assert table.loc[0, "Precision"] == pytest.approx(precision, abs=1e-12)   # not rounded
    matrix = pd.read_csv(folder / "matrix.csv")
    assert list(matrix.iloc[:, 0]) == ["disc", "ring", "background"]
    svg = plot_export.export_image(widgets["bars"], folder / "bars.svg")
    assert svg.read_text().lstrip().startswith("<?xml")
    d.deleteLater()


def test_many_classes_keep_room_in_the_bars(qapp):
    """7+ classes: each class keeps its width (the chart scrolls), long names
    are shortened under the axis, no values printed on the bars; the export
    slants the names."""
    from ui.dialogs import plot_export
    from ui.dialogs.eval_charts import METRIC_COLOURS, MetricBars
    rows = [(f"class number {i} with a long name", {m: 0.5 + i / 40 for m in METRIC_COLOURS})
            for i in range(12)]
    bars = MetricBars()
    bars.set_rows(rows)
    assert bars.plot.minimumWidth() >= 12 * bars.GROUP_WIDTH
    ticks = bars.plot.getAxis("bottom")._tickLevels[0]
    assert all(len(label) <= bars.NAME_CHARS for _x, label in ticks)
    import pyqtgraph as pg
    assert not [i for i in bars.plot.items() if isinstance(i, pg.TextItem)]
    assert bars.bar_at(*(lambda b: ((b[0] + b[1]) / 2, 0.1))(bars.bars[0])).startswith(
        "class number 0 with a long name")              # full name on hover
    plot, (width, _h) = plot_export.bars_figure(rows, METRIC_COLOURS)
    assert width > 12
    bars.set_rows(rows[:3])
    assert bars.plot.minimumWidth() == 0


def test_export_error_says_when_plotnine_is_missing():
    """Without plotnine, Export image explains the install, not a file error."""
    from ui.dialogs.plot_export import export_error_text
    text = export_error_text("/x/cm.png", ModuleNotFoundError("No module named 'plotnine'", name="plotnine"))
    assert "not installed" in text and "pip install plotnine" in text and "CSV" in text
    assert "Could not write /x/cm.png" in export_error_text("/x/cm.png", PermissionError("denied"))


def test_validation_is_kept_apart_from_evaluation(main_stub, tmp_path, fake_yolo):
    """Test set and validation set: own words, own badge, own results, and the
    validation score carries a warning."""
    from ui.dialogs.evaluation_dialog import VAL_NOTE, EvaluationDialog
    main, root, best = main_stub
    d = EvaluationDialog(main, split="val")             # no validation images yet
    assert d.split() == "val" and d.split_badge.text() == "VALIDATION SET"
    assert d.windowTitle() == "Model Validation: Validation Set"
    assert d.test_button.text().strip() == "Validate" and d.empty_title.text() == "Not validated yet"
    assert "validation set has no annotated images" in d.notice.text()
    d.start()
    assert not d.running()                               # refused
    d.deleteLater()

    lines = (root / "autosplit_test.txt").read_text()
    (root / "autosplit_val.txt").write_text(lines)
    data = {"model": str(best), "data": str(root / "data.yaml"), "device": "cpu", **SCENARIO}
    assert evaluate.run({**data, "split": "test",
                         "output_dir": str(evaluate.output_dir_for(best, root))}) == 0
    assert evaluate.run({**data, "split": "val", "conf": 0.5,
                         "output_dir": str(evaluate.output_dir_for(best, root, "val"))}) == 0
    d = EvaluationDialog(main)                          # the test set by default
    assert "test set" in d.about.text() and "confidence ≥ 0.25" in d.about.text()
    assert not d.split_note.isVisibleTo(d)
    d.split_box.setCurrentIndex(d.split_box.findData("val"))
    assert d.title_label.text() == "Model validation" and d.results.isVisibleTo(d)
    assert "validation set" in d.about.text() and "confidence ≥ 0.5" in d.about.text()
    assert d.split_note.isVisibleTo(d) and d.split_note.text() == VAL_NOTE
    assert d.result_dir.name == "validation_best"
    d.split_box.setCurrentIndex(d.split_box.findData("test"))
    assert d.title_label.text() == "Model evaluation" and "test set" in d.about.text()
    d.deleteLater()
