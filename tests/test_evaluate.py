"""Model -> Test Trained Model… (core/trainer/evaluate.py,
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


@pytest.fixture
def fake_yolo(monkeypatch):
    import ultralytics
    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    FakeYOLO.calls = []


def _run(root, tmp_path, **extra):
    request = {"model": str(tmp_path / "best.pt"), "data": str(root / "data.yaml"),
               "split": "test", "output_dir": str(tmp_path / "out"), "device": "cpu", **extra}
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
    code, out = _run(root, tmp_path, imgsz=0)              # 0: as trained
    assert code == 0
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
    assert d.split_box.itemText(0) == "Test images (2 annotated)"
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
    assert d.settings() == {"conf": 0.25, "iou_match": 0.5, "nms_iou": 0.2, "imgsz": 0}
    d.setting_boxes["conf"].setValue(0.5)
    d.setting_boxes["imgsz"].setValue(1024)
    d.start()
    d.thread.wait(5000)
    assert asked[0]["conf"] == 0.5 and asked[0]["imgsz"] == 1024
    assert asked[0]["iou_match"] == 0.5 and asked[0]["nms_iou"] == 0.2
    d.deleteLater()
    again = evaluation_dialog.EvaluationDialog(main)       # remembered
    assert again.settings()["conf"] == 0.5 and again.settings()["imgsz"] == 1024
    again.reset_settings()
    assert again.settings() == {"conf": 0.25, "iou_match": 0.5, "nms_iou": 0.2, "imgsz": 0}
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
                         "output_dir": str(out), "device": "cpu"}) == 0
    d = EvaluationDialog(main)                         # tested before: shown at once
    assert d.results.isVisibleTo(d)
    assert d.tiles["Objects found"].value.text() == "60%"
    assert d.tiles["Objects found"].detail.text() == "3 of 5"
    assert not hasattr(d, "verdict")                   # no comment card: numbers only
    assert "tested" in d.about.text() and "at least 0.25" in d.about.text()
    assert not d.empty.isVisibleTo(d)
    heads = [d.images.horizontalHeaderItem(c).text() for c in range(d.images.columnCount())]
    assert heads == ["Image", "Objects", "Found", "Missed", "Extra", "Wrong class"]
    assert d.images.rowCount() == 2 and d.images.item(0, 0).text() == "bad.jpg"
    assert not d.picture._pixmap.isNull()               # the worst image's picture
    d.show_in_app(0)
    assert main.shown == [2]                            # bad.jpg is image 3 of the project
    assert d.mixups.heads() == ["“disc”", "“ring”", "missed", "Total"]
    assert d.mixups.rows == ["disc", "ring", "nothing"]
    assert d.png_button.isEnabled()
    png = tmp_path / "report"                           # .png is added
    assert d.save_png(png)
    from PyQt6.QtGui import QImage
    image = QImage(str(png) + ".png")
    assert image.width() == 2800 and image.height() > 1000   # one sharp page
    assert d.classes.rowCount() == 2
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
    assert labels.index("Test Trained Model…") == labels.index("Train Custom Model…") + 1
    dialog = win.test_trained_model()
    assert dialog.isVisible() and win.test_trained_model() is not dialog   # a fresh window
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
