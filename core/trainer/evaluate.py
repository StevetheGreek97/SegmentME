"""How good is a trained model? Scores it on images it never learned from.

Run in the training helper process (core.trainer.training_worker, with
{"evaluate": true} in its request), so the window stays responsive and the
same code works in the packaged app. No PyQt import.

What it does:

1. The images: the test split of the exported dataset (autosplit_test.txt;
   the validation split if asked), only those that have masks -- the split
   lists every project image, and an image nobody annotated yet is not an
   image without objects: counting the model's masks on it as wrong would
   make the score meaningless. How many were left out is reported.
2. Classes are matched by name, so a model trained before classes were
   added still gets scored on the ones it knows (the others are named as
   not scored).
3. Right and wrong per image: the model's masks (scoring at least `conf`)
   matched to the true masks (IoU >= 0.5): correct, right place but wrong
   class, missed, extra. A picture per image shows which is which.
4. The scores, computed here from the same matching (not ultralytics' val,
   which reads class numbers straight from the label files and rewrites the
   project's labels.cache): mask mAP50-95 and mAP50 COCO-style (all masks
   down to a score of 0.001, IoU 0.50…0.95, 101-point interpolation), and
   precision / recall at `conf` -- what the pictures show.

Request keys: model, data, output_dir, split ("test"/"val"), device, and the
settings the window offers: conf (0.25), iou_match (0.5: overlap that counts
as found), nms_iou (0.2: overlapping masks of the model merged, as in Run
Inference) and imgsz (0: the size the model was trained at).

Writes <output_dir>/evaluation.json (read by ui/dialogs/evaluation_dialog.py)
and the pictures in <output_dir>/pictures/.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

RESULT_FILE = "evaluation.json"
IOU_MATCH = 0.5            # a mask "finds" an object when it overlaps it this much
DEFAULT_CONF = 0.25        # masks below this score are not counted (YOLO's default)
NMS_IOU = 0.2              # overlapping masks dropped like Run Inference does
MAX_SIDE = 1024            # matching and pictures at most this big (long side)
SPLIT_LISTS = {"test": "autosplit_test.txt", "val": "autosplit_val.txt"}

# Outcome -> BGR colour of its outline in the pictures (the app's palette).
COLOURS = {"correct": (122, 175, 27), "wrong_class": (52, 104, 235),
           "missed": (0, 161, 237), "extra": (77, 72, 229)}


def _say(text="", end="\n"):
    print(text, end=end, flush=True)


# ------------------------------------------------------------------ images
def label_path(image) -> Path:
    """YOLO's rule: …/images/x.jpg -> …/labels/x.txt."""
    parts = list(Path(image).parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return Path(image).with_suffix(".txt")


def split_images(project_root, split="test"):
    """(annotated images, number of images left out because they have no
    masks) of a split of the exported dataset."""
    root = Path(project_root)
    listing = root / SPLIT_LISTS[split]
    if not listing.is_file():
        return [], 0
    annotated, skipped = [], 0
    for line in listing.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        image = Path(line[2:] if line.startswith("./") else line)
        if not image.is_absolute():
            image = root / image
        label = label_path(image)
        if image.is_file() and label.is_file() and label.stat().st_size > 0:
            annotated.append(image)
        else:
            skipped += 1
    return annotated, skipped


def read_labels(path):
    """[(class id, polygon N×2 normalised)] from a YOLO segmentation .txt."""
    objects = []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return objects
    for line in text.splitlines():
        values = line.split()
        if len(values) < 7 or len(values) % 2 == 0:
            continue
        try:
            objects.append((int(float(values[0])), np.array(values[1:], np.float32).reshape(-1, 2)))
        except ValueError:
            continue
    return objects


def read_image(path):
    """BGR uint8 (any path; 16-bit and grey images made displayable)."""
    import cv2
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"could not read the image {Path(path).name}")
    if image.dtype != np.uint8:
        top = float(image.max()) or 1.0
        image = (image.astype(np.float32) / top * 255).astype(np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


# ---------------------------------------------------------------- matching
def _box(polygon):
    return (float(polygon[:, 0].min()), float(polygon[:, 1].min()),
            float(polygon[:, 0].max()), float(polygon[:, 1].max()))


def polygon_iou(a, b, box_a=None, box_b=None):
    """IoU of two polygons (pixels), drawn only where their boxes are."""
    import cv2
    ax0, ay0, ax1, ay1 = box_a or _box(a)
    bx0, by0, bx1, by1 = box_b or _box(b)
    if ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0:
        return 0.0
    x0, y0 = int(min(ax0, bx0)), int(min(ay0, by0))
    w, h = int(max(ax1, bx1)) - x0 + 2, int(max(ay1, by1)) - y0 + 2
    masks = np.zeros((2, h, w), np.uint8)
    for mask, polygon in zip(masks, (a, b)):
        cv2.fillPoly(mask, [np.round(polygon - (x0, y0)).astype(np.int32)], 1)
    inter = np.logical_and(masks[0], masks[1]).sum()
    union = np.logical_or(masks[0], masks[1]).sum()
    return float(inter / union) if union else 0.0


def iou_matrix(preds, truths):
    """IoU of every predicted polygon with every true polygon."""
    ious = np.zeros((len(preds), len(truths)), np.float32)
    boxes_t = [_box(t) for t in truths]
    for i, p in enumerate(preds):
        if len(p) < 3:
            continue
        box_p = _box(p)
        for j, t in enumerate(truths):
            ious[i, j] = polygon_iou(p, t, box_p, boxes_t[j])
    return ious


def match(pred_classes, pred_scores, ious, true_classes, threshold=IOU_MATCH):
    """Outcome of every predicted and every true object.

    Predictions, best score first, each take the unclaimed true object they
    overlap most (IoU >= threshold): "correct" when the class is the same,
    else "wrong_class". Unclaimed predictions are "extra", unclaimed true
    objects "missed". Returns (outcome per prediction, outcome per true object,
    index of the true object each prediction took or -1).
    """
    pred_out = ["extra"] * len(pred_classes)
    true_out = ["missed"] * len(true_classes)
    taken_by = [-1] * len(pred_classes)
    for i in np.argsort(-np.asarray(pred_scores, np.float32), kind="stable"):
        free = [j for j in range(len(true_classes)) if true_out[j] == "missed"]
        if not free:
            break
        j = max(free, key=lambda k: ious[i, k])
        if ious[i, j] >= threshold:
            outcome = "correct" if pred_classes[i] == true_classes[j] else "wrong_class"
            pred_out[i] = outcome
            true_out[j] = outcome
            taken_by[i] = j
    return pred_out, true_out, taken_by


IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def true_positives(pred_classes, pred_scores, ious, true_classes):
    """COCO-style: per IoU threshold (0.50…0.95), is each prediction a hit --
    the best free true object of the same class overlapping enough?
    Returns T×N bool, predictions in the order given."""
    tp = np.zeros((len(IOU_THRESHOLDS), len(pred_classes)), bool)
    order = np.argsort(-np.asarray(pred_scores, np.float32), kind="stable")
    for t, threshold in enumerate(IOU_THRESHOLDS):
        taken = np.zeros(len(true_classes), bool)
        for i in order:
            same = [j for j in range(len(true_classes))
                    if true_classes[j] == pred_classes[i] and not taken[j]]
            if not same:
                continue
            j = max(same, key=lambda k: ious[i, k])
            if ious[i, j] >= threshold:
                taken[j] = True
                tp[t, i] = True
    return tp


def average_precision(scores, hits, n_true):
    """AP of one class at one IoU threshold, COCO's 101-point interpolation."""
    if n_true == 0:
        return None
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores), kind="stable")
    hits = np.asarray(hits, bool)[order]
    tp = np.cumsum(hits)
    fp = np.cumsum(~hits)
    recall = tp / n_true
    precision = tp / np.maximum(tp + fp, 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]     # the envelope
    points = np.linspace(0, 1, 101)
    index = np.searchsorted(recall, points, side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in index]))


def draw_picture(image, true_polys, true_out, pred_polys, pred_out, pred_names, path):
    """The image with outlines: the model's correct masks green, wrong-class
    orange (with the class it said), extra red; missed objects yellow and
    shaded, so they read apart without colour too."""
    import cv2
    picture = image.copy()
    shade = picture.copy()
    for polygon, outcome in zip(true_polys, true_out):
        if outcome == "missed":
            cv2.fillPoly(shade, [np.round(polygon).astype(np.int32)], COLOURS["missed"])
    picture = cv2.addWeighted(shade, 0.35, picture, 0.65, 0)
    width = max(2, round(max(picture.shape[:2]) / 400))
    for polygon, outcome in zip(true_polys, true_out):
        if outcome == "missed":
            cv2.polylines(picture, [np.round(polygon).astype(np.int32)], True,
                          COLOURS["missed"], max(1, width - 1), cv2.LINE_AA)
    for polygon, outcome, name in zip(pred_polys, pred_out, pred_names):
        pts = np.round(polygon).astype(np.int32)
        if len(pts) < 3:
            continue
        cv2.polylines(picture, [pts], True, COLOURS[outcome],
                      width + (1 if outcome == "extra" else 0), cv2.LINE_AA)
        if outcome == "wrong_class":
            x, y = pts[:, 0].min(), max(12, pts[:, 1].min() - 4)
            cv2.putText(picture, name, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, COLOURS["wrong_class"], 1, cv2.LINE_AA)
    ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if ok:
        data.tofile(str(path))


# ---------------------------------------------------------------- scoring
def _fit(image, max_side=MAX_SIDE):
    """(image no bigger than max_side, scale used)."""
    import cv2
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    return image, scale


def class_mapping(model_names, project_names):
    """Model class id -> project class id, matched by name (a model trained
    before classes were added still fits), plus the names that do not match
    on either side. ValueError when they share no class at all."""
    by_name = {name: cls for cls, name in project_names.items()}
    mapping = {m: by_name[name] for m, name in model_names.items() if name in by_name}
    if not mapping:
        raise ValueError(
            "the model knows none of this project's classes.\n"
            f"  Model:   {', '.join(model_names.values())}\n"
            f"  Project: {', '.join(project_names.values())}\n"
            "Was it trained on another project?")
    model_only = [n for m, n in model_names.items() if m not in mapping]
    project_only = [n for c, n in project_names.items() if c not in mapping.values()]
    return mapping, model_only, project_only


def summarise(records, scored_classes, names, conf):
    """Per class and overall scores from the per-image records."""
    rows, aps50, aps = [], [], []
    for cls in scored_classes:
        scores, hits, n_true, images = [], [], 0, 0
        correct = predicted = 0
        for r in records:
            keep = [i for i, c in enumerate(r["pred_classes"]) if c == cls]
            scores += [r["pred_scores"][i] for i in keep]
            hits.append(r["tp"][:, keep])
            count = sum(1 for c in r["true_classes"] if c == cls)
            n_true += count
            images += 1 if count else 0
            for i in keep:
                if r["pred_scores"][i] >= conf:
                    predicted += 1
                    correct += r["pred_out"][i] == "correct"
        hits = np.concatenate(hits, axis=1) if hits else np.zeros((len(IOU_THRESHOLDS), 0), bool)
        per_t = [average_precision(scores, hits[t], n_true) for t in range(len(IOU_THRESHOLDS))]
        row = {"class": cls, "name": names[cls], "objects": n_true, "images": images,
               "predicted": predicted,
               "precision": correct / predicted if predicted else None,
               "recall": correct / n_true if n_true else None,
               "map50": per_t[0], "map": float(np.mean(per_t)) if n_true else None}
        if n_true:
            aps50.append(per_t[0])
            aps.append(row["map"])
        rows.append(row)
    found = sum(r["pred_out"].count("correct") for r in records)
    predicted = sum(sum(1 for s in r["pred_scores"] if s >= conf) for r in records)
    objects = sum(len(r["true_classes"]) for r in records)
    overall = {"map": float(np.mean(aps)) if aps else 0.0,
               "map50": float(np.mean(aps50)) if aps50 else 0.0,
               "precision": found / predicted if predicted else 0.0,
               "recall": found / objects if objects else 0.0}
    return rows, overall


def run(request) -> int:
    """Score the model in `request` (see the module docstring). Exit code:
    0 done, 1 failed with the reason printed."""
    import yaml
    from ultralytics import YOLO

    started = time.monotonic()
    model_path = Path(request["model"])
    data_yaml = Path(request["data"])
    project_root = data_yaml.parent
    split = request.get("split", "test")
    out = Path(request["output_dir"])
    conf = float(request.get("conf") or DEFAULT_CONF)
    iou_match = float(request.get("iou_match") or IOU_MATCH)
    nms_iou = float(request.get("nms_iou") or NMS_IOU)
    device = request.get("device") or "auto"
    if device == "auto":
        import torch
        device = (0 if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu")

    images, skipped = split_images(project_root, split)
    what = "test" if split == "test" else "validation"
    _say(f"Testing {model_path.name} on the {what} images of {project_root.name}")
    if not images:
        _say(f"Evaluation failed: there are no annotated {what} images. Export the "
             "annotations again with a share of images for testing (File -> Export "
             "annotations, \"Test\").")
        return 1
    _say(f"{len(images)} annotated {what} image(s)"
         + (f"; {skipped} without masks are left out (not annotated yet, so they "
            "cannot be scored)" if skipped else ""))

    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = data.get("names") or {}
    if isinstance(names, list):
        names = dict(enumerate(names))
    names = {int(k): str(v) for k, v in names.items()}

    model = YOLO(str(model_path))
    if getattr(model, "task", "segment") != "segment":
        _say(f"Evaluation failed: {model_path.name} is a {model.task} model, not a "
             "segmentation model.")
        return 1
    model_names = {int(k): str(v) for k, v in dict(model.names).items()}
    try:
        mapping, model_only, project_only = class_mapping(model_names, names)
    except ValueError as exc:
        _say(f"Evaluation failed: {exc}")
        return 1
    scored = sorted(set(mapping.values()))
    if project_only:
        _say(f"Not scored (the model does not know them; added after it was trained?): "
             f"{', '.join(project_only)}")
    if model_only:
        _say(f"The model also knows classes this project does not have: {', '.join(model_only)}")

    if out.exists():
        shutil.rmtree(out, ignore_errors=True)
    (out / "pictures").mkdir(parents=True, exist_ok=True)
    imgsz = int(request.get("imgsz") or (getattr(model, "overrides", {}) or {}).get("imgsz") or 640)
    _say(f"Checking every image at {imgsz} px (as in training)...")

    records, per_image = [], []
    totals = {"correct": 0, "wrong_class": 0, "missed": 0, "extra": 0}
    confusion = {}                       # (true name or "nothing", said name or "missed") -> n
    for n, image_path in enumerate(images, start=1):
        _say(f"  Image {n}/{len(images)}: {image_path.name}", end="\n" if n == len(images) else "\r")
        try:
            image = read_image(image_path)
        except ValueError as exc:
            _say(f"\n  Skipped: {exc}")
            continue
        small, scale = _fit(image)
        h, w = small.shape[:2]
        truth = [(c, p) for c, p in read_labels(label_path(image_path)) if c in scored]
        true_classes = [c for c, _p in truth]
        true_polys = [p * np.array([w, h], np.float32) for _c, p in truth]

        # Duplicates removed as Run Inference does (core/inference_worker.py),
        # so the score is that of the masks users get.
        prediction = model.predict(str(image_path), imgsz=imgsz, conf=0.001, max_det=300,
                                   iou=nms_iou, agnostic_nms=True, device=device,
                                   verbose=False)[0]
        boxes = prediction.boxes
        raw_classes = [int(c) for c in boxes.cls.tolist()] if boxes is not None else []
        raw_scores = [float(s) for s in boxes.conf.tolist()] if boxes is not None else []
        raw_polys = [np.asarray(p, np.float32) * scale for p in
                     (prediction.masks.xy if prediction.masks is not None else [])]
        # In project class numbers; a class the project lacks becomes -1.
        pred_classes = [mapping.get(c, -1) for c in raw_classes]

        ious = iou_matrix(raw_polys, true_polys)
        tp = true_positives(pred_classes, raw_scores, ious, true_classes)
        sure = [i for i, s in enumerate(raw_scores) if s >= conf]
        pred_out_sure, true_out, taken_by = match(
            [pred_classes[i] for i in sure], [raw_scores[i] for i in sure],
            ious[sure] if sure else np.zeros((0, len(truth)), np.float32), true_classes,
            threshold=iou_match)
        pred_out = ["low_score"] * len(raw_scores)
        for k, i in enumerate(sure):
            pred_out[i] = pred_out_sure[k]

        counts = {k: 0 for k in totals}
        for outcome in true_out:
            counts[outcome] += 1
        counts["extra"] = pred_out_sure.count("extra")
        for k in totals:
            totals[k] += counts[k]
        said = {}
        for k, i in enumerate(sure):
            name = names.get(pred_classes[i], model_names.get(raw_classes[i], "?"))
            if taken_by[k] >= 0:
                said[taken_by[k]] = name
            else:
                key = ("nothing", name)
                confusion[key] = confusion.get(key, 0) + 1
        for j, c in enumerate(true_classes):
            key = (names[c], said.get(j, "missed"))
            confusion[key] = confusion.get(key, 0) + 1

        picture = f"pictures/{n:04d}_{image_path.stem}.jpg"
        draw_picture(small, true_polys, true_out, [raw_polys[i] for i in sure], pred_out_sure,
                     [names.get(pred_classes[i], model_names.get(raw_classes[i], "?"))
                      for i in sure], out / picture)
        records.append({"pred_classes": pred_classes, "pred_scores": raw_scores, "tp": tp,
                        "pred_out": pred_out, "true_classes": true_classes})
        per_image.append({"image": str(image_path), "objects": len(truth), **counts,
                          "picture": picture})

    classes, overall = summarise(records, scored, names, conf)
    per_image.sort(key=lambda r: (-(r["missed"] + r["extra"] + r["wrong_class"]), r["correct"]))
    result = {
        "model": str(model_path), "data": str(data_yaml), "split": split,
        "images": len(per_image), "skipped": skipped, "imgsz": imgsz, "conf": conf,
        "iou_match": iou_match, "nms_iou": nms_iou, "seconds": round(time.monotonic() - started, 1),
        "when": time.strftime("%Y-%m-%d %H:%M"),
        "overall": overall, "counts": totals, "classes": classes,
        "not_scored": project_only, "model_only": model_only,
        "confusion": [{"true": t, "said": s, "count": c}
                      for (t, s), c in sorted(confusion.items())],
        "per_image": per_image,
    }
    (out / RESULT_FILE).write_text(json.dumps(result, indent=1), encoding="utf-8")
    objects = sum(r["objects"] for r in per_image)
    _say(f"Mask score (mAP50-95) {overall['map']:.3f}, mAP50 {overall['map50']:.3f} | "
         f"{totals['correct']} of {objects} objects found correctly, {totals['wrong_class']} "
         f"with the wrong class, {totals['missed']} missed, {totals['extra']} extra")
    _say(f"Evaluation complete. Results saved to {out}")
    return 0


def load_result(output_dir):
    """The saved evaluation.json as a dict, or None."""
    path = Path(output_dir) / RESULT_FILE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def output_dir_for(model_path, project_root) -> Path:
    """Where a model's test results go: next to its training run
    (<run>/evaluation), else <project>/evaluations/<model name>."""
    model_path = Path(model_path)
    if model_path.parent.name == "weights":
        return model_path.parent.parent / f"evaluation_{model_path.stem}"
    return Path(project_root) / "evaluations" / model_path.stem
