"""
Extra augmented copies of the training images, made with Albumentations
before training starts (Train Custom Model → Augmentation → "Make extra
training images").

The user picks the steps in order from every Albumentations transform that
works on 2-D images (catalogue()), sets each one's arguments and chance of
being applied, and how many copies each image gets. Only the annotated images of the
*training* split are copied: validation and test stay untouched, so the
scores YOLO reports are still measured on real images.

Masks follow the image exactly: every polygon is drawn into a label map,
the map goes through the same transform as the image (nearest-neighbour),
and the polygons are traced back from it. That handles rotation, crops,
warps and objects cut in two at the edge; an object pushed out of the
picture simply disappears from the copy's labels.

Layout, next to the exported dataset (File → Export Annotations, YOLO):

    <project>/augmented/images/<stem>_aug01.jpg
    <project>/augmented/labels/<stem>_aug01.txt
    <project>/augmented/train.txt      the copies, one "./images/…" per line
    <project>/augmented/data.yaml      data.yaml with train = originals + copies
    <project>/augmented/recipe.json    what made them (reused while unchanged)

No PyQt6 here: the training worker (a helper process, see
core.trainer.training_worker) runs make_copies().
"""
import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from services.image_io import read_image
from services.logger import get_logger

logger = get_logger(__name__)

# Albumentations >= 1.4 asks PyPI for a newer version on import: never.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

FOLDER = "augmented"
MAX_COPIES = 20
FORMAT_VERSION = 1           # bump when the output for the same recipe changes


# ------------------------------------------------------------- catalogue
# Every Albumentations transform that works on a 2-D image (and, when it
# moves pixels, on masks too) is offered, read from the library itself:
# its name, its description and its arguments with their defaults and
# types, so a newer Albumentations brings its new transforms along.

# Not offered: they need inputs SegmentME does not have (reference images,
# fonts, boxes, metadata), change the image type (tensors, floats), or do
# nothing useful here.
EXCLUDED = {
    "BasicTransform", "DualTransform", "ImageOnlyTransform", "Transform3D", "NoOp", "Lambda",
    "ToTensorV2", "ToTensor3D", "ToFloat", "FromFloat", "Normalize", "ToRGB",
    "FDA", "HistogramMatching", "PixelDistributionAdaptation", "TextImage",
    "Mosaic", "OverlayElements", "MaskDropout", "ConstrainedCoarseDropout",
    "RandomCropNearBBox", "BBoxSafeRandomCrop", "AtLeastOneBBoxRandomCrop",
    "RandomSizedBBoxSafeCrop", "CropNonEmptyMaskIfExists",
    "TimeReverse", "TimeMasking", "FrequencyMasking",          # spectrogram aliases
}

# Arguments never shown: the masks are label maps (object numbers), so
# they must be moved with nearest-neighbour and padded with 0 (no object);
# the rest are about boxes and keypoints, or not arguments of one step.
HIDDEN = {"p", "always_apply", "strict", "seed", "mask_interpolation", "fill_mask",
          "rotate_method", "keypoint_remapping_method"}

# Values for arguments without a default, so a dropped transform runs at once.
STARTING = {
    "CenterCrop": {"height": 512, "width": 512, "pad_if_needed": True},
    "RandomCrop": {"height": 512, "width": 512, "pad_if_needed": True},
    "RandomResizedCrop": {"size": [640, 640]},
    "RandomSizedCrop": {"min_max_height": [256, 512], "size": [640, 640]},
    "Resize": {"height": 640, "width": 640},
    "GridElasticDeform": {"num_grid_xy": [4, 4], "magnitude": 10},
    "Crop": {"pad_if_needed": True},
    "CropAndPad": {"percent": [-0.2, 0.0]},
    "LongestMaxSize": {"max_size": 640},
    "SmallestMaxSize": {"max_size": 640},
}

# Names for OpenCV flags shown in lists.
FLAG_NAMES = {
    "interpolation": {0: "nearest", 1: "linear", 2: "cubic", 3: "area", 4: "lanczos4"},
    "border_mode": {0: "constant (black)", 1: "replicate edge", 2: "reflect", 3: "wrap",
                    4: "reflect 101"},
}

# Shown with the transform (and in its tooltip).
NOTES = {
    "PiecewiseAffine": "Very slow: about 10 seconds per copy at image size 640. "
                       "ElasticTransform looks similar and is fast.",
}

SPATIAL, PIXEL = "Position and shape (masks move too)", "Colour, light and quality"
GROUPS = [SPATIAL, PIXEL]


@dataclass(frozen=True)
class Arg:
    name: str
    default: object              # JSON form (tuples as lists)
    kind: str                    # "bool", "choice", "int", "float", "range", "intrange", "value"
    choices: tuple = ()          # for "choice": the allowed values
    lo: float = None             # bounds the library states (Ge/Le), if any
    hi: float = None
    help: str = ""


@dataclass(frozen=True)
class Transform:
    name: str
    group: str
    summary: str                 # first sentence of the docstring
    doc: str                     # description paragraph
    args: tuple
    note: str = ""               # a warning (slow, …), from NOTES

    def arg(self, name):
        return next((a for a in self.args if a.name == name), None)


def _json(value):
    """Tuples as lists, recursively (what JSON and QSettings keep)."""
    if isinstance(value, (tuple, list)):
        return [_json(v) for v in value]
    return value


def _python(value):
    """Lists back to tuples: Albumentations wants ranges as tuples."""
    if isinstance(value, list):
        return tuple(_python(v) for v in value)
    if isinstance(value, dict):
        return {k: _python(v) for k, v in value.items()}
    return value


def _doc_parts(cls):
    """(summary, description, {argument: help}) from the docstring."""
    import inspect
    doc = inspect.cleandoc(cls.__doc__ or "")
    sections = doc.split("\n\n")
    description = sections[0].replace("\n", " ").strip() if sections else ""
    summary = description.split(". ")[0].rstrip(".") + "." if description else ""
    helps, current = {}, None
    in_args = False
    for line in doc.splitlines():
        stripped = line.strip()
        if stripped in ("Args:", "Arguments:", "Parameters:"):
            in_args = True
            continue
        if in_args:
            if stripped.endswith(":") and not line.startswith(" ") and stripped[:-1].isalpha():
                break                                    # the next section (Targets:, …)
            head = stripped.split(" ", 1)[0]
            if line.startswith("    ") and not line.startswith("        ") and \
                    (stripped.startswith(head + " (") or stripped.startswith(head + ":")):
                current = head
                text = stripped.split("):", 1)[-1] if "):" in stripped else stripped.split(":", 1)[-1]
                helps[current] = text.strip()
            elif current and stripped:
                helps[current] += " " + stripped
            elif not stripped:
                current = None
    return summary, description, helps


def _arg_kind(name, default, annotation):
    import typing
    literal = []
    plain = set()

    def walk(t):
        origin = typing.get_origin(t)
        if origin is typing.Annotated:
            walk(typing.get_args(t)[0])
        elif origin is typing.Union or str(origin) == "<class 'types.UnionType'>":
            for sub in typing.get_args(t):
                walk(sub)
        elif origin is typing.Literal:
            literal.extend(typing.get_args(t))
        else:
            plain.add(origin or t)
    import types
    if isinstance(annotation, types.UnionType):
        for sub in typing.get_args(annotation):
            walk(sub)
    else:
        walk(annotation)

    if isinstance(default, bool) or (plain == {bool} and not literal):
        return "bool", ()
    if literal and not (plain - {type(None)}):
        optional = type(None) in plain or default is None
        return "choice", tuple(literal) + ((None,) if optional and None not in literal else ())
    if isinstance(default, (tuple, list)) and len(default) == 2 and \
            all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in default):
        whole = all(isinstance(v, int) for v in default) and float not in plain
        return ("intrange" if whole else "range"), ()
    if isinstance(default, (int, float)) and not isinstance(default, bool) and \
            plain <= {int, float, tuple, type(None)} and not literal:
        return ("int" if isinstance(default, int) and float not in plain else "float"), ()
    return "value", ()


def _transform(name):
    import inspect

    import albumentations as A
    from albumentations.core.transforms_interface import (
        BasicTransform, DualTransform, ImageOnlyTransform)
    cls = getattr(A, name, None)
    if not (inspect.isclass(cls) and issubclass(cls, BasicTransform)) or name in EXCLUDED:
        return None
    targets = {str(t).rsplit(".", 1)[-1] for t in (getattr(cls, "_targets", None) or ())}
    if "IMAGE" not in targets:
        return None
    if issubclass(cls, DualTransform):
        if "MASK" not in targets:
            return None
        group = SPATIAL
    elif issubclass(cls, ImageOnlyTransform):
        group = PIXEL
    else:
        return None
    summary, description, helps = _doc_parts(cls)
    fields = getattr(getattr(cls, "InitSchema", None), "model_fields", {})
    args = []
    for pname, param in inspect.signature(cls.__init__).parameters.items():
        if pname in HIDDEN or pname == "self" or param.kind in (param.VAR_POSITIONAL,
                                                                 param.VAR_KEYWORD):
            continue
        default = STARTING.get(name, {}).get(pname, param.default)
        if default is inspect.Parameter.empty:
            return None                        # needs a value we cannot guess
        field_info = fields.get(pname)
        annotation = field_info.annotation if field_info is not None else type(default)
        kind, choices = _arg_kind(pname, default, annotation)
        lo = hi = None
        for meta in getattr(field_info, "metadata", ()) or ():
            lo = getattr(meta, "ge", getattr(meta, "gt", lo))
            hi = getattr(meta, "le", getattr(meta, "lt", hi))
        args.append(Arg(pname, _json(default), kind, choices, lo, hi, helps.get(pname, "")))
    return Transform(name, group, summary, description, tuple(args), NOTES.get(name, ""))


_CATALOGUE = None


def catalogue():
    """{name: Transform} of every transform offered, sorted by name."""
    global _CATALOGUE
    if _CATALOGUE is None:
        import albumentations as A
        found = {}
        for name in sorted(dir(A)):
            try:
                t = _transform(name)
            except Exception:                    # one odd class must not hide the rest
                logger.exception("Albumentations transform %s could not be read", name)
                continue
            if t is not None:
                found[name] = t
        _CATALOGUE = found
        logger.info("Albumentations %s: %d transforms offered", A.__version__, len(found))
    return _CATALOGUE


DEFAULT_COPIES = 0           # off until the user asks for copies
DEFAULT_STEPS = [
    {"op": "HorizontalFlip", "p": 0.5},
    {"op": "VerticalFlip", "p": 0.5},
    {"op": "Rotate", "p": 0.5, "params": {"limit": [-30, 30]}},
    {"op": "RandomBrightnessContrast", "p": 0.5},
    {"op": "GaussianBlur", "p": 0.2, "params": {"blur_limit": [3, 5]}},
]


def new_step(name):
    """A step of transform `name`: chance 0.5, the library's defaults (plus
    a starting value for any argument that has no default)."""
    if name not in catalogue():
        raise KeyError(name)
    return {"op": name, "p": 0.5, "params": dict(STARTING.get(name, {}))}


def clean_steps(steps):
    """`steps` as a valid list: unknown transforms and arguments dropped,
    chances inside 0–1, values in JSON form. Remembered settings go through
    here, so an old or edited value never breaks the window. Whether the
    values make sense together is step_error()'s job."""
    if isinstance(steps, str):
        try:
            steps = json.loads(steps)
        except ValueError:
            logger.warning("Augmentation steps are not valid JSON; using the defaults")
            return clean_steps(DEFAULT_STEPS)
    known = catalogue() if available() is None else {}
    cleaned = []
    for step in steps if isinstance(steps, list) else []:
        if not isinstance(step, dict) or step.get("op") not in known:
            logger.warning("Augmentation step %r ignored (unknown)", step)
            continue
        transform = known[step["op"]]
        try:
            p = min(1.0, max(0.0, float(step.get("p", 0.5))))
        except (TypeError, ValueError):
            p = 0.5
        given = step.get("params") if isinstance(step.get("params"), dict) else {}
        params = {k: _json(v) for k, v in given.items() if transform.arg(k) is not None}
        cleaned.append({"op": transform.name, "p": round(p, 3), "params": params})
    return cleaned


def changed_params(step):
    """The step's arguments that differ from the library's defaults."""
    transform = catalogue()[step["op"]]
    return {k: v for k, v in step.get("params", {}).items()
            if transform.arg(k) is not None and _json(v) != transform.arg(k).default}


def _value_text(value):
    if isinstance(value, list):
        return "(" + ", ".join(_value_text(v) for v in value) + ")"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def describe(steps):
    """'HorizontalFlip 50% → Rotate 50% (limit (-30, 30))' for logs and the monitor."""
    parts = []
    for step in clean_steps(steps):
        values = ", ".join(f"{k} {_value_text(v)}" for k, v in changed_params(step).items())
        parts.append(f"{step['op']} {step['p']:.0%}" + (f" ({values})" if values else ""))
    return " → ".join(parts) or "no steps"


def available() -> str | None:
    """None when Albumentations can be used, else why not (for a message)."""
    try:
        import albumentations  # noqa: F401
    except Exception as exc:                 # ImportError, or a broken install
        return f"Albumentations is not installed ({exc})."
    return None


def make_transform(step):
    """The Albumentations transform of one step (raises on bad values)."""
    import albumentations as A
    params = {k: _python(v) for k, v in step.get("params", {}).items()}
    cls = getattr(A, step["op"])
    import inspect
    names = inspect.signature(cls.__init__).parameters
    # Masks are object numbers: never blended, padded with "no object".
    if "mask_interpolation" in names:
        params["mask_interpolation"] = cv2.INTER_NEAREST
    if "fill_mask" in names:
        params["fill_mask"] = 0
    return cls(**params, p=step["p"])


def step_error(step):
    """None when the step's values are accepted, else the library's complaint."""
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            make_transform(step)
    except Exception as exc:                 # pydantic ValidationError, TypeError, ValueError
        text = str(exc)
        if "validation error" in text:       # pydantic: keep the useful lines
            lines = [ln.strip() for ln in text.splitlines()[1:]
                     if ln.strip() and not ln.strip().startswith("For further")]
            text = "; ".join(lines)
        return text
    return None


def build_pipeline(steps, seed=None):
    """The steps as one Albumentations pipeline, applied in their order."""
    import albumentations as A
    return A.Compose([make_transform(step) for step in clean_steps(steps)], seed=seed)


# --------------------------------------------------------- one image
def _layers(polygons, height, width):
    """Polygons (pixel coordinates) drawn as uint16 label maps, object i
    as value i + 1. Objects whose boxes overlap go to different maps, so an
    object drawn later never hides part of an earlier one."""
    layers, boxes = [], []
    for index, points in enumerate(polygons):
        pts = np.round(points).astype(np.int32)
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        box = (x0, y0, x1, y1)
        for layer, taken in zip(layers, boxes):
            if not any(x0 <= b[2] and b[0] <= x1 and y0 <= b[3] and b[1] <= y1 for b in taken):
                break
        else:
            layer, taken = np.zeros((height, width), np.uint16), []
            layers.append(layer)
            boxes.append(taken)
        cv2.fillPoly(layer, [pts], index + 1)
        taken.append(box)
    return layers


def _trace(layers, count, min_area=4.0, epsilon=1.0):
    """[(object index, polygon in pixels)] traced from the label maps. An
    object split in two (by a crop or the image edge) gives two polygons."""
    from scipy.ndimage import find_objects
    found = []
    for layer in layers:
        for value, where in enumerate(find_objects(layer, max_label=count), start=1):
            if where is None:
                continue
            piece = (layer[where] == value).astype(np.uint8)
            contours, _ = cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour) < min_area:
                    continue
                contour = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
                if len(contour) < 3:
                    continue
                offset = np.array([where[1].start, where[0].start])
                found.append((value - 1, (contour + offset).astype(np.float32)))
    found.sort(key=lambda item: item[0])
    return found


def fit(image, max_side):
    """`image` shrunk so its longest side is at most `max_side` (never enlarged)."""
    h, w = image.shape[:2]
    scale = max_side / max(h, w) if max_side else 1.0
    if scale >= 1.0:
        return image
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA)


def augment_image(image, objects, pipeline):
    """One augmented copy.

    image: H×W×3 uint8 (RGB); objects: [(class id, polygon N×2 in pixels)].
    Returns (new image, [(class id, polygon N×2 normalised to 0–1)]).
    """
    h, w = image.shape[:2]
    objects = [(c, np.asarray(pts, np.float32).reshape(-1, 2)) for c, pts in objects
               if len(pts) >= 3]
    layers = _layers([pts for _c, pts in objects], h, w)
    result = pipeline(image=image, masks=layers) if layers else pipeline(image=image)
    out = result["image"]
    oh, ow = out.shape[:2]
    labels = []
    if layers:
        for index, pts in _trace(list(result["masks"]), len(objects)):
            norm = np.clip(pts / np.array([ow, oh], np.float32), 0.0, 1.0)
            labels.append((objects[index][0], norm))
    return out, labels


# ---------------------------------------------------- YOLO files in/out
def read_labels(path):
    """[(class id, polygon N×2 normalised)] from a YOLO segmentation .txt."""
    objects = []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return objects
    for line in text.splitlines():
        values = line.split()
        if len(values) < 7 or len(values) % 2 == 0:      # class + at least 3 points
            continue
        try:
            cls = int(float(values[0]))
            pts = np.array(values[1:], np.float32).reshape(-1, 2)
        except ValueError:
            continue
        objects.append((cls, pts))
    return objects


def format_labels(labels):
    return "".join(f"{cls} " + " ".join(f"{v:.6f}" for v in pts.flatten()) + "\n"
                   for cls, pts in labels)


def _write_image(path, rgb):
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise OSError(f"could not encode {path.name}")
    data.tofile(str(path))


# ------------------------------------------------------ the whole set
def training_images(project_root):
    """[(image path, label path)] of the annotated images in the training split."""
    root = Path(project_root)
    listing = root / "autosplit_train.txt"
    pairs = []
    for line in listing.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        image = root / line[2:] if line.startswith("./") else Path(line)
        if not image.is_absolute():
            image = root / image
        label = root / "labels" / (image.stem + ".txt")
        if label.is_file() and label.stat().st_size > 0:
            pairs.append((image, label))
    return pairs


def _fingerprint(recipe, pairs):
    h = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode())
    for image, label in pairs:
        for f in (image, label):
            try:
                st = f.stat()
                h.update(f"{f}|{st.st_size}|{st.st_mtime_ns}\n".encode())
            except OSError:
                h.update(f"{f}|missing\n".encode())
    return h.hexdigest()


def make_copies(project_root, copies, steps, imgsz=640, report=print, seed=None):
    """Make `copies` augmented copies of every annotated training image and
    return the data.yaml that trains on the originals plus the copies.

    Reuses the copies made earlier when nothing changed (same recipe, same
    images and labels). `report(text, done, total)` is told the progress.
    Raises ValueError when there is nothing to copy, OSError when writing fails.
    """
    root = Path(project_root)
    out = root / FOLDER
    steps = clean_steps(steps)
    copies = int(copies)
    if not 1 <= copies <= MAX_COPIES:
        raise ValueError(f"copies must be 1–{MAX_COPIES}, not {copies}")
    if not steps:
        raise ValueError("no augmentation steps")
    pairs = training_images(root)
    if not pairs:
        raise ValueError("no annotated images in the training split: export the "
                         "annotations first (File → Export Annotations, YOLO)")

    # Copies are saved no bigger than training will look at them; the steps
    # work at up to twice that, so crops and zooms keep their detail.
    work_side, save_side = 2 * int(imgsz), int(imgsz)
    recipe = {"version": FORMAT_VERSION, "copies": copies, "steps": steps,
              "imgsz": int(imgsz), "seed": seed}
    fingerprint = _fingerprint(recipe, pairs)
    data_yaml = out / "data.yaml"
    recipe_file = out / "recipe.json"
    try:
        previous = json.loads(recipe_file.read_text(encoding="utf-8")).get("fingerprint")
    except (OSError, ValueError, AttributeError):
        previous = None
    if previous == fingerprint and data_yaml.is_file() and (out / "train.txt").is_file():
        count = sum(1 for _ in (out / "train.txt").open(encoding="utf-8"))
        report(f"Reusing the {count} augmented copies made earlier (nothing changed).",
               len(pairs), len(pairs))
        logger.info("Augmented copies reused from %s (%d images)", out, count)
        return data_yaml

    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir()
    pipeline = build_pipeline(steps, seed=seed)
    logger.info("Making %d augmented copies of %d training images in %s: %s",
                copies, len(pairs), out, describe(steps))

    written, skipped = [], []
    for done, (image_path, label_path) in enumerate(pairs, start=1):
        bgr = read_image(image_path)
        if bgr is None:
            skipped.append(image_path.name)
            logger.warning("Augmented copies: cannot read %s; skipped", image_path)
            continue
        rgb = cv2.cvtColor(fit(bgr, work_side), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        objects = [(c, pts * np.array([w, h], np.float32)) for c, pts in read_labels(label_path)]
        for k in range(1, copies + 1):
            new, labels = augment_image(rgb, objects, pipeline)
            name = f"{image_path.stem}_aug{k:02d}"
            _write_image(out / "images" / f"{name}.jpg", fit(new, save_side))
            (out / "labels" / f"{name}.txt").write_text(format_labels(labels), encoding="utf-8")
            written.append(f"./images/{name}.jpg")
        report(f"Augmenting: {done}/{len(pairs)} images", done, len(pairs))

    (out / "train.txt").write_text("".join(f"{w}\n" for w in written), encoding="utf-8")
    try:
        base = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot read the exported data.yaml: {exc}") from exc
    base["path"] = str(root)
    base["train"] = ["autosplit_train.txt", f"{FOLDER}/train.txt"]
    data_yaml.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    recipe_file.write_text(json.dumps({"fingerprint": fingerprint, **recipe}, indent=1),
                           encoding="utf-8")
    message = (f"Made {len(written)} augmented copies of {len(pairs) - len(skipped)} "
               f"training images.")
    if skipped:
        message += f" Could not read {len(skipped)}: {', '.join(skipped[:5])}"
    report(message, len(pairs), len(pairs))
    logger.info(message)
    return data_yaml
