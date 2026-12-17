"""Checks for a SAM model the user brings themselves.

Settings -> Models has a "Custom SAM model" row: the user picks a file
(usually an original SAM, MobileSAM, SAM2/2.1 or SAM3 model they or others
fine-tuned) and `check_custom_model` decides, before anything is saved,
whether the SAM tool can run it:

1. the file is there, is a file, and is big enough to be a model;
2. it holds plain weights only -- read with weights_only=True, so a file
   cannot run code when opened; files that need more (YOLO models, whole
   training checkpoints of other programs) are refused with the reason;
3. its tensor names say what it is: SAM2/2.1, SAM3, an original SAM (ViT-B/
   L/H or MobileSAM, also inside a bigger model such as CellSAM: see
   core.tools.sam1_loader), or something the SAM tool cannot use
   (Cellpose-SAM, unknown);
4. SAM2: an architecture (Hydra config) must fit every weight -- the model
   is really built once, which also tells which size it is.
   Original SAM: built the same way (strict); when the file holds several
   SAMs each is tried on a test picture and the one that works is kept.
   SAM3: its loader is lenient (strict=False, missing weights stay random),
   so the parts the tool needs must be in the file.

Free of PyQt6 imports: it runs on a worker thread.
"""
from dataclasses import dataclass
from pathlib import Path

from services.logger import get_logger

logger = get_logger(__name__)

MIN_SIZE_BYTES = 1_000_000  # the smallest SAM2 (Tiny, half precision) is ~78 MB

# Parts the interactive SAM tool cannot do without.
SAM2_PARTS = ("image_encoder.", "sam_prompt_encoder.", "sam_mask_decoder.")
SAM3_PARTS = ("detector.backbone.", "tracker.sam_prompt_encoder.", "tracker.sam_mask_decoder.")


class CustomModelError(Exception):
    """The file cannot be used; str() is a message for the user."""


@dataclass(frozen=True)
class CustomModelInfo:
    family: str        # "sam1", "sam2" or "sam3"
    kind: str          # what to call it, e.g. "SAM2.1 Small", "SAM3", "SAM ViT-B"
    config: str = ""   # SAM2: the Hydra config it fits; sam1: "prefix:<where it is>"


def _load_weights(path: Path):
    """The file's contents, reading plain tensors only."""
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    except Exception as first:
        message = str(first)
    # Files saved in torch's old (non-zip) format cannot be memory-mapped.
    if "mmap" in message or "zip" in message.lower():
        try:
            return torch.load(str(path), map_location="cpu", weights_only=True)
        except Exception as second:
            message = str(second)

    if "ultralytics" in message:
        raise CustomModelError(
            f"{path.name} is a YOLO model, not a SAM model.\n\n"
            "YOLO models are used in Run Inference (put them in the models "
            "folder's \"yolo\" subfolder, or browse for them there).")
    if "allowed global" in message or "GLOBAL " in message:
        raise CustomModelError(
            f"{path.name} holds more than model weights (saved program objects, "
            "e.g. a whole training checkpoint from another program).\n\n"
            "For safety SegmentME only opens plain weight files. Save just the "
            "weights, e.g.  torch.save(model.state_dict(), \"my_sam.pt\")")
    raise CustomModelError(
        f"{path.name} could not be read as a PyTorch model file.\n\n"
        "It may be damaged or not completely downloaded, or not be a model at all.")


def identify(state) -> str:
    """"sam1", "sam2", "sam3", or raise CustomModelError saying what it is
    instead."""
    from core.tools import sam1_loader

    if not isinstance(state, dict):
        raise CustomModelError("The file holds no model weights.")
    if isinstance(state.get("model"), dict):        # official / training save format
        state = state["model"]
    keys = [k for k in state if isinstance(k, str)]

    def has(prefix):
        return any(k.startswith(prefix) for k in keys)

    if has("detector.") or has("tracker."):
        missing = [p.rstrip(".") for p in SAM3_PARTS if not has(p)]
        if missing:
            raise CustomModelError(
                "This looks like a SAM3 model, but parts the SAM tool needs are "
                f"missing from it: {', '.join(missing)}.\n\n"
                "Use a complete SAM3 image model (like the official sam3.pt).")
        return "sam3"
    if has("image_encoder.trunk.") or has("sam_mask_decoder."):
        missing = [p.rstrip(".") for p in SAM2_PARTS if not has(p)]
        if missing:
            raise CustomModelError(
                "This looks like a SAM2 model, but parts the SAM tool needs are "
                f"missing from it: {', '.join(missing)}.")
        return "sam2"
    try:
        if sam1_loader.layout(state) is not None:
            return "sam1"
    except sam1_loader.Sam1Error as exc:
        raise CustomModelError(str(exc)) from exc
    if has("encoder.") and ("W2" in state or "out.weight" in state):
        raise CustomModelError(
            "This is a Cellpose-SAM model. It cannot be guided by clicks, so the "
            "SAM tool cannot use it; run it on whole images from Run Inference "
            "(SAM → Browse...).")
    if has("downsample.") and has("upsample.") and has("output."):
        raise CustomModelError(
            "This is a Cellpose model (not SAM), so the SAM tool cannot use it.")
    raise CustomModelError(
        "This file is not a SAM model SegmentME knows (original SAM ViT-B/L/H, "
        "MobileSAM, SAM2, SAM2.1 or SAM3): its contents were not recognised.")


def _kind_of_config(config_name) -> str:
    from core.tools import sam_registry

    for spec in sam_registry.SAM_VARIANTS.values():
        if config_name in spec.configs:
            return spec.label
    return "SAM2"


def _check_sam1(path, state, device) -> CustomModelInfo:
    """Build the original SAM in the file (the one that works, if several)."""
    from core.tools import sam1_loader
    from core.tools.sam_registry import PREFIX_TAG

    try:
        found, model = sam1_loader.choose_layout(state, device)
    except sam1_loader.Sam1Error as exc:
        raise CustomModelError(
            f"{path.name} holds an original SAM model, but it cannot be built.\n\n{exc}\n\n"
            "It may have been trained with a changed architecture, or the file "
            "is incomplete.") from exc
    del model
    kind = found.label
    if found.extra:
        kind += " (SAM part only)"     # e.g. CellSAM: its cell finder is left out
        logger.info("%s: using the SAM under %r; %d other tensors (e.g. a cell finder) "
                    "are not used", path.name, found.prefix, found.extra)
    return CustomModelInfo("sam1", kind, PREFIX_TAG + found.prefix)


def check_custom_model(path, device="cpu") -> CustomModelInfo:
    """Can the SAM tool run this file? CustomModelInfo if so, else
    CustomModelError with the reason. May take a few seconds (SAM2 is
    built to find its size)."""
    path = Path(path)
    logger.info("Checking custom SAM model %s", path)
    if not path.exists():
        raise CustomModelError(f"{path} does not exist (moved, renamed, or on a "
                               "drive that is not connected?).")
    if not path.is_file():
        raise CustomModelError(f"{path} is a folder, not a model file.")
    size = path.stat().st_size
    if size < MIN_SIZE_BYTES:
        from services.model_store import format_size
        raise CustomModelError(
            f"{path.name} is only {format_size(size)}, too small to be a SAM model. "
            "Was the download finished?")

    state = _load_weights(path)
    family = identify(state)
    if family != "sam1":
        del state

    if family == "sam3":
        info = CustomModelInfo("sam3", "SAM3")
    elif family == "sam1":
        info = _check_sam1(path, state, device)
        del state
    else:
        from core.tools.sam2_loader import fit_sam2_custom_model
        try:
            model, config = fit_sam2_custom_model(device, path)
        except RuntimeError as exc:
            raise CustomModelError(
                f"{path.name} looks like a SAM2 model, but its layers do not match "
                "any SAM2 or SAM2.1 size (Tiny, Small, Base+, Large).\n\n"
                "It may have been trained with a changed architecture, or the file "
                "is incomplete.") from exc
        del model
        info = CustomModelInfo("sam2", _kind_of_config(config), config)
    logger.info("Custom SAM model %s is usable: %s", path, info)
    return info
