"""Original SAM (version 1) models the user brings: ViT-B/L/H and MobileSAM.

Most custom SAMs are fine-tunes of the original SAM (MedSAM, micro-sam,
SAM-Med2D, the SAM inside CellSAM, ...). Their files hold weights only, so
the architecture is recognised from the tensors and built with the SAM code
that ships inside ultralytics (already part of the app; its SAM 1 classes
keep Meta's names, so Meta's weights load as they are):

* prefix: the SAM may sit under a prefix ("model.", "module.", "sam.", ...)
  next to other parts of a bigger model (e.g. CellSAM's cell finder); the
  SAM parts are taken out and the rest is left alone;
* size: ViT-B/L/H from the width of the patch embedding (768/1024/1280),
  MobileSAM from its TinyViT layers;
* every weight must fit (strict load), so a changed architecture is refused
  instead of running half-random;
* several SAMs in one file (CellSAM's general model keeps two copies, one of
  which does not work by itself): each is tried on a test picture -- a disc
  and the box around it -- and the one that outlines it best is kept.

`Sam1Predictor` gives the model the same set_image()/predict() interface as
SAM2's image predictor (it is Meta's SamPredictor API), so the SAM tool, its
windowing and F (find all) use it unchanged. No PyQt imports.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from services.logger import get_logger

logger = get_logger(__name__)

PARTS = ("image_encoder.", "prompt_encoder.", "mask_decoder.")
# Prefixes tried first, in this order (then any other found in the file).
USUAL_PREFIXES = ("", "module.", "model.", "sam.", "sam_model.", "module.model.")
VIT_SIZES = {768: "vit_b", 1024: "vit_l", 1280: "vit_h"}
ARCH_NAMES = {"vit_b": "SAM ViT-B", "vit_l": "SAM ViT-L", "vit_h": "SAM ViT-H",
              "mobile": "MobileSAM"}
IMAGE_SIZE = 1024             # SAM 1 looks at images resized to 1024 px (longest side)


class Sam1Error(Exception):
    """The weights are not a SAM 1 this app can build; str() says why."""


@dataclass(frozen=True)
class Sam1Layout:
    prefix: str     # where the SAM parts sit in the file ("" at the top)
    arch: str       # "vit_b", "vit_l", "vit_h" or "mobile"
    extra: int      # tensors in the file that are not part of the SAM (left out)

    @property
    def label(self) -> str:
        return ARCH_NAMES[self.arch]


def unwrap(state):
    """The state dict inside common save formats ({"model": …},
    {"state_dict": …})."""
    for key in ("model", "state_dict"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
    return state


def find_prefixes(keys):
    """Every prefix under which all three SAM 1 parts are (most usual first)."""
    keys = [k for k in keys if isinstance(k, str)]
    found = set()
    for key in keys:
        index = key.find(PARTS[0])
        if index >= 0 and (index == 0 or key[index - 1] == "."):
            found.add(key[:index])
    complete = [p for p in found
                if all(any(k.startswith(p + part) for k in keys) for part in PARTS[1:])]
    usual = [p for p in USUAL_PREFIXES if p in complete]
    return usual + sorted((p for p in complete if p not in usual),
                          key=lambda p: (p.count("."), p))


def layout(state, prefix=None) -> Sam1Layout | None:
    """Where the SAM 1 is in these weights (under `prefix`, else the most
    usual place) and which size it is; None when there is no SAM 1 in them.
    Sam1Error when there is one of a kind this app cannot build."""
    state = unwrap(state)
    if not isinstance(state, dict):
        return None
    if prefix is None:
        prefixes = find_prefixes(state)
        if not prefixes:
            return None
        prefix = prefixes[0]
    sam_keys = [k for k in state if isinstance(k, str) and k.startswith(prefix)
                and k[len(prefix):].startswith(PARTS)]
    if not sam_keys:
        return None
    patch = state.get(prefix + "image_encoder.patch_embed.proj.weight")
    if any(k.startswith(prefix + "image_encoder.trunk.") for k in sam_keys):
        return None                                    # a SAM2 image encoder
    if patch is not None and getattr(patch, "ndim", 0) == 4 and tuple(patch.shape[1:]) == (3, 16, 16):
        arch = VIT_SIZES.get(int(patch.shape[0]))
        if arch is None:
            raise Sam1Error(
                f"This is an original SAM model, but of a size this app does not know "
                f"(image encoder width {int(patch.shape[0])}; known: 768 = ViT-B, "
                "1024 = ViT-L, 1280 = ViT-H).")
    elif any(k.startswith(prefix + "image_encoder.layers.") for k in sam_keys):
        arch = "mobile"
    else:
        raise Sam1Error(
            "This looks like an original SAM model, but its image encoder is not one "
            "this app knows (ViT-B/L/H or MobileSAM's TinyViT).")
    return Sam1Layout(prefix, arch, extra=len(state) - len(sam_keys))


def test_picture():
    """A grey disc on a dark background, the box around it, and its mask:
    any working SAM outlines the disc from the box."""
    import cv2
    image = np.full((400, 400, 3), 30, np.uint8)
    cv2.circle(image, (200, 200), 70, (215, 205, 190), -1)
    truth = np.zeros((400, 400), bool)
    truth[cv2.circle(np.zeros((400, 400), np.uint8), (200, 200), 70, 1, -1) > 0] = True
    return image, np.array([125, 125, 275, 275], np.float32), truth


def self_test(model) -> float:
    """How well the model outlines the test disc from its box (IoU, 0..1)."""
    image, box, truth = test_picture()
    predictor = Sam1Predictor(model)
    predictor.set_image(image)
    masks, _scores, _low = predictor.predict(box=box, multimask_output=False)
    mask = masks[0]
    union = np.logical_or(mask, truth).sum()
    return float(np.logical_and(mask, truth).sum() / union) if union else 0.0


def choose_layout(state, device="cpu", report=None):
    """(layout, model) of the SAM 1 to use. A file can hold several (CellSAM
    keeps two copies, only one of which works by itself): then each is built
    and tried on a test picture and the best one is kept. None, None when
    there is no SAM 1. Sam1Error when none can be built."""
    prefixes = find_prefixes(unwrap(state)) if isinstance(unwrap(state), dict) else []
    if not prefixes:
        return None, None
    if len(prefixes) == 1:
        found = layout(state, prefixes[0])
        return found, build(found.arch, sam_weights(state, found.prefix), device)
    best, errors = None, []
    for prefix in prefixes:
        try:
            found = layout(state, prefix)
            model = build(found.arch, sam_weights(state, prefix), device)
        except Sam1Error as exc:
            errors.append(str(exc))
            continue
        if report:
            report(f"Trying the SAM under {prefix!r}...")
        score = self_test(model)
        logger.info("SAM copy under %r (%s) outlines the test disc with IoU %.2f",
                    prefix, found.label, score)
        if best is None or score > best[0]:
            best = (score, found, model)
    if best is None:
        raise Sam1Error(errors[0] if errors else "No SAM in the file could be built.")
    return best[1], best[2]


def sam_weights(state, prefix):
    """The SAM 1 tensors with the prefix taken off."""
    state = unwrap(state)
    return {k[len(prefix):]: v for k, v in state.items()
            if isinstance(k, str) and k.startswith(prefix) and k[len(prefix):].startswith(PARTS)}


def build(arch, weights, device="cpu"):
    """The SAM 1 model of `arch` holding `weights` (every one must fit)."""
    import torch
    from ultralytics.models.sam.build import (build_mobile_sam, build_sam_vit_b,
                                              build_sam_vit_h, build_sam_vit_l)

    builder = {"vit_b": build_sam_vit_b, "vit_l": build_sam_vit_l, "vit_h": build_sam_vit_h,
               "mobile": build_mobile_sam}[arch]
    model = builder(None)
    weights = {k: v.float() if torch.is_floating_point(v) else v for k, v in weights.items()}
    try:
        missing, unexpected = model.load_state_dict(weights, strict=False)
    except RuntimeError as exc:                        # a tensor of the wrong shape
        raise Sam1Error(f"Its layers do not match {ARCH_NAMES[arch]}: "
                        f"{str(exc).splitlines()[-1].strip()}") from exc
    # MobileSAM's classification head (TinyViT's ImageNet layers) is not used for masks.
    missing = [k for k in missing if not k.startswith(("image_encoder.head.",
                                                       "image_encoder.norm_head."))]
    if missing or unexpected:
        raise Sam1Error(
            f"Its layers do not match {ARCH_NAMES[arch]} ({len(missing)} missing, "
            f"{len(unexpected)} unexpected), e.g. {(missing or unexpected)[0]}.")
    return model.to(device).eval()


def read_weights(path):
    """The file's tensors, reading plain weights only (no code can run)."""
    import torch
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError:                               # old non-zip file: cannot be mmapped
        return torch.load(str(path), map_location="cpu", weights_only=True)


def load_sam1_model(path, device="cpu", prefix=None):
    """(model, layout) for the SAM 1 in the file at `path`: under `prefix`
    (as found when the file was chosen), else where choose_layout finds it."""
    start = time.perf_counter()
    state = read_weights(path)
    if prefix is not None:
        found = layout(state, prefix)
        if found is None:
            raise Sam1Error(f"{Path(path).name} has no SAM under {prefix!r} any more. "
                            "Choose it again in Settings -> Models.")
        model = build(found.arch, sam_weights(state, prefix), device)
    else:
        found, model = choose_layout(state, device)
        if found is None:
            raise Sam1Error(f"{Path(path).name} holds no original SAM model.")
    logger.info("Loaded %s from %s (prefix %r, %d other tensors left out) in %.1f s",
                found.label, path, found.prefix, found.extra, time.perf_counter() - start)
    return model, found


def load_sam1_predictor(device, path, prefix=None):
    """The SAM tool's predictor for a SAM 1 file (seconds; no Qt objects, so
    it can run on a worker thread)."""
    import torch
    device = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    if not Path(path).is_file():
        raise FileNotFoundError(f"Your custom SAM model is no longer at {path}. "
                                "Choose it again in Settings -> Models.")
    model, _found = load_sam1_model(path, device, prefix)
    return Sam1Predictor(model)


class Sam1Predictor:
    """Meta's SamPredictor interface for an ultralytics SAMModel: set_image()
    once per image, then predict() for each set of prompts."""

    def __init__(self, model):
        self.model = model
        self.features = None
        self.original_size = None      # (H, W) of the image given to set_image
        self.input_size = None         # (h, w) after resizing, before padding

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _scale(self):
        h, w = self.original_size
        scale = IMAGE_SIZE / max(h, w)
        return scale, (int(h * scale + 0.5), int(w * scale + 0.5))

    def set_image(self, image):
        """`image`: H×W×3 uint8 RGB."""
        import cv2
        import torch

        image = np.asarray(image)
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        image = image[..., :3]
        self.original_size = image.shape[:2]
        _scale, (h, w) = self._scale()
        resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        x = torch.as_tensor(np.ascontiguousarray(resized), device=self.device)
        x = x.permute(2, 0, 1).float()
        x = (x - self.model.pixel_mean) / self.model.pixel_std
        x = torch.nn.functional.pad(x, (0, IMAGE_SIZE - w, 0, IMAGE_SIZE - h))
        with torch.no_grad():
            self.features = self.model.image_encoder(x[None])
        self.input_size = (h, w)

    def predict(self, point_coords=None, point_labels=None, box=None, mask_input=None,
                multimask_output=True, return_logits=False):
        """(masks C×H×W, scores C, low-resolution logits C×256×256), numpy, for
        prompts in the coordinates of the image given to set_image."""
        import torch
        import torch.nn.functional as F

        if self.features is None:
            raise RuntimeError("set_image() must be called before predict().")
        scale_h = self.input_size[0] / self.original_size[0]
        scale_w = self.input_size[1] / self.original_size[1]
        factor = np.array([scale_w, scale_h], np.float32)
        device = self.device
        points = None
        if point_coords is not None and len(point_coords):
            coords = torch.as_tensor(np.asarray(point_coords, np.float32).reshape(-1, 2) * factor,
                                     device=device)[None]
            labels = torch.as_tensor(np.asarray(point_labels, np.int64).reshape(-1),
                                     device=device)[None]
            points = (coords, labels)
        boxes = None
        if box is not None:
            boxes = torch.as_tensor(np.asarray(box, np.float32).reshape(-1, 2, 2) * factor,
                                    device=device).reshape(-1, 4)[:1]
        masks_in = None
        if mask_input is not None:
            masks_in = torch.as_tensor(np.asarray(mask_input, np.float32), device=device)
            masks_in = masks_in.reshape(1, 1, *masks_in.shape[-2:])

        with torch.no_grad():
            sparse, dense = self.model.prompt_encoder(points=points, boxes=boxes, masks=masks_in)
            low_res, scores = self.model.mask_decoder(
                image_embeddings=self.features, image_pe=self.model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                multimask_output=multimask_output)
            masks = F.interpolate(low_res, (IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
                                  align_corners=False)
            masks = masks[..., :self.input_size[0], :self.input_size[1]]
            masks = F.interpolate(masks, self.original_size, mode="bilinear", align_corners=False)
        masks = masks[0].cpu().numpy()
        if not return_logits:
            masks = masks > self.model.mask_threshold
        return masks, scores[0].cpu().numpy(), low_res[0].cpu().numpy()

    def reset_image(self):
        self.features = None
