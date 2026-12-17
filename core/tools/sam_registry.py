"""Registry of the SAM model variants the unified SAM tool can run.

One sidebar button ("SAM") serves every variant; which one it loads is a
user preference persisted with QSettings and edited via
Settings -> Models in the menu bar.

The variants themselves are the SAM entries of services.model_store, which
also knows where checkpoints live and how to download them. A variant is
only usable once its checkpoint is installed -- `is_available` checks that,
and ToolManager offers to download a missing one when the tool is enabled.

Besides the published variants the user can bring their own SAM model
(an original SAM / MobileSAM, SAM2/2.1 or SAM3 checkpoint, usually a
fine-tuned one): "Custom" in Settings -> Models. It is used where it lies on
disk (nothing is copied), checked when chosen (core.tools.sam_custom), and
remembered in QSettings as its path, family and -- for SAM2 -- the
architecture (Hydra config) it was found to fit, for an original SAM the
place in the file its weights are at ("prefix:<prefix>").
"""
from pathlib import Path

from services import model_store
from services.model_store import ModelSpec as SamVariant  # noqa: F401  (kept for callers)

_SETTINGS_KEY = "sam/model"
_SETTINGS_ORG = "SegmentME"
_LEGACY_SETTINGS_ORG = "AquaVision"  # the app's name before the rename

SAM_VARIANTS = {
    key: spec for key, spec in model_store.MODELS.items()
    if spec.family in ("sam2", "sam3")
}

DEFAULT_KEY = "sam2_tiny"
CUSTOM_KEY = "custom"
CUSTOM_FAMILIES = ("sam1", "sam2", "sam3")    # sam1: original SAM ViT-B/L/H or MobileSAM
PREFIX_TAG = "prefix:"                         # custom_config of a sam1: where its weights are

_CUSTOM_PATH = "sam/custom_path"
_CUSTOM_FAMILY = "sam/custom_family"
_CUSTOM_CONFIG = "sam/custom_config"
_CUSTOM_KIND = "sam/custom_kind"


def _settings():
    from PyQt6.QtCore import QSettings  # lazy: keeps worker subprocesses free of PyQt6

    return QSettings(_SETTINGS_ORG, _SETTINGS_ORG)


def custom_variant():
    """The user's own SAM model as a ModelSpec, or None when none is set.

    `checkpoint` is the file's absolute path (model_store looks absolute
    paths up as they are), `configs` the SAM2 architecture it fits.
    """
    settings = _settings()
    path = settings.value(_CUSTOM_PATH) or ""
    family = settings.value(_CUSTOM_FAMILY) or ""
    if not path or family not in CUSTOM_FAMILIES:
        return None
    path = Path(path)
    config = settings.value(_CUSTOM_CONFIG) or ""
    kind = settings.value(_CUSTOM_KIND) or family.upper()
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    return model_store.ModelSpec(
        key=CUSTOM_KEY, label=f"Custom: {path.name}", family=family,
        checkpoint=str(path), size_bytes=size, configs=(config,) if config else (),
        description=f"Your own {kind} model, used from where it is:\n{path}",
    )


def custom_kind() -> str:
    """What the custom model was recognised as, e.g. "SAM2.1 Small"."""
    return _settings().value(_CUSTOM_KIND) or ""


def set_custom_model(path, family, config="", kind=""):
    """Remember the user's own SAM model (after core.tools.sam_custom checked it)."""
    if family not in CUSTOM_FAMILIES:
        raise ValueError(f"Unknown SAM family {family!r}")
    settings = _settings()
    settings.setValue(_CUSTOM_PATH, str(Path(path).resolve()))
    settings.setValue(_CUSTOM_FAMILY, family)
    settings.setValue(_CUSTOM_CONFIG, config or "")
    settings.setValue(_CUSTOM_KIND, kind or family.upper())


def custom_prefix(spec):
    """Where an original SAM's weights are in its file ("" at the top,
    "model." etc.), or None when not known (then the loader looks)."""
    for config in getattr(spec, "configs", ()) or ():
        if config.startswith(PREFIX_TAG):
            return config[len(PREFIX_TAG):]
    return None


def clear_custom_model():
    """Forget the custom model (the file itself is left alone)."""
    settings = _settings()
    for key in (_CUSTOM_PATH, _CUSTOM_FAMILY, _CUSTOM_CONFIG, _CUSTOM_KIND):
        settings.remove(key)


def is_known_key(key) -> bool:
    return key in SAM_VARIANTS or (key == CUSTOM_KEY and custom_variant() is not None)


def checkpoint_path(variant):
    """Where the variant's checkpoint is (or would be once downloaded)."""
    return model_store.checkpoint_path(variant)


def is_available(variant) -> bool:
    """True if the variant's checkpoint file is installed."""
    return model_store.is_available(variant)


def get_selected_key() -> str:
    """The persisted user choice, or the default if nothing valid is saved.

    The chosen checkpoint may not be installed yet: the SAM tool offers to
    download it when enabled, so a user who picked SAM2 Large keeps that
    choice instead of being silently bounced back to Tiny.
    """
    from PyQt6.QtCore import QSettings  # lazy: keeps worker subprocesses free of PyQt6

    key = _settings().value(_SETTINGS_KEY)
    if key is None:
        # Preference saved while the app was still called AquaVision.
        key = QSettings(_LEGACY_SETTINGS_ORG, _LEGACY_SETTINGS_ORG).value(_SETTINGS_KEY, DEFAULT_KEY)
    return key if is_known_key(key) else DEFAULT_KEY


def set_selected_key(key: str):
    if not is_known_key(key):
        raise ValueError(f"Unknown SAM variant {key!r}")
    _settings().setValue(_SETTINGS_KEY, key)


def get_selected_variant():
    key = get_selected_key()
    if key == CUSTOM_KEY:
        return custom_variant()
    return SAM_VARIANTS[key]
