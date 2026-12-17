"""Shared, cross-platform SAM2 model loading.

Two kinds of "paths" live here — do not mix them up:

* The checkpoint is a real file on disk: use pathlib.Path for it.
* Hydra config names are package-relative lookup keys resolved inside the
  installed `sam2` package. They must use '/' on every OS and must stay
  plain strings — wrapping them in Path() yields '\\' on Windows and
  breaks resolution.
"""
from contextlib import contextmanager
from pathlib import Path

import torch
from sam2.build_sam import build_sam2

from core.tools import sam_registry
from services.logger import get_logger

logger = get_logger(__name__)


def _is_config_lookup_error(exc) -> bool:
    """Did Hydra fail to *find/compose* the config (as opposed to the
    checkpoint not fitting the architecture it describes)?"""
    module = type(exc).__module__ or ""
    return (module.startswith(("hydra", "omegaconf"))
            or isinstance(exc, (ImportError, FileNotFoundError)))


def _is_cuda_error(exc) -> bool:
    """Is a CUDA/driver failure anywhere in this exception's chain (Hydra
    wraps the original error in its own InstantiationException)?"""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if "CUDA" in str(exc) or type(exc).__name__ == "AcceleratorError":
            return True
        exc = exc.__cause__ or exc.__context__
    return False


@contextmanager
def _cuda_hidden():
    """Build a CPU model without sam2 touching the graphics card.

    sam2 puts tensors on "cuda" while *building* the model whenever
    torch.cuda.is_available() -- position-encoding warm-up, RoPE tables,
    attention settings -- even for a model meant for the CPU. With a busy or
    broken GPU ("CUDA-capable device(s) is/are busy or unavailable", seen on
    a laptop after the driver got into a bad state) that crashed the CPU
    load too. Briefly affects other threads asking is_available()."""
    original = torch.cuda.is_available
    torch.cuda.is_available = lambda: False
    try:
        yield
    finally:
        torch.cuda.is_available = original


def _follow_pointer(yaml_path: Path) -> Path:
    """sam2's top-level 'sam2_hiera_t.yaml' etc. are symlinks in the repo
    that a wheel/zip stores as one-line text files holding the real path
    ('configs/sam2/sam2_hiera_t.yaml'). Hydra follows them; OmegaConf.load
    would read the path as the config ("Missing key load_state_dict")."""
    for _ in range(3):
        text = yaml_path.read_text(encoding="utf-8").strip()
        if "\n" in text or ":" in text or not text.endswith((".yaml", ".yml")):
            return yaml_path
        target = (yaml_path.parent / text).resolve()
        if not target.is_file():
            return yaml_path
        yaml_path = target
    return yaml_path


def _build_sam2_without_hydra(config_name, checkpoint, device):
    """Build a SAM2 model from the package's YAML without Hydra's compose().

    Fallback for the packaged app: Hydra's config search path relies on
    package resources that PyInstaller does not always expose, but the YAML
    files themselves are bundled with the sam2 package, so read the file
    directly and instantiate it the same way build_sam2 does -- including
    the dynamic-multimask post-processing overrides it applies.
    """
    import sam2
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    yaml_path = Path(sam2.__file__).resolve().parent / config_name
    if not yaml_path.is_file():
        raise FileNotFoundError(f"SAM2 config {config_name} not found at {yaml_path}")

    cfg = OmegaConf.load(_follow_pointer(yaml_path))
    for key, value in (("dynamic_multimask_via_stability", True),
                       ("dynamic_multimask_stability_delta", 0.05),
                       ("dynamic_multimask_stability_thresh", 0.98)):
        OmegaConf.update(cfg, f"model.sam_mask_decoder_extra_args.{key}", value, force_add=True)
    OmegaConf.resolve(cfg)

    model = instantiate(cfg.model, _recursive_=True)
    if checkpoint is None:                       # weights are loaded by the caller
        return model.to(device).eval()
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)["model"]
    missing, unexpected = model.load_state_dict(state)
    if missing or unexpected:
        raise RuntimeError(
            f"{Path(checkpoint).name} does not fit {config_name} "
            f"({len(missing)} missing, {len(unexpected)} unexpected keys)")
    return model.to(device).eval()


def _build_sam2_on(config_name, checkpoint, device):
    """build_sam2, falling back to a direct YAML load when Hydra cannot
    resolve the config name (the usual failure inside a frozen build)."""
    try:
        return build_sam2(config_name, None if checkpoint is None else str(checkpoint),
                          device=str(device))
    except Exception as exc:
        if not _is_config_lookup_error(exc) or _is_cuda_error(exc):
            raise
        logger.info("Hydra could not resolve %r (%s); loading the YAML directly", config_name, exc)
        return _build_sam2_without_hydra(config_name, checkpoint, device)


def _device_of(model):
    """Where the model really ended up (the GPU may have fallen back)."""
    try:
        return next(model.parameters()).device
    except Exception:
        return "?"


def _build_sam2(config_name, checkpoint, device):
    """Build on `device`; a GPU that fails (busy, driver in a bad state)
    falls back to the CPU instead of leaving the tool unusable. CPU models
    are built with CUDA hidden from sam2 (see _cuda_hidden)."""
    device = torch.device(device)
    if device.type == "cuda":
        try:
            return _build_sam2_on(config_name, checkpoint, device)
        except Exception as exc:
            if not _is_cuda_error(exc):
                raise
            logger.warning("SAM2 could not use the graphics card (%s); loading it on the CPU",
                           str(exc).splitlines()[0])
            device = torch.device("cpu")
    with _cuda_hidden():
        return _build_sam2_on(config_name, checkpoint, device)


def load_sam2_model(device, variant=None):
    """Build a SAM2-family model on `device`, working on Linux and Windows.

    `variant` is a sam_registry.SamVariant (any sam2/sam2.1 entry); omitted,
    it falls back to the registry default (SAM2 Tiny).

    Raises FileNotFoundError if the checkpoint is missing, RuntimeError if
    no known config name resolves in the installed sam2 package.
    """
    if variant is None:
        variant = sam_registry.SAM_VARIANTS[sam_registry.DEFAULT_KEY]

    if variant.key == sam_registry.CUSTOM_KEY:
        # The user's own file: its architecture was found when it was chosen
        # (variant.configs); tried first, the others only if it no longer fits.
        return load_sam2_custom_model(device, variant.checkpoint, preferred=variant.configs)

    checkpoint = sam_registry.checkpoint_path(variant)
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"{variant.label} checkpoint not found at {checkpoint}. "
            "Download it (or pick another model) in Settings -> Models."
        )

    last_error = None
    for config_name in variant.configs:
        try:
            model = _build_sam2(config_name, checkpoint, device)
        except Exception as exc:
            last_error = exc
            logger.debug("SAM2 config %r did not resolve: %s", config_name, exc)
            continue
        logger.info("Loaded %s model (config=%s, checkpoint=%s, device=%s)",
                    variant.label, config_name, checkpoint, _device_of(model))
        return model

    raise RuntimeError(
        f"Could not load {variant.label} with any known config name "
        f"{variant.configs}. Check that the 'sam2' package is installed "
        "correctly (pip install git+https://github.com/facebookresearch/sam2.git)."
    ) from last_error


def _config_mismatch(config_name, checkpoint_name):
    """Sort key putting configs that match the checkpoint filename first,
    so e.g. 'my_finetuned_sam2.1_hiera_small.pt' tries the SAM2.1 Small
    config before the seven others."""
    stem = config_name.rsplit("/", 1)[-1].removesuffix(".yaml")  # sam2.1_hiera_b+
    size = stem.rsplit("_", 1)[-1]  # t / s / b+ / l
    size_word = {"t": "tiny", "s": "small", "b+": "base_plus", "l": "large"}[size]
    mismatch = 0
    if ("2.1" in checkpoint_name) != stem.startswith("sam2.1"):
        mismatch += 2
    if size_word not in checkpoint_name and f"_{size}." not in checkpoint_name:
        mismatch += 1
    return mismatch


def read_sam2_state(checkpoint):
    """The weights inside a SAM2-family checkpoint, as a plain state dict.

    Accepts the official save format ({"model": state_dict}, also what
    sam2's own training writes) and a bare state dict, which is how most
    fine-tuning scripts save (torch.save(model.state_dict(), ...)).
    Only plain tensors are read (weights_only): a file cannot run code.
    """
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    if isinstance(state, dict) and isinstance(state.get("model"), dict):
        state = state["model"]
    if not isinstance(state, dict):
        raise RuntimeError(f"{Path(checkpoint).name} holds no model weights.")
    return state


def _candidate_configs(checkpoint_name, preferred=()):
    """Every known SAM2/2.1 config: `preferred` first, then best filename
    matches."""
    candidates = []
    for variant in sam_registry.SAM_VARIANTS.values():
        for config_name in variant.configs:
            if config_name not in candidates:
                candidates.append(config_name)
    # Top-level names ("sam2_hiera_t.yaml") only alias the configs/ ones for
    # old sam2 releases: try them last.
    candidates.sort(key=lambda c: ("/" not in c, _config_mismatch(c, checkpoint_name.lower())))
    first = [c for c in preferred if c in candidates]
    return first + [c for c in candidates if c not in first]


def fit_sam2_custom_model(device, checkpoint_path, preferred=()):
    """Build the SAM2/2.1 architecture a user-supplied checkpoint fits.

    Returns (model, config_name). Custom checkpoints (e.g. fine-tuned
    models) do not say which Hydra config they were trained with, so the
    known configs are tried -- `preferred`, then best filename matches --
    until every weight loads with the right shape and none is left over.

    Raises FileNotFoundError if the file is missing, RuntimeError if no
    known SAM2/2.1 architecture fits the checkpoint.
    """
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SAM2 checkpoint not found at {checkpoint}.")
    state = read_sam2_state(checkpoint)

    last_error = None
    for config_name in _candidate_configs(checkpoint.name, preferred):
        try:
            model = _build_sam2(config_name, None, device)
            missing, unexpected = model.load_state_dict(state, strict=False)
            if missing or unexpected:
                raise RuntimeError(f"{len(missing)} missing, {len(unexpected)} unexpected weights")
        except Exception as exc:        # wrong shapes raise inside load_state_dict
            last_error = exc
            logger.debug("SAM2 config %r did not fit %s: %s",
                         config_name, checkpoint.name, str(exc).splitlines()[0][:300])
            continue
        model.eval()
        logger.info("Loaded custom SAM2 model (config=%s, checkpoint=%s, device=%s)",
                    config_name, checkpoint, _device_of(model))
        return model, config_name

    raise RuntimeError(
        f"{checkpoint.name} does not match any known SAM2/2.1 architecture. "
        "Custom checkpoints must be SAM2 or SAM2.1 models (e.g. fine-tuned "
        "from an official checkpoint)."
    ) from last_error


def load_sam2_custom_model(device, checkpoint_path, preferred=()):
    """Build a SAM2-family model from a user-supplied checkpoint file (see
    fit_sam2_custom_model)."""
    return fit_sam2_custom_model(device, checkpoint_path, preferred)[0]
