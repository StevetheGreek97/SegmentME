"""Where models run: an NVIDIA GPU (CUDA), then an Apple Silicon GPU (MPS),
then the CPU.

One place for the choice, used by Run Inference (core/inference_worker.py),
the sidebar SAM/DEXTR tools (core/managers/tool_manager.py) and the model
loaders. Training and Test Trained Model use services/hardware.py, which
makes the same choice for ultralytics (with labels for the training window).

No Qt here: the inference worker process imports this.
"""
import platform

from services.logger import get_logger

logger = get_logger(__name__)


def best_device() -> str:
    """"cuda", "mps" or "cpu": the fastest device this computer has."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if platform.system() == "Darwin" and _mps_available(torch):
        return "mps"
    return "cpu"


def _mps_available(torch) -> bool:
    try:
        return bool(torch.backends.mps.is_available())
    except Exception:          # very old torch / no Metal: just the CPU
        return False


def usable(device) -> str:
    """`device` ("cuda", "cuda:0", "mps", "cpu" or a torch.device) as a
    string, or "cpu" when this computer cannot use it."""
    import torch
    name = str(device)
    kind = name.split(":")[0]
    if kind == "cuda" and not torch.cuda.is_available():
        return "cpu"
    if kind == "mps" and not _mps_available(torch):
        return "cpu"
    return name


def for_ultralytics(device: str):
    """What ultralytics takes: 0 for the first NVIDIA GPU, else the name."""
    return 0 if str(device).startswith("cuda") else str(device)


def is_gpu_error(exc) -> bool:
    """Is a GPU (CUDA or Apple MPS) failure anywhere in this exception's
    chain? Libraries often wrap the original error in their own."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        text = str(exc)
        if ("CUDA" in text or "MPS" in text or "Metal" in text
                or type(exc).__name__ == "AcceleratorError"):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def load_with_fallback(load, device, what):
    """load(device), or load("cpu") when the GPU fails (busy, a driver in a
    bad state, an operation Apple's GPU lacks): a slow tool beats a broken
    one. Returns (result, device it ended up on)."""
    device = str(device)
    if device == "cpu":
        return load("cpu"), "cpu"
    try:
        return load(device), device
    except Exception as exc:
        if not is_gpu_error(exc):          # e.g. a missing file: same on the CPU
            raise
        logger.warning("%s could not use the graphics card (%s: %s); loading it on the CPU",
                       what, device, str(exc).splitlines()[0] if str(exc) else type(exc).__name__)
        return load("cpu"), "cpu"
