"""Which device models run on (core/device.py): an NVIDIA GPU, then Apple's
GPU (MPS), then the CPU, with a fall back to the CPU when the GPU fails.
CI has no GPU, so torch's checks are faked."""
import pytest
import torch

from core import device


@pytest.fixture
def gpu(monkeypatch):
    """gpu("cuda" | "mps" | None, system="Darwin"): fake this computer."""
    def fake(kind, system="Darwin"):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: kind == "cuda")
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: kind == "mps")
        monkeypatch.setattr(device.platform, "system", lambda: system)
    return fake


@pytest.mark.parametrize("kind, system, expected", [
    ("cuda", "Linux", "cuda"),
    ("cuda", "Windows", "cuda"),
    ("mps", "Darwin", "mps"),          # the Mac's own GPU
    ("mps", "Linux", "cpu"),           # MPS is a Mac thing only
    (None, "Darwin", "cpu"),
    (None, "Linux", "cpu"),
])
def test_best_device(gpu, kind, system, expected):
    gpu(kind, system)
    assert device.best_device() == expected


def test_usable_turns_a_missing_gpu_into_the_cpu(gpu):
    gpu("mps")
    assert device.usable("mps") == "mps"
    assert device.usable(torch.device("mps")) == "mps"
    assert device.usable("cuda") == "cpu"
    assert device.usable("cuda:0") == "cpu"
    assert device.usable("cpu") == "cpu"
    gpu("cuda", "Linux")
    assert device.usable("cuda:0") == "cuda:0"
    assert device.usable("mps") == "cpu"


def test_for_ultralytics():
    assert device.for_ultralytics("cuda") == 0
    assert device.for_ultralytics("cuda:0") == 0
    assert device.for_ultralytics("mps") == "mps"
    assert device.for_ultralytics("cpu") == "cpu"


def test_gpu_errors_are_found_in_wrapped_exceptions():
    for text in ("CUDA error: unknown error", "MPS backend out of memory",
                 "Cannot convert a MPS Tensor to float64 dtype"):
        try:
            try:
                raise RuntimeError(text)
            except RuntimeError as inner:
                raise ValueError("Error instantiating model") from inner
        except ValueError as wrapped:
            assert device.is_gpu_error(wrapped)
    assert not device.is_gpu_error(FileNotFoundError("sam2.pt not found"))
    assert not device.is_gpu_error(None)


def test_load_falls_back_to_the_cpu_when_the_gpu_fails():
    tried = []

    def load(d):
        tried.append(d)
        if d != "cpu":
            raise RuntimeError("MPS backend out of memory")
        return "model"
    assert device.load_with_fallback(load, "mps", "SAM2") == ("model", "cpu")
    assert tried == ["mps", "cpu"]


def test_load_on_a_working_gpu_stays_there():
    assert device.load_with_fallback(lambda d: f"on {d}", "cuda", "x") == ("on cuda", "cuda")
    assert device.load_with_fallback(lambda d: f"on {d}", "cpu", "x") == ("on cpu", "cpu")


def test_other_load_errors_are_not_retried_on_the_cpu():
    tried = []

    def load(d):
        tried.append(d)
        raise FileNotFoundError("checkpoint not found")
    with pytest.raises(FileNotFoundError):
        device.load_with_fallback(load, "mps", "SAM2")
    assert tried == ["mps"]


# ----------------------------------------------------------- the sidebar tools
def _manager(tm):
    class Parent:
        def statusBar(self):
            from PyQt6.QtWidgets import QStatusBar
            return QStatusBar()
    manager = tm.ToolManager(None)
    manager.parent = Parent()
    return manager


def _load(manager, tool, spec):
    assert manager._start_loading(tool, spec)
    manager._loading.thread.join(5)
    manager._timer.stop()
    return manager._loading


@pytest.mark.parametrize("best", ["cuda", "mps", "cpu"])
def test_sam_tool_loads_on_the_best_device(qapp, monkeypatch, best):
    from core.managers import tool_manager as tm
    asked = []
    monkeypatch.setattr(tm.device, "best_device", lambda: best)
    monkeypatch.setattr(tm, "load_predictor", lambda d, spec: asked.append(d) or "predictor")
    loading = _load(_manager(tm), "sam", tm.sam_registry.SAM_VARIANTS["sam2_tiny"])
    assert asked == [best] and loading.model == "predictor"


def test_sam_tool_falls_back_to_the_cpu_when_the_gpu_fails(qapp, monkeypatch):
    from core.managers import tool_manager as tm
    asked = []

    def load(d, spec):
        asked.append(d)
        if d == "mps":
            raise RuntimeError("MPS backend out of memory")
        return "predictor"
    monkeypatch.setattr(tm.device, "best_device", lambda: "mps")
    monkeypatch.setattr(tm, "load_predictor", load)
    loading = _load(_manager(tm), "sam", tm.sam_registry.SAM_VARIANTS["sam2_tiny"])
    assert asked == ["mps", "cpu"]
    assert loading.model == "predictor" and loading.error is None


@pytest.mark.parametrize("best, expected", [("cuda", "cuda"), ("mps", "cpu"), ("cpu", "cpu")])
def test_sam3_uses_nvidia_but_not_apple_gpus(qapp, monkeypatch, best, expected):
    from core.managers import tool_manager as tm
    asked = []
    monkeypatch.setattr(tm.device, "best_device", lambda: best)
    monkeypatch.setattr(tm.sam3_loader, "load_sam3_predictor",
                        lambda d, checkpoint=None: asked.append(str(d)) or "predictor")
    _load(_manager(tm), "sam", tm.sam_registry.SAM_VARIANTS["sam3"])
    assert asked == [expected]


def test_dextr_tool_loads_on_the_best_device(qapp, monkeypatch):
    pytest.importorskip("DEXTR")
    from core.managers import tool_manager as tm
    from core.tools import dextr_mask
    asked = []
    monkeypatch.setattr(tm.device, "best_device", lambda: "mps")
    monkeypatch.setattr(dextr_mask, "load_dextr_model", lambda d: asked.append(d) or "model")
    _load(_manager(tm), "dextr", None)
    assert asked == ["mps"]


def test_dextr_inputs_go_where_the_model_is(qapp):
    pytest.importorskip("DEXTR")
    from core.tools.dextr_mask import DEXTRMasker
    model = torch.nn.Linear(2, 2)          # any model: its parameters say where it is
    tool = DEXTRMasker(object(), device="cuda", model=model)
    assert tool.device.type == "cpu"


# ----------------------------------------------------------- Run Inference
def test_yolo_inference_runs_on_the_best_device_and_falls_back(tmp_path, monkeypatch):
    import ultralytics
    from PIL import Image
    from core import inference_worker as iw

    image = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(image)
    devices_used, emitted = [], []

    class Result:
        masks = None
        boxes = None

    class FakeYOLO:
        names = {}

        def __init__(self, path):
            pass

        def predict(self, path, **kw):
            devices_used.append(kw["device"])
            if kw["device"] == "mps":
                raise RuntimeError("MPS: unsupported operation")
            return [Result()]
    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    monkeypatch.setattr(iw, "_emit", emitted.append)
    monkeypatch.setattr(iw, "_log", lambda *a: None)
    monkeypatch.setattr(device, "best_device", lambda: "mps")
    iw._run_yolo({"image_paths": [str(image), str(image)], "model_path": "m.pt",
                  "conf": 0.25, "dims": [640, 640]})
    assert devices_used == ["mps", "cpu", "cpu"]        # failed once, then the CPU for the rest
    assert [e.get("masks") for e in emitted if "image" in e and "status" not in e] == [[], []]


def test_yolo_inference_uses_nvidia_as_device_0(tmp_path, monkeypatch):
    import ultralytics
    from PIL import Image
    from core import inference_worker as iw

    image = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(image)
    used = []

    class FakeYOLO:
        names = {}

        def __init__(self, path):
            pass

        def predict(self, path, **kw):
            used.append(kw["device"])
            return [type("R", (), {"masks": None, "boxes": None})()]
    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    monkeypatch.setattr(iw, "_emit", lambda *a: None)
    monkeypatch.setattr(iw, "_log", lambda *a: None)
    monkeypatch.setattr(device, "best_device", lambda: "cuda")
    iw._run_yolo({"image_paths": [str(image)], "model_path": "m.pt",
                  "conf": 0.25, "dims": [640, 640]})
    assert used == [0]
