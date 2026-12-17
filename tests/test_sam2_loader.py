"""core/tools/sam2_loader.py: SAM must still load when the graphics card is
busy or broken, and the Hydra-less fallback must follow sam2's one-line
pointer configs. Seen on a laptop (v2.4.1): the GPU went "busy or
unavailable", sam2 touched it even for a CPU model, and the fallback then
failed with "Missing key load_state_dict"."""
import pytest

pytest.importorskip("sam2", reason="the loader imports the sam2 package")

import torch  # noqa: E402

from core.tools import sam2_loader  # noqa: E402


def test_pointer_files_are_followed(tmp_path):
    (tmp_path / "configs" / "sam2").mkdir(parents=True)
    real = tmp_path / "configs" / "sam2" / "sam2_hiera_t.yaml"
    real.write_text("model:\n  _target_: x\n")
    pointer = tmp_path / "sam2_hiera_t.yaml"
    pointer.write_text("configs/sam2/sam2_hiera_t.yaml")
    assert sam2_loader._follow_pointer(pointer) == real.resolve()
    assert sam2_loader._follow_pointer(real) == real               # a real config stays


def test_cuda_errors_are_recognised_through_hydra_wrapping():
    try:
        try:
            raise RuntimeError("CUDA error: CUDA-capable device(s) is/are busy or unavailable")
        except RuntimeError as inner:
            raise ValueError("Error in call to target 'PositionEmbeddingSine'") from inner
    except ValueError as wrapped:
        assert sam2_loader._is_cuda_error(wrapped)
    assert not sam2_loader._is_cuda_error(ValueError("Missing key load_state_dict"))


class _FakeModel(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1, device=device))


@pytest.fixture
def broken_gpu(monkeypatch):
    """A GPU that is "available" but fails on use, and a build_sam2 that,
    like the real one, touches CUDA whenever torch says it is available."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    calls = []

    def fake_build(config, ckpt, device="cuda"):
        calls.append(device)
        if torch.cuda.is_available():
            raise RuntimeError("CUDA error: CUDA-capable device(s) is/are busy or unavailable")
        return _FakeModel(device)
    monkeypatch.setattr(sam2_loader, "build_sam2", fake_build)
    return calls


def test_cpu_model_never_touches_the_gpu(broken_gpu):
    model = sam2_loader._build_sam2("configs/sam2/sam2_hiera_t.yaml", "x.pt", "cpu")
    assert model.w.device.type == "cpu"
    assert torch.cuda.is_available()                  # restored afterwards


def test_failing_gpu_falls_back_to_the_cpu(broken_gpu):
    model = sam2_loader._build_sam2("configs/sam2/sam2_hiera_t.yaml", "x.pt", "cuda")
    assert model.w.device.type == "cpu"
    assert broken_gpu == ["cuda", "cpu"]


def test_other_errors_are_not_hidden(monkeypatch):
    def fake_build(config, ckpt, device="cuda"):
        raise RuntimeError("size mismatch for image_encoder")
    monkeypatch.setattr(sam2_loader, "build_sam2", fake_build)
    with pytest.raises(RuntimeError, match="size mismatch"):
        sam2_loader._build_sam2("configs/sam2/sam2_hiera_t.yaml", "x.pt", "cuda")


def _tiny_checkpoint():
    from core.tools import sam_registry
    path = sam_registry.checkpoint_path(sam_registry.SAM_VARIANTS[sam_registry.DEFAULT_KEY])
    if not path.is_file():
        pytest.skip("SAM2 Tiny checkpoint not downloaded")
    return path


def test_fallback_loads_tiny_through_the_pointer_config():
    model = sam2_loader._build_sam2_without_hydra("sam2_hiera_t.yaml", _tiny_checkpoint(), "cpu")
    assert next(model.parameters()).device.type == "cpu"


def test_real_tiny_loads_on_cpu_while_the_gpu_is_broken(monkeypatch):
    checkpoint = _tiny_checkpoint()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)   # CPU torch: any CUDA use fails
    model = sam2_loader.load_sam2_model("cpu")
    assert next(model.parameters()).device.type == "cpu"
    assert checkpoint.is_file()
