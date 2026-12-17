"""installer/windows.iss: both flavours install to the same folder, so the
installer must remove the previous build first -- otherwise the CPU build
installed over the CUDA one left CPU torch next to SegmentME-cuda.exe, and
the GPU was no longer found."""
import re
from pathlib import Path

ISS = Path(__file__).resolve().parents[1] / "installer" / "windows.iss"


def _section(text, name):
    m = re.search(rf"^\[{name}\]\s*$(.*?)(?=^\[|\Z)", text, re.M | re.S)
    assert m, f"[{name}] missing"
    return [l.strip() for l in m.group(1).splitlines() if l.strip() and not l.strip().startswith(";")]


def test_installer_removes_the_previous_build_but_keeps_models():
    lines = _section(ISS.read_text(encoding="utf-8"), "InstallDelete")
    names = {re.search(r'Name:\s*"([^"]+)"', l).group(1) for l in lines}
    assert {r"{app}\_internal", r"{app}\SegmentME.exe", r"{app}\SegmentME-cuda.exe"} <= names
    assert not any("models" in n for n in names)
