"""The app-wide look (ui/theme.py): light or dark like the computer, applied
once in main.py (and in the tests' qapp)."""
import re
from pathlib import Path

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPalette, QPixmap

from ui import theme

ROOT = Path(__file__).resolve().parents[1]
MODES = [theme.DARK, theme.LIGHT]


@pytest.fixture
def restore(qapp):
    """Put the tests' look back after a test switched it."""
    sheet, pal, mode = qapp.styleSheet(), QPalette(qapp.palette()), theme.mode()
    yield qapp
    theme._mode = mode
    qapp.setPalette(pal)
    qapp.setStyleSheet(sheet)


def test_the_app_runs_with_the_theme(qapp):
    pal = qapp.palette()
    c = theme.colours()
    assert pal.color(QPalette.ColorRole.Window) == QColor(c["window"])
    assert pal.color(QPalette.ColorRole.Highlight) == QColor(c["accent"])
    assert "QTabBar::tab" in qapp.styleSheet()


@pytest.mark.parametrize("which", MODES)
def test_apply_follows_the_given_mode(restore, which):
    assert theme.apply(restore, which)
    assert theme.mode() == which and theme.is_dark() == (which == theme.DARK)
    window = restore.palette().color(QPalette.ColorRole.Window)
    assert (window.lightness() < 128) == (which == theme.DARK)
    assert f"/theme/{which}/" in restore.styleSheet()        # this mode's pictures


@pytest.mark.parametrize("scheme, expected", [(Qt.ColorScheme.Dark, theme.DARK),
                                              (Qt.ColorScheme.Light, theme.LIGHT)])
def test_system_mode_follows_the_computer(qapp, monkeypatch, scheme, expected):
    monkeypatch.delenv("SEGMENTME_THEME", raising=False)
    hints = type("Hints", (), {"colorScheme": lambda self: scheme})()
    app = type("App", (), {"styleHints": lambda self: hints, "palette": qapp.palette})()
    assert theme.system_mode(app) == expected


def test_unknown_scheme_falls_back_to_the_desktop_then_its_palette(qapp, monkeypatch):
    monkeypatch.delenv("SEGMENTME_THEME", raising=False)
    hints = type("Hints", (), {"colorScheme": lambda self: Qt.ColorScheme.Unknown})()
    app = type("App", (), {"styleHints": lambda self: hints, "palette": qapp.palette})()
    monkeypatch.setattr(theme, "_linux_desktop_mode", lambda: theme.LIGHT)
    if theme.sys.platform.startswith("linux"):
        assert theme.system_mode(app) == theme.LIGHT
    monkeypatch.setattr(theme, "_linux_desktop_mode", lambda: None)
    monkeypatch.setattr(theme, "_system_palette", theme.palette(theme.DARK))
    assert theme.system_mode(app) == theme.DARK
    monkeypatch.setattr(theme, "_system_palette", theme.palette(theme.LIGHT))
    assert theme.system_mode(app) == theme.LIGHT


def test_environment_overrides_the_system(qapp, monkeypatch):
    monkeypatch.setenv("SEGMENTME_THEME", "light")
    assert theme.system_mode(qapp) == theme.LIGHT
    monkeypatch.setenv("SEGMENTME_THEME", "dark")
    assert theme.system_mode(qapp) == theme.DARK


def test_switching_the_system_switches_the_app(restore, monkeypatch):
    theme.apply(restore, theme.DARK)
    monkeypatch.setattr(theme, "system_mode", lambda app: theme.LIGHT)
    theme._follow(restore)
    assert theme.mode() == theme.LIGHT
    assert restore.palette().color(QPalette.ColorRole.Window) == QColor(theme.colours()["window"])


def test_gnome_setting_is_read(monkeypatch):
    monkeypatch.delenv("GTK_THEME", raising=False)
    monkeypatch.setattr(theme.shutil, "which", lambda name: "/usr/bin/gsettings")
    answers = {"color-scheme": "'prefer-dark'\n"}
    monkeypatch.setattr(theme.subprocess, "run", lambda cmd, **k: type(
        "R", (), {"stdout": answers.get(cmd[-1], "")})())
    assert theme._linux_desktop_mode() == theme.DARK
    answers["color-scheme"] = "'default'\n"
    assert theme._linux_desktop_mode() == theme.LIGHT
    monkeypatch.setenv("GTK_THEME", "Adwaita:dark")
    assert theme._linux_desktop_mode() == theme.DARK


def test_dark_cards_and_fields_are_steps_above_the_window():
    pal = theme.palette(theme.DARK)
    window, card, field = (pal.color(r).lightness() for r in (
        QPalette.ColorRole.Window, QPalette.ColorRole.AlternateBase, QPalette.ColorRole.Base))
    assert window < card < field


def test_light_cards_stand_out_from_the_window_and_the_fields():
    pal = theme.palette(theme.LIGHT)
    window, card, field = (pal.color(r).lightness() for r in (
        QPalette.ColorRole.Window, QPalette.ColorRole.AlternateBase, QPalette.ColorRole.Base))
    assert window < card and field < card


def _luminance(colour):
    c = QColor(colour)

    def channel(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * channel(c.red()) + 0.7152 * channel(c.green()) + 0.0722 * channel(c.blue())


def _contrast(a, b):
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("which", MODES)
def test_text_is_readable_on_every_surface(which):
    c = theme.colours(which)
    for surface in ("window", "card", "field", "button", "popup"):
        assert _contrast(c["text"], c[surface]) >= 7, surface        # body text: WCAG AAA
        assert _contrast(c["muted"], c[surface]) >= 4.5, surface     # hints: WCAG AA
    assert _contrast("#ffffff", c["accent"]) >= 3                    # white on the accent


@pytest.mark.parametrize("which", MODES)
def test_both_modes_have_the_same_colour_names(which):
    assert set(theme.colours(which)) == set(theme.colours(theme.DARK))


@pytest.mark.parametrize("which", MODES)
def test_icons_are_drawn_sharp_and_used_by_the_style_sheet(tmp_path, which):
    icons = theme.make_icons(tmp_path, which)
    assert set(icons) == set(theme.ICON_NAMES)
    for name, path in icons.items():
        one, two = QPixmap(path), QPixmap(path.replace(".png", "@2x.png"))
        assert not one.isNull() and two.width() == 2 * one.width(), name
    sheet = theme.style_sheet(icons, which)
    for url in re.findall(r"url\(([^)]+)\)", sheet):
        assert Path(url).is_file(), url


@pytest.mark.parametrize("which", MODES)
def test_style_sheet_is_well_formed(which):
    sheet = theme.style_sheet({k: "x.png" for k in theme.ICON_NAMES}, which)
    assert sheet.count("{") == sheet.count("}")
    assert "transform" not in sheet and "{c[" not in sheet


def test_apply_without_pictures_still_sets_the_colours(restore, monkeypatch):
    def broken(folder, which=None):
        raise OSError("disk full")
    monkeypatch.setattr(theme, "make_icons", broken)
    assert theme.apply(restore, theme.LIGHT) is False
    assert restore.palette().color(QPalette.ColorRole.Window) == QColor(
        theme.colours(theme.LIGHT)["window"])


# Qt style sheets name palette colours in lower case with hyphens
# (palette(alternate-base)); "AlternateBase" is silently ignored.
_PALETTE_ROLE = re.compile(r"palette\(([A-Za-z-]+)\)")
_ROLES = {"window", "window-text", "base", "alternate-base", "button", "button-text", "text",
          "bright-text", "light", "midlight", "mid", "dark", "shadow", "highlight",
          "highlighted-text", "link", "link-visited", "placeholder-text"}


@pytest.mark.parametrize("source", sorted((ROOT / "ui").rglob("*.py")),
                         ids=lambda p: str(p.relative_to(ROOT)))
def test_style_sheets_name_real_palette_colours(source):
    found = _PALETTE_ROLE.findall(source.read_text(encoding="utf-8"))
    wrong = {name for name in found if name.lower() not in _ROLES}
    assert not wrong, f"unknown palette colour(s) in {source.name}: {sorted(wrong)}"
