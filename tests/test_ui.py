"""The technician page keeps a readable size and a theme toggle."""

from __future__ import annotations

from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "ui" / "index.html"


def test_page_uses_a_readable_type_size() -> None:
    """The base size stays at 15px so the page is not oversized."""
    html = PAGE.read_text(encoding="utf-8")
    assert "font-size: 15px" in html
    assert "clamp(18px" not in html


def test_page_has_a_light_and_dark_toggle() -> None:
    """Light and dark are both available, and the choice is stored."""
    html = PAGE.read_text(encoding="utf-8")
    assert 'id="theme-light"' in html
    assert 'id="theme-dark"' in html
    assert "fixfirst-theme" in html
    assert 'data-theme' in html
    assert "low-confidence" in html
