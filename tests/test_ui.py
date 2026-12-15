"""The technician page is Sears navy and white, with a theme toggle."""

from __future__ import annotations

from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "ui" / "index.html"


def test_page_uses_sears_navy_and_white() -> None:
    """Light mode keeps the navy banner and white panels."""
    html = PAGE.read_text(encoding="utf-8")
    assert "--navy: #005b99" in html
    assert "font-weight: 800" not in html
    assert "font-weight: 700" not in html
    assert "--on-navy: #ffffff" in html
    assert "--panel: #ffffff" in html
    assert "var(--amber)" not in html
    assert "font-size: 16px" in html
    assert "grid-template-columns: 1fr" in html
    assert "@media (min-width: 900px)" in html
    assert "safe-area-inset" in html


def test_page_has_a_light_and_dark_toggle() -> None:
    """Light and dark are both available, and the choice is stored."""
    html = PAGE.read_text(encoding="utf-8")
    assert 'id="theme-light"' in html
    assert 'id="theme-dark"' in html
    assert "fixfirst-theme" in html
    assert "data-theme" in html
    assert "low-confidence" in html
    assert "--bg: #0e1520" in html
    assert "--panel: #172433" in html
    assert "--bg: #003d66" not in html
    assert '<select id="model-number"' in html
    assert '<select id="error-code"' in html
    assert "WRX735SDHZ" in html
    assert "22E" in html
    assert "Select brand and appliance first" in html
