"""The technician page uses Sears navy and white."""

from __future__ import annotations

from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "ui" / "index.html"


def test_page_uses_sears_navy_and_white() -> None:
    """The banner, buttons, and page surface stay in the Sears palette."""
    html = PAGE.read_text(encoding="utf-8")
    assert "--navy: #00205b" in html
    assert "--on-navy: #ffffff" in html
    assert "--panel: #ffffff" in html
    assert "var(--amber)" not in html
    assert "font-size: 16px" in html
