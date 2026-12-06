"""Locations of the committed results/ tree and the gitignored output tree."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
OUTPUT_DIR = ROOT / "output"
CONFIGURATIONS_DIR = OUTPUT_DIR / "configurations"
RESULTS_DIR = ROOT / "results"
CERTIFICATES_DIR = RESULTS_DIR / "certificates"


def configuration_path(label: str) -> Path:
    return CONFIGURATIONS_DIR / f"{label}.json"


def certificate_dir(dimension: int, n: int) -> Path:
    return CERTIFICATES_DIR / f"d{dimension}-n{n:02d}"
