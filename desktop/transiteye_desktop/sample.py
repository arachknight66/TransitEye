"""Locate the real TESS sample used by the desktop."""

from __future__ import annotations

from pathlib import Path

from transiteye.data import sample_light_curve_path


def resolve_sample(path: Path | None = None) -> Path:
    """Return the packaged sample after checking it, or the caller's own FITS file."""
    if path is None:
        return sample_light_curve_path()
    candidate = path.expanduser().resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"Sample FITS file not found: {candidate}.")
    return candidate
