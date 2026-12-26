#!/usr/bin/env python3
"""Search the packaged TESS light curve of WASP-154 from Python. No download is needed.

    uv run python examples/quickstart_tutorial.py

`transiteye detect --sample` does the same and adds vetting, a transit fit and an HTML report.
"""

from __future__ import annotations

from transiteye.data import sample_light_curve_path
from transiteye.detection.search import blind_search
from transiteye.domain.models import AnalysisSettings
from transiteye.io.fits import read_tess_light_curve
from transiteye.preprocessing.representation import prepare_light_curve

PUBLISHED_PERIOD_DAYS = 3.811678  # WASP-154 b, NASA Exoplanet Archive


def main() -> int:
    light_curve = read_tess_light_curve(sample_light_curve_path())
    print(f"TIC {light_curve.provenance.target_id}, sector {light_curve.provenance.sector}: "
          f"{light_curve.time_days.size} brightness measurements")

    # Remove the star's slow changes, then search for repeating box-shaped dips.
    # These are the settings that `transiteye detect` uses.
    settings = AnalysisSettings(max_candidates=3, snr_threshold=7.0, screen_snr_threshold=5.0,
                                device="cpu")
    detection = blind_search(prepare_light_curve(light_curve), settings).detection
    for candidate in detection.candidates:
        print(f"Period {candidate.period_days:.4f} days, depth {candidate.depth_ppm:.0f} ppm, "
              f"signal-to-noise {candidate.detection_snr:.1f}")
    print(f"Published period of the known planet: {PUBLISHED_PERIOD_DAYS} days")
    return 0 if detection.candidates else 1


if __name__ == "__main__":
    raise SystemExit(main())
