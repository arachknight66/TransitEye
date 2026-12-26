"""Small measured inputs shipped with the package: completeness map v3 and one sample star.

``scripts/build_packaged_data.py`` rebuilds both. The map is valid only for the search it was
measured with, so ``settings_differing_from_map`` names every setting that departs from it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from transiteye.domain.models import AnalysisSettings

_ROOT = Path(__file__).resolve().parent
MAP_DIRECTORY = _ROOT / "completeness_v3"
COMPLETENESS_PATH = MAP_DIRECTORY / "completeness.json"
COMPLETENESS_SHA256 = "26043ca9fb004b8e1d495d8487dace550afa95ce05645e26b282f98b359c57fc"

# f(S) measured from the same trials: `scripts/check_star_sensitivity.py curve --run <v3 run>`.
RECOVERY_CURVE_PATH = MAP_DIRECTORY / "recovery_curve.json"
RECOVERY_CURVE_SHA256 = "23264e6c094b8c668be8bb29d475865e46460d8afac14fb2f5c096e348fcb247"

SAMPLE_PATH = _ROOT / "sample_wasp154_s0092.fits.gz"
SAMPLE_SOURCE_SHA256 = "bc72da696325dc56949d1d871d6a1ce404984388a83dddc77fb3086c370994ef"
SAMPLE_SHA256 = "061adb02e823768960b37b16368123028413d5c76b2004f1079a5ab40fcf5d86"

# Everything that changes which signals the blind search finds. Fit, bootstrap and compute-device
# options are left out: they do not decide whether an injected planet is recovered.
MAP_SETTING_NAMES = (
    "max_candidates", "snr_threshold", "screen_snr_threshold", "baseline_window_days",
    "quality_mask", "gap_threshold_hours", "reject_positive_outliers_sigma",
    "bls_min_period_days", "bls_max_period_days", "bls_min_duration_hours",
    "bls_max_duration_hours", "bls_num_durations", "bls_frequency_factor", "bls_duration_policy",
    "bls_period_bands", "bls_stellar_density_gcc", "bls_snr_noise", "bls_residual_masking",
    "detrend_estimator",
)


def settings_differing_from_map(settings: AnalysisSettings) -> tuple[str, ...]:
    """Names of the search settings that differ from those the packaged map was measured with."""
    document = json.loads((MAP_DIRECTORY / "matched_trials.json").read_text(encoding="utf-8"))
    frozen: Mapping[str, Any] = document["search_settings"]
    return tuple(name for name in MAP_SETTING_NAMES if getattr(settings, name) != frozen[name])


def sample_light_curve_path() -> Path:
    """The packaged TESS light curve of WASP-154 (TIC 857186, sector 92), checked before use."""
    if hashlib.sha256(SAMPLE_PATH.read_bytes()).hexdigest() != SAMPLE_SHA256:
        raise ValueError(f"The packaged sample light curve has been changed: {SAMPLE_PATH}")
    return SAMPLE_PATH
