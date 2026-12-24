"""The shared blind-search entry point (completeness plan, Phase 1)."""

import numpy as np

from transiteye.detection.peaks import find_candidates
from transiteye.detection.search import blind_search, characterisation_pass
from transiteye.domain.models import AnalysisSettings, LightCurve, Provenance
from transiteye.evaluation.physical_injection import (
    Host,
    PlanetInjection,
    inject_planet,
    stellar_density_gcc,
)
from transiteye.preprocessing.detrend import two_pass_detrend
from transiteye.preprocessing.representation import prepare_light_curve

SETTINGS = AnalysisSettings(max_candidates=2, snr_threshold=7.0, screen_snr_threshold=5.0,
                            device="cpu")
SUN = Host(1.0, stellar_density_gcc(1.0, mass_msun=1.0), (0.4, 0.25))


def _light_curve(seed=3):
    rng = np.random.default_rng(seed)
    time = np.arange(0.0, 13.0, 10.0 / 1440.0)
    flux = 1000.0 * (1 + 2e-3 * np.sin(2 * np.pi * time / 3.7) + rng.normal(0, 4e-4, time.size))
    provenance = Provenance(
        source_uri="synthetic", source_path=None, checksum_sha256=None,
        product_type="synthetic", target_id="s", sector=1, time_system="TDB",
        time_reference="BTJD",
    )
    base = LightCurve(
        time_days=time, flux=flux, flux_error=np.full(time.size, 0.4),
        quality=np.zeros(time.size, dtype=np.int64), cadence_number=None,
        centroid_column=None, centroid_row=None, flux_kind="PDCSAP_FLUX", flux_unit="e-/s",
        provenance=provenance,
    )
    injected, _, geometry = inject_planet(base, PlanetInjection(2.7, 1.1, 4.0, 0.2), SUN,
                                          10.0 / 1440.0)
    return injected, geometry


def _prepared(light_curve):
    return prepare_light_curve(light_curve, quality_mask=SETTINGS.quality_mask,
                               gap_threshold_hours=SETTINGS.gap_threshold_hours,
                               reject_positive_outliers_sigma=SETTINGS.reject_positive_outliers_sigma)


def test_blind_search_is_the_configured_find_candidates_call():
    prepared = _prepared(_light_curve()[0])
    search = blind_search(prepared, SETTINGS, device="cpu")
    pass1 = two_pass_detrend(prepared, baseline_window_days=SETTINGS.baseline_window_days,
                             device="cpu", estimator=SETTINGS.detrend_estimator)
    direct = find_candidates(
        pass1, max_candidates=2, snr_threshold=7.0, device="cpu",
        duration_policy="physical", snr_noise="robust_oot", residual_masking="exclude",
        band_detrender=lambda w: two_pass_detrend(
            prepared, baseline_window_days=w, device="cpu",
            estimator=SETTINGS.detrend_estimator).detrended_flux,
    )
    np.testing.assert_array_equal(search.pass1.detrended_flux, pass1.detrended_flux)
    assert search.detection.candidates == direct.candidates
    best = search.detection.candidates[0]
    assert abs(best.period_days / 2.7 - 1) < 0.01


def test_known_events_reach_only_the_pass_two_mask():
    light_curve, geometry = _light_curve()
    prepared = _prepared(light_curve)
    search = blind_search(prepared, SETTINGS, device="cpu")
    plain, plain_detection = characterisation_pass(prepared, search.detection, SETTINGS)
    # A known event that the search did not report: a second ephemeris.
    known = ((0.4, 5.3, 3.0),)
    masked, masked_detection = characterisation_pass(prepared, search.detection, SETTINGS,
                                                     known_events=known)
    again = blind_search(prepared, SETTINGS, device="cpu")
    assert again.detection.candidates == search.detection.candidates
    assert np.count_nonzero(masked.in_transit_mask) > np.count_nonzero(plain.in_transit_mask)
    assert np.all(masked.in_transit_mask[plain.in_transit_mask])
    assert len(masked_detection.candidates) == len(plain_detection.candidates)


def test_cli_parses_known_ephemerides():
    import argparse

    import pytest

    from transiteye.__main__ import _known_ephemeris

    assert _known_ephemeris("1500.5,3.2,2.5") == (1500.5, 3.2, 2.5)
    with pytest.raises(argparse.ArgumentTypeError):
        _known_ephemeris("1500.5,-3,2")
    with pytest.raises(argparse.ArgumentTypeError):
        _known_ephemeris("nonsense")


def test_pass_two_research_respects_the_search_duration_ceiling():
    from dataclasses import replace

    from transiteye.detection.peaks import research_candidate

    light_curve, _ = _light_curve()
    prepared = _prepared(light_curve)
    search = blind_search(prepared, SETTINGS, device="cpu")
    candidate = replace(search.detection.candidates[0], period_days=6.45, duration_hours=11.0)
    pass2, _ = characterisation_pass(prepared, search.detection, SETTINGS)
    bounded = research_candidate(candidate, pass2.prepared.time_days, pass2.detrended_flux,
                                 pass2.prepared.flux_error_normalized, max_duration_hours=12.0)
    # astropy's fast BLS quantises durations to its bin width (about 1% here).
    assert bounded.duration_hours <= 12.0 * 1.02
