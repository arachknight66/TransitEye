"""Period-banded BLS whose longest searched duration follows Kepler's third law."""

import numpy as np
import pytest

from transiteye.detection.bls import (
    circular_transit_duration_days,
    physical_period_bands,
    run_bls,
)


def _box_light_curve(period=8.0, duration_hours=6.0, depth=1.5e-3, sigma=1e-3, seed=0):
    rng = np.random.default_rng(seed)
    time = np.arange(0.0, 27.0, 2.0 / 1440.0)
    flux = 1.0 + rng.normal(0.0, sigma, time.size)
    phase = ((time - 1.3 + 0.5 * period) % period) - 0.5 * period
    flux[np.abs(phase) < duration_hours / 48.0] -= depth
    return time, flux


def test_solar_twin_duration_matches_kepler_scaling():
    # Earth around the Sun: ~13 h central duration.
    assert circular_transit_duration_days(365.25, 1.41) * 24 == pytest.approx(13.0, abs=0.3)
    # T scales as P^(1/3) rho^(-1/3) for wide orbits.
    ratio = circular_transit_duration_days(80.0, 1.0) / circular_transit_duration_days(10.0, 1.0)
    assert ratio == pytest.approx(2.0, rel=0.02)


def test_bands_cover_range_and_respect_astropy_limit():
    bands = physical_period_bands(0.3, 13.5, 0.5 / 24, 0.5, 6, 0.1)
    assert bands[0][0] == pytest.approx(0.3) and bands[-1][1] == pytest.approx(13.5)
    for (_low, high, longest), (next_low, _, next_longest) in zip(bands, bands[1:], strict=False):
        assert high == pytest.approx(next_low)
        assert longest <= next_longest
    assert all(longest < low for low, _, longest in bands)
    assert bands[-1][2] * 24 == pytest.approx(12.0)


def test_physical_policy_recovers_long_duration_and_full_snr():
    time, flux = _box_light_curve()
    legacy = run_bls(time, flux)
    physical = run_bls(time, flux, duration_policy="physical", snr_noise="robust_oot")
    assert legacy.best_duration_hours == pytest.approx(1.8, abs=0.05)
    assert physical.best_period == pytest.approx(8.0, rel=1e-3)
    assert physical.best_duration_hours == pytest.approx(6.0, rel=0.1)
    # Matched-filter loss of the capped search is ~sqrt(1.8 / 6).
    assert legacy.best_snr / physical.best_snr == pytest.approx(np.sqrt(1.8 / 6.0), rel=0.15)


def test_invalid_policies_rejected():
    time, flux = _box_light_curve()
    with pytest.raises(ValueError):
        run_bls(time, flux, duration_policy="other")
    with pytest.raises(ValueError):
        run_bls(time, flux, snr_noise="other")


def test_service_default_recovers_six_hour_transit(tmp_path):
    """End to end: the default analysis no longer truncates long transits to 1.8 hours."""
    from astropy.io import fits

    from transiteye.domain.models import AnalysisSettings
    from transiteye.execution.service import analyze_light_curve
    from transiteye.io.fits import read_tess_light_curve

    time, flux = _box_light_curve(depth=2.0e-3, seed=3)
    path = tmp_path / "long.fits"
    table = fits.BinTableHDU.from_columns([
        fits.Column(name="TIME", format="D", array=time),
        fits.Column(name="PDCSAP_FLUX", format="D", array=flux),
        fits.Column(name="PDCSAP_FLUX_ERR", format="D", array=np.full_like(flux, 1e-3)),
        fits.Column(name="QUALITY", format="K", array=np.zeros(time.size, dtype=np.int64)),
    ])
    table.header["TIMESYS"] = "TDB"
    table.header["BJDREFI"] = 2457000
    primary = fits.PrimaryHDU()
    primary.header["TICID"] = 424242
    primary.header["SECTOR"] = 1
    primary.header["MISSION"] = "TESS"
    fits.HDUList([primary, table]).writeto(path)
    result, _ = analyze_light_curve(
        read_tess_light_curve(path), output_dir=tmp_path / "out",
        analysis_settings=AnalysisSettings(
            max_candidates=1, snr_threshold=6.0, screen_snr_threshold=5.0,
            device="cpu", bootstrap_replicates=10,
        ),
    )
    best = result.candidates[0]
    assert best.period_days == pytest.approx(8.0, rel=2e-3)
    assert best.duration_hours == pytest.approx(6.0, rel=0.15)
    assert best.red_noise_snr is not None and best.red_noise_snr > 10


def test_pass2_research_corrects_biased_pass1_parameters():
    from transiteye.detection.peaks import research_candidate
    from transiteye.domain.models import Candidate

    time, flux = _box_light_curve(seed=5)
    biased = Candidate(
        candidate_id="c", period_days=8.05, epoch_days=1.31, duration_hours=3.0,
        depth_ppm=900.0, observed_event_count=3, detection_snr=20.0, search_significance=None,
    )
    refined = research_candidate(biased, time, flux, None)
    assert refined.period_days == pytest.approx(8.0, rel=1e-3)
    assert refined.duration_hours == pytest.approx(6.0, rel=0.15)
    assert refined.detection_snr == 20.0  # the admitting statistic is not rewritten


def test_feature_pipeline_mismatch_uses_historical_defaults_and_recorded_values():
    from types import SimpleNamespace

    from transiteye.classification.models import feature_pipeline_mismatch
    from transiteye.domain.models import AnalysisSettings

    current = AnalysisSettings(1, 6.0, 5.0, "cpu")
    legacy = AnalysisSettings(1, 6.0, 5.0, "cpu", bls_duration_policy="global",
                              detrend_estimator="wotan_legacy", fit_robust_scale_sigma=None,
                              exposure_policy="assume_2min")
    historical_model = SimpleNamespace(extra={})
    assert set(feature_pipeline_mismatch(historical_model, current)) == {
        "bls_duration_policy", "detrend_estimator", "fit_robust_scale_sigma", "exposure_policy"}
    assert feature_pipeline_mismatch(historical_model, legacy) == {}
    recorded = SimpleNamespace(extra={"feature_pipeline": {
        "bls_duration_policy": "physical", "detrend_estimator": "transiteye_biweight_v1",
        "fit_robust_scale_sigma": 3.0, "exposure_policy": "from_fits"}})
    assert feature_pipeline_mismatch(recorded, current) == {}
