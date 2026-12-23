"""Odd/even and secondary-eclipse diagnostics on injected planets and eclipsing binaries."""

import math

import numpy as np
import pytest
from scipy.signal import lfilter

from transiteye.characterization.fitting import evaluate_trapezoid
from transiteye.diagnostics.eclipse import (
    empty_parity,
    max_planet_secondary_depth,
    odd_even_depths,
    search_secondary,
)

TIME = np.arange(0.0, 27.0, 2.0 / 1440.0)
PERIOD, EPOCH, DURATION = 3.5, 1.0, 0.12


def _dip(epoch=EPOCH):
    return 1.0 - evaluate_trapezoid(TIME, epoch, PERIOD, DURATION, 1.0, 0.2, exposure_days=2 / 1440)


def _light_curve(seed, odd=4e-3, even=4e-3, secondary=0.0, secondary_phase=0.5, red=0.0):
    rng = np.random.default_rng(seed)
    cycle = np.round((TIME - EPOCH) / PERIOD).astype(int)
    shape = _dip()
    flux = 1.0 - np.where(cycle % 2 == 1, odd, even) * shape
    flux -= secondary * _dip(EPOCH + secondary_phase * PERIOD)
    flux += rng.normal(0, 1e-3, TIME.size)
    if red:
        phi = math.exp(-(2 / 1440) / 0.05)  # AR(1) with a 1.2-hour correlation time
        flux += red * lfilter([math.sqrt(1 - phi * phi)], [1, -phi], rng.normal(0, 1, TIME.size))
    return flux, shape


def test_odd_even_z_is_calibrated_for_a_planet_in_red_noise():
    z = [odd_even_depths(TIME, *_light_curve(s, red=3e-4), PERIOD, EPOCH, DURATION).z_score
         for s in range(40)]
    assert abs(np.mean(z)) < 0.4
    assert 0.7 < np.std(z) < 1.3
    assert np.mean(np.abs(z) > 3) <= 0.05


def test_odd_even_detects_binary_at_half_period():
    result = odd_even_depths(TIME, *_light_curve(0, odd=4e-3, even=3e-3), PERIOD, EPOCH, DURATION)
    assert result.z_score > 3
    # The template fit recovers the trapezoid depth parameter of each parity.
    assert result.odd_depth == pytest.approx(4e-3, rel=0.05)
    assert result.even_depth == pytest.approx(3e-3, rel=0.07)


def _three_events(seed, odd=4e-3, even=4e-3):
    """A 9-day planet: three transits in strongly correlated noise."""
    rng = np.random.default_rng(seed)
    period, duration, epoch = 9.0, 0.2, 3.0
    shape = 1.0 - evaluate_trapezoid(TIME, epoch, period, duration, 1.0, 0.2, exposure_days=2 / 1440)
    cycle = np.round((TIME - epoch) / period).astype(int)
    phi = math.exp(-(2 / 1440) / 0.1)
    noise = rng.normal(0, 3e-4, TIME.size) + 3e-4 * lfilter(
        [math.sqrt(1 - phi * phi)], [1, -phi], rng.normal(0, 1, TIME.size))
    flux = 1.0 - np.where(cycle % 2 == 1, odd, even) * shape + noise
    return TIME, flux, shape, period, epoch, duration


def test_local_controls_calibrate_the_test_when_few_events_measure_no_scatter():
    old = [odd_even_depths(*_three_events(s)).z_score for s in range(40)]
    new = [odd_even_depths(*_three_events(s), local_controls=True).z_score for s in range(40)]
    assert np.mean(np.abs(old) > 3) > 0.3  # white-noise error alone: planets are rejected
    assert np.mean(np.abs(new) > 3) <= 0.05
    assert 0.6 < np.std(new) < 1.4
    # Unequal eclipses are still told apart.
    binary = odd_even_depths(*_three_events(0, odd=6e-3), local_controls=True)
    assert binary.z_score > 3
    assert binary.noise_inflation > 2


def test_empty_parity_needs_one_absent_event():
    def side(**depths):
        return empty_parity(odd_even_depths(*_three_events(1, **depths), local_controls=True))

    assert side(odd=0.0) == 1
    assert side(even=0.0) == 0
    assert side() is None
    assert side(odd=8e-3, even=16e-3) is None  # both eclipses are present


def test_secondary_search_false_alarm_rate_is_near_nominal():
    flags = [search_secondary(TIME, _light_curve(s)[0], PERIOD, EPOCH, DURATION).significant
             for s in range(60)]
    assert np.sum(flags) <= 4  # nominal 1% search-wide; 4/60 is the 99.7% binomial bound


@pytest.mark.parametrize("phase", [0.5, 0.37])
def test_secondary_search_finds_circular_and_eccentric_eclipses(phase):
    flux, _ = _light_curve(3, secondary=1e-3, secondary_phase=phase)
    result = search_secondary(TIME, flux, PERIOD, EPOCH, DURATION)
    assert result.significant
    assert result.phase == pytest.approx(phase, abs=0.01)
    assert result.depth == pytest.approx(0.9e-3, rel=0.15)


def test_planetary_occultation_limit():
    # Hot Jupiter around a Sun: albedo-1 reflection 156 ppm plus ~13 ppm thermal at 800 nm.
    assert max_planet_secondary_depth(0.1, 8.0, 5772.0) * 1e6 == pytest.approx(169, abs=3)
    # The limit grows steeply with irradiation (Wien side of the Planck function).
    assert max_planet_secondary_depth(0.09, 3.2, 10170.0) > 10 * max_planet_secondary_depth(0.09, 8.0, 5772.0)


def _analyze(flux, tmp_path):
    from transiteye.domain.models import AnalysisSettings, LightCurve, Provenance
    from transiteye.execution.service import analyze_light_curve

    provenance = Provenance(
        source_uri="synthetic", source_path=None, checksum_sha256=None, product_type="synthetic",
        target_id="eb", sector=1, time_system="TDB", time_reference="BTJD",
    )
    curve = LightCurve(
        time_days=TIME, flux=flux, flux_error=np.full(TIME.size, 1e-3), quality=None,
        cadence_number=None, centroid_column=None, centroid_row=None, flux_kind="PDCSAP_FLUX",
        flux_unit=None, provenance=provenance,
        metadata={"logg": "4.438", "radius": "1.0", "teff": "5772"},
    )
    settings = AnalysisSettings(1, 6.0, 5.0, "cpu", bootstrap_replicates=10,
                                density_diagnostic_min_snr=None)
    result, _ = analyze_light_curve(curve, analysis_settings=settings, output_dir=tmp_path)
    return result.candidates[0]


def test_service_flags_unequal_eclipses(tmp_path):
    candidate = _analyze(_light_curve(5, odd=6e-3, even=4e-3)[0], tmp_path)
    assert candidate.period_days == pytest.approx(PERIOD, rel=1e-3)
    assert candidate.odd_even_depth_z > 3
    assert "odd_even_depth_mismatch" in candidate.flags


def test_service_flags_binary_with_secondary_at_either_period(tmp_path):
    # A 4,000 ppm primary with a 2,000 ppm secondary at phase 0.5 is also a dip every P/2, and
    # the blind search may legitimately prefer P/2. The diagnostics must flag a binary either way:
    # at P through the secondary, at P/2 through alternating depths.
    candidate = _analyze(_light_curve(6, secondary=2e-3)[0], tmp_path)
    if candidate.period_days == pytest.approx(PERIOD, rel=1e-3):
        assert {"significant_secondary", "secondary_too_deep_for_planet"} <= set(candidate.flags)
        assert candidate.secondary_phase == pytest.approx(0.5, abs=0.01)
    else:
        assert candidate.period_days == pytest.approx(PERIOD / 2, rel=1e-3)
        assert "odd_even_depth_mismatch" in candidate.flags


def test_service_does_not_flag_a_planet(tmp_path):
    candidate = _analyze(_light_curve(7)[0], tmp_path)
    assert candidate.period_days == pytest.approx(PERIOD, rel=1e-3)
    assert not {"odd_even_depth_mismatch", "secondary_too_deep_for_planet"} & set(candidate.flags)


def _long_period_flux(period, epoch, depth=4e-3):
    dip = 1.0 - evaluate_trapezoid(TIME, epoch, period, 0.2, 1.0, 0.2, exposure_days=2 / 1440)
    return 1.0 - depth * dip + np.random.default_rng(8).normal(0, 1e-3, TIME.size)


def test_service_doubles_the_period_when_every_second_event_is_absent(tmp_path):
    # Two transits 16 d apart: the search stops near 13.5 d and folds them at 8 d.
    candidate = _analyze(_long_period_flux(16.0, 5.0), tmp_path)
    assert candidate.period_days == pytest.approx(16.0, rel=2e-3)
    assert "period_doubled_every_second_event_absent" in candidate.flags
    assert "odd_even_depth_mismatch" not in candidate.flags
    assert candidate.observed_event_count == 2
    assert candidate.depth_ppm == pytest.approx(4000, rel=0.1)
