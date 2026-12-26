"""The per-star recovery probability: its physics, its bookkeeping and its curve."""

import math

import numpy as np
import pytest

from transiteye.evaluation.physical_injection import stellar_density_gcc, transit_epochs_in_data
from transiteye.evaluation.sensitivity import (
    PHASES,
    RecoveryCurve,
    StarSensitivity,
    covered_transits,
    effective_snr,
    expected_snr,
    fit_recovery_curve,
    predicted_count,
    recovery_grid,
    recovery_probability,
    smallest_radius,
)

CURVE = RecoveryCurve((1.0, 7.0, 10.0, 50.0), (0.0, 0.5, 0.9, 1.0), (100, 100, 100, 100))


def _star(noise_ppm=1000.0, radius=1.0, days=27.0, gap=True):
    time = np.arange(0.0, days, 2.0 / 1440.0)
    if gap:
        time = time[(time < 12.5) | (time > 14.0)]
    hours = (0.5, 1.0, 2.0, 4.0, 8.0, 13.0, 24.0)
    return StarSensitivity(
        time_days=time, radius_rsun=radius, density_gcc=stellar_density_gcc(radius, logg_cgs=4.438),
        exposure_days=2.0 / 1440.0, noise_ppm=noise_ppm,
        binned_noise_ppm={f"{h:g}": noise_ppm / math.sqrt(30.0 * h) for h in hours},
        longest_period_days=0.5 * days, shortest_period_days=0.3)


def test_covered_transits_matches_the_injection_code():
    star = _star()
    for period, duration in ((0.7, 1.5), (3.3, 2.9), (13.0, 6.0), (29.0, 8.0)):
        slow = [transit_epochs_in_data(star.time_days, period, p * period, duration)
                for p in PHASES]
        assert covered_transits(star.time_days, period, duration).tolist() == slow


def test_white_noise_snr_scales_as_the_matched_filter():
    # Twice the noise halves S; twice the radius quadruples it, up to the edges of the transit.
    quiet, noisy = _star(500.0), _star(1000.0)
    base = expected_snr(noisy, 3.0, 2.0)
    assert expected_snr(quiet, 3.0, 2.0) == pytest.approx(2.0 * base)
    assert expected_snr(noisy, 3.0, 4.0)[0].mean() / base[0].mean() == pytest.approx(4.0, rel=0.03)
    # The absolute scale: depth / (sigma / sqrt(cadences in transit)).
    depth = (2.0 * 6.3781e8 / 6.957e10) ** 2 * 1e6
    in_transit = 30.0 * 3.2 * 9
    assert base[0].max() == pytest.approx(depth * math.sqrt(in_transit) / 1000.0, rel=0.2)


def test_periods_the_search_cannot_reach():
    assert effective_snr(20.0, 1, 5.0, 13.5) == 0.0
    assert effective_snr(20.0, 3, 5.0, 13.5) == 20.0
    assert effective_snr(20.0, 2, 20.0, 13.5) == pytest.approx(20.0 / math.sqrt(2.0))
    assert effective_snr(20.0, 2, 30.0, 13.5) == pytest.approx(20.0 / math.sqrt(3.0))
    assert effective_snr(20.0, 2, 60.0, 13.5) == 0.0
    assert recovery_probability(_star(), CURVE, 0.2, 10.0) == 0.0


def test_curve_is_monotone_and_keeps_the_total():
    rng = np.random.default_rng(1)
    snr = np.exp(rng.uniform(0.0, 5.0, 4000))
    hits = rng.random(4000) < 1.0 / (1.0 + np.exp(-(snr - 8.0)))
    trials = [{"failure": None, "excluded": None, "expected_snr_red": s, "transits_in_data": 5,
               "period_days": 2.0, "searched_max_period_days": 13.0, "recovered": h}
              for s, h in zip(snr, hits, strict=True)]
    curve = fit_recovery_curve(trials)
    assert np.all(np.diff(curve.fraction) >= 0) and np.all(np.diff(curve.snr) > 0)
    assert np.dot(curve.fraction, curve.trials) == pytest.approx(hits.sum())
    assert curve(np.array([0.0]))[0] == 0.0
    mean, sd = predicted_count([np.array([s]) for s in snr], curve)
    assert abs(mean - hits.sum()) < 3 * sd


def test_grid_and_smallest_radius():
    star, radii = _star(), np.geomspace(0.5, 16.0, 16)
    grid = recovery_grid(star, CURVE, (1.0, 5.0, 12.0), radii)
    assert np.all(np.diff(grid, axis=0) >= -1e-9)
    half = smallest_radius(grid, radii, 0.5)
    assert half[0] < half[1] < half[2]  # fewer transits need a larger planet
    worse = smallest_radius(recovery_grid(_star(4000.0), CURVE, (1.0,), radii), radii, 0.5)
    assert worse[0] == pytest.approx(2.0 * half[0], rel=0.05)
    assert smallest_radius(np.zeros((16, 1)), radii, 0.5) == [None]
