"""MCMC transit characterisation with the autocorrelation stopping rule (plan Phase 4)."""

import math

import numpy as np
import pytest

from transiteye.characterization.mcmc import (
    MISFIT_FLAG,
    McmcSettings,
    a_from_duration,
    density_from_a,
    kipping_to_quadratic,
    sample_transit,
)
from transiteye.evaluation.physical_injection import (
    Host,
    PlanetInjection,
    stellar_density_gcc,
    transit_geometry,
    transit_model,
)

SUN = Host(1.0, stellar_density_gcc(1.0, mass_msun=1.0), (0.38, 0.21))


def test_duration_parametrisation_inverts_the_forward_geometry():
    planet = PlanetInjection(5.3, 0.0, 4.0, 0.45)
    geometry = transit_geometry(planet, SUN)
    a_rs = a_from_duration(5.3, geometry.radius_ratio, 0.45, geometry.duration_hours / 24)
    assert a_rs == pytest.approx(geometry.a_over_rstar, rel=1e-9)
    assert density_from_a(5.3, a_rs) == pytest.approx(SUN.density_gcc, rel=1e-9)
    u1, u2 = kipping_to_quadratic(0.36, 0.3)
    assert (u1, u2) == pytest.approx((0.36, 0.24))


def _data(seed=2):
    rng = np.random.default_rng(seed)
    time = np.arange(0.0, 12.0, 2.0 / 1440.0)
    planet = PlanetInjection(2.5, 0.8, 8.0, 0.3)
    model, geometry = transit_model(time, planet, SUN, 2.0 / 1440.0)
    return time, model + rng.normal(0, 4e-4, time.size), planet, geometry, model


def test_posterior_converges_and_covers_the_truth():
    time, flux, planet, geometry, model = _data()
    result = sample_transit(
        time, flux, np.full(time.size, 4e-4), period=2.5005, epoch=0.801,
        duration_hours=geometry.duration_hours, depth=1 - model.min(),
        exposure_days=2.0 / 1440.0, radius_rsun=1.0,
        settings=McmcSettings(max_steps=30000, seed=3),
    )
    assert result.converged, result.tau
    assert result.steps > 50 * max(result.tau.values())
    assert "mcmc_unconverged" not in result.flags
    for name, truth in (("k", geometry.radius_ratio), ("period", 2.5),
                        ("duration_hours", geometry.duration_hours),
                        ("rho_star", SUN.density_gcc)):
        low, _, _, _, high = result.summary[name]
        assert low <= truth <= high, (name, truth, result.summary[name])
    assert result.summary["error_scale"][2] == pytest.approx(1.0, abs=0.05)
    assert math.isfinite(result.summary["radius_rearth"][2])


def test_short_chain_is_flagged_unconverged():
    time, flux, _, geometry, model = _data()
    result = sample_transit(
        time, flux, np.full(time.size, 4e-4), period=2.5005, epoch=0.801,
        duration_hours=geometry.duration_hours, depth=1 - model.min(),
        exposure_days=2.0 / 1440.0, settings=McmcSettings(block_steps=200, max_steps=400),
    )
    assert not result.converged
    assert "mcmc_unconverged" in result.flags


def test_hpd_interval_is_shortest_and_includes_a_boundary_mode():
    from transiteye.characterization.mcmc import hpd_interval

    rng = np.random.default_rng(0)
    gauss = rng.normal(0.0, 1.0, 200_000)
    low, high = hpd_interval(gauss, 0.6827)
    assert low == pytest.approx(-1.0, abs=0.02) and high == pytest.approx(1.0, abs=0.02)
    # Half-normal piled against zero: the HPD reaches the edge, the equal-tailed interval cannot.
    half = np.abs(gauss)
    assert hpd_interval(half, 0.6827)[0] == pytest.approx(0.0, abs=1e-3)
    assert np.percentile(half, 16) > 0.19


def test_scatter_beyond_the_error_scale_ceiling_is_flagged_as_misfit():
    time, flux, _, geometry, model = _data()
    result = sample_transit(
        time, flux, np.full(time.size, 4e-5), period=2.5005, epoch=0.801,  # errors 10x too small
        duration_hours=geometry.duration_hours, depth=1 - model.min(),
        exposure_days=2.0 / 1440.0, settings=McmcSettings(max_steps=2000, seed=3, red_noise=False),
    )
    assert MISFIT_FLAG in result.flags


def _drifting(seed, red):
    from scipy.signal import lfilter

    time = np.arange(0.0, 27.0, 2.0 / 1440.0)
    phi = math.exp(-(2 / 1440) / 0.05)
    rng = np.random.default_rng(seed)
    flux = 1 + rng.normal(0, 5e-4, time.size)
    return time, flux + red * lfilter([math.sqrt(1 - phi * phi)], [1, -phi],
                                      rng.normal(size=time.size))


def test_noise_model_recovers_white_and_correlated_parts():
    from transiteye.characterization.mcmc import fit_noise

    error = np.full(19440, 4e-4)  # quoted errors 20% too small
    fits = [fit_noise(*_drifting(seed, 2e-4), error, 3.5, 1.0, 0.12) for seed in range(6)]
    assert np.median([m.white_scale for m in fits]) == pytest.approx(1.25, rel=0.02)
    assert np.median([m.red_sigma for m in fits]) == pytest.approx(2e-4, rel=0.1)
    assert np.median([m.red_timescale_days for m in fits]) == pytest.approx(0.05, rel=0.25)
    white = [fit_noise(*_drifting(seed, 0.0), error, 3.5, 1.0, 0.12) for seed in range(6)]
    # Added variance of a transit-long average, relative to the white part, stays negligible.
    n = 0.12 * 720
    excess = [n * (m.red_sigma / 5e-4) ** 2 * min(1.0, 2 * m.red_timescale_days / 0.12)
              for m in white]
    assert np.median(excess) < 0.3


def test_correlated_likelihood_matches_the_dense_covariance():
    from transiteye.characterization.mcmc import NoiseModel, TransitPosterior

    time, flux, _, _, _ = _data()
    time, flux = time[:400], flux[:400]
    error = np.full(time.size, 4e-4)
    noise = NoiseModel(1.2, 3e-4, 0.05)
    posterior = TransitPosterior(time, flux, error, 2.0 / 1440.0, (0.7, 0.9), (2.4, 2.6), noise)
    theta = np.array([0.8, 2.5, 0.073, 0.3, math.log(0.1), 0.36, 0.3, 0.2, 1.0])
    residual = flux - posterior.light_curve(theta)
    covariance = math.exp(0.4) * (np.diag((1.2 * error) ** 2)
                                  + 9e-8 * np.exp(-np.abs(time[:, None] - time) / 0.05))
    _, logdet = np.linalg.slogdet(2 * math.pi * covariance)
    dense = -0.5 * (residual @ np.linalg.solve(covariance, residual) + logdet)
    assert posterior(theta) == pytest.approx(dense, rel=1e-9)
