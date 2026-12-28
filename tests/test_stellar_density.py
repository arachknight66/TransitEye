"""Stellar-density consistency: analytic inversions and injections into batman light curves."""

import math

import batman
import numpy as np
import pytest

from transiteye.diagnostics.stellar_density import (
    a_over_rstar,
    align_sectors,
    catalogue_density_gcc,
    catalogue_ln_density_sigma,
    density_consistency,
    geometry_from_shape,
    profile_density,
)

PERIOD = 3.5
SIGMA = 1e-3
TIME = np.arange(0.0, 27.0, 2.0 / 1440.0)
SUN = catalogue_density_gcc(4.438, 1.0)


def _forward(period, k, b, a):
    """Seager & Mallen-Ornelas (2003) eqs. 1-2: total and full durations of a circular orbit."""
    sin_i = math.sin(math.acos(b / a))
    t14 = period / math.pi * math.asin(math.sqrt((1 + k) ** 2 - b**2) / (a * sin_i))
    t23 = period / math.pi * math.asin(math.sqrt((1 - k) ** 2 - b**2) / (a * sin_i))
    return t14, t23


def _transit(density, k, b, dilution=1.0, seed=1):
    a = a_over_rstar(density, PERIOD)
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a = 1.0, PERIOD, k, a
    p.inc, p.ecc, p.w = math.degrees(math.acos(b / a)), 0.0, 90.0
    p.u, p.limb_dark = [0.4, 0.25], "quadratic"
    clean = batman.TransitModel(p, TIME, supersample_factor=5, exp_time=2 / 1440).light_curve(p)
    clean = 1 - (1 - clean) * dilution
    return clean + np.random.default_rng(seed).normal(0, SIGMA, TIME.size), 1 - clean.min()


def _profile(flux, depth):
    return profile_density(
        TIME, flux, np.full(TIME.size, SIGMA), period_days=PERIOD, epoch_days=1.0,
        duration_days=0.15, depth=depth, limb_darkening=(0.4, 0.25), exposure_days=2 / 1440,
    )


def test_solar_catalogue_density():
    assert SUN == pytest.approx(1.41, abs=0.01)
    assert catalogue_ln_density_sigma(0.1, 0.1) == pytest.approx(math.hypot(0.2303, 0.1), rel=1e-3)


@pytest.mark.parametrize("period,k,b,a", [(3.0, 0.1, 0.3, 9.0), (10.0, 0.05, 0.7, 20.0), (1.2, 0.15, 0.0, 4.5)])
def test_analytic_inversion_round_trips(period, k, b, a):
    t14, t23 = _forward(period, k, b, a)
    geometry = geometry_from_shape(period, k * k, t14, t23)
    assert geometry.radius_ratio == pytest.approx(k, rel=1e-9)
    assert geometry.impact_parameter == pytest.approx(b, abs=1e-6)
    assert geometry.a_over_rstar == pytest.approx(a, rel=1e-9)
    assert geometry.ingress_resolved


def test_planet_on_sunlike_star_is_consistent():
    flux, depth = _transit(1.41, 0.1, 0.3)
    profile = _profile(flux, depth)
    assert profile.ln_density_lower < math.log(1.41) < profile.ln_density_upper
    result = density_consistency(profile, SUN, catalogue_ln_density_sigma(), stellar_radius_rsun=1.0)
    assert abs(result.z_score) < 1.0
    assert result.companion_radius_rearth == pytest.approx(10.9, rel=0.05)


def test_diluted_background_binary_is_inconsistent_and_too_large():
    # Two Suns (k = 1, total mass 2 Msun so rho_eff = 2 rho_sun) contributing 3% of the light.
    flux, depth = _transit(2.82, 1.0, 0.3, dilution=0.03)
    profile = _profile(flux, depth)
    result = density_consistency(profile, SUN, catalogue_ln_density_sigma(), stellar_radius_rsun=1.0)
    assert result.z_score < -3.0
    assert result.companion_radius_rearth > 24.7


def test_density_mismatch_detects_wrong_host():
    # A planet whose true host is a subgiant (rho = 0.2) but whose catalogue star is Sun-like.
    flux, depth = _transit(0.2, 0.08, 0.3)
    profile = _profile(flux, depth)
    result = density_consistency(profile, SUN, catalogue_ln_density_sigma())
    assert result.z_score < -3.0
    assert result.companion_radius_rearth is None


def test_sap_dilution_scales_companion_radius():
    flux, depth = _transit(1.41, 0.1, 0.3)
    profile = _profile(flux, depth)
    undiluted = density_consistency(profile, SUN, 0.25, stellar_radius_rsun=1.0)
    diluted = density_consistency(profile, SUN, 0.25, stellar_radius_rsun=1.0, dilution=0.25)
    assert diluted.companion_radius_rearth == pytest.approx(2 * undiluted.companion_radius_rearth)


def test_service_reports_density_diagnostic(tmp_path):
    from transiteye.domain.models import AnalysisSettings, LightCurve, Provenance
    from transiteye.execution.service import analyze_light_curve

    flux, _ = _transit(1.41, 0.1, 0.3)
    provenance = Provenance(
        source_uri="synthetic", source_path=None, checksum_sha256=None, product_type="synthetic",
        target_id="density", sector=1, time_system="TDB", time_reference="BTJD",
    )
    curve = LightCurve(
        time_days=TIME, flux=flux, flux_error=np.full(TIME.size, SIGMA), quality=None,
        cadence_number=None, centroid_column=None, centroid_row=None, flux_kind="PDCSAP_FLUX",
        flux_unit=None, provenance=provenance,
        metadata={"logg": "4.438", "radius": "1.0", "teff": "5772"},
    )
    settings = AnalysisSettings(1, 6.0, 5.0, "cpu", bootstrap_replicates=10)
    result, _ = analyze_light_curve(curve, analysis_settings=settings, output_dir=tmp_path)
    candidate = result.candidates[0]
    assert candidate.period_days == pytest.approx(PERIOD, rel=1e-3)
    assert candidate.implied_stellar_density_gcc == pytest.approx(1.41, rel=0.25)
    assert abs(candidate.stellar_density_z) < 3.0
    assert "stellar_density_inconsistent" not in candidate.flags
    assert candidate.companion_radius_rearth == pytest.approx(10.9, rel=0.1)


def _several_sectors(shift_hours, rng, duration_days=0.12):
    """Six sectors over five years; the transits of each come early or late by its own shift."""
    starts = np.array([0.0, 27.0, 400.0, 740.0, 1500.0, 1800.0])
    time = np.concatenate([np.arange(s, s + 26.0, 2.0 / 1440.0) for s in starts])
    sector = np.searchsorted(starts, time, side="right") - 1
    params = batman.TransitParams()
    params.t0, params.per, params.rp, params.inc = 902.0, 7.0, 0.03, 89.9
    params.a = a_over_rstar(1.41, 7.0)
    params.ecc, params.w, params.u, params.limb_dark = 0.0, 90.0, [0.35, 0.25], "quadratic"
    moved = time - np.asarray(shift_hours)[sector] / 24.0
    model = batman.TransitModel(params, moved, supersample_factor=5, exp_time=2.0 / 1440.0)
    return time, model.light_curve(params) + rng.normal(0.0, 1e-3, time.size), starts


def test_transits_that_come_early_or_late_keep_their_density():
    shifts = [0.0, 1.2, -1.2, 1.0, -1.0, 0.0]
    time, flux, starts = _several_sectors(shifts, np.random.default_rng(3))
    ephemeris = {"period_days": 7.0, "epoch_days": 902.0, "duration_days": 0.17}
    aligned = align_sectors(time, flux, starts, exposure_days=2.0 / 1440.0, **ephemeris)
    assert 24.0 * np.array(aligned.shifts_days) == pytest.approx(shifts, abs=0.6)
    profile = profile_density(aligned.time_days, aligned.flux, aligned.flux_err, depth=1e-3,
                              limb_darkening=(0.35, 0.25), exposure_days=aligned.exposure_days,
                              **ephemeris)
    assert abs(density_consistency(profile, 1.41, 0.25).z_score) < 2.0


def test_aligning_does_not_hide_a_dip_that_lasts_too_long():
    # The same transits, in front of a star ten times denser than the one that made them.
    time, flux, starts = _several_sectors([0.0] * 6, np.random.default_rng(4))
    ephemeris = {"period_days": 7.0, "epoch_days": 902.0, "duration_days": 0.17}
    aligned = align_sectors(time, flux, starts, exposure_days=2.0 / 1440.0, **ephemeris)
    profile = profile_density(aligned.time_days, aligned.flux, aligned.flux_err, depth=1e-3,
                              limb_darkening=(0.35, 0.25), exposure_days=aligned.exposure_days,
                              **ephemeris)
    assert density_consistency(profile, 14.1, 0.25).z_score < -2.0


def test_a_long_v_shaped_dip_on_a_short_period_is_not_explained_by_timing():
    # A variable star: dips of 7.2 h every 1.83 d, seen in four sectors.
    starts = np.array([0.0, 730.0, 1080.0, 1110.0])
    time = np.concatenate([np.arange(s, s + 26.0, 2.0 / 1440.0) for s in starts])
    phase = np.abs((time - 1.0 + 0.915) % 1.83 - 0.915)
    flux = 1.0 - 600e-6 * np.clip(1.0 - phase / 0.15, 0.0, None)
    flux += np.random.default_rng(5).normal(0.0, 4e-4, time.size)
    ephemeris = {"period_days": 1.83, "epoch_days": 1.0, "duration_days": 0.3}
    aligned = align_sectors(time, flux, starts, exposure_days=2.0 / 1440.0, **ephemeris)
    assert aligned.exposure_days < 0.025
    profile = profile_density(aligned.time_days, aligned.flux, aligned.flux_err, depth=3.7e-4,
                              limb_darkening=(0.2, 0.2), exposure_days=aligned.exposure_days,
                              **ephemeris)
    assert density_consistency(profile, 0.12, 0.25).z_score < -2.0
