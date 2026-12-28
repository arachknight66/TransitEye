"""Stellar density implied by transit shape, compared with the catalogue star.

For a circular orbit and a dark companion much less massive than the star, the light curve alone
fixes the stellar density (Seager & Mallen-Ornelas 2003, ApJ 585, 1038, eqs. 3, 7, 8, 9):

    sin^2(pi T23 / P) / sin^2(pi T14 / P) = [(1 - k)^2 - b^2] / [(1 + k)^2 - b^2]
    (a / R*)^2 = [(1 + k)^2 - b^2 (1 - sin^2(pi T14 / P))] / sin^2(pi T14 / P)
    rho* = 3 pi (a / R*)^3 / (G P^2)

with k = Rp / R* = sqrt(depth) for a flat-bottomed, unblended transit. The density is a
property of the *host*: if the signal comes from a blended eclipsing binary, from an eccentric
orbit, or from a companion that is not dark, the implied density disagrees with the catalogue
value (Dawson & Johnson 2012, ApJ 756, 122: rho_obs / rho_true = [(1 + e sin w) / sqrt(1 - e^2)]^3).

The comparison is made in ln(rho) because both errors are multiplicative.

Measured on batman injections (Sun-like host, P = 3.5 d, quadratic limb darkening): inverting a
*trapezoid* fit with the equations above biases rho low by 22-70%, because limb darkening rounds
the transit floor and the trapezoid reads that as a long ingress (large b, small a/R*). The
diagnostic therefore uses the limb-darkened model through ``profile_density``; the analytic
inversion is kept for unblended, flat-bottomed shapes and for tests.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

G_CGS = 6.674_30e-8
R_SUN_CM = 6.957e10
SECONDS_PER_DAY = 86_400.0

# Catalogue uncertainties when the product gives none: TIC-8 logg and radius are typically good to
# ~0.1 dex and ~10% for dwarfs (Stassun et al. 2019, AJ 158, 138). They are combined as if
# independent, which overstates the error slightly because TIC logg is derived from M and R.
DEFAULT_LOGG_SIGMA_DEX = 0.1
DEFAULT_RADIUS_FRACTIONAL_SIGMA = 0.1


@dataclass(frozen=True, slots=True)
class TransitGeometry:
    """Geometry implied by (P, depth, T14, T23) under the dark, circular, unblended model."""

    radius_ratio: float
    impact_parameter: float
    a_over_rstar: float
    stellar_density_gcc: float
    ingress_resolved: bool


def geometry_from_shape(
    period_days: float, depth: float, t14_days: float, t23_days: float
) -> TransitGeometry:
    """Invert the exact Seager & Mallen-Ornelas relations.

    ``ingress_resolved`` is False when T23 = 0 (V shape): the transit is then grazing or its
    ingress is unresolved, b is set to its minimum 1 - k and the density is not constrained.
    """
    if not (period_days > 0 and 0 < depth < 1 and 0 < t14_days < period_days):
        raise ValueError("Need P > 0, 0 < depth < 1 and 0 < T14 < P.")
    if not 0 <= t23_days <= t14_days:
        raise ValueError("Need 0 <= T23 <= T14.")
    k = math.sqrt(depth)
    s14 = math.sin(math.pi * t14_days / period_days) ** 2
    ratio = math.sin(math.pi * t23_days / period_days) ** 2 / s14
    resolved = ratio > 0.0
    if ratio >= 1.0:
        raise ValueError("T23 = T14 implies an infinitely small companion.")
    b2 = ((1 - k) ** 2 - ratio * (1 + k) ** 2) / (1 - ratio)
    b2 = max(b2, 0.0)  # noise can push T23/T14 beyond the b = 0 limit
    a2 = ((1 + k) ** 2 - b2 * (1 - s14)) / s14
    a = math.sqrt(a2)
    period_s = period_days * SECONDS_PER_DAY
    rho = 3.0 * math.pi * a**3 / (G_CGS * period_s**2)
    return TransitGeometry(k, math.sqrt(b2), a, rho, resolved)


def geometry_from_trapezoid(
    period_days: float, depth_ppm: float, duration_hours: float, ingress_fraction: float
) -> TransitGeometry:
    """Geometry from TransitEye's trapezoid parameters.

    The trapezoid's ``ingress_fraction`` f is the ingress time over the half duration, so
    T23 = T14 (1 - f).
    """
    t14 = duration_hours / 24.0
    return geometry_from_shape(period_days, depth_ppm / 1e6, t14, t14 * (1.0 - ingress_fraction))


def catalogue_density_gcc(logg_cgs: float, radius_rsun: float) -> float:
    """rho = 3 g / (4 pi G R), from surface gravity and radius."""
    if not (np.isfinite(logg_cgs) and np.isfinite(radius_rsun) and radius_rsun > 0):
        raise ValueError("logg and radius must be finite, radius positive.")
    gravity = 10.0**logg_cgs
    return 3.0 * gravity / (4.0 * math.pi * G_CGS * radius_rsun * R_SUN_CM)


def catalogue_ln_density_sigma(
    logg_sigma_dex: float | None = None, radius_fractional_sigma: float | None = None
) -> float:
    """sigma of ln(rho_cat) from the logg and radius errors (first order)."""
    sl = DEFAULT_LOGG_SIGMA_DEX if logg_sigma_dex is None else logg_sigma_dex
    sr = DEFAULT_RADIUS_FRACTIONAL_SIGMA if radius_fractional_sigma is None else radius_fractional_sigma
    return math.hypot(math.log(10.0) * sl, sr)


@dataclass(frozen=True, slots=True)
class DensityProfile:
    """Profile likelihood of the host density from a limb-darkened circular transit model.

    ln(rho*) is the parameter of interest; (t0, P, k, b) are profiled out at each fixed rho, with
    a/R* = (G rho P^2 / 3 pi)^(1/3). Profiling over b, which is bounded at 0 and degenerate with
    a/R* at low SNR, is what makes the interval honest: a linearised covariance under-covers badly
    (pull standard deviation 3.9 for k = 0.05 at 1,000 ppm), and profiling over b at fixed b grid
    points instead of over rho misses the density error when b sits at its bound. The 68%
    interval is Delta chi^2 <= 1 after rescaling chi^2 by max(1, reduced chi^2) and by the
    time-averaging red-noise factor beta^2 (Winn et al. 2008, ApJ 683, 1076).
    """

    best_density_gcc: float
    best_impact_parameter: float
    best_radius_ratio: float
    ln_density_lower: float
    ln_density_upper: float
    lower_at_scan_limit: bool
    upper_at_scan_limit: bool
    red_noise_beta: float
    chi2_scale: float


def _noise_sigma(flux: np.ndarray) -> float:
    diffs = np.diff(flux)
    diffs = diffs[np.isfinite(diffs)]
    return 1.4826 * float(np.median(np.abs(diffs - np.median(diffs)))) / math.sqrt(2.0)


def _beta(residuals: np.ndarray, bin_size: int) -> float:
    """Time-averaging red-noise factor at one bin size (>= 1)."""
    n_bins = residuals.size // bin_size
    if bin_size < 2 or n_bins < 5:
        return 1.0
    sigma1 = float(np.std(residuals))
    binned = residuals[: n_bins * bin_size].reshape(n_bins, bin_size).mean(axis=1)
    expected = sigma1 / math.sqrt(bin_size) * math.sqrt(n_bins / (n_bins - 1))
    return max(1.0, float(np.std(binned)) / expected) if expected > 0 else 1.0


def a_over_rstar(density_gcc: float, period_days: float) -> float:
    """Kepler's third law for a companion of negligible mass: a/R* = (G rho P^2 / 3 pi)^(1/3)."""
    return (G_CGS * density_gcc * (period_days * SECONDS_PER_DAY) ** 2 / (3.0 * math.pi)) ** (1 / 3)


# Timing left after ``align_sectors``, as a share of the duration. Moving a dip of squared SNR Q by x
# durations costs it about 2 x Q, so at Q = 36 an error of 9 / 72 = 1/8 either way goes unnoticed.
TIMING_BLUR = 0.25  # of the duration
MAX_TIMING_BLUR = 0.01  # of the period: larger timing variations are rare


@dataclass(frozen=True, slots=True)
class AlignedTransit:
    """All transits of several sectors on top of one another, binned; one event at ``epoch``."""

    time_days: np.ndarray
    flux: np.ndarray
    flux_err: np.ndarray
    exposure_days: float  # exposure, bin width and timing left over, together
    shifts_days: tuple[float, ...]  # per sector


def align_sectors(time_days: np.ndarray, flux: np.ndarray, sector_starts: Sequence[float], *,
                  period_days: float, epoch_days: float, duration_days: float,
                  exposure_days: float, bins_per_transit: int = 30) -> AlignedTransit:
    """Fold several sectors, with a timing offset per sector and per transit, and bin the result.

    Planets pull on one another, and a period is known only so well, so over years they
    can come an hour early or late. Folded on one period they blur into a longer dip, which reads
    as a star of low density. First whole sectors are moved, then single transits, and only where
    that raises the squared SNR of the dip by more than 9; elsewhere the offset is noise and stays
    zero. What timing is left blurs the dip like a long exposure, and is modelled as one. It is
    limited to a hundredth of the period, or long V-shaped dips of a fast variable star would pass.
    """
    time, values = (np.asarray(a, dtype=np.float64) for a in (time_days, flux))
    phase = (time - epoch_days + 0.5 * period_days) % period_days - 0.5 * period_days
    reach = max(0.1, 1.5 * duration_days) + 0.5 * duration_days
    near = np.isfinite(values) & (np.abs(phase) <= min(reach, 0.5 * period_days))
    noise = _noise_sigma(values)
    phase, values = phase[near], values[near]
    offsets = np.linspace(-0.5, 0.5, 41) * duration_days

    def settle(group: np.ndarray) -> float:
        """Move one group of cadences to where its dip is strongest; returns the offset."""
        x, y = phase[group], values[group]
        gains = np.zeros(offsets.size)
        for i, offset in enumerate(offsets):
            distance = np.abs(x - offset)
            inside = distance <= 0.5 * duration_days
            outside = (distance > 0.75 * duration_days) & (distance <= 1.5 * duration_days)
            if inside.sum() >= 10 and outside.sum() >= 10:
                depth = float(y[outside].mean() - y[inside].mean())
                variance = noise**2 * (1.0 / inside.sum() + 1.0 / outside.sum())
                gains[i] = max(depth, 0.0) ** 2 / variance
        best = int(np.argmax(gains))
        if gains[best] - gains[offsets.size // 2] <= 9.0:
            return 0.0
        phase[group] -= offsets[best]
        return float(offsets[best])

    sector = np.searchsorted(np.asarray(sector_starts), time[near], side="right")
    shifts = [settle(sector == number) for number in range(1, len(sector_starts) + 1)]
    cycle = np.floor((time[near] - epoch_days) / period_days + 0.5)
    for number in np.unique(cycle):
        settle(cycle == number)
    width = max(duration_days / bins_per_transit, exposure_days)
    blur = min(TIMING_BLUR * duration_days, MAX_TIMING_BLUR * period_days)
    index = np.floor(phase / width).astype(np.int64)
    bins, inverse, count = np.unique(index, return_inverse=True, return_counts=True)
    return AlignedTransit(
        epoch_days + np.bincount(inverse, phase) / count, np.bincount(inverse, values) / count,
        noise / np.sqrt(count),
        math.sqrt(exposure_days**2 + width**2 + blur**2), tuple(shifts))


def profile_density(
    time_days: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray | None,
    *,
    period_days: float,
    epoch_days: float,
    duration_days: float,
    depth: float,
    limb_darkening: tuple[float, float],
    exposure_days: float,
    scan_limit_ln: float = 3.0,
) -> DensityProfile:
    """Return the maximum-likelihood host density and its 68% profile-likelihood interval."""
    import batman
    from scipy.optimize import brentq, least_squares, minimize_scalar

    if not (period_days > 0 and duration_days > 0 and 0 < depth < 1):
        raise ValueError("Need positive period and duration and 0 < depth < 1.")
    phase = ((time_days - epoch_days + 0.5 * period_days) % period_days) - 0.5 * period_days
    window = np.abs(phase) <= max(0.1, 1.5 * duration_days)
    t = np.asarray(time_days[window], dtype=np.float64)
    f = np.asarray(flux[window], dtype=np.float64)
    if flux_err is not None:
        sigma = np.asarray(flux_err[window], dtype=np.float64)
        sigma = np.where(np.isfinite(sigma) & (sigma > 0), sigma, np.nanmedian(sigma))
    else:
        sigma = np.full(t.size, _noise_sigma(np.asarray(flux, dtype=np.float64)))
    if t.size < 20 or not np.all(sigma > 0):
        raise ValueError("Too few in-window cadences or no usable noise estimate.")

    k0 = math.sqrt(depth)
    params = batman.TransitParams()
    params.t0, params.per, params.rp, params.a, params.inc = epoch_days, period_days, k0, 10.0, 90.0
    params.ecc, params.w, params.u, params.limb_dark = 0.0, 90.0, list(limb_darkening), "quadratic"
    model = batman.TransitModel(params, t, supersample_factor=5, exp_time=exposure_days)

    def light_curve(t0: float, per: float, k: float, b: float, ln_rho: float) -> np.ndarray:
        a = a_over_rstar(math.exp(ln_rho), per)
        params.t0, params.per, params.rp, params.a = t0, per, k, a
        params.inc = math.degrees(math.acos(min(1.0, b / a)))
        return model.light_curve(params)

    lo4 = [epoch_days - 0.05 * period_days, 0.99 * period_days, 1e-3, 0.0]
    hi4 = [epoch_days + 0.05 * period_days, 1.01 * period_days, 0.6, 1.5]

    def profile(ln_rho: float, start: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        # The inner minimum over b is multimodal near grazing geometry; a single warm start can
        # stay on the wrong branch, overstate chi^2 and narrow the interval. Restart from fixed b.
        best_res = None
        for b0 in (None, 0.1, 0.5, 0.9):
            x0 = np.array(start, dtype=np.float64)
            if b0 is not None:
                if abs(x0[3] - b0) < 0.15:
                    continue
                x0[3] = b0
            res = least_squares(lambda p: (f - light_curve(*p, ln_rho)) / sigma,
                                np.clip(x0, lo4, hi4), bounds=(lo4, hi4), x_scale="jac",
                                max_nfev=200)
            if best_res is None or res.cost < best_res.cost:
                best_res = res
        assert best_res is not None
        return 2.0 * best_res.cost, best_res.x, best_res.fun * sigma

    # Global fit from several impact parameters: the b - rho valley can hold two minima.
    a_guess = max(1.5, period_days / (math.pi * duration_days))
    ln_rho_guess = math.log(3.0 * math.pi * a_guess**3 / (G_CGS * (period_days * SECONDS_PER_DAY) ** 2))
    best: tuple[float, np.ndarray] | None = None
    for b0 in (0.1, 0.5, 0.85):
        start = np.array([epoch_days, period_days, k0, b0, ln_rho_guess])
        res = least_squares(lambda p: (f - light_curve(*p)) / sigma, start,
                            bounds=(lo4 + [ln_rho_guess - 6], hi4 + [ln_rho_guess + 6]),
                            x_scale="jac", max_nfev=300)
        if best is None or 2.0 * res.cost < best[0]:
            best = (2.0 * res.cost, res.x)
    assert best is not None
    _, x_best = best
    # The joint fit can stop short of the minimum along the b - rho valley; an interval measured
    # from a point above the minimum is shifted and too narrow. Minimise the profile itself.
    start4 = x_best[:4]
    refine = minimize_scalar(lambda v: profile(v, start4)[0],
                             bounds=(float(x_best[4]) - 0.7, float(x_best[4]) + 0.7),
                             method="bounded", options={"xatol": 1e-3})
    ln_rho_best = float(refine.x)
    chi2_min, nuisance, residual = profile(ln_rho_best, start4)

    s2 = max(1.0, chi2_min / max(1, t.size - 5))
    cadence = float(np.median(np.diff(time_days))) if time_days.size > 1 else duration_days
    beta = _beta(residual, max(1, int(round(duration_days / max(cadence, 1e-6)))))
    scale = s2 * beta**2

    def crossing(direction: int) -> tuple[float, bool]:
        step, previous, start = 0.02, ln_rho_best, nuisance
        while abs(previous - ln_rho_best) < scan_limit_ln:
            trial = previous + direction * step
            chi2, x, _ = profile(trial, start)
            if (chi2 - chi2_min) / scale > 1.0:
                root = brentq(lambda v, s0=start: (profile(v, s0)[0] - chi2_min) / scale - 1.0,
                              min(previous, trial), max(previous, trial), xtol=1e-3)
                return float(root), False
            previous, start, step = trial, x, step * 1.5
        return float(previous), True

    ln_lo, lo_edge = crossing(-1)
    ln_hi, hi_edge = crossing(+1)
    return DensityProfile(
        best_density_gcc=math.exp(ln_rho_best),
        best_impact_parameter=float(nuisance[3]),
        best_radius_ratio=float(nuisance[2]),
        ln_density_lower=ln_lo, ln_density_upper=ln_hi,
        lower_at_scan_limit=lo_edge, upper_at_scan_limit=hi_edge,
        red_noise_beta=beta, chi2_scale=scale,
    )


@dataclass(frozen=True, slots=True)
class DensityConsistency:
    """ln(rho_obs / rho_cat), its 1-sigma error and z score, and the implied companion radius."""

    observed_density_gcc: float
    catalogue_density_gcc: float
    ln_ratio: float
    ln_ratio_sigma: float
    z_score: float
    companion_radius_rearth: float | None
    observed_interval_at_scan_limit: bool


R_EARTH_PER_RSUN = 109.08


def density_consistency(
    profile: DensityProfile,
    catalogue_gcc: float,
    catalogue_ln_sigma: float,
    stellar_radius_rsun: float | None = None,
    dilution: float | None = None,
) -> DensityConsistency:
    """Compare the profiled density with the catalogue density.

    The observed error is the profile half-width on the side facing the catalogue value (the
    interval is asymmetric when b is near 0). ``dilution`` is the fraction of aperture flux from
    the target (CROWDSAP) for SAP photometry; the true radius ratio is k / sqrt(dilution).
    """
    if catalogue_gcc <= 0 or catalogue_ln_sigma < 0:
        raise ValueError("Catalogue density must be positive and its error nonnegative.")
    ln_best = math.log(profile.best_density_gcc)
    ln_ratio = ln_best - math.log(catalogue_gcc)
    half = (ln_best - profile.ln_density_lower) if ln_ratio > 0 else (profile.ln_density_upper - ln_best)
    sigma = math.hypot(max(half, 0.0), catalogue_ln_sigma)
    radius = None
    if stellar_radius_rsun is not None and np.isfinite(stellar_radius_rsun) and stellar_radius_rsun > 0:
        k = profile.best_radius_ratio
        if dilution is not None and 0 < dilution <= 1:
            k = k / math.sqrt(dilution)
        radius = k * stellar_radius_rsun * R_EARTH_PER_RSUN
    return DensityConsistency(
        observed_density_gcc=profile.best_density_gcc,
        catalogue_density_gcc=catalogue_gcc,
        ln_ratio=ln_ratio,
        ln_ratio_sigma=sigma,
        z_score=ln_ratio / sigma if sigma > 0 else math.copysign(math.inf, ln_ratio),
        companion_radius_rearth=radius,
        observed_interval_at_scan_limit=profile.lower_at_scan_limit or profile.upper_at_scan_limit,
    )
