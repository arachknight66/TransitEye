"""Exposure-integrated trapezoid fitting and optional batman limb-darkened transit refinement."""

from __future__ import annotations

from dataclasses import dataclass

import batman
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from transiteye.domain.models import Candidate

# Robust-loss scale for the bounded least-squares fits, in units of the per-cadence noise sigma.
# Residuals beyond ~3 sigma are down-weighted (soft-L1); inside they are fitted by least squares.
# ``None`` reproduces the historical constants (0.1 for the trapezoid, 1.0 for batman) applied to
# sigma-weighted residuals. Those make the loss effectively L1 at every cadence, which converges
# slowly and fails at max_nfev on sharp-edged (box-like) transits.
DEFAULT_ROBUST_SCALE_SIGMA = 3.0


def _robust_f_scale(
    flux: NDArray[np.float64],
    flux_err: NDArray[np.float64] | None,
    robust_scale_sigma: float | None,
    legacy_value: float,
) -> float:
    """Return ``f_scale`` for ``least_squares`` in the units of the fitted residuals."""
    if robust_scale_sigma is None:
        return legacy_value
    if not np.isfinite(robust_scale_sigma) or robust_scale_sigma <= 0:
        raise ValueError("robust_scale_sigma must be finite and positive, or None for legacy.")
    if flux_err is not None:
        return float(robust_scale_sigma)  # residuals are already in sigma units
    # Unweighted residuals are in flux units: estimate sigma from point-to-point scatter, which
    # is insensitive to the transit and to slow trends.
    diffs = np.diff(np.asarray(flux, dtype=np.float64))
    diffs = diffs[np.isfinite(diffs)]
    sigma = 1.4826 * float(np.median(np.abs(diffs - np.median(diffs)))) / np.sqrt(2.0) if diffs.size else 0.0
    return float(robust_scale_sigma * sigma) if sigma > 0 else legacy_value


@dataclass(frozen=True, slots=True)
class RefinedCandidate:
    """Refined parameter estimates and model curves for a detected candidate."""

    candidate: Candidate
    period_days: float
    epoch_days: float
    duration_hours: float
    measured_depth_ppm: float
    dilution_corrected_depth_ppm: float | None
    ingress_fraction: float
    chi2_reduced: float
    bic: float
    batman_delta_bic: float | None
    phase_coverage: float
    trapezoid_model_curve: NDArray[np.float64]
    batman_model_curve: NDArray[np.float64] | None
    exposure_days: float = 2.0 / 1440.0
    robust_scale_sigma: float | None = DEFAULT_ROBUST_SCALE_SIGMA
    # Trapezoid parameters whose optimum lies on a box bound (see ``parameters_at_bounds``).
    # A bound-limited optimum is not a stationary point of the likelihood, so its value and any
    # interval derived from it describe the prior box, not the data.
    parameters_at_bounds: tuple[str, ...] = ()


def evaluate_trapezoid(
    time_days: NDArray[np.float64],
    epoch_days: float,
    period_days: float,
    duration_days: float,
    depth: float,
    ingress_fraction: float,
    baseline: float = 1.0,
    supersample: int = 5,
    exposure_days: float = 2.0 / 1440.0,
) -> NDArray[np.float64]:
    """Evaluate a symmetric trapezoid with an exact periodic boxcar average.

    duration_days: Total transit duration (T1 to T4).
    ingress_fraction: Fraction of half-duration spent in ingress/egress (in [0, 1]).
    supersample <= 1 selects instantaneous samples; larger values select the exact integral.
    """
    if period_days <= 0 or duration_days <= 0 or not 0 <= ingress_fraction <= 1:
        raise ValueError("Period and duration must be positive and ingress fraction must be in [0, 1].")
    if supersample > 1:
        if not np.isfinite(exposure_days) or exposure_days <= 0:
            raise ValueError("Exposure must be finite and positive for integrated samples.")
        half_duration = 0.5 * duration_days
        ingress = ingress_fraction * half_duration
        flat_end = half_duration - ingress

        def area_from_center(phase: NDArray[np.float64]) -> NDArray[np.float64]:
            distance = np.minimum(np.abs(phase), half_duration)
            area = np.minimum(distance, flat_end)
            if ingress > 0:
                ramp = np.maximum(distance - flat_end, 0.0)
                area = area + ramp - ramp * ramp / (2.0 * ingress)
            return np.sign(phase) * area

        area_per_period = 2.0 * float(area_from_center(np.array([0.5 * period_days]))[0])

        def cumulative(times: NDArray[np.float64]) -> NDArray[np.float64]:
            relative = times - epoch_days
            cycles = np.floor((relative + 0.5 * period_days) / period_days)
            phase = relative - cycles * period_days
            return cycles * area_per_period + area_from_center(phase)

        integrated_dip = (
            cumulative(time_days + 0.5 * exposure_days)
            - cumulative(time_days - 0.5 * exposure_days)
        ) / exposure_days
        return np.asarray(baseline - depth * integrated_dip, dtype=np.float64)

    offsets = np.array([0.0])

    # Broadcast evaluation over sub-exposure offsets
    # time shape: (N,), offsets shape: (S,) -> (N, S)
    t_mesh = time_days[:, np.newaxis] + offsets[np.newaxis, :]
    half_dur = 0.5 * duration_days
    t_ing = ingress_fraction * half_dur
    t_flat = max(0.0, half_dur - t_ing)

    phase = ((t_mesh - epoch_days + 0.5 * period_days) % period_days) - 0.5 * period_days
    abs_phase = np.abs(phase)

    # Default out of transit is baseline
    flux_mesh = np.full_like(t_mesh, baseline)

    # In flat bottom
    flat_mask = abs_phase <= t_flat
    flux_mesh[flat_mask] = baseline - depth

    # In ingress / egress ramp
    ramp_mask = (abs_phase > t_flat) & (abs_phase < half_dur)
    if t_ing > 0:
        ramp_factor = (half_dur - abs_phase[ramp_mask]) / t_ing
        flux_mesh[ramp_mask] = baseline - depth * ramp_factor

    # Average over sub-exposure offsets
    return np.mean(flux_mesh, axis=1)


TRAPEZOID_PARAMETERS = ("epoch_days", "period_days", "duration_days", "depth", "ingress_fraction", "baseline")
# Shape parameters at their box edge describe a box-like (or V-like) profile; that is a
# legitimate optimum, so they are recorded but do not by themselves raise ``fit_at_bound``.
SHAPE_PARAMETERS = frozenset({"ingress_fraction"})
BOUND_RELATIVE_TOLERANCE = 1e-6


def parameters_at_bounds(
    x: NDArray[np.float64] | list[float],
    lower: list[float],
    upper: list[float],
    names: tuple[str, ...] = TRAPEZOID_PARAMETERS,
    rtol: float = BOUND_RELATIVE_TOLERANCE,
) -> tuple[str, ...]:
    """Return the names of parameters within ``rtol`` of the box width from a bound."""
    hits = []
    for name, value, lo, hi in zip(names, x, lower, upper, strict=True):
        tolerance = rtol * max(hi - lo, np.finfo(float).tiny)
        if value - lo <= tolerance or hi - value <= tolerance:
            hits.append(name)
    return tuple(hits)


def fit_trapezoid(
    time_days: NDArray[np.float64],
    flux: NDArray[np.float64],
    flux_err: NDArray[np.float64] | None,
    init_epoch: float,
    init_period: float,
    init_duration_hours: float,
    init_depth_ppm: float,
    exposure_days: float = 2.0 / 1440.0,
    robust_scale_sigma: float | None = DEFAULT_ROBUST_SCALE_SIGMA,
) -> tuple[dict[str, float], NDArray[np.float64], float, float]:
    """Fit a symmetrical trapezoid model using bounded non-linear least squares."""
    params, model_curve, chi2_nu, bic, _ = _fit_trapezoid_with_bounds(
        time_days, flux, flux_err, init_epoch, init_period, init_duration_hours, init_depth_ppm,
        exposure_days=exposure_days, robust_scale_sigma=robust_scale_sigma,
    )
    return params, model_curve, chi2_nu, bic


def _fit_trapezoid_with_bounds(
    time_days: NDArray[np.float64],
    flux: NDArray[np.float64],
    flux_err: NDArray[np.float64] | None,
    init_epoch: float,
    init_period: float,
    init_duration_hours: float,
    init_depth_ppm: float,
    exposure_days: float = 2.0 / 1440.0,
    robust_scale_sigma: float | None = DEFAULT_ROBUST_SCALE_SIGMA,
) -> tuple[dict[str, float], NDArray[np.float64], float, float, tuple[str, ...]]:
    """Trapezoid fit that also reports which parameters ended on a box bound."""
    if not np.isfinite(init_depth_ppm) or not 0.0 <= init_depth_ppm <= 1_000_000.0:
        raise ValueError("initial depth must be finite and between 0 and 1,000,000 ppm")
    weights = 1.0 / flux_err if flux_err is not None else np.ones_like(flux)
    weights = np.where(weights <= 0, 1.0, weights)

    init_dur_days = init_duration_hours / 24.0
    init_depth = max(1e-5, init_depth_ppm / 1e6)

    # Window optimization: fit on near-transit cadences for 50x speedup
    phase_init = ((time_days - init_epoch + 0.5 * init_period) % init_period) - 0.5 * init_period
    near_mask = np.abs(phase_init) <= max(0.1, 3.5 * init_dur_days)
    if np.sum(near_mask) < 15:
        near_mask = np.ones_like(time_days, dtype=bool)

    t_fit = time_days[near_mask]
    f_fit = flux[near_mask]
    w_fit = weights[near_mask]

    # Initial vector: [epoch, period, duration_days, depth, ingress_frac, baseline]
    p0 = [init_epoch, init_period, init_dur_days, init_depth, 0.2, 1.0]

    bounds_lower = [
        init_epoch - 0.2 * init_period,
        0.8 * init_period,
        max(1e-3, 0.2 * init_dur_days),
        0.0,
        0.01,
        0.95,
    ]
    bounds_upper = [
        init_epoch + 0.2 * init_period,
        1.2 * init_period,
        max(1e-2, 3.0 * init_dur_days),
        1.0,
        0.99,
        1.05,
    ]

    def residual(p: list[float]) -> np.ndarray:
        model = evaluate_trapezoid(
            t_fit,
            epoch_days=p[0],
            period_days=p[1],
            duration_days=p[2],
            depth=p[3],
            ingress_fraction=p[4],
            baseline=p[5],
            exposure_days=exposure_days,
        )
        return (f_fit - model) * w_fit

    res = least_squares(
        residual,
        p0,
        bounds=(bounds_lower, bounds_upper),
        loss="soft_l1",
        f_scale=_robust_f_scale(f_fit, flux_err, robust_scale_sigma, 0.1),
        max_nfev=300,
    )
    if not res.success:
        raise RuntimeError(f"trapezoid optimizer did not converge: {res.message}")
    p_opt = res.x

    model_curve = evaluate_trapezoid(
        time_days,
        epoch_days=p_opt[0],
        period_days=p_opt[1],
        duration_days=p_opt[2],
        depth=p_opt[3],
        ingress_fraction=p_opt[4],
        baseline=p_opt[5],
        exposure_days=exposure_days,
    )

    n_data = len(flux)
    n_params = len(p_opt)
    chi2 = float(np.sum(((flux - model_curve) * weights) ** 2))
    chi2_nu = chi2 / max(1, n_data - n_params)
    bic = float(chi2 + n_params * np.log(max(1, n_data)))

    params = {
        "epoch_days": float(p_opt[0]),
        "period_days": float(p_opt[1]),
        "duration_hours": float(p_opt[2] * 24.0),
        "depth_ppm": float(p_opt[3] * 1e6),
        "ingress_fraction": float(p_opt[4]),
        "baseline": float(p_opt[5]),
    }
    return params, model_curve, chi2_nu, bic, parameters_at_bounds(p_opt, bounds_lower, bounds_upper)


def estimate_limb_darkening_coefficients(
    teff: float | None = None,
    logg: float | None = None,
) -> tuple[float, float]:
    """Estimate quadratic limb-darkening coefficients (u1, u2) for the TESS bandpass.

    Approximated from Claret (2018) PHOENIX/ATLAS tables across stellar effective temperature:
    - Cool M/K dwarfs (Teff < 4000 K): strong limb darkening (u1 ~ 0.48, u2 ~ 0.28)
    - Intermediate K/G stars (4000 <= Teff < 6000 K): solar-like (u1 ~ 0.32, u2 ~ 0.26)
    - Hot F/A stars (Teff >= 6000 K): weaker limb darkening (u1 ~ 0.22, u2 ~ 0.24)
    Default fallback when Teff is unspecified: (0.30, 0.22).
    """
    if teff is None or np.isnan(teff) or teff <= 0:
        return 0.30, 0.22

    if teff < 3800.0:
        return 0.48, 0.28
    if teff < 4500.0:
        return 0.40, 0.27
    if teff < 6000.0:
        return 0.32, 0.26
    if teff < 7500.0:
        return 0.25, 0.24
    return 0.18, 0.22


def fit_batman_refinement(
    time_days: NDArray[np.float64],
    flux: NDArray[np.float64],
    flux_err: NDArray[np.float64] | None,
    init_epoch: float,
    init_period: float,
    init_duration_days: float,
    init_depth: float,
    u_coeffs: tuple[float, float] = (0.30, 0.22),
    exposure_days: float = 2.0 / 1440.0,
    robust_scale_sigma: float | None = DEFAULT_ROBUST_SCALE_SIGMA,
) -> tuple[dict[str, float], NDArray[np.float64], float] | None:
    """Refine candidate parameters using batman quadratic limb-darkened transit model."""
    weights = 1.0 / flux_err if flux_err is not None else np.ones_like(flux)
    weights = np.where(weights <= 0, 1.0, weights)

    # Initial Rp/Rstar approximation
    init_rp = np.sqrt(max(1e-6, init_depth))

    # Rough estimate of semi-major axis (a/Rstar) from period and duration:
    # duration = P/pi * arcsin(Rstar/a * sqrt((1+rp)^2 - b^2))
    # For b=0, a/Rstar ~ P / (pi * duration)
    init_a = max(2.0, init_period / (np.pi * max(1e-3, init_duration_days)))

    # Parameter vector to optimize: [t0, period, rp, a, inc]
    p0 = [init_epoch, init_period, init_rp, init_a, 88.0]
    bounds_lower = [init_epoch - 0.1 * init_period, 0.9 * init_period, 0.001, 1.5, 60.0]
    bounds_upper = [init_epoch + 0.1 * init_period, 1.1 * init_period, 0.5, 200.0, 90.0]

    u_list = [float(u_coeffs[0]), float(u_coeffs[1])]

    def residual(p: list[float]) -> np.ndarray:
        params = batman.TransitParams()
        params.t0 = p[0]
        params.per = p[1]
        params.rp = p[2]
        params.a = p[3]
        params.inc = p[4]
        params.ecc = 0.0
        params.w = 90.0
        params.u = u_list
        params.limb_dark = "quadratic"

        model = batman.TransitModel(params, time_days, supersample_factor=5, exp_time=exposure_days)
        m_flux = model.light_curve(params)
        return (flux - m_flux) * weights

    try:
        res = least_squares(
            residual,
            p0,
            bounds=(bounds_lower, bounds_upper),
            loss="soft_l1",
            f_scale=_robust_f_scale(flux, flux_err, robust_scale_sigma, 1.0),
            max_nfev=200,
        )
        if not res.success:
            return None
        p_opt = res.x

        params = batman.TransitParams()
        params.t0 = p_opt[0]
        params.per = p_opt[1]
        params.rp = p_opt[2]
        params.a = p_opt[3]
        params.inc = p_opt[4]
        params.ecc = 0.0
        params.w = 90.0
        params.u = u_list
        params.limb_dark = "quadratic"
        model_obj = batman.TransitModel(params, time_days, supersample_factor=5, exp_time=exposure_days)
        model_curve = model_obj.light_curve(params)

        n_data = len(flux)
        n_params = len(p_opt)
        chi2 = float(np.sum(((flux - model_curve) * weights) ** 2))
        bic = float(chi2 + n_params * np.log(max(1, n_data)))

        res_dict = {
            "epoch_days": float(p_opt[0]),
            "period_days": float(p_opt[1]),
            "rp_rstar": float(p_opt[2]),
            "a_rstar": float(p_opt[3]),
            "inc_deg": float(p_opt[4]),
        }
        return res_dict, model_curve, bic
    except Exception:
        return None


def compute_phase_coverage(
    time_days: NDArray[np.float64],
    epoch_days: float,
    period_days: float,
    duration_days: float,
    n_bins: int = 20,
) -> float:
    """Compute fraction of in-transit phase bins that contain at least one observation."""
    half_dur = 0.5 * duration_days
    phase = ((time_days - epoch_days + 0.5 * period_days) % period_days) - 0.5 * period_days
    in_transit_phases = phase[np.abs(phase) <= half_dur] / half_dur  # in [-1, 1]

    if len(in_transit_phases) == 0:
        return 0.0

    bins = np.linspace(-1.0, 1.0, n_bins + 1)
    counts, _ = np.histogram(in_transit_phases, bins=bins)
    occupied = np.count_nonzero(counts > 0)
    return float(occupied / n_bins)


def crowding_correction_factor(flux_kind: str, crowdsap: float | None) -> float | None:
    """Return the CROWDSAP factor to divide into a measured depth, or None if inapplicable.

    SPOC PDCSAP flux has already been corrected for crowding (CROWDSAP) and the aperture flux
    fraction (FLFRCSAP). Dividing its depths by CROWDSAP again would double-correct, so the
    correction applies only to simple-aperture (SAP) flux.
    """
    if flux_kind.strip().upper() != "SAP_FLUX":
        return None
    if crowdsap is None or not np.isfinite(crowdsap) or not 0.0 < crowdsap <= 1.0:
        return None
    return float(crowdsap)


def refine_candidate(
    candidate: Candidate,
    time_days: NDArray[np.float64],
    flux_detrended: NDArray[np.float64],
    flux_err: NDArray[np.float64] | None,
    crowdsap: float | None = None,
    batman_snr_threshold: float = 7.0,
    teff: float | None = None,
    logg: float | None = None,
    exposure_days: float = 2.0 / 1440.0,
    robust_scale_sigma: float | None = DEFAULT_ROBUST_SCALE_SIGMA,
) -> RefinedCandidate:
    """Refine detected candidate with trapezoid fitting and optional batman refinement."""
    trap_params, trap_curve, chi2_nu, trap_bic, bound_hits = _fit_trapezoid_with_bounds(
        time_days,
        flux_detrended,
        flux_err,
        init_epoch=candidate.epoch_days or 0.0,
        init_period=candidate.period_days or 1.0,
        init_duration_hours=candidate.duration_hours or 2.0,
        init_depth_ppm=candidate.depth_ppm or 1000.0,
        exposure_days=exposure_days,
        robust_scale_sigma=robust_scale_sigma,
    )

    # Optional batman refinement for transit-like candidates with SNR >= batman_snr_threshold
    batman_res = None
    batman_delta_bic = None
    batman_curve = None
    if (candidate.detection_snr or 0.0) >= batman_snr_threshold and trap_params["ingress_fraction"] < 0.8:
        u_coeffs = estimate_limb_darkening_coefficients(teff, logg)
        batman_res = fit_batman_refinement(
            time_days,
            flux_detrended,
            flux_err,
            init_epoch=trap_params["epoch_days"],
            init_period=trap_params["period_days"],
            init_duration_days=trap_params["duration_hours"] / 24.0,
            init_depth=trap_params["depth_ppm"] / 1e6,
            u_coeffs=u_coeffs,
            exposure_days=exposure_days,
            robust_scale_sigma=robust_scale_sigma,
        )
        if batman_res is not None:
            _, batman_curve, batman_bic = batman_res
            batman_delta_bic = float(batman_bic - trap_bic)

    # Dilution correction from CROWDSAP
    measured_depth = trap_params["depth_ppm"]
    dilution_corrected_depth = None
    if crowdsap is not None and 0.0 < crowdsap <= 1.0:
        dilution_corrected_depth = float(measured_depth / crowdsap)

    # Phase coverage in transit
    coverage = compute_phase_coverage(
        time_days,
        epoch_days=trap_params["epoch_days"],
        period_days=trap_params["period_days"],
        duration_days=trap_params["duration_hours"] / 24.0,
    )

    return RefinedCandidate(
        candidate=candidate,
        period_days=trap_params["period_days"],
        epoch_days=trap_params["epoch_days"],
        duration_hours=trap_params["duration_hours"],
        measured_depth_ppm=measured_depth,
        dilution_corrected_depth_ppm=dilution_corrected_depth,
        ingress_fraction=trap_params["ingress_fraction"],
        chi2_reduced=chi2_nu,
        bic=trap_bic,
        batman_delta_bic=batman_delta_bic,
        phase_coverage=coverage,
        trapezoid_model_curve=trap_curve,
        batman_model_curve=batman_curve,
        exposure_days=exposure_days,
        robust_scale_sigma=robust_scale_sigma,
        parameters_at_bounds=bound_hits,
    )
