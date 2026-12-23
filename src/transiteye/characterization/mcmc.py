"""Posterior sampling of a physical transit model with an autocorrelation-time convergence check.

Model: circular orbit, quadratic limb darkening (batman), integrated over the product exposure.
Parameters (sampled vector):

    T0 [d], P [d], k = Rp/R*, b, ln T14 [d], q1, q2, ln beta, f0

* The full duration T14 is sampled instead of the stellar density because the data constrain it
  directly; sampling ln rho* leaves the strongly curved b-rho*-k degeneracy in the chain (tau of
  about 1,000 steps in tests, against about 100 with T14). For a circular orbit
  ``sin(pi T14 / P) = sqrt((1 + k)^2 - b^2) / (a/R* sin i)`` and ``a sin i`` combine to
  ``(a/R*)^2 = ((1 + k)^2 - b^2) / sin^2(pi T14 / P) + b^2``; ``cos i = b / (a/R*)``, and the stellar
  density ``rho* = 3 pi (a/R*)^3 / (G P^2)`` is derived (a vetting diagnostic against the TIC).
  The implied prior on rho* is not uniform; it is reported as a posterior, not assumed.
* Limb darkening uses Kipping (2013) ``q1, q2 ~ U(0, 1)``, which covers exactly the physical
  quadratic coefficients with a uniform prior: ``u1 = 2 sqrt(q1) q2``, ``u2 = sqrt(q1)(1 - 2 q2)``.
* The likelihood is Gaussian with per-point standard deviation ``beta * err``, a free error scale
  (log-uniform in [0.2, 5]). An additive jitter was tried first: when the errors are adequate its
  posterior runs to the lower bound, a long flat direction that slowed mixing for every parameter.
  ``f0`` is the out-of-transit level of the detrended flux.

* Correlated noise (2026-12-23). A Gaussian likelihood with independent points underestimates every
  error when the noise drifts over hours: ``beta`` only absorbs the point-to-point scatter. The
  log-likelihood is therefore divided by ``F^2``, where ``F >= 1`` is the ratio of the measured
  scatter of out-of-transit averages, over ingress-like to transit-like times, to the white-noise
  expectation (Pont et al. 2006; the time-averaging method of Winn et al. 2008). This widens every
  interval by F and leaves the optimum unchanged. Inflating the errors instead would do nothing,
  because ``beta`` is free and would shrink to cancel it. F describes noise that averages down more
  slowly than white noise; it does not cover dilution, spots crossed in transit or a wrong model.

Priors are uniform on the bounds in ``bounds_ok`` (log-uniform for T14 and beta). The sampler is
emcee's affine-invariant ensemble (Goodman & Weare 2010; Foreman-Mackey et al. 2013).

Convergence (the check cannot be skipped): the chain is extended in blocks; after each block the
integrated autocorrelation time tau of every parameter is estimated (emcee's windowed estimator,
Sokal 1997). Sampling stops when the chain is longer than ``50 tau_max`` and every tau changed by
less than 5% since the previous block (a 1% tolerance was never met within 60,000 steps in tests:
the estimator's own scatter between 2,000-step blocks is a few per cent). Burn-in is ``5 tau_max`` and the posterior is thinned by
``tau_min / 2``. If ``max_steps`` is reached first the result is returned with
``converged=False``; callers must not report it as a converged posterior.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import batman
import numpy as np
from numpy.typing import NDArray

from transiteye.evaluation.physical_injection import G_CGS, SECONDS_PER_DAY


def _moves():
    import emcee

    return emcee.moves.StretchMove()


QUANTILES = (2.5, 16.0, 50.0, 84.0, 97.5)
MAX_ERROR_SCALE = 5.0
MISFIT_FLAG = "model_misfit_error_scale_at_ceiling"
GRAZING_FLAG = "grazing_or_degenerate_impact_parameter"
PARAMETERS = ("t0", "period", "k", "b", "ln_t14", "q1", "q2", "ln_error_scale", "f0")


@dataclass(frozen=True, slots=True)
class McmcSettings:
    walkers_per_dim: int = 4
    block_steps: int = 2000
    max_steps: int = 60000
    tau_factor: float = 50.0
    tau_tolerance: float = 0.05
    window_durations: float = 2.0
    red_noise: bool = True  # divide the log-likelihood by F^2 (see the module docstring)
    seed: int = 0


@dataclass(frozen=True, slots=True)
class McmcResult:
    converged: bool
    steps: int
    walkers: int
    tau: dict[str, float]
    acceptance_fraction: float
    burn_in: int
    thin: int
    samples: int
    summary: dict[str, tuple[float, ...]]  # 2.5th, 16th, 50th, 84th, 97.5th percentiles
    flags: tuple[str, ...] = field(default_factory=tuple)
    # Highest-posterior-density intervals (lo68, hi68, lo95, hi95). Equal-tailed intervals
    # exclude a truth that sits at the edge of the posterior's support by construction (b = 0,
    # where rho* is at its maximum for a given T14); the shortest interval does not.
    hpd: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    red_noise_factor: float = 1.0


def hpd_interval(samples: NDArray[np.float64] | list[float], mass: float) -> tuple[float, float]:
    """Shortest interval containing ``mass`` of the samples (unimodal posteriors)."""
    values = np.sort(np.asarray(samples, dtype=np.float64))
    n = values.size
    if n == 0:
        return (math.nan, math.nan)
    width = max(1, int(math.ceil(mass * n)))
    if width >= n:
        return (float(values[0]), float(values[-1]))
    spans = values[width - 1:] - values[: n - width + 1]
    start = int(np.argmin(spans))
    return (float(values[start]), float(values[start + width - 1]))


def red_noise_factor(time: NDArray[np.float64], flux: NDArray[np.float64], period: float,
                     epoch: float, duration_days: float) -> float:
    """Excess scatter F >= 1 of averaged out-of-transit flux over the white-noise expectation.

    Averages are taken in bins of 0.25, 0.5 and 1 transit durations (ingress to full transit) and
    the largest excess is returned. Timescales with fewer than 20 usable bins are skipped.
    """
    phase = (time - epoch + 0.5 * period) % period - 0.5 * period
    keep = np.isfinite(time) & np.isfinite(flux) & (np.abs(phase) > 0.75 * duration_days)
    t, f = time[keep], flux[keep]
    if t.size < 100:
        return 1.0
    cadence = float(np.median(np.diff(t)))

    def spread(values: NDArray[np.float64]) -> float:
        return 1.4826 * float(np.median(np.abs(values - np.median(values))))

    # Point-to-point scatter: the part of the noise that is white at the cadence.
    white = spread(np.diff(f)) / math.sqrt(2.0)
    if not white > 0:
        return 1.0
    factor = 1.0
    for fraction in (0.25, 0.5, 1.0):
        width = fraction * duration_days
        expected = width / cadence
        if expected < 2:
            continue
        index = np.floor((t - t[0]) / width).astype(np.int64)
        counts = np.bincount(index)
        usable = counts >= 0.5 * expected
        if np.count_nonzero(usable) < 20:
            continue
        means = np.bincount(index, weights=f)[usable] / counts[usable]
        # Each mean is scaled by its own count, so partly filled bins do not add scatter.
        scaled = (means - np.median(means)) * np.sqrt(counts[usable])
        factor = max(factor, spread(scaled) / white)
    return factor


def _a_over_rstar(period_days: float, rho_gcc: float) -> float:
    return (G_CGS * rho_gcc * (period_days * SECONDS_PER_DAY) ** 2 / (3.0 * math.pi)) ** (1 / 3)


def a_from_duration(period: float, k: float, b: float, t14_days: float) -> float:
    """Scaled semi-major axis of a circular orbit with full duration T14."""
    chord = (1.0 + k) ** 2 - b**2
    sine = math.sin(math.pi * t14_days / period)
    if chord <= 0 or sine <= 0:
        return math.nan
    return math.sqrt(chord / sine**2 + b**2)


def density_from_a(period_days: float, a_rs: float) -> float:
    return 3.0 * math.pi * a_rs**3 / (G_CGS * (period_days * SECONDS_PER_DAY) ** 2)


def kipping_to_quadratic(q1: float, q2: float) -> tuple[float, float]:
    root = math.sqrt(q1)
    return 2.0 * root * q2, root * (1.0 - 2.0 * q2)


class TransitPosterior:
    """Log-posterior of the transit model for a windowed light curve."""

    def __init__(self, time: NDArray[np.float64], flux: NDArray[np.float64],
                 error: NDArray[np.float64], exposure_days: float,
                 t0_bounds: tuple[float, float], period_bounds: tuple[float, float],
                 red_noise: float = 1.0):
        self.temperature = red_noise**2
        self.time = np.asarray(time, dtype=np.float64)
        self.flux = np.asarray(flux, dtype=np.float64)
        self.error = np.asarray(error, dtype=np.float64)
        self.t0_bounds = t0_bounds
        self.period_bounds = period_bounds
        self.params = batman.TransitParams()
        self.params.t0, self.params.per, self.params.rp = t0_bounds[0], period_bounds[0], 0.01
        self.params.a, self.params.inc, self.params.ecc, self.params.w = 10.0, 90.0, 0.0, 90.0
        self.params.u, self.params.limb_dark = [0.4, 0.2], "quadratic"
        # 2-minute exposures barely smear ingress; longer ones are integrated.
        factor = 1 if exposure_days * 1440.0 <= 2.5 else max(5, math.ceil(exposure_days * 2880))
        self.model = batman.TransitModel(self.params, self.time, supersample_factor=factor,
                                         exp_time=exposure_days)

    def bounds_ok(self, theta: NDArray[np.float64]) -> bool:
        t0, period, k, b, ln_t14, q1, q2, ln_beta, f0 = theta
        return (self.t0_bounds[0] < t0 < self.t0_bounds[1]
                and self.period_bounds[0] < period < self.period_bounds[1]
                and 1e-4 < k < 0.5 and 0.0 <= b < 1.0 + k
                and math.log(5.0 / 1440.0) < ln_t14 < math.log(0.25 * period)
                and 0.0 < q1 < 1.0 and 0.0 < q2 < 1.0
                and math.log(0.2) < ln_beta < math.log(MAX_ERROR_SCALE) and 0.9 < f0 < 1.1)

    def light_curve(self, theta: NDArray[np.float64]) -> NDArray[np.float64]:
        t0, period, k, b, ln_t14, q1, q2, _, f0 = theta
        a_rs = a_from_duration(period, k, b, math.exp(ln_t14))
        if not math.isfinite(a_rs) or b >= a_rs:
            return np.full_like(self.time, f0)
        self.params.t0, self.params.per, self.params.rp = t0, period, k
        self.params.a = a_rs
        self.params.inc = math.degrees(math.acos(b / a_rs))
        self.params.u = list(kipping_to_quadratic(q1, q2))
        return f0 * self.model.light_curve(self.params)

    def __call__(self, theta: NDArray[np.float64]) -> float:
        if not self.bounds_ok(theta):
            return -math.inf
        a_rs = a_from_duration(theta[1], theta[2], theta[3], math.exp(theta[4]))
        if not math.isfinite(a_rs) or a_rs < 1.5:
            return -math.inf
        residual = self.flux - self.light_curve(theta)
        variance = (math.exp(theta[7]) * self.error) ** 2
        return float(-0.5 * np.sum(residual**2 / variance + np.log(2.0 * math.pi * variance))
                     / self.temperature)


def window_mask(time: NDArray[np.float64], period: float, epoch: float, duration_hours: float,
                durations: float) -> NDArray[np.bool_]:
    phase = (time - epoch + 0.5 * period) % period - 0.5 * period
    return np.abs(phase) <= max(durations * duration_hours / 24.0, 0.25)


def derived(theta: NDArray[np.float64]) -> dict[str, float]:
    t0, period, k, b, ln_t14, q1, q2, ln_beta, _ = theta
    a_rs = a_from_duration(period, k, b, math.exp(ln_t14))
    rho = density_from_a(period, a_rs)
    t14 = math.exp(ln_t14) * 24.0
    u1, u2 = kipping_to_quadratic(q1, q2)
    return {"t0": t0, "period": period, "k": k, "b": b, "rho_star": rho, "a_over_rstar": a_rs,
            "inclination_deg": math.degrees(math.acos(min(1.0, b / a_rs))),
            "duration_hours": t14, "u1": u1, "u2": u2, "error_scale": math.exp(ln_beta)}


def sample_transit(
    time: NDArray[np.float64],
    flux: NDArray[np.float64],
    error: NDArray[np.float64] | None,
    *,
    period: float,
    epoch: float,
    duration_hours: float,
    depth: float,
    exposure_days: float,
    settings: McmcSettings | None = None,
    radius_rsun: float | None = None,
) -> McmcResult:
    """Sample the transit posterior around a detected candidate (detrended, normalised flux)."""
    import emcee
    from emcee.ensemble import walkers_independent

    settings = settings or McmcSettings()
    time = np.asarray(time, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    finite = np.isfinite(time) & np.isfinite(flux)
    keep = finite & window_mask(time, period, epoch, duration_hours, settings.window_durations)
    if np.count_nonzero(keep) < 20:
        raise ValueError("Too few cadences around the transits for a fit.")
    t, f = time[keep], flux[keep]
    if error is None:
        scatter = float(1.4826 * np.median(np.abs(f - np.median(f))))
        e = np.full_like(f, max(scatter, 1e-6))
    else:
        e = np.asarray(error, dtype=np.float64)[keep]
        e = np.where(np.isfinite(e) & (e > 0), e, np.nanmedian(e))
    duration_days = duration_hours / 24.0
    # Reference epoch near the middle of the data reduces the T0-P correlation.
    cycle = round((np.median(t) - epoch) / period)
    t0_ref = epoch + cycle * period
    n_cycles = max(1.0, (t.max() - t.min()) / period)
    red_noise = (red_noise_factor(time[finite], flux[finite], period, epoch, duration_days)
                 if settings.red_noise else 1.0)
    posterior = TransitPosterior(
        t, f, e, exposure_days,
        t0_bounds=(t0_ref - 0.5 * duration_days, t0_ref + 0.5 * duration_days),
        period_bounds=(period - duration_days / n_cycles, period + duration_days / n_cycles),
        red_noise=red_noise,
    )
    k0 = min(0.45, max(1e-3, math.sqrt(max(depth, 1e-8))))
    t14_0 = min(max(duration_days, 6.0 / 1440.0), 0.2 * period)
    centre = np.array([t0_ref, period, k0, 0.3, math.log(t14_0), 0.36, 0.3,
                       0.0, 1.0])
    ndim = len(centre)
    walkers = max(2 * ndim, settings.walkers_per_dim * ndim)
    rng = np.random.default_rng(settings.seed)
    scale = np.array([0.02 * duration_days, 1e-3 * duration_days / n_cycles, 0.05 * k0, 0.1, 0.05,
                      0.05, 0.05, 0.02, 1e-5])
    start = []
    while len(start) < walkers:
        trial = centre + scale * rng.standard_normal(ndim)
        trial[3] = abs(trial[3])
        if np.isfinite(posterior(trial)):
            start.append(trial)
    sampler = emcee.EnsembleSampler(walkers, ndim, posterior, moves=_moves())
    sampler._random = np.random.mtrand.RandomState(settings.seed)  # deterministic proposals
    state = np.array(start)
    previous_tau = np.full(ndim, np.inf)
    converged = False
    tau = np.full(ndim, np.nan)
    while sampler.iteration < settings.max_steps:
        # emcee's condition-number check raises on any block's opening state. On TIC 737546
        # (0.7644 d) the start was healthy (condition number 2.4), but the ensemble passed
        # through a nearly degenerate state while still climbing to the optimum, and then left
        # it. So the check is not fatal here; it is applied to the final state instead: a
        # collapsed ensemble can never count as converged.
        state = sampler.run_mcmc(state, settings.block_steps, progress=False,
                                 skip_initial_state_check=True)
        tau = sampler.get_autocorr_time(tol=0)
        if np.all(np.isfinite(tau)):
            long_enough = sampler.iteration > settings.tau_factor * float(np.max(tau))
            stable = np.all(np.abs(previous_tau - tau) / tau < settings.tau_tolerance)
            if long_enough and stable and walkers_independent(state.coords):
                converged = True
                break
        previous_tau = tau
    tau_max = float(np.nanmax(tau)) if np.any(np.isfinite(tau)) else float(sampler.iteration)
    tau_min = float(np.nanmin(tau)) if np.any(np.isfinite(tau)) else 1.0
    burn = min(int(5 * tau_max), sampler.iteration // 2)
    thin = max(1, int(tau_min / 2))
    chain = sampler.get_chain(discard=burn, thin=thin, flat=True)
    values = [derived(theta) for theta in chain]
    summary = {}
    hpd = {}
    for name in values[0]:
        column = np.array([v[name] for v in values])
        summary[name] = tuple(float(x) for x in np.percentile(column, QUANTILES))
        hpd[name] = (*hpd_interval(column, 0.6827), *hpd_interval(column, 0.9545))
    depth_samples = np.array([v["k"] ** 2 for v in values])
    summary["depth_k2"] = tuple(float(x) for x in np.percentile(depth_samples, QUANTILES))
    hpd["depth_k2"] = (*hpd_interval(depth_samples, 0.6827), *hpd_interval(depth_samples, 0.9545))
    if radius_rsun is not None and math.isfinite(radius_rsun) and radius_rsun > 0:
        radius = np.array([v["k"] for v in values]) * radius_rsun * 109.07637
        summary["radius_rearth"] = tuple(float(x) for x in np.percentile(radius, QUANTILES))
        hpd["radius_rearth"] = (*hpd_interval(radius, 0.6827), *hpd_interval(radius, 0.9545))
    flags = [] if converged else ["mcmc_unconverged"]
    if summary["error_scale"][4] > 0.95 * MAX_ERROR_SCALE:
        # The scatter cannot be explained by the transit model plus rescaled noise, so the
        # (narrow) intervals describe a wrong model.
        flags.append(MISFIT_FLAG)
    upper_b = np.percentile([v["b"] for v in values], 84)
    if upper_b > 0.9:
        flags.append(GRAZING_FLAG)
    return McmcResult(
        converged=converged, steps=int(sampler.iteration), walkers=walkers,
        tau={name: float(value) for name, value in zip(PARAMETERS, tau, strict=True)},
        acceptance_fraction=float(np.mean(sampler.acceptance_fraction)), burn_in=burn,
        thin=thin, samples=int(chain.shape[0]), summary=summary, flags=tuple(flags), hpd=hpd,
        red_noise_factor=red_noise,
    )
