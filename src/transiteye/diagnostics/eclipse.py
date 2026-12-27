"""Eclipse diagnostics: odd/even depth difference and a full-phase secondary-eclipse search.

Both test the same physical question. A planet is dark and identical at every transit; an
eclipsing binary seen at half its true period shows alternating (odd/even) depths, and a
self-luminous companion shows a secondary eclipse, at any phase if the orbit is eccentric.

Errors are measured empirically from the light curve rather than from the white-noise level,
because the dominant TESS noise at transit time scales is correlated:

* odd/even: the error of each parity's mean depth is the scatter of its per-event depths divided
  by sqrt(n), with the white-noise value as a floor. With two events or fewer per parity there is
  no scatter to measure and that floor ignores correlated noise, so ``local_controls`` fits each
  event with its own straight baseline and scales every error by the scatter of the same fit
  placed where no transit is;
* secondary: the depth error is the robust spread of box depths at every trial phase. The trial
  phases sample the same noise process, so the spread includes red noise, and the detection
  threshold is set for the number of independent phases searched (look-elsewhere).

The planetary limit on a secondary eclipse is reflected light with geometric albedo 1 plus
thermal emission from a zero-albedo, non-redistributing day side, both in the TESS band
(effective wavelength ~800 nm):

    depth_max = k^2 [ (R*/a)^2 + B(800 nm, T_day) / B(800 nm, T_eff) ],
    T_day = T_eff sqrt(R*/a) (2/3)^(1/4)

A significant secondary deeper than this cannot come from a planet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

TESS_EFFECTIVE_WAVELENGTH_M = 800e-9
H_PLANCK = 6.626_070_15e-34
C_LIGHT = 2.997_924_58e8
K_BOLTZMANN = 1.380_649e-23


def _robust_sigma(values: NDArray[np.float64]) -> float:
    values = values[np.isfinite(values)]
    if values.size < 2:
        return float("nan")
    return 1.4826 * float(np.median(np.abs(values - np.median(values))))


def _white_sigma(flux: NDArray[np.float64]) -> float:
    return _robust_sigma(np.diff(flux)) / math.sqrt(2.0)


@dataclass(frozen=True, slots=True)
class OddEvenResult:
    odd_depth: float
    even_depth: float
    difference_sigma: float
    z_score: float
    odd_events: int
    even_events: int
    odd_sigma: float = float("nan")
    even_sigma: float = float("nan")
    noise_inflation: float = 1.0  # control-window scatter over the white-noise expectation


MIN_CONTROL_WINDOWS = 10


def _local_event_depths(
    time_days: NDArray[np.float64], flux: NDArray[np.float64], template_dip: NDArray[np.float64],
    cycle: NDArray[np.int64], phase_time: NDArray[np.float64], duration: float, white: float,
    min_points: int,
) -> tuple[dict[int, tuple[float, float]], float] | None:
    """Per-event depths above a local straight line, with errors scaled to control windows.

    Every window is three durations wide. The control windows slide in steps of half a duration
    and touch no transit. The scale is the robust scatter of (control depth / white error), at
    least 1, so partly covered events keep their larger error.
    """
    half = 1.5 * duration
    good = np.isfinite(time_days) & np.isfinite(flux)
    near = good & (np.abs(phase_time) <= half)
    order = np.argsort(phase_time[near])
    shape_x, shape_y = phase_time[near][order], template_dip[near][order]
    if shape_x.size < 3 * min_points or white <= 0:
        return None

    def fit(mask: NDArray[Any], offset: NDArray[np.float64], dip: NDArray[np.float64]
            ) -> tuple[float, float] | None:
        inside = np.abs(offset) <= 0.5 * duration
        # The line needs data on both sides, otherwise it is degenerate with the depth.
        if (np.count_nonzero(inside & (dip > 0)) < min_points
                or np.count_nonzero(offset < -0.5 * duration) < min_points
                or np.count_nonzero(offset > 0.5 * duration) < min_points):
            return None
        design = np.column_stack([-dip, np.ones(offset.size), offset / duration])
        normal = design.T @ design
        if np.linalg.cond(normal) > 1e8:
            return None
        inverse = np.linalg.inv(normal)
        return (float((inverse @ (design.T @ flux[mask]))[0]),
                white * math.sqrt(float(inverse[0, 0])))

    events: dict[int, tuple[float, float]] = {}
    for c in np.unique(cycle[near]):
        mask = near & (cycle == c)
        fitted = fit(mask, phase_time[mask], template_dip[mask])
        if fitted is not None:
            events[int(c)] = fitted
    in_order = np.flatnonzero(good)[np.argsort(time_days[good], kind="stable")]
    quiet = time_days[in_order]
    ratios = []
    for centre in np.arange(quiet[0] + half, quiet[-1] - half, 0.5 * duration):
        # Only the neighbourhood is looked at: over years most windows fall into gaps.
        low, high = np.searchsorted(quiet, (centre - 1.01 * half, centre + 1.01 * half))
        mask = np.sort(in_order[low:high])
        mask = mask[np.abs(time_days[mask] - centre) <= half]
        if not mask.size or np.min(np.abs(phase_time[mask])) <= 0.6 * duration:
            continue
        offset = time_days[mask] - centre
        fitted = fit(mask, offset, np.interp(offset, shape_x, shape_y))
        if fitted is not None:
            ratios.append(fitted[0] / fitted[1])
    if len(ratios) < MIN_CONTROL_WINDOWS or not events:
        return None
    inflation = max(1.0, 1.4826 * float(np.median(np.abs(ratios))))
    return {c: (d, e * inflation) for c, (d, e) in events.items()}, inflation


def odd_even_depths(
    time_days: NDArray[np.float64],
    flux: NDArray[np.float64],
    template_dip: NDArray[np.float64],
    period_days: float,
    epoch_days: float,
    duration_days: float,
    *,
    min_points_per_event: int = 3,
    local_controls: bool = False,
) -> OddEvenResult | None:
    """Fit the transit template's amplitude to every event and compare odd and even means.

    ``local_controls`` measures depths and errors as described in the module docstring. It needs
    out-of-transit windows three durations wide; without at least ten the plain fit is used.

    ``template_dip`` is the fitted model's fractional dip (1 - model) / depth, so each event's
    least-squares depth is sum(s (1 - f)) / sum(s^2) over that event's in-transit cadences.
    """
    cycle = np.round((time_days - epoch_days) / period_days).astype(np.int64)
    phase_time = time_days - epoch_days - cycle * period_days
    in_transit = (np.abs(phase_time) <= 0.5 * duration_days) & (template_dip > 0)
    depths: dict[int, tuple[float, float]] = {}
    white = _white_sigma(np.asarray(flux, dtype=np.float64))
    for c in np.unique(cycle[in_transit]):
        mask = in_transit & (cycle == c)
        if np.count_nonzero(mask) < min_points_per_event:
            continue
        s = template_dip[mask]
        norm = float(np.sum(s * s))
        if norm <= 0:
            continue
        depths[int(c)] = (float(np.sum(s * (1.0 - flux[mask]))) / norm, white / math.sqrt(norm))
    inflation = 1.0
    if local_controls:
        local = _local_event_depths(time_days, np.asarray(flux, dtype=np.float64), template_dip,
                                    cycle, phase_time, duration_days, white, min_points_per_event)
        if local is not None:
            depths, inflation = local
    odd = np.array([d for c, (d, _) in depths.items() if c % 2])
    even = np.array([d for c, (d, _) in depths.items() if not c % 2])
    if odd.size == 0 or even.size == 0:
        return None

    def mean_and_error(group: NDArray[np.float64], parity: int) -> tuple[float, float, float]:
        """Mean depth, its error, and the error's degrees of freedom (inf for the white floor)."""
        floor = math.sqrt(sum(e * e for c, (_, e) in depths.items() if c % 2 == parity)) / group.size
        if group.size >= 3:
            empirical = float(np.std(group, ddof=1)) / math.sqrt(group.size)
            if empirical > floor:
                return float(np.mean(group)), empirical, float(group.size - 1)
        return float(np.mean(group)), floor, math.inf

    d_odd, e_odd, nu_odd = mean_and_error(odd, 1)
    d_even, e_even, nu_even = mean_and_error(even, 0)
    sigma = math.hypot(e_odd, e_even)
    if sigma <= 0:
        return None
    t_stat = (d_odd - d_even) / sigma
    # Welch-Satterthwaite degrees of freedom: with a few events per parity the empirical error is
    # itself uncertain and t has heavy tails. Report the Gaussian z with the same tail probability.
    terms = [(e**4 / nu) for e, nu in ((e_odd, nu_odd), (e_even, nu_even)) if math.isfinite(nu)]
    dof = sigma**4 / sum(terms) if terms else math.inf
    z = t_stat if not math.isfinite(dof) else float(
        math.copysign(stats.norm.isf(stats.t.sf(abs(t_stat), dof)), t_stat)
    )
    return OddEvenResult(d_odd, d_even, sigma, z, int(odd.size), int(even.size),
                         e_odd, e_even, inflation)


def empty_parity(result: OddEvenResult, threshold: float = 3.0) -> int | None:
    """Parity (0 even, 1 odd) at which there is no event at all, or None.

    An empty parity means that the search folded at half the orbital period, usually because the
    true period lies beyond the searched range. The depths differ (|z| > threshold), one mean is
    consistent with zero and is also well below the other: its upper limit is under half of it.
    An eclipsing binary with a visible secondary does not qualify.
    """
    if abs(result.z_score) <= threshold:
        return None
    sides = [(result.even_depth, result.even_sigma), (result.odd_depth, result.odd_sigma)]
    parity = 0 if sides[0][0] < sides[1][0] else 1
    shallow, sigma = sides[parity]
    deep, deep_sigma = sides[1 - parity]
    empty = abs(shallow) < threshold * sigma and shallow + threshold * sigma < 0.5 * deep
    return parity if empty and deep > threshold * deep_sigma else None


@dataclass(frozen=True, slots=True)
class SecondaryResult:
    phase: float
    depth: float
    depth_sigma: float
    snr: float
    detection_threshold: float
    significant: bool
    independent_trials: int


def search_secondary(
    time_days: NDArray[np.float64],
    flux: NDArray[np.float64],
    period_days: float,
    epoch_days: float,
    duration_days: float,
    *,
    false_alarm: float = 0.01,
    oversample: int = 3,
    min_points: int = 3,
) -> SecondaryResult | None:
    """Box search for the deepest dip at any phase outside the primary transit."""
    phase = ((time_days - epoch_days) / period_days) % 1.0
    width = duration_days / period_days
    if not 0 < width < 0.25:
        return None
    outside = (phase > width) & (phase < 1.0 - width)
    ph, f = phase[outside], flux[outside]
    centres = np.arange(1.5 * width, 1.0 - 1.5 * width, width / oversample)
    depths = np.full(centres.size, np.nan)
    for i, c in enumerate(centres):
        mask = np.abs(ph - c) <= 0.5 * width
        if np.count_nonzero(mask) >= min_points:
            depths[i] = 1.0 - float(np.mean(f[mask]))
    good = np.isfinite(depths)
    if np.count_nonzero(good) < 10:
        return None
    # Empirical depth error: spread of box depths over all trial phases (includes red noise).
    sigma = _robust_sigma(depths[good] - np.median(depths[good]))
    if not np.isfinite(sigma) or sigma <= 0:
        return None
    baseline = float(np.median(depths[good]))
    best = int(np.nanargmax(depths))
    snr = (depths[best] - baseline) / sigma
    trials = max(1, int(round((1.0 - 3.0 * width) / width)))
    threshold = float(stats.norm.isf(false_alarm / trials))
    return SecondaryResult(float(centres[best]), float(depths[best] - baseline), sigma, float(snr),
                           threshold, bool(snr >= threshold), trials)


def _planck_ratio(t_hot: float, t_star: float, wavelength_m: float) -> float:
    x = H_PLANCK * C_LIGHT / (wavelength_m * K_BOLTZMANN)
    return math.expm1(x / t_star) / math.expm1(x / t_hot) if t_hot > 0 else 0.0


def max_planet_secondary_depth(radius_ratio: float, a_over_rstar: float, teff_k: float) -> float:
    """Deepest occultation a planet can produce in the TESS band (albedo 1 plus hottest day side)."""
    if not (radius_ratio > 0 and a_over_rstar > 1 and teff_k > 0):
        raise ValueError("Need k > 0, a/R* > 1 and Teff > 0.")
    reflected = (1.0 / a_over_rstar) ** 2
    t_day = teff_k * math.sqrt(1.0 / a_over_rstar) * (2.0 / 3.0) ** 0.25
    thermal = _planck_ratio(t_day, teff_k, TESS_EFFECTIVE_WAVELENGTH_M)
    return radius_ratio**2 * (reflected + thermal)
