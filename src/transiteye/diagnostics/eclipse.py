"""Eclipse diagnostics: odd/even depth difference and a full-phase secondary-eclipse search.

Both test the same physical question. A planet is dark and identical at every transit; an
eclipsing binary seen at half its true period shows alternating (odd/even) depths, and a
self-luminous companion shows a secondary eclipse, at any phase if the orbit is eccentric.

Errors are measured empirically from the light curve rather than from the white-noise level,
because the dominant TESS noise at transit time scales is correlated:

* odd/even: the error of each parity's mean depth is the scatter of its per-event depths divided
  by sqrt(n), with the white-noise value as a floor;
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


def odd_even_depths(
    time_days: NDArray[np.float64],
    flux: NDArray[np.float64],
    template_dip: NDArray[np.float64],
    period_days: float,
    epoch_days: float,
    duration_days: float,
    *,
    min_points_per_event: int = 3,
) -> OddEvenResult | None:
    """Fit the transit template's amplitude to every event and compare odd and even means.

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
    return OddEvenResult(d_odd, d_even, sigma, z, int(odd.size), int(even.size))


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
