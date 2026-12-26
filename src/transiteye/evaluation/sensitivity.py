"""What could this search have found around *this* star?

A completeness map averages over stars, but at fixed period and radius the search responds to

    S = depth * sqrt(N) / sigma(T14),

the transit depth over the star's own scatter on the transit's timescale, times the square root of
the number of transits that fall in the data. The map's injections give the recovery probability f
as a function of S. For a planet of given period and radius around a given star, S still depends on
the unknown impact parameter b and epoch t0, so the probability of recovery is the average

    P(found | P, Rp, star) = < f( S(P, Rp, b, t0; star) ) >   over b and t0.

Nothing here looks at whether a planet was found: the inputs are the star's radius and density, its
noise and its time stamps. The result is conditional on the planet transiting with b <= 0.9, the
range of the injections.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from transiteye.domain.models import AnalysisSettings, LightCurve
from transiteye.evaluation.completeness import (
    MIN_A_OVER_RSTAR,
    _metadata_float,
    _prepare,
    _robust_sigma,
    binned_noise,
    noise_at,
)
from transiteye.evaluation.physical_injection import (
    Host,
    PlanetInjection,
    stellar_density_gcc,
    transit_geometry,
    transit_model,
)
from transiteye.io.exposure import resolve_exposure
from transiteye.preprocessing.detrend import two_pass_detrend

LIMB_DARKENING = (0.38, 0.21)  # as injected in map v3
MAX_IMPACT_PARAMETER = 0.9
# Midpoints of equal intervals, so both averages are over uniform distributions.
IMPACT_PARAMETERS = tuple((i + 0.5) * MAX_IMPACT_PARAMETER / 6 for i in range(6))
PHASES = tuple((i + 0.5) / 24 for i in range(24))
# Edges of the bins in S that the recovery curve is measured in.
CURVE_EDGES = (0.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 15.0, 20.0, 30.0, 50.0, math.inf)


@dataclass(frozen=True, slots=True)
class RecoveryCurve:
    """Recovery probability against S: linear in log S between bin medians, nondecreasing."""

    snr: tuple[float, ...]
    fraction: tuple[float, ...]
    trials: tuple[int, ...]

    def weights(self, snr: NDArray[np.float64]) -> NDArray[np.float64]:
        """Interpolation weight of every knot (last axis) at each S; all zero where S is zero."""
        s = np.asarray(snr, dtype=np.float64)
        x = np.log(np.asarray(self.snr))
        at = np.clip(np.log(np.maximum(s, 1e-12)), x[0], x[-1])
        upper = np.clip(np.searchsorted(x, at), 1, x.size - 1)
        t = (at - x[upper - 1]) / (x[upper] - x[upper - 1])
        out = np.zeros((*s.shape, x.size))
        np.put_along_axis(out, (upper - 1)[..., None], (1.0 - t)[..., None], axis=-1)
        np.put_along_axis(out, upper[..., None], t[..., None], axis=-1)
        return out * (s > 0)[..., None]

    def __call__(self, snr: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.weights(snr) @ np.asarray(self.fraction)


def effective_snr(snr: Any, transits: Any, period_days: float, longest_period_days: float) -> Any:
    """S as the search sees it: zero when it cannot find the planet.

    Two transits are needed. A planet beyond the longest searched period can still be found at a
    half or a third of its period. Folding there mixes in empty events: the mean depth falls by the
    factor m and the number of events rises by m, so S falls by sqrt(m).
    """
    order = max(1, math.ceil(period_days / longest_period_days - 1e-12))
    if order > 3:
        return np.zeros_like(np.asarray(snr, dtype=np.float64))
    return np.where(np.asarray(transits) >= 2, np.asarray(snr) / math.sqrt(order), 0.0)


def fit_recovery_curve(trials: Sequence[Mapping[str, Any]],
                       edges: Sequence[float] = CURVE_EDGES) -> RecoveryCurve:
    """Binned recovery fraction of map trials against S, made nondecreasing by pooling."""
    snr, hit = [], []
    for t in trials:
        if t.get("failure") is not None or t.get("excluded") or not t.get("expected_snr_red"):
            continue
        value = float(effective_snr(t["expected_snr_red"], t["transits_in_data"],
                                    t["period_days"], t["searched_max_period_days"]))
        if value > 0:
            snr.append(value)
            hit.append(bool(t["recovered"]))
    s, h = np.asarray(snr), np.asarray(hit, dtype=float)
    index = np.digitize(s, edges) - 1
    used = [j for j in range(len(edges) - 1) if np.any(index == j)]
    counts = [int(np.count_nonzero(index == j)) for j in used]
    # Pool adjacent violators: the least-squares nondecreasing fit.
    blocks: list[list[float]] = []
    for j, n in zip(used, counts, strict=True):
        blocks.append([float(h[index == j].mean()), n, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, n2, w2 = blocks.pop()
            v1, n1, w1 = blocks.pop()
            blocks.append([(v1 * n1 + v2 * n2) / (n1 + n2), n1 + n2, w1 + w2])
    fraction = [v for v, _, width in blocks for _ in range(int(width))]
    return RecoveryCurve(
        tuple(float(np.exp(np.median(np.log(s[index == j])))) for j in used),
        tuple(fraction), tuple(counts))


def load_recovery_curve(path: Path) -> RecoveryCurve:
    data = json.loads(path.read_text(encoding="utf-8"))
    return RecoveryCurve(tuple(data["snr"]), tuple(data["fraction"]), tuple(data["trials"]))


@dataclass(frozen=True, slots=True)
class StarSensitivity:
    """What the calculation needs to know about one light curve."""

    time_days: NDArray[np.float64]
    radius_rsun: float
    density_gcc: float
    exposure_days: float
    noise_ppm: float
    binned_noise_ppm: Mapping[str, float]
    longest_period_days: float
    shortest_period_days: float

    @property
    def noise_scale(self) -> float:
        """R*^2 x noise: how hard a planet of fixed size is to see around this star."""
        return self.radius_rsun**2 * self.noise_ppm


def describe_star(light_curve: LightCurve, settings: AnalysisSettings,
                  exposure_days: float | None = None) -> StarSensitivity:
    """Measure a star as the map hosts were measured. Raises ValueError when it cannot be done."""
    radius, logg = _metadata_float(light_curve, "radius"), _metadata_float(light_curve, "logg")
    if radius is None or logg is None or radius <= 0:
        raise ValueError("the catalogue gives no radius or surface gravity for this star")
    exposure = exposure_days or resolve_exposure(light_curve).days
    if exposure is None:
        raise ValueError("the exposure time is unknown")
    prepared = _prepare(light_curve, settings)
    pass1 = two_pass_detrend(prepared, baseline_window_days=settings.baseline_window_days,
                             device="cpu", estimator=settings.detrend_estimator)
    time = np.asarray(prepared.time_days, dtype=np.float64)
    flux = np.asarray(pass1.detrended_flux, dtype=np.float64)
    span = float(np.nanmax(time) - np.nanmin(time))
    longest = (settings.bls_max_period_days if settings.bls_max_period_days is not None
               else max(settings.bls_min_period_days + 0.1, 0.5 * span))
    return StarSensitivity(
        time_days=np.sort(time[np.isfinite(time)]), radius_rsun=radius,
        density_gcc=stellar_density_gcc(radius, logg_cgs=logg), exposure_days=float(exposure),
        noise_ppm=_robust_sigma(flux - 1.0) * 1e6, binned_noise_ppm=binned_noise(time, flux),
        longest_period_days=float(longest), shortest_period_days=settings.bls_min_period_days)


def covered_transits(time_days: NDArray[np.float64], period_days: float, duration_hours: float,
                     phases: Sequence[float] = PHASES, *, min_coverage: float = 0.5
                     ) -> NDArray[np.int64]:
    """``transit_epochs_in_data`` for many epochs at once (``time_days`` must be sorted)."""
    cadence = float(np.median(np.diff(time_days)))
    half = 0.5 * duration_hours / 24.0
    needed = min_coverage * max(1.0, 2.0 * half / cadence)
    first, last = float(time_days[0]), float(time_days[-1])
    cycles = np.arange(-1, math.ceil((last - first) / period_days) + 2)
    centres = first + (np.asarray(phases)[:, None] + cycles[None, :]) * period_days
    inside = (np.searchsorted(time_days, centres + half, side="right")
              - np.searchsorted(time_days, centres - half, side="left"))
    return np.count_nonzero((inside > 0) & (inside >= needed), axis=1)


def expected_snr(star: StarSensitivity, period_days: float, radius_rearth: float
                 ) -> NDArray[np.float64] | None:
    """S for every (impact parameter, phase); None where the map has no injections."""
    host = Host(star.radius_rsun, star.density_gcc, LIMB_DARKENING)
    out = np.zeros((len(IMPACT_PARAMETERS), len(PHASES)))
    if period_days < star.shortest_period_days:
        return out
    for i, b in enumerate(IMPACT_PARAMETERS):
        planet = PlanetInjection(period_days, 0.0, radius_rearth, b)
        geometry = transit_geometry(planet, host)
        if geometry.a_over_rstar < MIN_A_OVER_RSTAR:
            return None
        if not geometry.transits:
            continue
        reach = 0.5 * geometry.duration_hours / 24.0 + star.exposure_days
        model, _ = transit_model(np.linspace(-reach, reach, 121), planet, host,
                                 star.exposure_days)
        depth_ppm = float(np.mean(1.0 - model[model < 1.0])) * 1e6 if np.any(model < 1.0) else 0.0
        # Beyond the longest tabulated timescale the scatter at that timescale is used.
        tabulated = [float(k) for k in star.binned_noise_ppm]
        sigma = (noise_at(star.binned_noise_ppm, min(geometry.duration_hours, max(tabulated)))
                 if tabulated else None)
        if not sigma:
            return None
        transits = covered_transits(star.time_days, period_days, geometry.duration_hours)
        out[i] = effective_snr(depth_ppm * np.sqrt(transits) / sigma, transits, period_days,
                               star.longest_period_days)
    return out


def recovery_probability(star: StarSensitivity, curve: RecoveryCurve, period_days: float,
                         radius_rearth: float) -> float | None:
    """Chance that the search finds a transiting planet of this period and radius here."""
    snr = expected_snr(star, period_days, radius_rearth)
    return None if snr is None else float(np.mean(curve(snr)))


def recovery_grid(star: StarSensitivity, curve: RecoveryCurve, periods: Sequence[float],
                  radii: Sequence[float]) -> NDArray[np.float64]:
    """Recovery probability on a (radius, period) grid; NaN where the map has no injections."""
    grid = [[recovery_probability(star, curve, p, r) for p in periods] for r in radii]
    return np.array([[np.nan if v is None else v for v in row] for row in grid])


def smallest_radius(probability: NDArray[np.float64], radii: Sequence[float], level: float
                    ) -> list[float | None]:
    """Per period, the smallest radius from which recovery stays at or above ``level``."""
    out: list[float | None] = []
    x = np.log(np.asarray(radii))
    for column in probability.T:
        below = np.flatnonzero(~(column >= level))
        first = int(below[-1]) + 1 if below.size else 0
        if first >= column.size:
            out.append(None)
        elif first == 0 or not np.isfinite(column[first - 1]):
            out.append(float(radii[first]))
        else:
            t = (level - column[first - 1]) / (column[first] - column[first - 1])
            out.append(float(np.exp(x[first - 1] + t * (x[first] - x[first - 1]))))
    return out


def predicted_count(snrs: Sequence[NDArray[np.float64]], curve: RecoveryCurve
                    ) -> tuple[float, float]:
    """Expected number of recoveries and its standard deviation.

    The variance has the binomial part of each planet and the finite number of trials behind the
    curve, whose errors are shared by all planets.
    """
    if not snrs:
        return 0.0, 0.0
    fraction, trials = np.asarray(curve.fraction), np.asarray(curve.trials, dtype=float)
    weights = np.array([curve.weights(s).reshape(-1, fraction.size).mean(axis=0) for s in snrs])
    p = weights @ fraction
    shared = np.sum(weights.sum(axis=0) ** 2 * fraction * (1.0 - fraction) / trials)
    return float(p.sum()), math.sqrt(float(np.sum(p * (1.0 - p)) + shared))
