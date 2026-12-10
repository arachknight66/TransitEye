"""Where on the sky is the transiting source? Local in-transit centroid shifts per unit depth.

The flux-weighted centroid of an aperture is c = sum(F_i x_i) / sum(F_i). If a source at x_s
loses a fraction of the aperture flux equal to the observed depth delta, the centroid moves by

    dc = -delta (x_s - c_out) / (1 - delta),   so   x_s - c_out = -dc (1 - delta) / delta.

The shift per unit depth therefore *locates* the transiting source relative to the out-of-transit
light centroid. If the target is the source, the offset is the target's own small separation
from the light centroid (set by contaminating flux); a background binary sits arcseconds to
arcminutes away.

Two corrections to the naive in-versus-out mean over a whole sector:

* TESS centroids drift (pointing jitter, momentum dumps, orbit-scale trends). Each event's shift
  is measured against a straight-line baseline fitted to that event's own neighbouring
  out-of-transit centroids, not the sector mean.
* Centroid noise is strongly correlated, so the error is the scatter of per-event shifts over
  sqrt(n) (with the local white-noise error as a floor), not the white error of all cadences.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

TESS_PIXEL_SCALE_ARCSEC = 21.0


@dataclass(frozen=True, slots=True)
class CentroidOffset:
    shift_column_pixels: float
    shift_row_pixels: float
    shift_column_sigma: float
    shift_row_sigma: float
    shift_z: float
    source_offset_pixels: float
    source_offset_sigma_pixels: float
    events: int

    @property
    def source_offset_arcsec(self) -> float:
        return self.source_offset_pixels * TESS_PIXEL_SCALE_ARCSEC


def _event_shift(
    t: NDArray[np.float64], c: NDArray[np.float64], in_mask: NDArray[np.bool_], out_mask: NDArray[np.bool_]
) -> tuple[float, float] | None:
    """Mean in-transit departure from a line fitted to the neighbouring baseline, and its error."""
    ti, ci = t[in_mask], c[in_mask]
    to, co = t[out_mask], c[out_mask]
    good_i, good_o = np.isfinite(ci), np.isfinite(co)
    if np.count_nonzero(good_i) < 3 or np.count_nonzero(good_o) < 6:
        return None
    ti, ci, to, co = ti[good_i], ci[good_i], to[good_o], co[good_o]
    t0 = float(np.mean(ti))
    slope, intercept = np.polyfit(to - t0, co, 1)
    resid_out = co - (slope * (to - t0) + intercept)
    white = 1.4826 * float(np.median(np.abs(resid_out - np.median(resid_out))))
    shift = float(np.mean(ci - (slope * (ti - t0) + intercept)))
    return shift, white * math.sqrt(1.0 / ti.size + 1.0 / to.size)


def centroid_source_offset(
    time_days: NDArray[np.float64],
    column: NDArray[np.float64],
    row: NDArray[np.float64],
    *,
    period_days: float,
    epoch_days: float,
    duration_days: float,
    depth: float,
) -> CentroidOffset | None:
    """Measure the in-transit centroid shift per event and convert it to a source offset."""
    if not (period_days > 0 and duration_days > 0 and 0 < depth < 1):
        return None
    cycle = np.round((time_days - epoch_days) / period_days).astype(np.int64)
    dt = time_days - epoch_days - cycle * period_days
    half = 0.5 * duration_days
    in_all = np.abs(dt) <= half
    # Baseline: from half a duration after egress out to two durations, both sides.
    out_all = (np.abs(dt) >= 1.5 * half) & (np.abs(dt) <= half + 2.0 * duration_days)
    shifts: dict[str, list[tuple[float, float]]] = {"col": [], "row": []}
    for c in np.unique(cycle[in_all]):
        m_in, m_out = in_all & (cycle == c), out_all & (cycle == c)
        col = _event_shift(time_days, column, m_in, m_out)
        rw = _event_shift(time_days, row, m_in, m_out)
        if col is not None and rw is not None:
            shifts["col"].append(col)
            shifts["row"].append(rw)
    n = len(shifts["col"])
    if n == 0:
        return None

    def combine(values: list[tuple[float, float]]) -> tuple[float, float, float]:
        d = np.array([v for v, _ in values])
        floor = math.sqrt(sum(e * e for _, e in values)) / n
        if n >= 3:
            emp = float(np.std(d, ddof=1)) / math.sqrt(n)
            if emp > floor:
                return float(np.mean(d)), emp, float(n - 1)
        return float(np.mean(d)), floor, math.inf

    dx, sx, nux = combine(shifts["col"])
    dy, sy, nuy = combine(shifts["row"])
    if sx <= 0 or sy <= 0:
        return None
    # Each axis: t statistic -> Gaussian-equivalent z (heavy tails with few events), then the two
    # axes combine as chi^2 with 2 degrees of freedom.
    def gaussianise(value: float, sigma: float, nu: float) -> float:
        t = value / sigma
        return t if not math.isfinite(nu) else float(math.copysign(stats.norm.isf(stats.t.sf(abs(t), nu)), t))

    chi2 = gaussianise(dx, sx, nux) ** 2 + gaussianise(dy, sy, nuy) ** 2
    shift_z = float(stats.norm.isf(stats.chi2.sf(chi2, 2)))
    scale = (1.0 - depth) / depth
    offset = math.hypot(dx, dy) * scale
    # First-order error of the offset magnitude along the shift direction.
    if offset > 0:
        ux, uy = dx / math.hypot(dx, dy), dy / math.hypot(dx, dy)
        sigma_offset = math.sqrt((ux * sx) ** 2 + (uy * sy) ** 2) * scale
    else:
        sigma_offset = math.hypot(sx, sy) * scale / math.sqrt(2.0)
    return CentroidOffset(dx, dy, sx, sy, shift_z, offset, sigma_offset, n)
