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
from collections.abc import Mapping, Sequence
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


def _across_sectors(shifts: Mapping[str, Sequence[tuple[float, float]]],
                    sector: NDArray[np.int64], depth: float) -> CentroidOffset | None:
    """Combine sector means without assuming a common direction.

    The camera turns between sectors, so the same offset on the sky points elsewhere on the
    detector and a plain mean over sectors would cancel it. Each sector gives a two-component mean
    shift; their chi^2 add up. The error scale is common: the scatter of events about their own
    sector's mean over the white-noise error, at least 1. Only an excess of chi^2 is evidence for
    a shift, so z is never negative here.
    """
    values = np.array([[v for v, _ in shifts[axis]] for axis in ("col", "row")])
    errors = np.array([[e for _, e in shifts[axis]] for axis in ("col", "row")])
    if not np.all(errors > 0):
        return None
    # A few events fall on pointing jumps. Judge them by the sectors with at least three events.
    residual = np.full_like(values, np.nan)
    for label in np.unique(sector):
        own = sector == label
        n = np.count_nonzero(own)
        if n >= 3:
            residual[:, own] = math.sqrt(n / (n - 1)) * ((values[:, own] - np.median(values[:, own], axis=1, keepdims=True))
                                                         / errors[:, own])
    if np.isfinite(residual).any():
        limit = 6.0 * 1.4826 * float(np.nanmedian(np.abs(residual)))
        keep = ~np.any(np.abs(residual) > limit, axis=0)
        values, errors, sector = values[:, keep], errors[:, keep], sector[keep]
    labels, index = np.unique(sector, return_inverse=True)
    weight = errors**-2.0
    total = np.array([np.bincount(index, w, labels.size) for w in weight])
    mean = np.array([np.bincount(index, w * v, labels.size) for w, v in zip(weight, values,
                                                                            strict=True)]) / total
    spare = 2 * (values.shape[1] - labels.size)
    within = float(np.sum(weight * (values - mean[:, index]) ** 2))
    inflation = max(1.0, within / spare) if spare > 0 else 1.0
    k = 2 * labels.size
    ratio = float(np.sum(total * mean**2)) / inflation / k
    # The scale is itself estimated, so few events give the heavier tail of the F distribution.
    tail = stats.f.sf(ratio, k, spare) if spare > 0 else stats.chi2.sf(ratio * k, k)
    variance = inflation / total
    importance = 1.0 / variance.sum(axis=0)
    squared = float(np.average((mean**2 - variance).sum(axis=0), weights=importance))
    size = math.sqrt(max(squared, 0.0))
    sigma = math.sqrt(1.0 / float(importance.sum()))
    scale = (1.0 - depth) / depth
    axes = [math.sqrt(1.0 / float((1.0 / v).sum())) for v in variance]
    return CentroidOffset(float("nan"), float("nan"), axes[0], axes[1],
                          max(float(stats.norm.isf(tail)), 0.0), size * scale, sigma * scale,
                          int(values.shape[1]))


def centroid_source_offset(
    time_days: NDArray[np.float64],
    column: NDArray[np.float64],
    row: NDArray[np.float64],
    *,
    period_days: float,
    epoch_days: float,
    duration_days: float,
    depth: float,
    sector_starts: Sequence[float] = (),
) -> CentroidOffset | None:
    """Measure the in-transit centroid shift per event and convert it to a source offset.

    With more than one entry in ``sector_starts`` the shifts are averaged inside each sector only:
    see ``_across_sectors``.
    """
    if not (period_days > 0 and duration_days > 0 and 0 < depth < 1):
        return None
    cycle = np.round((time_days - epoch_days) / period_days).astype(np.int64)
    dt = time_days - epoch_days - cycle * period_days
    half = 0.5 * duration_days
    in_all = np.abs(dt) <= half
    # Baseline: from half a duration after egress out to two durations, both sides.
    out_all = (np.abs(dt) >= 1.5 * half) & (np.abs(dt) <= half + 2.0 * duration_days)
    shifts: dict[str, list[tuple[float, float]]] = {"col": [], "row": []}
    centres: list[float] = []
    for c in np.unique(cycle[in_all]):
        m_in, m_out = in_all & (cycle == c), out_all & (cycle == c)
        col = _event_shift(time_days, column, m_in, m_out)
        rw = _event_shift(time_days, row, m_in, m_out)
        if col is not None and rw is not None:
            shifts["col"].append(col)
            shifts["row"].append(rw)
            centres.append(float(np.median(time_days[m_in])))
    n = len(shifts["col"])
    if n == 0:
        return None
    if len(sector_starts) > 1:
        return _across_sectors(shifts, np.searchsorted(sector_starts, centres, side="right"), depth)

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
