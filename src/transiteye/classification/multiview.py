"""Multi-view representations of a detected candidate for the multi-view vetting CNN.

A single candidate-centred window (``build_candidate_sequence``) answers one question: what does
the dip look like? A vetter asks several more, each a different projection of the same
phase-folded light curve onto a fixed grid:

* global view: the whole orbit, so a secondary eclipse, phase-curve or ellipsoidal modulation
  is visible wherever it lies;
* local view: the primary event at high resolution, so ingress/egress shape (U versus V) is
  resolved;
* odd and even views: the primary for odd and even cycles separately, so a binary folded at
  half its period shows two unequal eclipses;
* secondary view: the deepest dip found anywhere outside the primary, centred, in units of the
  primary depth;
* centroid view: the flux-weighted centroid around the primary; light from a background binary
  moves the centroid during the event, light from the target star does not.

Every flux view carries the same light in two gauges. In the depth gauge the out-of-event
baseline is 0 and the primary depth is -1, so shape is compared at fixed depth (a pure-shape
representation, independent of SNR). In the noise gauge the flux is divided by the per-cadence
robust scatter, so the significance of each feature is kept. A third channel records bin
occupancy, zero marking gaps; empty bins are linearly interpolated from their neighbours so the
convolutions see no artificial steps.

A vector of measured scalars complements the views: depth, period, duration, duty cycle,
detection SNR, odd/even depth z, secondary depth ratio and SNR, centroid shift z, and, from the
FITS header, the host radius, temperature and surface gravity with the companion radius and the
transit-implied density that follow from them.

The candidate ephemeris aligns the data; it is never a feature by itself beyond the period and
duration that the blind search measured. Catalogue labels and catalogue ephemerides are not
used here at all.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from transiteye.diagnostics.centroid import centroid_source_offset
from transiteye.diagnostics.eclipse import odd_even_depths, search_secondary
from transiteye.diagnostics.stellar_density import (
    G_CGS,
    R_SUN_CM,
    SECONDS_PER_DAY,
    catalogue_density_gcc,
)

GLOBAL_BINS = 1024
LOCAL_BINS = 256
ODD_EVEN_BINS = 128
SECONDARY_BINS = 128
CENTROID_BINS = 128
LOCAL_HALF_WINDOW_DURATIONS = 4.0
NARROW_HALF_WINDOW_DURATIONS = 2.0
DEPTH_CLIP = 4.0
NOISE_CLIP = 30.0
CENTROID_CLIP = 10.0
R_EARTH_CM = 6.371e8

VIEW_SHAPES: dict[str, tuple[int, int]] = {
    "global": (3, GLOBAL_BINS),
    "local": (3, LOCAL_BINS),
    "odd_even": (4, ODD_EVEN_BINS),
    "secondary": (3, SECONDARY_BINS),
    "centroid": (3, CENTROID_BINS),
}

SIGNAL_SCALARS = (
    "log10_depth_ppm",
    "log10_period_days",
    "log10_duration_hours",
    "log10_duty_cycle",
    "log10_detection_snr",
    "log10_events",
    "odd_even_z",
    "secondary_to_primary_depth",
    "secondary_snr",
    "secondary_phase",
    "centroid_shift_z",
    "centroid_missing",
)
STELLAR_SCALARS = (
    "log10_stellar_radius_rsun",
    "teff_over_5778",
    "logg_cgs",
    "log10_companion_radius_rearth",
    "ln_density_ratio",
    "stellar_missing",
)
SCALAR_NAMES = SIGNAL_SCALARS + STELLAR_SCALARS


@dataclass(frozen=True, slots=True)
class FoldedSeries:
    """Detrended, normalized flux (median ~1) and optional centroids on one time axis."""

    time_days: NDArray[np.float64]
    flux: NDArray[np.float64]
    centroid_column: NDArray[np.float64] | None = None
    centroid_row: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        n = self.time_days.shape
        if self.time_days.ndim != 1 or self.flux.shape != n:
            raise ValueError("time_days and flux must be one-dimensional and aligned.")
        for values in (self.centroid_column, self.centroid_row):
            if values is not None and values.shape != n:
                raise ValueError("Centroid series must align with time_days.")


@dataclass(frozen=True, slots=True)
class CandidateViews:
    """Fixed-shape views and scalars for one candidate, with provenance of the measurement."""

    views: Mapping[str, NDArray[np.float32]]
    scalars: NDArray[np.float32]
    period_days: float
    epoch_days: float
    duration_hours: float
    depth: float
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _phase_offset(
    time: NDArray[np.float64], epoch: float | NDArray[np.float64], period: float
) -> NDArray[np.float64]:
    """Time from the nearest event, in days, in [-P/2, P/2)."""
    return (time - epoch + 0.5 * period) % period - 0.5 * period


@dataclass(frozen=True, slots=True)
class BoxEvent:
    """A box-shaped description of a periodic dip: epoch, duration, depth and its white SNR."""

    epoch_days: float
    duration_days: float
    depth: float
    snr: float


def measure_box_duration(
    time_days: NDArray[np.float64],
    flux: NDArray[np.float64],
    period_days: float,
    epoch_days: float,
    *,
    min_hours: float = 0.4,
    max_hours: float = 24.0,
    durations: int = 25,
) -> BoxEvent | None:
    """Box duration and epoch that maximise the white-noise SNR at a fixed period.

    The blind search's duration grid can be capped below real transit durations, so the
    duration is measured here: for each trial width (log-spaced, at most a fifth of the period)
    the epoch is scanned over +-half a width around the given epoch, and the width and epoch of
    the highest depth * sqrt(n_in) / sigma are kept. For a limb-darkened transit the optimum box
    lies between T23 and T14; it is a box-equivalent duration, not T14.
    """
    if not (period_days > 0 and math.isfinite(epoch_days)):
        raise ValueError("Period must be positive and the epoch finite.")
    finite = np.isfinite(time_days) & np.isfinite(flux)
    time, values = time_days[finite], flux[finite]
    upper = min(max_hours / 24.0, 0.2 * period_days)
    lower = min(min_hours / 24.0, 0.5 * upper)
    widths = np.geomspace(lower, upper, durations)
    offsets = _phase_offset(time, epoch_days, period_days)
    outside = np.abs(offsets) > 1.5 * upper
    if np.count_nonzero(outside) < 50:
        outside = np.abs(offsets) > upper
    if np.count_nonzero(outside) < 20:
        return None
    baseline = float(np.median(values[outside]))
    sigma = _robust_sigma(values[outside])
    if not np.isfinite(sigma) or sigma <= 0:
        return None
    near = np.abs(offsets) <= 1.5 * upper
    offsets, values = offsets[near], values[near]
    best: BoxEvent | None = None
    for width in widths:
        for shift in np.linspace(-0.5, 0.5, 9) * width:
            inside = np.abs(offsets - shift) <= 0.5 * width
            n_in = int(np.count_nonzero(inside))
            if n_in < 3:
                continue
            depth = baseline - float(np.mean(values[inside]))
            snr = depth * math.sqrt(n_in) / sigma
            if best is None or snr > best.snr:
                best = BoxEvent(epoch_days + float(shift), float(width), depth, snr)
    return best


def align_sector(
    time_days: NDArray[np.float64],
    flux: NDArray[np.float64],
    period_days: float,
    duration_days: float,
    *,
    oversample: int = 6,
) -> BoxEvent | None:
    """Best box epoch at a fixed period and width anywhere in phase, for one sector.

    Sectors years apart cannot be phase-connected with a single-sector period (the cycle count
    across the gap is ambiguous), so each sector's events are located independently. The fold
    is histogrammed in bins of width/oversample and a circular running sum gives every trial
    epoch at once, which costs O(N + bins) rather than O(N * trials).
    """
    if not (period_days > 0 and 0 < duration_days < 0.5 * period_days):
        raise ValueError("Need a positive period and a duration below half of it.")
    finite = np.isfinite(time_days) & np.isfinite(flux)
    time, values = time_days[finite], flux[finite]
    if time.size < 50:
        return None
    bins = max(int(round(oversample * period_days / duration_days)), oversample + 1)
    reference = float(time[0])
    index = np.minimum((((time - reference) / period_days) % 1.0 * bins).astype(np.int64), bins - 1)
    sums = np.bincount(index, weights=values, minlength=bins)
    counts = np.bincount(index, minlength=bins).astype(np.float64)
    window = np.ones(oversample)
    wrapped_sums = np.concatenate([sums, sums[: oversample - 1]])
    wrapped_counts = np.concatenate([counts, counts[: oversample - 1]])
    box_sums = np.convolve(wrapped_sums, window, mode="valid")
    box_counts = np.convolve(wrapped_counts, window, mode="valid")
    baseline = float(np.median(values))
    sigma = _robust_sigma(values)
    if not np.isfinite(sigma) or sigma <= 0:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        depth = baseline - box_sums / box_counts
        snr = np.where(box_counts >= 3, depth * np.sqrt(box_counts) / sigma, -np.inf)
    best = int(np.argmax(snr))
    if not np.isfinite(snr[best]):
        return None
    centre_phase = (best + 0.5 * oversample) / bins
    return BoxEvent(reference + centre_phase * period_days, duration_days, float(depth[best]), float(snr[best]))


def _bin_median(
    x: NDArray[np.float64], y: NDArray[np.float64], lo: float, hi: float, bins: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Median of y in equal bins of x over [lo, hi); empty bins are interpolated (count 0)."""
    inside = np.isfinite(x) & np.isfinite(y) & (x >= lo) & (x < hi)
    index = np.minimum(((x[inside] - lo) / (hi - lo) * bins).astype(np.int64), bins - 1)
    values = y[inside]
    counts = np.bincount(index, minlength=bins).astype(np.float64)
    medians = np.full(bins, np.nan)
    if index.size:
        order = np.argsort(index, kind="stable")
        index, values = index[order], values[order]
        starts = np.flatnonzero(np.r_[True, index[1:] != index[:-1]])
        for start, end in zip(starts, np.r_[starts[1:], index.size], strict=True):
            medians[index[start]] = float(np.median(values[start:end]))
    filled = np.isfinite(medians)
    if not filled.any():
        return np.zeros(bins), counts
    if not filled.all():
        grid = np.arange(bins)
        medians = np.interp(grid, grid[filled], medians[filled])
    return medians, counts


def _robust_sigma(values: NDArray[np.float64]) -> float:
    values = values[np.isfinite(values)]
    if values.size < 2:
        return float("nan")
    return 1.4826 * float(np.median(np.abs(values - np.median(values))))


def _flux_view(
    offsets: NDArray[np.float64],
    flux: NDArray[np.float64],
    lo: float,
    hi: float,
    bins: int,
    baseline: float,
    depth: float,
    sigma: float,
) -> NDArray[np.float32]:
    medians, counts = _bin_median(offsets, flux, lo, hi, bins)
    occupancy = counts / counts.max() if counts.max() > 0 else counts
    depth_gauge = np.clip((medians - baseline) / depth, -DEPTH_CLIP, DEPTH_CLIP)
    noise_gauge = np.clip((medians - baseline) / sigma, -NOISE_CLIP, NOISE_CLIP) / 10.0
    return np.stack([depth_gauge, noise_gauge, occupancy]).astype(np.float32)


def _centroid_residuals(
    offsets: NDArray[np.float64],
    cycle: NDArray[np.int64],
    values: NDArray[np.float64],
    duration: float,
    half_window: float,
) -> NDArray[np.float64]:
    """Remove a straight line fitted to each event's out-of-event baseline within the window."""
    residual = np.full(values.shape, np.nan)
    window = np.abs(offsets) <= half_window
    baseline = window & (np.abs(offsets) >= 0.75 * duration)
    for c in np.unique(cycle[window]):
        in_cycle = window & (cycle == c)
        base = baseline & (cycle == c) & np.isfinite(values)
        if np.count_nonzero(base) < 6:
            continue
        slope, intercept = np.polyfit(offsets[base], values[base], 1)
        residual[in_cycle] = values[in_cycle] - (slope * offsets[in_cycle] + intercept)
    return residual


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _asinh(value: float | None, scale: float = 1.0, cap: float = 50.0) -> float:
    """Signed compression of a z-like statistic; an overflowing (infinite) z maps to the cap."""
    if value is None or math.isnan(value):
        return 0.0
    return float(math.asinh(max(-cap, min(cap, value)) / scale))


def build_candidate_views(
    series: FoldedSeries,
    *,
    period_days: float,
    epoch_days: float,
    duration_hours: float,
    detection_snr: float,
    stellar: Mapping[str, Any] | None = None,
    parity_mask: NDArray[np.bool_] | None = None,
) -> CandidateViews:
    """Project a detrended light curve onto the five fixed views and the scalar vector.

    ``series`` holds detrended flux normalized to a median of one, from one or several sectors.
    Sectors aligned independently are passed on a shifted time axis on which the single
    ephemeris (``epoch_days``, ``period_days``) holds. Cycle parity is only defined where
    the cycle count is known, so ``parity_mask`` selects the cadences (one phase-connected
    stretch, normally the detection sector) used for the odd/even view and statistic.
    ``stellar`` may hold header values ``radius`` (R_sun), ``teff`` (K) and ``logg`` (cgs); any
    missing or non-physical value is replaced by a neutral number and flagged.
    """
    if not (period_days > 0 and duration_hours > 0 and math.isfinite(epoch_days)):
        raise ValueError("Period and duration must be positive and the epoch finite.")
    time, flux = series.time_days, series.flux
    finite = np.isfinite(time) & np.isfinite(flux)
    if np.count_nonzero(finite) < 100:
        raise ValueError("Too few finite cadences for multi-view extraction.")
    duration = duration_hours / 24.0
    period = period_days
    if duration >= 0.5 * period:
        raise ValueError("Duration must be shorter than half the period.")
    offsets = _phase_offset(time, epoch_days, period)
    cycle = np.round((time - epoch_days) / period).astype(np.int64)

    out_of_event = finite & (np.abs(offsets) > duration)
    if np.count_nonzero(out_of_event) < 50:
        raise ValueError("Too few out-of-event cadences to set the baseline.")
    baseline = float(np.median(flux[out_of_event]))
    sigma = _robust_sigma(flux[out_of_event])
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = float(np.std(flux[out_of_event])) or 1e-6

    # Primary depth: median of in-event cadences within the central half duration.
    core = finite & (np.abs(offsets) <= 0.25 * duration)
    if np.count_nonzero(core) < 3:
        raise ValueError("Too few cadences inside the primary event.")
    measured_depth = baseline - float(np.median(flux[core]))
    # Floor at the per-cadence noise over sqrt(core cadences), so a marginal dip cannot blow up
    # the depth gauge.
    depth_floor = sigma / math.sqrt(np.count_nonzero(core))
    depth = max(measured_depth, depth_floor)

    local_half = min(LOCAL_HALF_WINDOW_DURATIONS * duration, 0.5 * period)
    narrow_half = min(NARROW_HALF_WINDOW_DURATIONS * duration, 0.5 * period)
    phase = offsets / period
    views: dict[str, NDArray[np.float32]] = {
        "global": _flux_view(phase, flux, -0.5, 0.5, GLOBAL_BINS, baseline, depth, sigma),
        "local": _flux_view(offsets, flux, -local_half, local_half, LOCAL_BINS, baseline, depth, sigma),
    }

    eligible = np.ones(time.shape, dtype=np.bool_) if parity_mask is None else np.asarray(parity_mask, dtype=np.bool_)
    if eligible.shape != time.shape:
        raise ValueError("parity_mask must align with time_days.")
    odd = eligible & (cycle % 2 == 1)
    even = eligible & (cycle % 2 == 0)
    odd_view = _flux_view(offsets[odd], flux[odd], -narrow_half, narrow_half, ODD_EVEN_BINS, baseline, depth, sigma)
    even_view = _flux_view(offsets[even], flux[even], -narrow_half, narrow_half, ODD_EVEN_BINS, baseline, depth,
                           sigma)
    views["odd_even"] = np.stack([odd_view[0], odd_view[2], even_view[0], even_view[2]]).astype(np.float32)

    good_time, good_flux = time[finite], flux[finite]
    secondary = search_secondary(good_time, good_flux, period, epoch_days, duration)
    secondary_phase = secondary.phase if secondary is not None else 0.5
    secondary_offsets = _phase_offset(time, epoch_days + secondary_phase * period, period)
    views["secondary"] = _flux_view(
        secondary_offsets, flux, -narrow_half, narrow_half, SECONDARY_BINS, baseline, depth, sigma
    )

    centroid_shift_z: float | None = None
    centroid_view = np.zeros(VIEW_SHAPES["centroid"], dtype=np.float32)
    if series.centroid_column is not None and series.centroid_row is not None:
        channels = []
        for values in (series.centroid_column, series.centroid_row):
            residual = _centroid_residuals(offsets, cycle, values, duration, local_half)
            scatter = _robust_sigma(residual[np.abs(offsets) >= 0.75 * duration])
            medians, counts = _bin_median(offsets, residual, -narrow_half, narrow_half, CENTROID_BINS)
            scale = scatter if np.isfinite(scatter) and scatter > 0 else 1.0
            channels.append((np.clip(medians / scale, -CENTROID_CLIP, CENTROID_CLIP) / 3.0, counts))
        occupancy = channels[0][1] / channels[0][1].max() if channels[0][1].max() > 0 else channels[0][1]
        if occupancy.max() > 0:
            centroid_view = np.stack([channels[0][0], channels[1][0], occupancy]).astype(np.float32)
            column = np.where(finite, series.centroid_column, np.nan)
            row = np.where(finite, series.centroid_row, np.nan)
            offset = centroid_source_offset(
                time, column, row, period_days=period, epoch_days=epoch_days, duration_days=duration,
                depth=min(max(depth, 1e-6), 0.999),
            )
            centroid_shift_z = offset.shift_z if offset is not None else None
    views["centroid"] = centroid_view

    template = (np.abs(offsets) <= 0.5 * duration).astype(np.float64)
    parity = finite & eligible
    odd_even = odd_even_depths(time[parity], flux[parity], template[parity], period, epoch_days, duration)
    events = int(np.unique(cycle[finite & (np.abs(offsets) <= 0.5 * duration)]).size)

    stellar = stellar or {}
    radius = _finite_float(stellar.get("radius"))
    teff = _finite_float(stellar.get("teff"))
    logg = _finite_float(stellar.get("logg"))
    radius = radius if radius is not None and 0.05 < radius < 500 else None
    teff = teff if teff is not None and 2000 < teff < 60000 else None
    logg = logg if logg is not None and -1 < logg < 6 else None
    stellar_missing = radius is None or teff is None or logg is None

    positive_depth = max(measured_depth, 1e-7)
    ratio = math.sqrt(positive_depth)
    companion_radius = None if radius is None else ratio * radius * R_SUN_CM / R_EARTH_CM
    # Density implied by period and duration for a central (b = 0), circular transit of a dark
    # companion: a/R* = P (1 + k) / (pi T14), rho* = 3 pi (a/R*)^3 / (G P^2).
    a_over_r = period * (1.0 + ratio) / (math.pi * duration)
    transit_density = 3.0 * math.pi * a_over_r**3 / (G_CGS * (period * SECONDS_PER_DAY) ** 2)
    density_ratio = None
    if radius is not None and logg is not None:
        density_ratio = math.log(transit_density / catalogue_density_gcc(logg, radius))

    secondary_ratio = 0.0 if secondary is None else float(np.clip(secondary.depth / depth, -2.0, 2.0))
    scalars = {
        "log10_depth_ppm": math.log10(positive_depth * 1e6),
        "log10_period_days": math.log10(period),
        "log10_duration_hours": math.log10(duration_hours),
        "log10_duty_cycle": math.log10(duration / period),
        "log10_detection_snr": math.log10(max(detection_snr, 1.0)),
        "log10_events": math.log10(max(events, 1)),
        "odd_even_z": _asinh(None if odd_even is None else odd_even.z_score, 3.0),
        "secondary_to_primary_depth": secondary_ratio,
        "secondary_snr": _asinh(None if secondary is None else secondary.snr, 3.0),
        "secondary_phase": float(secondary_phase),
        "centroid_shift_z": _asinh(centroid_shift_z, 3.0),
        "centroid_missing": float(centroid_shift_z is None),
        "log10_stellar_radius_rsun": 0.0 if radius is None else math.log10(radius),
        "teff_over_5778": 1.0 if teff is None else teff / 5778.0,
        "logg_cgs": 4.4 if logg is None else logg,
        "log10_companion_radius_rearth": 0.0 if companion_radius is None else math.log10(companion_radius),
        "ln_density_ratio": 0.0 if density_ratio is None else float(np.clip(density_ratio, -8.0, 8.0)),
        "stellar_missing": float(stellar_missing),
    }
    vector = np.array([scalars[name] for name in SCALAR_NAMES], dtype=np.float32)
    for name, view in views.items():
        if view.shape != VIEW_SHAPES[name] or not np.isfinite(view).all():
            raise ValueError(f"View {name} has the wrong shape or non-finite values.")
    if not np.isfinite(vector).all():
        raise ValueError("Scalar vector contains non-finite values.")
    return CandidateViews(
        views=views,
        scalars=vector,
        period_days=period,
        epoch_days=epoch_days,
        duration_hours=duration_hours,
        depth=measured_depth,
        metadata={
            "baseline": baseline,
            "sigma": sigma,
            "events": events,
            "secondary_found": secondary is not None,
            "odd_even_found": odd_even is not None,
            "centroid_found": centroid_shift_z is not None,
        },
    )
