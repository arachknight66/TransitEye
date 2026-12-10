"""Uncertainty-weighted Box Least Squares (BLS) periodogram search."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.timeseries import BoxLeastSquares
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class BlsPeriodogram:
    """Results of a Box Least Squares period search."""

    periods: NDArray[np.float64]
    powers: NDArray[np.float64]
    durations: NDArray[np.float64]
    depths: NDArray[np.float64]
    transit_times: NDArray[np.float64]
    best_period: float
    best_duration_hours: float
    best_epoch_days: float
    best_depth_ppm: float
    best_snr: float
    sde: float


class BlsSearchBudgetExceeded(ValueError):
    """The requested BLS period grid exceeds its explicit trial-period budget."""


_G_CGS: float = 6.674e-8
_SECONDS_PER_DAY: float = 86400.0
DURATION_POLICIES: tuple[str, ...] = ("global", "physical")


def circular_transit_duration_days(period_days: float, stellar_density_gcc: float) -> float:
    """Central (b=0) transit duration for a circular orbit around a star of density rho.

    Kepler's third law gives a/R* = (G rho P^2 / 3 pi)^(1/3), so T ~ (P/pi) arcsin(R*/a) and
    T scales as P^(1/3) rho^(-1/3). Contact or sub-contact orbits (a/R* <= 1) return P/2.
    """
    if not np.isfinite(period_days) or period_days <= 0:
        raise ValueError("period_days must be finite and positive.")
    if not np.isfinite(stellar_density_gcc) or stellar_density_gcc <= 0:
        raise ValueError("stellar_density_gcc must be finite and positive.")
    period_s = period_days * _SECONDS_PER_DAY
    a_over_r = (_G_CGS * stellar_density_gcc * period_s**2 / (3.0 * np.pi)) ** (1.0 / 3.0)
    if a_over_r <= 1.0:
        return 0.5 * period_days
    return float(period_days / np.pi * np.arcsin(1.0 / a_over_r))


def physical_period_bands(
    min_period: float,
    max_period: float,
    min_duration_days: float,
    max_duration_days: float,
    num_bands: int,
    stellar_density_gcc: float,
    duration_margin: float = 1.3,
) -> tuple[tuple[float, float, float], ...]:
    """Split a period range into log bands, each with its own maximum searched duration.

    Each band's longest duration is ``duration_margin`` times the central circular duration at
    the band's longest period for the given (deliberately low) stellar density, capped by the
    caller's maximum and by one quarter of the band's shortest period (astropy requires every
    duration to be shorter than every trial period).
    Returns (band_min_period, band_max_period, band_max_duration_days) tuples.
    """
    if num_bands < 1:
        raise ValueError("num_bands must be positive.")
    edges = np.geomspace(min_period, max_period, num_bands + 1)
    bands: list[tuple[float, float, float]] = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        physical = duration_margin * circular_transit_duration_days(float(high), stellar_density_gcc)
        upper = min(max_duration_days, physical, 0.25 * float(low))
        if upper <= min_duration_days:
            upper = min(min_duration_days * 1.5, np.nextafter(float(low), 0.0))
        bands.append((float(low), float(high), float(upper)))
    return tuple(bands)


def _estimated_grid_size(
    baseline: float, min_period: float, max_period: float, min_duration: float, oversample: float
) -> float:
    frequency_step = oversample * min_duration / baseline**2
    span = 1.0 / min_period - 1.0 / max_period
    return span / frequency_step if frequency_step > 0 else float("inf")


def _robust_out_of_transit_sigma(
    time_days: NDArray[np.float64],
    flux: NDArray[np.float64],
    period: float,
    epoch: float,
    duration_days: float,
) -> float:
    """Robust (MAD) per-cadence scatter excluding the candidate's own in-transit cadences."""
    phase = ((time_days - epoch + 0.5 * period) % period) - 0.5 * period
    outside = np.abs(phase) > duration_days
    values = flux[outside] if np.count_nonzero(outside) >= 10 else flux
    centre = float(np.median(values))
    return float(1.4826 * np.median(np.abs(values - centre)))


def run_bls(
    time_days: NDArray[np.float64],
    flux: NDArray[np.float64],
    flux_err: NDArray[np.float64] | None = None,
    min_period: float = 0.3,
    max_period: float | None = None,
    min_duration_hours: float = 0.5,
    max_duration_hours: float = 12.0,
    num_durations: int = 15,
    oversample: float = 5.0,
    device: str = "auto",
    *,
    max_trial_periods: int | None = None,
    duration_policy: str = "global",
    num_period_bands: int = 6,
    stellar_density_gcc: float = 0.1,
    snr_noise: str = "std",
) -> BlsPeriodogram:
    """Run BLS, rejecting an oversized period grid when a budget is supplied.

    duration_policy:
        ``"global"`` (historical) caps every trial duration at a quarter of ``min_period``,
        which is 1.8 h for the 0.3-day default. ``"physical"`` splits the period range into
        ``num_period_bands`` log bands whose longest duration follows T ~ P^(1/3) rho^(-1/3)
        for a deliberately low ``stellar_density_gcc`` (0.1 g/cm^3 covers dwarfs and subgiants).
    snr_noise:
        ``"std"`` (historical) uses the standard deviation of all cadences; ``"robust_oot"``
        uses the MAD of cadences outside the best candidate's transits.
    """
    if duration_policy not in DURATION_POLICIES:
        raise ValueError(f"duration_policy must be one of {DURATION_POLICIES}.")
    if snr_noise not in ("std", "robust_oot"):
        raise ValueError("snr_noise must be 'std' or 'robust_oot'.")
    if max_trial_periods is not None and (
        isinstance(max_trial_periods, bool)
        or not isinstance(max_trial_periods, (int, np.integer))
        or max_trial_periods < 1
    ):
        raise ValueError("max_trial_periods must be a positive integer or None.")

    length = len(time_days)
    if length < 50:
        raise ValueError("BLS requires at least 50 cadences.")

    baseline = float(time_days[-1] - time_days[0])
    if baseline <= 0:
        raise ValueError("Time baseline must be positive.")

    if max_period is None:
        max_period = max(min_period + 0.1, 0.5 * baseline)

    min_dur_days = min_duration_hours / 24.0
    if duration_policy == "global":
        max_dur_days = min(max_duration_hours / 24.0, 0.25 * min_period)
        if max_dur_days <= min_dur_days:
            max_dur_days = min(min_dur_days * 1.5, np.nextafter(min_period, 0.0))
        bands: tuple[tuple[float, float, float], ...] = ((min_period, max_period, max_dur_days),)
    else:
        bands = physical_period_bands(
            min_period, max_period, min_dur_days, max_duration_hours / 24.0,
            num_period_bands, stellar_density_gcc,
        )

    model = BoxLeastSquares(time_days, flux, dy=flux_err)
    model_baseline = float(np.ptp(time_days))

    if max_trial_periods is not None and np.isfinite(oversample) and oversample > 0:
        # Astropy's autoperiod uses df = frequency_factor * min(duration) / baseline**2.
        # Its rounded endpoint can add at most one period outside each requested band.
        estimated = sum(
            _estimated_grid_size(model_baseline, low, high, min_dur_days, oversample)
            for low, high, _ in bands
        )
        if estimated > max_trial_periods + len(bands):
            raise BlsSearchBudgetExceeded(
                f"BLS trial-period grid exceeds max_trial_periods={max_trial_periods}; "
                "reduce the requested search range or change the explicit budget."
            )

    period_parts: list[NDArray[np.float64]] = []
    power_parts: list[NDArray[np.float64]] = []
    duration_parts: list[NDArray[np.float64]] = []
    depth_parts: list[NDArray[np.float64]] = []
    time_parts: list[NDArray[np.float64]] = []
    for index, (low, high, band_max_duration) in enumerate(bands):
        durations_days = np.geomspace(min_dur_days, band_max_duration, num_durations)
        periods = np.asarray(
            model.autoperiod(
                durations_days,
                minimum_period=low,
                maximum_period=high,
                frequency_factor=oversample,
            ),
            dtype=np.float64,
        )
        # Astropy's grid may overshoot requested limits by one grid step; bands are half-open
        # except the last, so shared edges are searched once.
        last = index == len(bands) - 1
        keep = (periods >= low) & ((periods <= high) if last else (periods < high))
        periods = periods[keep]
        if periods.size == 0:
            continue
        result = model.power(periods, durations_days)
        period_parts.append(periods)
        power_parts.append(np.asarray(result.power, dtype=np.float64))
        duration_parts.append(np.asarray(result.duration, dtype=np.float64))
        depth_parts.append(np.asarray(result.depth, dtype=np.float64))
        time_parts.append(np.asarray(result.transit_time, dtype=np.float64))

    if not period_parts:
        raise ValueError("No trial periods fall within the requested BLS search range.")
    periods = np.concatenate(period_parts)
    if max_trial_periods is not None and periods.size > max_trial_periods:
        raise BlsSearchBudgetExceeded(
            f"BLS trial-period grid has {periods.size} periods, exceeding "
            f"max_trial_periods={max_trial_periods}."
        )
    powers = np.concatenate(power_parts)
    result_durations = np.concatenate(duration_parts)
    result_depths = np.concatenate(depth_parts)
    result_times = np.concatenate(time_parts)
    order = np.argsort(periods, kind="stable")
    periods, powers = periods[order], powers[order]
    result_durations, result_depths, result_times = (
        result_durations[order], result_depths[order], result_times[order]
    )

    # Signal Detection Efficiency (SDE)
    mean_power = float(np.mean(powers))
    std_power = float(np.std(powers))
    max_idx = int(np.argmax(powers))
    best_power = float(powers[max_idx])
    sde = float((best_power - mean_power) / std_power) if std_power > 0 else 0.0

    best_period = float(periods[max_idx])
    best_duration = float(result_durations[max_idx]) * 24.0  # in hours
    best_epoch = float(result_times[max_idx])
    best_depth = float(result_depths[max_idx]) * 1e6  # in ppm

    stats = model.compute_stats(best_period, best_duration / 24.0, best_epoch)
    depth_val = float(stats["depth"][0]) if "depth" in stats else (best_depth / 1e6)
    in_transit_pts = sum(stats.get("per_transit_count", [1]))
    if snr_noise == "std":
        scatter = float(np.std(flux)) if len(flux) > 1 else 1.0
    else:
        scatter = _robust_out_of_transit_sigma(
            time_days, flux, best_period, best_epoch, best_duration / 24.0
        )
    snr = float(depth_val / (scatter / np.sqrt(max(1, in_transit_pts)))) if scatter > 0 else 0.0

    return BlsPeriodogram(
        periods=periods,
        powers=powers,
        durations=result_durations * 24.0,
        depths=result_depths * 1e6,
        transit_times=result_times,
        best_period=best_period,
        best_duration_hours=best_duration,
        best_epoch_days=best_epoch,
        best_depth_ppm=best_depth,
        best_snr=max(0.0, snr),
        sde=sde,
    )
