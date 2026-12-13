"""Transit Least Squares (Hippke & Heller 2019) as an optional search back end.

The comparison with BLS is meant to isolate the template: TLS sees exactly the flux the BLS sees.
Under the physical duration policy that means the same period bands, each searched on flux
detrended with the same band window, so a difference in recovery cannot come from detrending.
Each band contributes its strongest TLS peak; peaks are admitted by TLS's own signal detection
efficiency (SDE) threshold, and the TLS SNR is recorded beside it so the two detectors can also
be compared at a common SNR threshold.

``transitleastsquares`` is an optional dependency (extra ``tls``).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from transiteye.detection.bls import physical_period_bands
from transiteye.domain.models import AnalysisSettings
from transiteye.preprocessing.detrend import DualLightCurve

logger = logging.getLogger(__name__)

DEFAULT_SDE_THRESHOLD = 7.0  # Hippke & Heller (2019): ~1% false-alarm rate on white noise


@dataclass(frozen=True, slots=True)
class TlsPeak:
    """The strongest TLS signal in one period band."""

    period_days: float
    epoch_days: float
    duration_hours: float
    depth_ppm: float
    sde: float
    snr: float
    transit_count: int
    band: tuple[float, float]


def _run_tls(time: NDArray[np.float64], flux: NDArray[np.float64],
             error: NDArray[np.float64] | None, period_min: float, period_max: float,
             threads: int) -> TlsPeak | None:
    from transitleastsquares import transitleastsquares

    good = np.isfinite(time) & np.isfinite(flux)
    if error is not None:
        good &= np.isfinite(error) & (error > 0)
    if np.count_nonzero(good) < 100:
        return None
    model = transitleastsquares(time[good], flux[good],
                                None if error is None else error[good], verbose=False)
    result = model.power(period_min=period_min, period_max=period_max, use_threads=threads,
                         show_progress_bar=False, verbose=False)
    sde = float(result.SDE)
    if not math.isfinite(sde) or not math.isfinite(float(result.period)):
        return None
    return TlsPeak(
        period_days=float(result.period), epoch_days=float(result.T0),
        duration_hours=24.0 * float(result.duration),
        depth_ppm=1e6 * (1.0 - float(result.depth)), sde=sde, snr=float(result.snr),
        transit_count=int(result.distinct_transit_count)
        if math.isfinite(result.distinct_transit_count) else 0,
        band=(period_min, period_max),
    )


def tls_search(pass1: DualLightCurve, settings: AnalysisSettings,
               band_detrender: Callable[[float], NDArray[np.float64]] | None = None,
               threads: int = 1) -> tuple[TlsPeak, ...]:
    """TLS over the BLS's period bands and band-detrended flux; peaks sorted by SDE."""
    prepared = pass1.prepared
    time = np.asarray(prepared.time_days, dtype=np.float64)
    error = prepared.flux_error_normalized
    finite = time[np.isfinite(time)]
    baseline = float(finite.max() - finite.min()) if finite.size else 0.0
    min_period = settings.bls_min_period_days
    max_period = (settings.bls_max_period_days if settings.bls_max_period_days is not None
                  else max(min_period + 0.1, 0.5 * baseline))
    if settings.bls_duration_policy == "physical":
        if band_detrender is None:
            raise ValueError("The physical duration policy requires a band_detrender.")
        bands = physical_period_bands(
            min_period, max_period, settings.bls_min_duration_hours / 24.0,
            settings.bls_max_duration_hours / 24.0, settings.bls_period_bands,
            settings.bls_stellar_density_gcc,
        )
        cache: dict[float, NDArray[np.float64]] = {}
        searches = []
        for low, high, longest in bands:
            window = round(max(pass1.window_days, 3.0 * longest), 6)
            if window not in cache:
                cache[window] = np.asarray(band_detrender(window), dtype=np.float64)
            searches.append((low, high, cache[window]))
    else:
        searches = [(min_period, max_period, np.asarray(pass1.detrended_flux, dtype=np.float64))]
    peaks = []
    for low, high, flux in searches:
        try:
            peak = _run_tls(time, flux, error, low, high, threads)
        except Exception as exc:  # a failed band is logged and contributes no peak
            logger.warning("TLS failed in band %.3f-%.3f d: %s", low, high, exc)
            continue
        if peak is not None:
            peaks.append(peak)
    return tuple(sorted(peaks, key=lambda p: p.sde, reverse=True))


HARMONIC_ORDERS = (1, 2, 3, 4, 5)
HARMONIC_TOLERANCE = 0.01


def is_harmonic(period: float, reference: float, tolerance: float = HARMONIC_TOLERANCE) -> bool:
    """True when period/reference is within ``tolerance`` of n or 1/n for n in 1..5."""
    ratio = period / reference
    return any(abs(ratio * n - 1.0) <= tolerance or abs(ratio / n - 1.0) <= tolerance
               for n in HARMONIC_ORDERS)


def admitted(peaks: tuple[TlsPeak, ...], max_candidates: int,
             sde_threshold: float = DEFAULT_SDE_THRESHOLD) -> tuple[TlsPeak, ...]:
    """Peaks above the SDE threshold, strongest first, at most ``max_candidates``.

    Each band normalises its own SDE, so one strong signal reappears at its harmonics in the
    other bands; a peak harmonically related to a stronger admitted peak is dropped.
    """
    kept: list[TlsPeak] = []
    for peak in peaks:
        if peak.sde < sde_threshold:
            continue
        if any(is_harmonic(peak.period_days, k.period_days) for k in kept):
            continue
        kept.append(peak)
        if len(kept) == max_candidates:
            break
    return tuple(kept)
