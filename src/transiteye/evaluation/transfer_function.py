"""Ledger A: measure what detrending and search do to transits of known shape.

Every injection is a symmetric trapezoid (exact exposure integral) multiplied into a real or
synthetic host light curve. Two quantities are measured per injection:

* **depth retention**: the detrended in-transit depth of (host + injection) minus that of the
  host alone, divided by the injected depth. Differencing against the host's own detrended flux
  cancels the noise realisation, so this isolates the detrender's transfer function. It is
  measured twice: *search* retention uses the unmasked band window that the blind search sees
  (this sets detection SNR); *measurement* retention masks the known events and uses the pass-2
  window max(3T, 0.5 d), which is the flux that depths, durations and fits are measured on.
* **recovery**: whether the blind search finds the injected period (or a 1/2, 2, 1/3 or 3
  alias within 1%), and the recovered duration ratio.

The release gate in the product plan requires median *measurement* retention >= 0.95 and
5th-percentile >= 0.85 for every injected duration up to 13 hours. Search retention is reported,
not gated: it is what the injection-recovery rate already integrates.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from transiteye.characterization.fitting import evaluate_trapezoid
from transiteye.detection.bls import physical_period_bands
from transiteye.detection.peaks import find_candidates
from transiteye.domain.models import AnalysisSettings, LightCurve
from transiteye.preprocessing.detrend import (
    build_in_transit_mask,
    detrend_biweight,
    two_pass_detrend,
)
from transiteye.preprocessing.representation import PreparedLightCurve, prepare_light_curve

ALIAS_FACTORS: tuple[float, ...] = (1.0, 0.5, 2.0, 1.0 / 3.0, 3.0)


@dataclass(frozen=True, slots=True)
class Injection:
    period_days: float
    duration_hours: float
    depth_ppm: float
    epoch_offset_fraction: float = 0.37
    ingress_fraction: float = 0.2


@dataclass(frozen=True, slots=True)
class TransferRow:
    host_id: str
    period_days: float
    duration_hours: float
    depth_ppm: float
    detrend_window_days: float
    depth_retention: float | None
    measurement_retention: float | None
    recovered: bool
    recovered_period_days: float | None
    recovered_duration_ratio: float | None
    alias_factor: float | None
    failure: str | None = None


def injection_grid(
    periods: Sequence[float], durations_hours: Sequence[float], depths_ppm: Sequence[float]
) -> tuple[Injection, ...]:
    """Full Cartesian grid, skipping durations no shorter than a quarter period."""
    return tuple(
        Injection(p, t, d)
        for p in periods for t in durations_hours for d in depths_ppm
        if t / 24.0 < 0.25 * p
    )


def band_window_days(period_days: float, settings: AnalysisSettings, baseline: float) -> float:
    """Detrending window the physical search uses for the band containing ``period_days``."""
    max_period = settings.bls_max_period_days or max(
        settings.bls_min_period_days + 0.1, 0.5 * baseline
    )
    for low, high, longest in physical_period_bands(
        settings.bls_min_period_days, max_period, settings.bls_min_duration_hours / 24.0,
        settings.bls_max_duration_hours / 24.0, settings.bls_period_bands,
        settings.bls_stellar_density_gcc,
    ):
        if low <= period_days <= high:
            return max(settings.baseline_window_days, 3.0 * longest)
    return settings.baseline_window_days


def _inject(prepared: PreparedLightCurve, injection: Injection) -> tuple[
    NDArray[np.float64], NDArray[np.bool_], float
]:
    time = prepared.time_days
    epoch = float(time[0] + injection.epoch_offset_fraction * injection.period_days)
    model = evaluate_trapezoid(
        time, epoch_days=epoch, period_days=injection.period_days,
        duration_days=injection.duration_hours / 24.0, depth=injection.depth_ppm * 1e-6,
        ingress_fraction=injection.ingress_fraction,
    )
    phase = ((time - epoch + 0.5 * injection.period_days) % injection.period_days)
    phase -= 0.5 * injection.period_days
    flat = np.abs(phase) <= 0.5 * (1 - injection.ingress_fraction) * injection.duration_hours / 24
    return prepared.flux_normalized * model, flat, epoch


def measure_injection(
    host_id: str,
    prepared: PreparedLightCurve,
    injection: Injection,
    settings: AnalysisSettings,
    *,
    search: bool = True,
) -> TransferRow:
    """Inject one trapezoid into a prepared host and measure retention and recovery."""
    time = prepared.time_days
    baseline = float(time[-1] - time[0])
    window = band_window_days(injection.period_days, settings, baseline)
    injected_flux, flat, epoch = _inject(prepared, injection)
    if np.count_nonzero(flat) < 3:
        return TransferRow(host_id, injection.period_days, injection.duration_hours,
                           injection.depth_ppm, window, None, None, False, None, None, None,
                           failure="no_in_transit_cadences")
    common = dict(segment_slices=prepared.segment_slices, window_days=window, device="cpu",
                  estimator=settings.detrend_estimator)
    depth = injection.depth_ppm * 1e-6
    host_detrended, _ = detrend_biweight(time, prepared.flux_normalized, **common)
    injected_detrended, _ = detrend_biweight(time, injected_flux, **common)
    retention = float(np.mean(host_detrended[flat] - injected_detrended[flat]) / depth)
    # Pass-2 conditions: known events masked (1.5x duration), window max(3T, 0.5 d).
    events = ((epoch, injection.period_days, injection.duration_hours),)
    mask = build_in_transit_mask(time, events, buffer_factor=1.5)
    measured = dict(common, window_days=max(3.0 * injection.duration_hours / 24.0, 0.5), mask=mask)
    host_masked, _ = detrend_biweight(time, prepared.flux_normalized, **measured)
    injected_masked, _ = detrend_biweight(time, injected_flux, **measured)
    measurement = float(np.mean(host_masked[flat] - injected_masked[flat]) / depth)
    if not search:
        return TransferRow(host_id, injection.period_days, injection.duration_hours,
                           injection.depth_ppm, window, retention, measurement,
                           False, None, None, None)

    injected_prepared = replace(prepared, flux_normalized=injected_flux)
    dual = two_pass_detrend(injected_prepared, settings.baseline_window_days, device="cpu",
                            estimator=settings.detrend_estimator)
    detection = find_candidates(
        dual, max_candidates=1, snr_threshold=settings.snr_threshold, device="cpu",
        min_period=settings.bls_min_period_days, max_period=settings.bls_max_period_days,
        min_duration_hours=settings.bls_min_duration_hours,
        max_duration_hours=settings.bls_max_duration_hours,
        num_durations=settings.bls_num_durations,
        frequency_factor=settings.bls_frequency_factor,
        duration_policy=settings.bls_duration_policy,
        num_period_bands=settings.bls_period_bands,
        stellar_density_gcc=settings.bls_stellar_density_gcc,
        snr_noise=settings.bls_snr_noise,
        band_detrender=lambda w: two_pass_detrend(
            injected_prepared, w, device="cpu", estimator=settings.detrend_estimator
        ).detrended_flux,
    )
    if not detection.candidates:
        return TransferRow(host_id, injection.period_days, injection.duration_hours,
                           injection.depth_ppm, window, retention, measurement,
                           False, None, None, None)
    found = detection.candidates[0]
    found_period = float(found.period_days or 0.0)
    alias = next(
        (k for k in ALIAS_FACTORS
         if abs(found_period / (k * injection.period_days) - 1.0) <= 0.01),
        None,
    )
    return TransferRow(
        host_id, injection.period_days, injection.duration_hours, injection.depth_ppm, window,
        retention, measurement, alias is not None, found_period,
        float(found.duration_hours or 0.0) / injection.duration_hours, alias,
    )


def run_transfer_study(
    hosts: Iterable[tuple[str, LightCurve]],
    injections: Sequence[Injection],
    settings: AnalysisSettings,
    *,
    search: bool = True,
) -> list[TransferRow]:
    """Measure every injection in every host. Hosts that cannot be prepared are reported."""
    rows: list[TransferRow] = []
    for host_id, light_curve in hosts:
        try:
            prepared = prepare_light_curve(
                light_curve, quality_mask=settings.quality_mask,
                gap_threshold_hours=settings.gap_threshold_hours,
                reject_positive_outliers_sigma=settings.reject_positive_outliers_sigma,
            )
        except Exception as exc:  # retained as an explicit failed row per injection
            rows.extend(
                TransferRow(host_id, i.period_days, i.duration_hours, i.depth_ppm, float("nan"),
                            None, None, False, None, None, None, failure=f"prepare: {exc}")
                for i in injections
            )
            continue
        rows.extend(measure_injection(host_id, prepared, i, settings, search=search)
                    for i in injections)
    return rows


def summarise_retention(
    rows: Sequence[TransferRow], max_gate_duration_hours: float = 13.0
) -> dict[float, dict[str, float | int | bool]]:
    """Per injected duration: median and 5th-percentile retention, recovery rate, gate result."""
    summary: dict[float, dict[str, float | int | bool]] = {}
    for duration in sorted({r.duration_hours for r in rows}):
        group = [r for r in rows if r.duration_hours == duration]
        search = np.array([r.depth_retention for r in group if r.depth_retention is not None])
        retention = np.array(
            [r.measurement_retention for r in group if r.measurement_retention is not None]
        )
        median = float(np.median(retention)) if retention.size else float("nan")
        p5 = float(np.percentile(retention, 5)) if retention.size else float("nan")
        summary[duration] = {
            "injections": len(group),
            "failures": sum(r.failure is not None for r in group),
            "median_search_retention": float(np.median(search)) if search.size else float("nan"),
            "median_retention": median,
            "p5_retention": p5,
            "recovery_rate": sum(r.recovered for r in group) / len(group),
            "passes_gate": bool(
                duration > max_gate_duration_hours or (median >= 0.95 and p5 >= 0.85)
            ),
        }
    return summary
