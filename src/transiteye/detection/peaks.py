"""Candidate peak refinement, alias testing, odd/even checks, and iterative residual search."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from astropy.timeseries import BoxLeastSquares
from numpy.typing import NDArray

from transiteye.detection.bls import BlsPeriodogram, physical_period_bands, run_bls
from transiteye.detection.variability import VariabilitySummary, run_variability_search
from transiteye.domain.models import Candidate
from transiteye.preprocessing.detrend import DualLightCurve


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Complete blind detection summary including BLS periodograms, variability, and candidates."""

    candidates: tuple[Candidate, ...]
    primary_bls: BlsPeriodogram
    variability: VariabilitySummary
    residual_bls: tuple[BlsPeriodogram, ...]


def find_candidates(
    dual_light_curve: DualLightCurve,
    max_candidates: int = 3,
    snr_threshold: float = 6.0,
    device: str = "auto",
    min_period: float = 0.3,
    max_period: float | None = None,
    min_duration_hours: float = 0.5,
    max_duration_hours: float = 12.0,
    num_durations: int = 15,
    frequency_factor: float = 5.0,
    *,
    duration_policy: str = "global",
    num_period_bands: int = 6,
    stellar_density_gcc: float = 0.1,
    snr_noise: str = "std",
    residual_masking: str = "fill_unity",
    band_detrender: Callable[[float], NDArray[np.float64]] | None = None,
) -> DetectionResult:
    """Search a light curve for periodic transit/eclipse candidates and stellar variability.

    Iteratively extracts up to `max_candidates` distinct dip signals from residual light curves.
    ``residual_masking`` sets how earlier candidates' transits are removed before each residual
    search: ``"exclude"`` drops those cadences; ``"fill_unity"`` (historical default) sets them
    to 1.0, where they still enter the noise estimate as noise-free points.
    """
    time_days = dual_light_curve.prepared.time_days
    flux_detrended = dual_light_curve.detrended_flux
    flux_err = dual_light_curve.prepared.flux_error_normalized
    target_id = dual_light_curve.prepared.provenance.target_id or "target"

    length = len(time_days)
    baseline = float(time_days[-1] - time_days[0]) if length > 1 else 0.0

    # Guardrails: require at least 200 valid points and 2.0 days baseline
    if length < 200 or baseline < 2.0:
        # Return empty detection result with dummy periodograms
        empty_bls = BlsPeriodogram(
            periods=np.array([1.0]),
            powers=np.array([0.0]),
            durations=np.array([1.0]),
            depths=np.array([0.0]),
            transit_times=np.array([time_days[0] if length > 0 else 0.0]),
            best_period=1.0,
            best_duration_hours=1.0,
            best_epoch_days=time_days[0] if length > 0 else 0.0,
            best_depth_ppm=0.0,
            best_snr=0.0,
            sde=0.0,
        )
        empty_var = VariabilitySummary(
            best_period_days=1.0,
            peak_power=0.0,
            false_alarm_prob=1.0,
            periods=np.array([1.0]),
            powers=np.array([0.0]),
        )
        return DetectionResult(
            candidates=(),
            primary_bls=empty_bls,
            variability=empty_var,
            residual_bls=(),
        )

    # 1. Run variability search on minimally processed (normalized) light curve
    variability = run_variability_search(
        time_days,
        dual_light_curve.prepared.flux_normalized,
        flux_err=flux_err,
        device=device,
    )

    # 2. Define the searched (period range, detrended flux, longest duration) bands.
    # "global" is the historical single search on the pass-1 detrended flux. "physical" splits
    # the period range into log bands whose longest duration grows as P^(1/3); each band is
    # searched on flux detrended with a window of at least three times its longest duration,
    # so the detrender cannot absorb the transits that band is looking for.
    resolved_max_period = (
        max_period if max_period is not None else max(min_period + 0.1, 0.5 * baseline)
    )
    if duration_policy == "physical":
        if band_detrender is None:
            raise ValueError("The physical duration policy requires a band_detrender.")
        bands = physical_period_bands(
            min_period, resolved_max_period, min_duration_hours / 24.0,
            max_duration_hours / 24.0, num_period_bands, stellar_density_gcc,
        )
        window_cache: dict[float, NDArray[np.float64]] = {}
        searches: list[tuple[float, float, float, NDArray[np.float64]]] = []
        for low, high, longest_days in bands:
            window = round(max(dual_light_curve.window_days, 3.0 * longest_days), 6)
            if window not in window_cache:
                window_cache[window] = np.asarray(band_detrender(window), dtype=np.float64)
            searches.append((low, high, longest_days * 24.0, np.copy(window_cache[window])))
    elif duration_policy == "global":
        searches = [(min_period, max_period, max_duration_hours, np.copy(flux_detrended))]
    else:
        raise ValueError("duration_policy must be 'global' or 'physical'.")

    if residual_masking not in ("exclude", "fill_unity"):
        raise ValueError("residual_masking must be 'exclude' or 'fill_unity'.")
    masked_mask = np.zeros(length, dtype=np.bool_)

    def _search() -> tuple[BlsPeriodogram, NDArray[np.float64]]:
        results: list[tuple[BlsPeriodogram, NDArray[np.float64]]] = []
        keep = ~masked_mask if residual_masking == "exclude" else slice(None)
        for low, high, longest_hours, flux in searches:
            try:
                results.append((
                    run_bls(
                        time_days[keep], flux[keep],
                        flux_err=None if flux_err is None else flux_err[keep], device=device,
                        min_period=low, max_period=high,
                        min_duration_hours=min_duration_hours,
                        max_duration_hours=longest_hours, num_durations=num_durations,
                        oversample=frequency_factor, snr_noise=snr_noise,
                    ),
                    flux,
                ))
            except ValueError:
                if len(searches) == 1:
                    raise
        if not results:
            raise ValueError("No trial periods fall within the requested BLS search range.")
        best, best_flux = max(results, key=lambda item: item[0].best_snr)
        if len(results) == 1:
            return best, best_flux
        # Merged periodogram for display; best_* and SDE come from the winning band, because
        # powers computed on differently detrended fluxes are not on a common scale.
        merged = {
            name: np.concatenate([getattr(r, name) for r, _ in results])
            for name in ("periods", "powers", "durations", "depths", "transit_times")
        }
        order = np.argsort(merged["periods"], kind="stable")
        return replace(best, **{name: values[order] for name, values in merged.items()}), best_flux

    primary_bls, curr_flux = _search()

    candidates: list[Candidate] = []
    residual_bls: list[BlsPeriodogram] = []

    curr_bls = primary_bls

    for cand_idx in range(1, max_candidates + 1):
        if curr_bls.best_snr < snr_threshold:
            break

        period = curr_bls.best_period
        epoch = curr_bls.best_epoch_days
        duration_hours = curr_bls.best_duration_hours
        depth_ppm = curr_bls.best_depth_ppm
        snr = curr_bls.best_snr

        # Analyze event statistics via Astropy BoxLeastSquares
        keep = ~masked_mask if residual_masking == "exclude" else slice(None)
        bls_model = BoxLeastSquares(
            time_days[keep], curr_flux[keep], dy=None if flux_err is None else flux_err[keep])
        dur_days = duration_hours / 24.0
        stats = bls_model.compute_stats(period, dur_days, epoch)

        per_transit_counts = stats.get("per_transit_count", [])
        observed_event_count = int(sum(1 for cnt in per_transit_counts if cnt >= 3))

        flags: list[str] = []
        if observed_event_count < 2:
            flags.append("single_or_unconstrained_event")
        elif observed_event_count == 2:
            flags.append("weak_two_event")

        # Odd / even transit depth check
        depth_odd = stats.get("depth_odd", (None, None))[0]
        depth_even = stats.get("depth_even", (None, None))[0]
        if depth_odd is not None and depth_even is not None and depth_odd > 0 and depth_even > 0:
            diff_ratio = abs(depth_odd - depth_even) / max(depth_odd, depth_even)
            if diff_ratio > 0.4:
                flags.append("odd_even_mismatch")

        # Harmonics check
        aliases = (
            float(round(period / 2.0, 6)),
            float(round(period * 2.0, 6)),
        )

        cand = Candidate(
            candidate_id=f"{target_id}_{cand_idx:02d}",
            period_days=float(period),
            epoch_days=float(epoch),
            duration_hours=float(duration_hours),
            depth_ppm=float(depth_ppm),
            observed_event_count=observed_event_count,
            detection_snr=float(snr),
            search_significance=None,
            aliases_days=aliases,
            flags=tuple(flags),
        )
        candidates.append(cand)

        if cand_idx == max_candidates:
            break

        # Mask in-transit cadences for this candidate
        phase = ((time_days - epoch + 0.5 * period) % period) - 0.5 * period
        in_transit = np.abs(phase) <= (0.75 * dur_days)
        masked_mask |= in_transit

        # Replace in-transit cadences with the out-of-transit level (1.0) in every band
        for _, _, _, flux in searches:
            flux[in_transit] = 1.0

        # Run residual BLS
        if np.count_nonzero(~masked_mask) >= 100:
            next_bls, curr_flux = _search()
            residual_bls.append(next_bls)
            curr_bls = next_bls
        else:
            break

    return DetectionResult(
        candidates=tuple(candidates),
        primary_bls=primary_bls,
        variability=variability,
        residual_bls=tuple(residual_bls),
    )


def research_candidate(
    candidate: Candidate,
    time_days: NDArray[np.float64],
    flux: NDArray[np.float64],
    flux_err: NDArray[np.float64] | None,
    *,
    period_tolerance: float = 0.02,
    num_durations: int = 15,
    snr_noise: str = "robust_oot",
    max_duration_hours: float | None = None,
) -> Candidate:
    """Repeat the box search near a candidate on the pass-2 (transit-masked) detrended flux.

    Pass-2 detrending no longer absorbs part of the transit, so the period, epoch, duration and
    depth found there supersede the pass-1 values when the local search is at least as strong.
    The detection SNR is left unchanged: it is the statistic that admitted the candidate.
    ``max_duration_hours`` bounds the local duration grid by the search's own ceiling, so the
    re-search cannot report a duration the blind search was never allowed to consider.
    """
    period = candidate.period_days
    duration = candidate.duration_hours
    if period is None or duration is None or period <= 0 or duration <= 0:
        return candidate
    low = period * (1.0 - period_tolerance)
    high = period * (1.0 + period_tolerance)
    longest = min(3.0 * duration, 0.25 * low * 24.0)
    if max_duration_hours is not None:
        longest = min(longest, max(max_duration_hours, duration))
    shortest = min(duration / 3.0, 0.5 * longest)
    try:
        local = run_bls(
            time_days, flux, flux_err=flux_err, min_period=low, max_period=high,
            min_duration_hours=shortest, max_duration_hours=longest,
            num_durations=num_durations, snr_noise=snr_noise,
        )
    except ValueError:
        return replace(candidate, flags=(*candidate.flags, "pass2_research_failed"))
    if local.best_depth_ppm <= 0:
        return replace(candidate, flags=(*candidate.flags, "pass2_research_failed"))
    return replace(
        candidate,
        period_days=float(local.best_period),
        epoch_days=float(local.best_epoch_days),
        duration_hours=float(local.best_duration_hours),
        depth_ppm=float(local.best_depth_ppm),
    )
