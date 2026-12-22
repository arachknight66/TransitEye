"""The single blind-search entry point shared by the analysis service and every measurement.

The completeness map, the known-planet audit and the search-method comparisons must measure the
detector the tool actually runs. They therefore call these functions rather than reassembling the
pipeline from its parts:

* :func:`blind_search` - pass-1 detrend (baseline biweight window) followed by the BLS and
  Lomb-Scargle search configured by :class:`AnalysisSettings`, including per-band detrending
  under the physical duration policy. Catalogue information never enters this stage.
* :func:`characterisation_pass` - pass-2 detrending with the candidates' transits masked from the
  trend (plus, optionally, known catalogue transits), then a local re-search of each candidate on
  that flux under the physical policy.

``known_events`` exists only for characterising targets whose ephemerides are already known, so
that the detrender does not eat part of a known transit while a candidate is being measured. It
cannot change which candidates the blind search returns, because it is applied after the search.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from transiteye.detection.peaks import DetectionResult, find_candidates, research_candidate
from transiteye.domain.models import AnalysisSettings
from transiteye.preprocessing.detrend import DualLightCurve, two_pass_detrend
from transiteye.preprocessing.representation import PreparedLightCurve

KnownEvent = tuple[float, float, float]
"""(epoch in the light curve's time system [days], period [days], duration [hours])."""


@dataclass(frozen=True, slots=True)
class BlindSearch:
    """Pass-1 flux and the candidates admitted by the blind search."""

    pass1: DualLightCurve
    detection: DetectionResult


def blind_search(
    prepared: PreparedLightCurve, settings: AnalysisSettings, device: str = "cpu"
) -> BlindSearch:
    """Run the blind search exactly as the analysis service does."""
    pass1 = two_pass_detrend(
        prepared, baseline_window_days=settings.baseline_window_days, device=device,
        estimator=settings.detrend_estimator,
    )
    detection = find_candidates(
        pass1,
        max_candidates=settings.max_candidates,
        snr_threshold=settings.snr_threshold,
        device=device,
        min_period=settings.bls_min_period_days,
        max_period=settings.bls_max_period_days,
        min_duration_hours=settings.bls_min_duration_hours,
        max_duration_hours=settings.bls_max_duration_hours,
        num_durations=settings.bls_num_durations,
        frequency_factor=settings.bls_frequency_factor,
        duration_policy=settings.bls_duration_policy,
        num_period_bands=settings.bls_period_bands,
        stellar_density_gcc=settings.bls_stellar_density_gcc,
        snr_noise=settings.bls_snr_noise,
        residual_masking=settings.bls_residual_masking,
        band_detrender=lambda window: two_pass_detrend(
            prepared, baseline_window_days=window, device=device,
            estimator=settings.detrend_estimator,
        ).detrended_flux,
    )
    return BlindSearch(pass1=pass1, detection=detection)


def candidate_events(detection: DetectionResult) -> tuple[KnownEvent, ...]:
    """Candidate ephemerides in the (epoch, period, duration-hours) form the masker expects."""
    return tuple(
        (c.epoch_days or 0.0, c.period_days or 1.0, c.duration_hours or 2.0)
        for c in detection.candidates
    )


def characterisation_pass(
    prepared: PreparedLightCurve,
    detection: DetectionResult,
    settings: AnalysisSettings,
    device: str = "cpu",
    known_events: Sequence[KnownEvent] = (),
) -> tuple[DualLightCurve, DetectionResult]:
    """Pass-2 detrend with candidate (and optional known) transits masked, then re-search.

    With no known events this reproduces the service's historical pass 2 exactly.
    """
    known = tuple(
        (float(epoch), float(period), float(duration))
        for epoch, period, duration in known_events
        if period > 0 and duration > 0
    )
    events = candidate_events(detection) + known
    pass2 = two_pass_detrend(
        prepared,
        baseline_window_days=settings.baseline_window_days,
        candidate_events=events,
        device=device,
        estimator=settings.detrend_estimator,
    )
    if settings.bls_duration_policy == "physical":
        detection = replace(detection, candidates=tuple(
            research_candidate(
                candidate, pass2.prepared.time_days, pass2.detrended_flux,
                pass2.prepared.flux_error_normalized, snr_noise=settings.bls_snr_noise,
                max_duration_hours=settings.bls_max_duration_hours,
            )
            for candidate in detection.candidates
        ))
    return pass2, detection
