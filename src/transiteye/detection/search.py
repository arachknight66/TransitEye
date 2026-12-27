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

import numpy as np
from numpy.typing import NDArray

from transiteye.detection.bls import BlsPeriodogram
from transiteye.detection.multisector import (
    Bands,
    BinnedSectors,
    JointSearch,
    JointSearchSettings,
    bin_sectors,
    box_depth,
    joint_search,
    refine_signal,
)
from transiteye.detection.peaks import DetectionResult, find_candidates, research_candidate
from transiteye.detection.variability import run_variability_search
from transiteye.domain.models import AnalysisSettings, Candidate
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


class SearchStage:
    """How the service finds candidates and measures them again on the masked detrend."""

    def blind(self, prepared: PreparedLightCurve, settings: AnalysisSettings,
              device: str) -> BlindSearch:
        return blind_search(prepared, settings, device=device)

    def characterise(self, prepared: PreparedLightCurve, detection: DetectionResult,
                     settings: AnalysisSettings, device: str,
                     known_events: Sequence[KnownEvent] = (),
                     ) -> tuple[DualLightCurve, DetectionResult]:
        return characterisation_pass(prepared, detection, settings, device=device,
                                     known_events=known_events)


class JointStage(SearchStage):
    """The joint search over a stitched light curve (``detection.multisector``).

    ``result`` keeps the search with its lone dips for the report.
    """

    WINDOWS_DAYS = (0.75, 1.0, 1.5)  # each leaves transits of up to a third of it intact

    def __init__(self, sector_starts: Sequence[float], sectors: Sequence[int],
                 settings: JointSearchSettings | None = None, workers: int | None = None) -> None:
        self.starts, self.sectors = np.asarray(sector_starts, dtype=np.float64), tuple(sectors)
        if self.starts.size != len(self.sectors) or np.any(np.diff(self.starts) <= 0):
            raise ValueError("Need one ascending start time per sector.")
        self.settings, self.workers = settings or JointSearchSettings(), workers
        self.result: JointSearch | None = None

    def _binned(self, time: NDArray[np.float64], flux: NDArray[np.float64]) -> BinnedSectors:
        index = np.searchsorted(self.starts, time, side="right") - 1
        return bin_sectors([(time[index == i], flux[index == i]) for i in range(self.starts.size)],
                           self.sectors, self.settings.bin_minutes)

    def blind(self, prepared: PreparedLightCurve, settings: AnalysisSettings,
              device: str) -> BlindSearch:
        passes = [two_pass_detrend(prepared, baseline_window_days=window, device=device,
                                   estimator=settings.detrend_estimator)
                  for window in self.WINDOWS_DAYS]
        time = prepared.time_days
        self.result = joint_search(
            Bands(tuple(w / 3.0 for w in self.WINDOWS_DAYS),
                  tuple(self._binned(time, p.detrended_flux) for p in passes)),
            replace(self.settings, max_signals=settings.max_candidates), self.workers)
        target = prepared.provenance.target_id or "target"
        candidates = tuple(
            Candidate(
                candidate_id=f"{target}_joint_{i:02d}", period_days=s.period_days,
                epoch_days=s.epoch_days, duration_hours=24.0 * s.duration_days,
                depth_ppm=1e6 * s.depth, observed_event_count=s.events, detection_snr=s.snr,
                search_significance=None,
                aliases_days=tuple(p for p in s.allowed_periods if p != s.period_days),
                flags=((("period_ambiguous",) if len(s.allowed_periods) > 1 else ())
                       + (("weak_two_event",) if s.events == 2 else ())),
            ) for i, s in enumerate(self.result.signals, start=1))
        first = self.result.signals[0] if self.result.signals else None
        periodogram = BlsPeriodogram(
            periods=self.result.periods, powers=self.result.snr,
            durations=np.zeros_like(self.result.snr), depths=np.zeros_like(self.result.snr),
            transit_times=np.zeros_like(self.result.snr),
            best_period=first.period_days if first else float(self.result.periods[0]),
            best_duration_hours=24.0 * first.duration_days if first else 0.0,
            best_epoch_days=first.epoch_days if first else float(time[0]),
            best_depth_ppm=1e6 * first.depth if first else 0.0,
            best_snr=first.snr if first else float(self.result.snr.max()), sde=0.0)
        # Rotation is measured in one sector: a periodogram over years is slow and starspots do
        # not keep their phase that long.
        index = np.searchsorted(self.starts, time, side="right") - 1
        longest = index == np.argmax(np.bincount(index))
        error = prepared.flux_error_normalized
        variability = run_variability_search(
            time[longest], prepared.flux_normalized[longest],
            flux_err=None if error is None else error[longest], device=device)
        return BlindSearch(passes[0], DetectionResult(candidates, periodogram, variability, ()))

    def characterise(self, prepared: PreparedLightCurve, detection: DetectionResult,
                     settings: AnalysisSettings, device: str,
                     known_events: Sequence[KnownEvent] = (),
                     ) -> tuple[DualLightCurve, DetectionResult]:
        pass2 = two_pass_detrend(
            prepared, baseline_window_days=settings.baseline_window_days,
            candidate_events=candidate_events(detection) + tuple(known_events), device=device,
            estimator=settings.detrend_estimator)
        data = self._binned(prepared.time_days, pass2.detrended_flux)
        measured = []
        for c in detection.candidates:
            assert c.period_days and c.epoch_days is not None and c.duration_hours
            snr, period, epoch, duration = refine_signal(
                data, c.period_days, c.epoch_days, c.duration_hours / 24.0, self.settings)
            depth = box_depth(data, period, epoch, duration)
            measured.append(replace(c, period_days=period, epoch_days=epoch,
                                    duration_hours=24.0 * duration, depth_ppm=1e6 * depth)
                            if depth > 0 else
                            replace(c, flags=(*c.flags, "pass2_research_failed")))
        return pass2, replace(detection, candidates=tuple(measured))
