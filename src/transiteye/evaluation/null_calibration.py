"""Ledger B: search-wide false-alarm probability calibrated by running the whole search on nulls.

A null realisation keeps a real light curve's noise (white, red and stellar) but destroys any
periodic dip:

* ``inverted``: ``f -> 2 - f`` after normalisation. Dips become bumps, which a box search for
  *decrements* cannot fit, while the noise spectrum is unchanged (it is symmetric under sign flip).
* ``segment_shift``: each contiguous segment is cyclically rolled by an independent random offset.
  This destroys phase coherence *between* segments only. A signal with two or more events inside
  one segment survives at reduced strength (measured: a 1,000 ppm, 3.3 d signal searched at
  SNR 10.2 still gave null maxima of 6.1 and 6.5 against a noise-only median of 5.4). It is
  therefore valid only on hosts known to be signal-free, and is not in the default ``kinds``.

For each null the complete blind search (detrending, banded BLS, SNR) is run and the strongest
candidate's statistic is recorded. The false-alarm probability of an observed statistic ``x`` is
the probability that the maximum over a whole search on noise reaches ``x``: the empirical
exceedance ``(k + 1) / (n + 1)`` inside the sampled range and a Gumbel (extreme-value) tail fit
beyond it, flagged as extrapolated. Tables are calibrated per (cadence, sector count, magnitude)
bin and stored, not recomputed per star.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from transiteye.domain.models import AnalysisSettings
from transiteye.preprocessing.representation import PreparedLightCurve

NULL_KINDS: tuple[str, ...] = ("inverted", "segment_shift")
DETERMINISTIC_KINDS: frozenset[str] = frozenset({"inverted"})
SCHEMA_VERSION = 1


def make_null(
    prepared: PreparedLightCurve, kind: str, rng: np.random.Generator
) -> PreparedLightCurve:
    """Return one null realisation of a prepared light curve."""
    flux = prepared.flux_normalized
    if kind == "inverted":
        null_flux = 2.0 - flux
    elif kind == "segment_shift":
        null_flux = np.array(flux, copy=True)
        for start, end in prepared.segment_slices:
            if end - start > 1:
                null_flux[start:end] = np.roll(flux[start:end], int(rng.integers(1, end - start)))
    else:
        raise ValueError(f"kind must be one of {NULL_KINDS}.")
    return replace(prepared, flux_normalized=np.asarray(null_flux, dtype=np.float64))


@dataclass(frozen=True, slots=True)
class FapTable:
    """Sorted null maxima of one search statistic, with a Gumbel tail fit."""

    label: str
    statistic: str
    null_maxima: tuple[float, ...]
    gumbel_loc: float
    gumbel_scale: float
    settings_fingerprint: str
    schema_version: int = SCHEMA_VERSION

    def false_alarm_probability(self, value: float) -> tuple[float, bool]:
        """Return (FAP, extrapolated). Extrapolated values come from the Gumbel tail."""
        maxima = np.asarray(self.null_maxima)
        exceed = int(np.count_nonzero(maxima >= value))
        if exceed > 0:
            return (exceed + 1) / (maxima.size + 1), False
        tail = float(stats.gumbel_r.sf(value, loc=self.gumbel_loc, scale=self.gumbel_scale))
        return min(tail, 1.0 / (maxima.size + 1)), True

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True))

    @classmethod
    def load(cls, path: Path) -> FapTable:
        data = json.loads(path.read_text())
        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported FAP table schema version.")
        data["null_maxima"] = tuple(data["null_maxima"])
        return cls(**data)


def settings_fingerprint(settings: AnalysisSettings) -> str:
    """Stable description of the search settings a table is valid for."""
    keys = (
        "bls_min_period_days", "bls_max_period_days", "bls_min_duration_hours",
        "bls_max_duration_hours", "bls_num_durations", "bls_frequency_factor",
        "bls_duration_policy", "bls_period_bands", "bls_stellar_density_gcc", "bls_snr_noise",
        "detrend_estimator", "baseline_window_days",
    )
    return json.dumps({k: getattr(settings, k) for k in keys}, sort_keys=True)


def build_fap_table(
    label: str,
    hosts: Iterable[PreparedLightCurve],
    search_statistic: Callable[[PreparedLightCurve], float],
    settings: AnalysisSettings,
    *,
    kinds: Sequence[str] = ("inverted",),
    realisations_per_host: int = 1,
    seed: int = 0,
    statistic: str = "detection_snr",
) -> FapTable:
    """Run ``search_statistic`` on null realisations of every host and fit the tail."""
    rng = np.random.default_rng(seed)
    maxima: list[float] = []
    for host in hosts:
        for kind in kinds:
            # The inverted null is deterministic: repeating it would duplicate one maximum and
            # understate the spread of the null distribution.
            repeats = 1 if kind in DETERMINISTIC_KINDS else realisations_per_host
            for _ in range(repeats):
                value = float(search_statistic(make_null(host, kind, rng)))
                if np.isfinite(value):
                    maxima.append(value)
    if len(maxima) < 10:
        raise ValueError("At least 10 finite null maxima are required to calibrate a FAP table.")
    values: NDArray[np.float64] = np.sort(np.asarray(maxima))
    loc, scale = stats.gumbel_r.fit(values)
    return FapTable(
        label=label, statistic=statistic, null_maxima=tuple(float(v) for v in values),
        gumbel_loc=float(loc), gumbel_scale=float(scale),
        settings_fingerprint=settings_fingerprint(settings),
    )


def blind_search_statistic(
    settings: AnalysisSettings, device: str = "cpu"
) -> Callable[[PreparedLightCurve], float]:
    """The strongest blind-search detection SNR of a prepared light curve (0 if none)."""
    from transiteye.detection.peaks import find_candidates
    from transiteye.preprocessing.detrend import two_pass_detrend

    def statistic(prepared: PreparedLightCurve) -> float:
        dual = two_pass_detrend(prepared, settings.baseline_window_days, device=device,
                                estimator=settings.detrend_estimator)
        detection = find_candidates(
            dual, max_candidates=1, snr_threshold=0.0, device=device,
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
                prepared, w, device=device, estimator=settings.detrend_estimator
            ).detrended_flux,
        )
        return float(detection.primary_bls.best_snr)

    return statistic
