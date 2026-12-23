"""Typed, serializable contracts for scientific analysis results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray


class AnalysisStatus(StrEnum):
    """Terminal or intermediate state for an analysis request."""

    PENDING = "pending"
    COMPLETE = "complete"
    NO_SIGNIFICANT_SIGNAL = "no_significant_signal"
    INSUFFICIENT_DATA = "insufficient_data"
    FAILED = "failed"


class MissingReason(StrEnum):
    """Reason a value or diagnostic is intentionally unavailable."""

    NOT_APPLICABLE = "not_applicable"
    NOT_COMPUTED = "not_computed"
    INSUFFICIENT_DATA = "insufficient_data"
    FIT_FAILED = "fit_failed"
    SOURCE_DATA_MISSING = "source_data_missing"


class MorphologyClass(StrEnum):
    """Mutually exclusive morphology classes, independent from source attribution."""

    TRANSIT_LIKE = "transit_like"
    ECLIPSE_LIKE = "eclipse_like"
    STELLAR_VARIABILITY = "stellar_variability"
    OTHER_ARTIFACT = "other_artifact"
    UNCERTAIN = "uncertain"


class SourceAssessment(StrEnum):
    """Assessment of whether a candidate originates at its requested target."""

    TARGET_CONSISTENT = "target_consistent"
    BLEND_SUSPECTED = "blend_suspected"
    UNRESOLVED = "unresolved"
    NOT_ASSESSED = "not_assessed"


@dataclass(frozen=True, slots=True)
class Provenance:
    """Identifies input data and the conditions under which it was used."""

    source_uri: str
    source_path: str | None
    checksum_sha256: str | None
    product_type: str
    target_id: str | None
    sector: int | None
    time_system: str | None
    time_reference: str | None
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LightCurve:
    """A validated, delivered TESS light curve with no preprocessing applied."""

    time_days: NDArray[np.float64]
    flux: NDArray[np.float64]
    flux_error: NDArray[np.float64] | None
    quality: NDArray[np.int64] | None
    cadence_number: NDArray[np.int64] | None
    centroid_column: NDArray[np.float64] | None
    centroid_row: NDArray[np.float64] | None
    flux_kind: str
    flux_unit: str | None
    provenance: Provenance
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        length = len(self.time_days)
        if length == 0:
            raise ValueError("A light curve must contain at least one cadence.")
        if len(self.flux) != length:
            raise ValueError("time_days and flux must have equal length.")
        for name in (
            "flux_error",
            "quality",
            "cadence_number",
            "centroid_column",
            "centroid_row",
        ):
            values = getattr(self, name)
            if values is not None and len(values) != length:
                raise ValueError(f"{name} must have the same length as time_days.")


@dataclass(frozen=True, slots=True)
class Interval:
    """A two-sided parameter interval with explicit probability coverage."""

    lower: float | None
    upper: float | None
    coverage: float
    missing_reason: MissingReason | None = None

    def __post_init__(self) -> None:
        if not 0 < self.coverage < 1:
            raise ValueError("coverage must be strictly between zero and one.")
        if self.missing_reason is None and (self.lower is None or self.upper is None):
            raise ValueError("An available interval requires lower and upper bounds.")


@dataclass(frozen=True, slots=True)
class Candidate:
    """A periodic or quasi-periodic candidate, before classification."""

    candidate_id: str
    period_days: float | None
    epoch_days: float | None
    duration_hours: float | None
    depth_ppm: float | None
    observed_event_count: int | None
    detection_snr: float | None
    search_significance: float | None
    aliases_days: tuple[float, ...] = ()
    flags: tuple[str, ...] = ()
    # Pont et al. (2006) red-noise SNR of the refined candidate. ``detection_snr`` remains the
    # white-noise BLS statistic that gated the search; the two are never interchangeable.
    red_noise_snr: float | None = None
    # Search-wide false-alarm probability from a calibrated null table (Ledger B); None when no
    # table matching the analysis settings was supplied.
    false_alarm_probability: float | None = None
    # Host density implied by the limb-darkened transit shape for a circular orbit and a dark
    # companion (profile-likelihood maximum), its z score against the catalogue star in ln(rho),
    # and the companion radius k * R* (dilution-corrected for SAP flux). None when not computed.
    implied_stellar_density_gcc: float | None = None
    stellar_density_z: float | None = None
    companion_radius_rearth: float | None = None
    # Odd/even template-depth difference as a Gaussian-equivalent z (per-event errors, Welch
    # degrees of freedom), and the deepest box dip outside the primary at any phase: depth, SNR
    # against the empirical phase-to-phase spread, and phase (0 = primary).
    odd_even_depth_z: float | None = None
    secondary_depth_ppm: float | None = None
    secondary_snr: float | None = None
    secondary_phase: float | None = None
    # Transiting-source offset from the out-of-transit light centroid, from locally detrended
    # per-event centroid shifts per unit depth, its 1-sigma error, and the shift's z score.
    centroid_source_offset_arcsec: float | None = None
    centroid_source_offset_sigma_arcsec: float | None = None
    centroid_shift_z: float | None = None


@dataclass(frozen=True, slots=True)
class Classification:
    """Calibrated morphology probabilities and independent source assessment."""

    probabilities: Mapping[MorphologyClass, float]
    predicted_class: MorphologyClass | None
    source_assessment: SourceAssessment
    abstained: bool
    model_version: str | None

    def __post_init__(self) -> None:
        if any(probability < 0 or probability > 1 for probability in self.probabilities.values()):
            raise ValueError("Classification probabilities must be in [0, 1].")
        total = sum(self.probabilities.values())
        if self.probabilities and not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError("Classification probabilities must sum to one.")
        if self.abstained and self.predicted_class is not None:
            raise ValueError("An abstained classification cannot have a predicted class.")


@dataclass(frozen=True, slots=True)
class AnalysisSettings:
    """Effective analysis options and fixed assumptions recorded with each run."""

    max_candidates: int
    snr_threshold: float
    screen_snr_threshold: float
    device: str
    baseline_window_days: float = 0.75
    bootstrap_replicates: int = 200
    quality_mask: int = 0x0BEE
    gap_threshold_hours: float = 6.0
    reject_positive_outliers_sigma: float | None = 5.0
    bls_min_period_days: float = 0.3
    bls_max_period_days: float | None = None
    bls_min_duration_hours: float = 0.5
    bls_max_duration_hours: float = 12.0
    bls_num_durations: int = 15
    bls_frequency_factor: float = 5.0
    # "physical": log period bands whose longest duration grows as P^(1/3) (approved
    # 2026-12-10). "global": the historical single 1.8-hour cap, kept for frozen protocols.
    bls_duration_policy: str = "physical"
    bls_period_bands: int = 6
    bls_stellar_density_gcc: float = 0.1
    bls_snr_noise: str = "robust_oot"
    # Residual searches after a candidate is masked: "exclude" drops masked cadences from the
    # periodogram and its noise estimate (2026-12-22). "fill_unity" (historical, frozen
    # protocols) sets them to 1.0, which still counts them as noise-free cadences: the noise
    # estimate collapses and later candidates get inflated SNR.
    bls_residual_masking: str = "exclude"
    # One biweight estimator on CPU and GPU; "wotan_legacy" reproduces historical results.
    detrend_estimator: str = "transiteye_biweight_v1"
    # Soft-L1 scale of the trapezoid and batman fits in noise sigmas; None = historical constants.
    fit_robust_scale_sigma: float | None = 3.0
    # "from_fits": integrate fitted models over the product's INT_TIME * NUM_FRM exposure.
    # "assume_2min": the historical fixed 2-minute assumption, kept for frozen protocols.
    exposure_policy: str = "from_fits"
    # Profile-likelihood stellar-density diagnostic for candidates at or above this detection
    # SNR (about 1-5 s each). None disables it (frozen protocols).
    density_diagnostic_min_snr: float | None = 10.0
    # Odd/even and full-phase secondary-eclipse diagnostics (False in frozen protocols).
    eclipse_diagnostics: bool = True
    # Depth errors of the odd/even test (2026-12-23). "local_control" gives each event its own
    # baseline and scales the errors to out-of-transit windows; "template" is the earlier test,
    # whose error is white noise alone when a parity has fewer than three events.
    odd_even_method: str = "local_control"
    # Move a candidate to twice its period when every second event is absent (2026-12-23). Only
    # acts with ``eclipse_diagnostics``.
    resolve_half_period: bool = True
    # Per-event centroid-offset diagnostic (False in frozen protocols).
    centroid_diagnostic: bool = True
    seed_strategy: str = field(default="sha256(target_id,candidate_id)", init=False)
    trapezoid_exposure_days: float | None = None
    exposure_status: str = field(default="fixed_assumption_unverified", init=False)

    def __post_init__(self) -> None:
        if self.trapezoid_exposure_days is None:
            object.__setattr__(self, "trapezoid_exposure_days", 2.0 / 1440.0)
        else:
            if not np.isfinite(self.trapezoid_exposure_days) or self.trapezoid_exposure_days <= 0:
                raise ValueError("trapezoid_exposure_days must be finite and positive.")
            object.__setattr__(self, "exposure_status", "user_supplied")
        if self.max_candidates < 1:
            raise ValueError("max_candidates must be positive.")
        if not np.isfinite(self.snr_threshold) or self.snr_threshold < 0:
            raise ValueError("snr_threshold must be finite and nonnegative.")
        if not np.isfinite(self.screen_snr_threshold) or self.screen_snr_threshold < 0:
            raise ValueError("screen_snr_threshold must be finite and nonnegative.")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu, or cuda.")
        if not np.isfinite(self.baseline_window_days) or self.baseline_window_days <= 0:
            raise ValueError("baseline_window_days must be finite and positive.")
        if self.bls_duration_policy not in ("global", "physical"):
            raise ValueError("bls_duration_policy must be 'global' or 'physical'.")
        if self.detrend_estimator not in ("transiteye_biweight_v1", "wotan_legacy"):
            raise ValueError("detrend_estimator must be transiteye_biweight_v1 or wotan_legacy.")
        if self.fit_robust_scale_sigma is not None and (
            not np.isfinite(self.fit_robust_scale_sigma) or self.fit_robust_scale_sigma <= 0
        ):
            raise ValueError("fit_robust_scale_sigma must be finite and positive, or None.")
        if self.density_diagnostic_min_snr is not None and not (
            np.isfinite(self.density_diagnostic_min_snr) and self.density_diagnostic_min_snr >= 0
        ):
            raise ValueError("density_diagnostic_min_snr must be finite and nonnegative, or None.")
        if self.exposure_policy not in ("from_fits", "assume_2min"):
            raise ValueError("exposure_policy must be 'from_fits' or 'assume_2min'.")
        if self.bls_period_bands < 1:
            raise ValueError("bls_period_bands must be positive.")
        if not np.isfinite(self.bls_stellar_density_gcc) or self.bls_stellar_density_gcc <= 0:
            raise ValueError("bls_stellar_density_gcc must be finite and positive.")
        if self.bls_snr_noise not in ("std", "robust_oot"):
            raise ValueError("bls_snr_noise must be 'std' or 'robust_oot'.")
        if self.bls_residual_masking not in ("exclude", "fill_unity"):
            raise ValueError("bls_residual_masking must be 'exclude' or 'fill_unity'.")
        if self.odd_even_method not in ("local_control", "template"):
            raise ValueError("odd_even_method must be 'local_control' or 'template'.")
        if self.bootstrap_replicates < 1:
            raise ValueError("bootstrap_replicates must be positive.")
        if self.quality_mask < 0:
            raise ValueError("quality_mask must be nonnegative.")
        if not np.isfinite(self.gap_threshold_hours) or self.gap_threshold_hours <= 0:
            raise ValueError("gap_threshold_hours must be finite and positive.")
        if self.reject_positive_outliers_sigma is not None and (
            not np.isfinite(self.reject_positive_outliers_sigma)
            or self.reject_positive_outliers_sigma <= 0
        ):
            raise ValueError("reject_positive_outliers_sigma must be finite and positive, or None.")
        if not np.isfinite(self.bls_min_period_days) or self.bls_min_period_days <= 0:
            raise ValueError("bls_min_period_days must be finite and positive.")
        if self.bls_max_period_days is not None and (
            not np.isfinite(self.bls_max_period_days)
            or self.bls_max_period_days <= self.bls_min_period_days
        ):
            raise ValueError("bls_max_period_days must exceed bls_min_period_days.")
        if (
            not np.isfinite(self.bls_min_duration_hours)
            or not np.isfinite(self.bls_max_duration_hours)
            or self.bls_min_duration_hours <= 0
            or self.bls_max_duration_hours < self.bls_min_duration_hours
            or self.bls_min_duration_hours >= self.bls_min_period_days * 24
        ):
            raise ValueError("BLS durations must be positive, ordered, and shorter than the minimum period.")
        if self.bls_num_durations < 1 or not np.isfinite(self.bls_frequency_factor) or self.bls_frequency_factor <= 0:
            raise ValueError("BLS grid size and frequency factor must be positive.")


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    """The complete versioned result contract returned by backend services."""

    analysis_id: str
    status: AnalysisStatus
    provenance: Provenance
    candidates: tuple[Candidate, ...]
    classifications: Mapping[str, Classification] = field(default_factory=dict)
    parameter_intervals: Mapping[str, Mapping[str, Interval | Mapping[str, Interval]]] = field(
        default_factory=dict
    )
    missing_reasons: Mapping[str, MissingReason] = field(default_factory=dict)
    configuration_version: str = "unconfigured"
    schema_version: str = "1"
    error_message: str | None = None
    analysis_settings: AnalysisSettings | None = None
    code_version: str | None = None
    code_sha256: str | None = None
    resolved_device: str | None = None
    model_id: str | None = None
    model_sha256: str | None = None
    candidate_errors: Mapping[str, str] = field(default_factory=dict)
    candidate_seeds: Mapping[str, int] = field(default_factory=dict)
    # Exposure over which fitted transit models were integrated, and where it came from.
    fit_exposure_days: float | None = None
    fit_exposure_source: str | None = None

    def __post_init__(self) -> None:
        candidate_ids = {candidate.candidate_id for candidate in self.candidates}
        if not set(self.classifications).issubset(candidate_ids):
            raise ValueError("Classifications must reference returned candidates.")
        if not set(self.candidate_errors).issubset(candidate_ids):
            raise ValueError("Candidate errors must reference returned candidates.")
        if not set(self.candidate_seeds).issubset(candidate_ids):
            raise ValueError("Candidate seeds must reference returned candidates.")
        if self.status is AnalysisStatus.FAILED and not self.error_message:
            raise ValueError("Failed analyses require an error_message.")


def as_jsonable(value: Any) -> Any:
    """Convert domain records and NumPy scalars/arrays to JSON-compatible values."""

    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value):
        return as_jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {
            str(key.value if isinstance(key, StrEnum) else key): as_jsonable(item)
            for key, item in value.items()
        }
    if isinstance(value, tuple | list):
        return [as_jsonable(item) for item in value]
    return value
