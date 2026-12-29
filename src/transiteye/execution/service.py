"""Scientific analysis service API shared between CLI and background/desktop runners."""

from __future__ import annotations

import hashlib
import logging
import math
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from transiteye import __version__
from transiteye.characterization.fitting import (
    SHAPE_PARAMETERS,
    RefinedCandidate,
    crowding_correction_factor,
    estimate_limb_darkening_coefficients,
    refine_candidate,
)
from transiteye.characterization.uncertainty import (
    compute_parameter_intervals,
    compute_red_noise_snr,
)
from transiteye.classification.models import ModelBundle, feature_pipeline_mismatch
from transiteye.config import AppConfig, default_config, ensure_workspace
from transiteye.detection.search import KnownEvent, SearchStage
from transiteye.diagnostics.centroid import TESS_PIXEL_SCALE_ARCSEC, centroid_source_offset
from transiteye.diagnostics.eclipse import (
    OddEvenResult,
    empty_parity,
    max_planet_secondary_depth,
    odd_even_depths,
    search_secondary,
)
from transiteye.diagnostics.stellar_density import (
    a_over_rstar,
    align_sectors,
    catalogue_density_gcc,
    catalogue_ln_density_sigma,
    density_consistency,
    profile_density,
)
from transiteye.domain.models import (
    AnalysisResult,
    AnalysisSettings,
    AnalysisStatus,
    Candidate,
    Classification,
    Interval,
    LightCurve,
    MissingReason,
    SourceAssessment,
)
from transiteye.execution.compute import resolve_device
from transiteye.features.extractors import extract_features, stellar_temperature
from transiteye.io.exposure import resolve_exposure
from transiteye.io.tpf import TargetPixelData, read_target_pixel_fits
from transiteye.preprocessing.representation import prepare_light_curve
from transiteye.provenance import code_fingerprint
from transiteye.reporting.bundles import write_result_bundle
from transiteye.vetting.source import VettingEvidence, vet_source

logger = logging.getLogger(__name__)


def _fit_exposure(light_curve: LightCurve, settings: AnalysisSettings) -> tuple[float, str]:
    """Exposure used to integrate fitted transit models over each cadence.

    A model integrated over a window shorter than the sampling interval is piecewise constant in
    the transit edge positions between cadences, which leaves the fit without a gradient there.
    The product's own INT_TIME * NUM_FRM is used unless the user supplied an exposure or the
    legacy 2-minute assumption is pinned.
    """
    assumed = float(settings.trapezoid_exposure_days or 2.0 / 1440.0)
    if settings.exposure_status == "user_supplied":
        return assumed, "user_supplied"
    if settings.exposure_policy == "assume_2min":
        return assumed, "assumed_2min"
    try:
        resolved = resolve_exposure(light_curve)
    except ValueError as exc:
        logger.warning("Invalid exposure metadata (%s); assuming 2 minutes.", exc)
        return assumed, "assumed_2min_invalid_metadata"
    if resolved.days is None:
        return assumed, "assumed_2min_missing_metadata"
    return float(resolved.days), str(resolved.source)


# Largest radii of known planets are about 2 R_Jup (inflated hot Jupiters); brown dwarfs and
# low-mass stars overlap above ~1 R_Jup, so only a companion clearly larger than any planet is
# flagged (2.2 R_Jup = 24.7 R_Earth).
MAX_PLANET_RADIUS_REARTH = 24.7
DENSITY_Z_THRESHOLD = 3.0


def _metadata_float(light_curve: LightCurve, key: str) -> float | None:
    value = light_curve.metadata.get(key)
    try:
        parsed = float(value) if value not in (None, "None", "") else None
    except (TypeError, ValueError):
        return None
    return parsed if parsed is not None and np.isfinite(parsed) else None


def _with_density_diagnostic(
    cand: Candidate,
    refined: Any,
    dual_final: Any,
    light_curve: LightCurve,
    settings: AnalysisSettings,
    teff: float | None,
    crowdsap: float | None,
    exposure_days: float,
    missing_reasons: dict[str, MissingReason],
) -> Candidate:
    """Attach the stellar-density consistency diagnostic, or record why it is missing."""
    key = cand.candidate_id
    threshold = settings.density_diagnostic_min_snr
    if threshold is None or (cand.detection_snr or 0.0) < threshold:
        missing_reasons[f"{key}.stellar_density"] = MissingReason.NOT_COMPUTED
        return cand
    logg = _metadata_float(light_curve, "logg")
    radius = _metadata_float(light_curve, "radius")
    if logg is None or radius is None or radius <= 0:
        missing_reasons[f"{key}.stellar_density"] = MissingReason.SOURCE_DATA_MISSING
        return cand
    time, flux = dual_final.prepared.time_days, dual_final.detrended_flux
    error = dual_final.prepared.flux_error_normalized
    starts = light_curve.metadata.get("sector_start_days", ())
    try:
        if len(starts) > 1:
            aligned = align_sectors(
                time, flux, starts, period_days=refined.period_days,
                epoch_days=refined.epoch_days, duration_days=refined.duration_hours / 24.0,
                exposure_days=exposure_days)
            time, flux, error = aligned.time_days, aligned.flux, aligned.flux_err
            exposure_days = aligned.exposure_days
        profile = profile_density(
            time, flux, error,
            period_days=refined.period_days, epoch_days=refined.epoch_days,
            duration_days=refined.duration_hours / 24.0,
            depth=min(0.5, max(1e-6, refined.measured_depth_ppm / 1e6)),
            limb_darkening=estimate_limb_darkening_coefficients(teff, logg),
            exposure_days=exposure_days,
        )
        dilution = crowding_correction_factor(light_curve.flux_kind, crowdsap)
        result = density_consistency(
            profile, catalogue_density_gcc(logg, radius), catalogue_ln_density_sigma(),
            stellar_radius_rsun=radius, dilution=dilution,
        )
    except Exception as exc:
        logger.warning("Stellar-density diagnostic failed for %s: %s", key, exc)
        missing_reasons[f"{key}.stellar_density"] = MissingReason.FIT_FAILED
        return cand
    flags = list(cand.flags)
    if abs(result.z_score) > DENSITY_Z_THRESHOLD:
        flags.append("stellar_density_inconsistent")
    if profile.best_impact_parameter > 1.0 - profile.best_radius_ratio:
        flags.append("grazing_geometry")
    if (result.companion_radius_rearth or 0.0) > MAX_PLANET_RADIUS_REARTH:
        flags.append("companion_too_large_for_planet")
    return replace(
        cand,
        implied_stellar_density_gcc=result.observed_density_gcc,
        stellar_density_z=result.z_score,
        companion_radius_rearth=result.companion_radius_rearth,
        flags=tuple(flags),
    )


ODD_EVEN_Z_THRESHOLD = 3.0


def _odd_even(refined: RefinedCandidate, dual_final: Any, method: str) -> OddEvenResult | None:
    depth = refined.measured_depth_ppm / 1e6
    if depth <= 0:
        return None
    model = np.asarray(refined.trapezoid_model_curve, dtype=np.float64)
    template = np.clip((float(np.max(model)) - model) / depth, 0.0, None)
    return odd_even_depths(
        dual_final.prepared.time_days, np.asarray(dual_final.detrended_flux, dtype=np.float64),
        template, refined.period_days, refined.epoch_days, refined.duration_hours / 24.0,
        local_controls=method == "local_control",
    )


def _at_double_period(cand: Candidate, refined: RefinedCandidate, dual_final: Any,
                      settings: AnalysisSettings) -> Candidate | None:
    """The candidate moved to twice its period if every second event is absent, else None."""
    odd_even = _odd_even(refined, dual_final, settings.odd_even_method)
    empty = empty_parity(odd_even, ODD_EVEN_Z_THRESHOLD) if odd_even is not None else None
    if odd_even is None or empty is None:
        return None
    events = odd_even.even_events if empty == 1 else odd_even.odd_events
    depth = odd_even.even_depth if empty == 1 else odd_even.odd_depth
    flags = [f for f in cand.flags if f not in ("odd_even_mismatch", "weak_two_event")]
    flags.append("period_doubled_every_second_event_absent")
    if events < 2:
        flags.append("single_event_period_unknown")
    return replace(
        cand, period_days=2.0 * refined.period_days,
        epoch_days=refined.epoch_days + (refined.period_days if empty == 0 else 0.0),
        duration_hours=refined.duration_hours, depth_ppm=depth * 1e6,
        observed_event_count=events, aliases_days=(*cand.aliases_days, refined.period_days),
        flags=tuple(flags),
    )


def _with_eclipse_diagnostics(
    cand: Candidate,
    refined: Any,
    dual_final: Any,
    light_curve: LightCurve,
    teff: float | None,
    missing_reasons: dict[str, MissingReason],
    odd_even_method: str,
) -> Candidate:
    """Attach odd/even and secondary-eclipse diagnostics, with physically motivated flags."""
    key = cand.candidate_id
    time = dual_final.prepared.time_days
    flux = np.asarray(dual_final.detrended_flux, dtype=np.float64)
    period, epoch = refined.period_days, refined.epoch_days
    duration = refined.duration_hours / 24.0
    flags = list(cand.flags)
    updates: dict[str, Any] = {}
    odd_even = _odd_even(refined, dual_final, odd_even_method)
    if odd_even is None:
        missing_reasons[f"{key}.odd_even"] = MissingReason.INSUFFICIENT_DATA
    else:
        updates["odd_even_depth_z"] = odd_even.z_score
        if abs(odd_even.z_score) > ODD_EVEN_Z_THRESHOLD:
            # Alternating depths mean the search locked onto half the orbital period of a binary
            # whose primary and secondary eclipses differ.
            flags.extend(("odd_even_depth_mismatch", "true_period_may_be_double"))
    secondary = search_secondary(time, flux, period, epoch, duration)
    if secondary is None:
        missing_reasons[f"{key}.secondary"] = MissingReason.INSUFFICIENT_DATA
    else:
        updates.update(secondary_depth_ppm=secondary.depth * 1e6, secondary_snr=secondary.snr,
                       secondary_phase=secondary.phase)
        if secondary.significant:
            flags.append("significant_secondary")
            limit = _planet_secondary_limit(cand, refined, light_curve, teff)
            if limit is not None and secondary.depth - 3.0 * secondary.depth_sigma > limit:
                flags.append("secondary_too_deep_for_planet")
            if abs(secondary.phase - 0.5) > 1.5 * duration / period:
                flags.append("eccentric_secondary")
    return replace(cand, flags=tuple(flags), **updates)


def _planet_secondary_limit(
    cand: Candidate, refined: Any, light_curve: LightCurve, teff: float | None
) -> float | None:
    """Deepest planetary occultation allowed for this candidate, or None without a/R* or Teff."""
    if teff is None or refined.measured_depth_ppm <= 0:
        return None
    logg = _metadata_float(light_curve, "logg")
    radius = _metadata_float(light_curve, "radius")
    if logg is not None and radius is not None and radius > 0:
        density = catalogue_density_gcc(logg, radius)
    elif cand.implied_stellar_density_gcc is not None:
        density = cand.implied_stellar_density_gcc
    else:
        return None
    a = a_over_rstar(density, refined.period_days)
    if a <= 1:
        return None
    return max_planet_secondary_depth(math.sqrt(refined.measured_depth_ppm / 1e6), a, teff)


# A transiting target's offset from the light centroid is set by contaminating flux and is well
# under a pixel in apertures SPOC accepts; a source whose 3-sigma lower bound lies beyond one
# TESS pixel (21 arcsec) is not the target.
SOURCE_OFFSET_FLAG_PIXELS = 1.0


def _with_centroid_diagnostic(
    cand: Candidate, refined: Any, dual_final: Any, missing_reasons: dict[str, MissingReason],
    sector_starts: Sequence[float] = (),
) -> Candidate:
    """Attach the per-event centroid source offset, or record why it is missing."""
    prepared = dual_final.prepared
    key = f"{cand.candidate_id}.centroid_source_offset"
    if prepared.centroid_column is None or prepared.centroid_row is None:
        missing_reasons[key] = MissingReason.SOURCE_DATA_MISSING
        return cand
    result = centroid_source_offset(
        prepared.time_days, np.asarray(prepared.centroid_column, dtype=np.float64),
        np.asarray(prepared.centroid_row, dtype=np.float64),
        period_days=refined.period_days, epoch_days=refined.epoch_days,
        duration_days=refined.duration_hours / 24.0,
        depth=min(0.5, max(1e-6, refined.measured_depth_ppm / 1e6)),
        sector_starts=sector_starts,
    )
    if result is None:
        missing_reasons[key] = MissingReason.INSUFFICIENT_DATA
        return cand
    flags = list(cand.flags)
    lower = result.source_offset_pixels - 3.0 * result.source_offset_sigma_pixels
    if lower > SOURCE_OFFSET_FLAG_PIXELS:
        flags.append("transit_source_offset")
    return replace(
        cand,
        centroid_source_offset_arcsec=result.source_offset_arcsec,
        centroid_source_offset_sigma_arcsec=result.source_offset_sigma_pixels * TESS_PIXEL_SCALE_ARCSEC,
        centroid_shift_z=result.shift_z,
        flags=tuple(flags),
    )


def analyze_light_curve(
    light_curve: LightCurve,
    config: AppConfig | None = None,
    max_candidates: int = 3,
    snr_threshold: float = 6.0,
    screen_snr_threshold: float = 5.0,
    device: str = "auto",
    model_bundle: ModelBundle | None = None,
    tpf_path: Path | None = None,
    tpf_data: TargetPixelData | None = None,
    output_dir: Path | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    analysis_settings: AnalysisSettings | None = None,
    execution_device: str | None = None,
    fap_table: Any | None = None,
    known_events: Sequence[KnownEvent] = (),
    search_stage: SearchStage | None = None,
) -> tuple[AnalysisResult, Path]:
    """Execute end-to-end scientific analysis on a delivered light curve.

    Produces typed AnalysisResult contract and writes structured result bundle.
    When supplied, analysis_settings takes precedence over the legacy analysis arguments.
    known_events (epoch, period, duration-hours) are masked from the pass-2 trend only, for
    characterising targets with known ephemerides; they never enter the blind search.
    search_stage replaces the search of one sector, e.g. by the joint search over several.
    """
    cfg = config or default_config()
    ensure_workspace(cfg)

    settings = analysis_settings or AnalysisSettings(
        max_candidates=max_candidates,
        snr_threshold=snr_threshold,
        screen_snr_threshold=screen_snr_threshold,
        device=device,
    )
    max_candidates = settings.max_candidates
    snr_threshold = settings.snr_threshold
    screen_snr_threshold = settings.screen_snr_threshold
    device = resolve_device(execution_device or settings.device)
    fit_exposure_days, fit_exposure_source = _fit_exposure(light_curve, settings)
    result_provenance = {
        "analysis_settings": settings,
        "code_version": __version__,
        "code_sha256": code_fingerprint(),
        "resolved_device": device,
        "fit_exposure_days": fit_exposure_days,
        "fit_exposure_source": fit_exposure_source,
        "model_id": model_bundle.metadata.model_id if model_bundle is not None else None,
        "model_sha256": model_bundle.artifact_sha256 if model_bundle is not None else None,
    }

    target_id = light_curve.provenance.target_id or "unknown"
    analysis_id = f"analysis_{target_id}_{uuid.uuid4().hex}"

    # Load TPF if path is provided and object not pre-loaded
    if tpf_path is not None and tpf_data is None:
        try:
            tpf_data = read_target_pixel_fits(tpf_path)
        except Exception as e:
            logger.warning("Failed to load companion TPF %s: %s", tpf_path, e)

    def _progress(stage: str, percent: int) -> None:
        if progress_callback is not None:
            progress_callback(
                {
                    "stage": stage,
                    "percent": percent,
                    "fraction": round(percent / 100.0, 3),
                    "target_id": target_id,
                    "analysis_id": analysis_id,
                    "timestamp": time.time(),
                }
            )

    _progress("preparing_light_curve", 10)

    # 1. Quality filtering and segmentation
    try:
        prepared = prepare_light_curve(
            light_curve, quality_mask=settings.quality_mask,
            gap_threshold_hours=settings.gap_threshold_hours,
            reject_positive_outliers_sigma=settings.reject_positive_outliers_sigma,
        )
    except Exception as exc:
        res = AnalysisResult(
            analysis_id=analysis_id,
            status=AnalysisStatus.INSUFFICIENT_DATA,
            provenance=light_curve.provenance,
            candidates=(),
            error_message=str(exc),
            configuration_version=cfg.version,
            schema_version="3",
            **result_provenance,
        )
        dest_dir = output_dir or (cfg.workspace.results_directory / analysis_id)
        write_result_bundle(res, None, None, (), dest_dir)
        _progress("complete", 100)
        return res, dest_dir

    if len(prepared.time_days) < 200 or prepared.time_days[-1] - prepared.time_days[0] < 2.0:
        res = AnalysisResult(
            analysis_id=analysis_id,
            status=AnalysisStatus.INSUFFICIENT_DATA,
            provenance=light_curve.provenance,
            candidates=(),
            error_message="At least 200 valid cadences spanning two days are required for the search.",
            configuration_version=cfg.version,
            schema_version="3",
            **result_provenance,
        )
        dest_dir = output_dir or (cfg.workspace.results_directory / analysis_id)
        write_result_bundle(res, None, None, (), dest_dir)
        _progress("complete", 100)
        return res, dest_dir

    _progress("detrending_pass_1", 25)

    # 2-3. Pass-1 detrending and the blind BLS and Lomb-Scargle search (shared entry point)
    stage = search_stage or SearchStage()
    search = stage.blind(prepared, settings, device)
    dual_p1, detection = search.pass1, search.detection

    if not detection.candidates:
        res = AnalysisResult(
            analysis_id=analysis_id,
            status=AnalysisStatus.NO_SIGNIFICANT_SIGNAL,
            provenance=light_curve.provenance,
            candidates=(),
            configuration_version=cfg.version,
            schema_version="3",
            **result_provenance,
        )
        dest_dir = output_dir or (cfg.workspace.results_directory / analysis_id)
        write_result_bundle(res, dual_p1, detection, (), dest_dir)
        _progress("complete", 100)
        return res, dest_dir

    _progress("detrending_pass_2", 60)

    # 4. Pass-2 detrending with candidate (and any known catalogue) transits masked from the
    # trend, then a local re-search of each candidate (physical policy only).
    dual_final, detection = stage.characterise(prepared, detection, settings, device, known_events)

    _progress("characterizing_and_uncertainty", 75)

    # 5. Candidate refinement, Red-noise SNR, Block-bootstrap, and Empirical Significance
    crowdsap_str = light_curve.metadata.get("crowdsap")
    try:
        crowdsap_value = (
            float(crowdsap_str) if crowdsap_str and crowdsap_str != "None" else None
        )
    except (TypeError, ValueError):
        crowdsap_value = None
    # PDCSAP depths are already crowding-corrected; only SAP depths receive the correction.
    crowdsap = crowding_correction_factor(light_curve.flux_kind, crowdsap_value)
    teff = stellar_temperature(light_curve)

    refined_list: list[RefinedCandidate] = []
    updated_candidates: list[Candidate] = []
    intervals_map: dict[str, dict[str, dict[str, Interval]]] = {}
    classifications_map: dict[str, Classification] = {}
    vetting_map: dict[str, VettingEvidence] = {}
    features_map: dict[str, dict[str, float]] = {}
    missing_reasons: dict[str, MissingReason] = {}
    candidate_errors: dict[str, str] = {}
    candidate_seeds: dict[str, int] = {}
    failed_candidates: list[Candidate] = []

    active_model = model_bundle
    fap_usable = False
    if fap_table is not None:
        from transiteye.evaluation.null_calibration import settings_fingerprint

        fap_usable = fap_table.settings_fingerprint == settings_fingerprint(settings)
        if not fap_usable:
            logger.warning("FAP table %s was calibrated for different search settings; "
                           "false-alarm probabilities are not reported.", fap_table.label)
    # Models record the search policy their training features came from; historical bundles
    # predate the physical policy and were trained with the global 1.8-hour duration cap.
    pipeline_mismatch = (
        feature_pipeline_mismatch(model_bundle.metadata, settings) if model_bundle is not None else {}
    )
    model_policy_mismatch = "bls_duration_policy" in pipeline_mismatch
    if pipeline_mismatch:
        logger.warning(
            "Model features were computed with %s but this analysis uses %s; classifier inputs "
            "may be out of distribution.",
            {k: v[0] for k, v in pipeline_mismatch.items()},
            {k: v[1] for k, v in pipeline_mismatch.items()},
        )

    for cand in detection.candidates:
        # The false-alarm probability belongs to the detection, so it is reported even when
        # the later fit fails.
        fap_value = None
        if fap_usable and cand.detection_snr is not None:
            fap_value, extrapolated = fap_table.false_alarm_probability(float(cand.detection_snr))
            cand = replace(cand, false_alarm_probability=fap_value)
            if extrapolated:
                cand = replace(cand, flags=(*cand.flags, "fap_extrapolated"))
        else:
            missing_reasons[f"{cand.candidate_id}.false_alarm_probability"] = (
                MissingReason.NOT_COMPUTED
            )
        pass1_snr = float(cand.detection_snr or 0.0)
        is_fast_screened = pass1_snr < screen_snr_threshold

        # When fast-screened, skip batman fit by using a high batman threshold
        def refine(candidate: Candidate, fast: bool = is_fast_screened) -> RefinedCandidate:
            return refine_candidate(
                candidate,
                dual_final.prepared.time_days,
                dual_final.detrended_flux,
                dual_final.prepared.flux_error_normalized,
                crowdsap=crowdsap,
                batman_snr_threshold=1e9 if fast else 7.0,
                teff=teff,
                exposure_days=fit_exposure_days,
                robust_scale_sigma=settings.fit_robust_scale_sigma,
            )

        try:
            refined = refine(cand)
            if settings.eclipse_diagnostics and settings.resolve_half_period:
                doubled = _at_double_period(cand, refined, dual_final, settings)
                if doubled is not None:
                    cand, refined = doubled, refine(doubled)
        except Exception as exc:
            logger.exception("Candidate fit failed for %s", cand.candidate_id)
            candidate_errors[cand.candidate_id] = f"{type(exc).__name__}: {exc}"
            failed_candidates.append(replace(cand, flags=(*cand.flags, "fit_failed", "preliminary_detection")))
            for field_name in ("fit", "parameter_intervals", "classification", "source_assessment"):
                missing_reasons[f"{cand.candidate_id}.{field_name}"] = MissingReason.FIT_FAILED
            missing_reasons[f"{cand.candidate_id}.search_significance"] = MissingReason.NOT_COMPUTED
            classifications_map[cand.candidate_id] = Classification(
                probabilities={}, predicted_class=None, abstained=True,
                source_assessment=SourceAssessment.NOT_ASSESSED, model_version=None,
            )
            continue
        if refined.batman_model_curve is not None and "physical_quadrature_unvalidated" not in cand.flags:
            cand = replace(cand, flags=(*cand.flags, "physical_quadrature_unvalidated"))
            refined = replace(refined, candidate=cand)
        elif (
            refined.batman_model_curve is None
            and not is_fast_screened
            and pass1_snr >= 7.0
            and refined.ingress_fraction < 0.8
        ):
            if "physical_fit_failed" not in cand.flags:
                cand = replace(cand, flags=(*cand.flags, "physical_fit_failed"))
                refined = replace(refined, candidate=cand)
            missing_reasons[f"{cand.candidate_id}.physical_fit"] = MissingReason.FIT_FAILED
        if (
            set(refined.parameters_at_bounds) - SHAPE_PARAMETERS
            and "fit_at_bound" not in cand.flags
        ):
            # The optimum sits on the prior box (e.g. duration at 3x the search duration),
            # so the fitted value and its bootstrap interval are bound-limited, not measured.
            cand = replace(cand, flags=(*cand.flags, "fit_at_bound"))
            refined = replace(refined, candidate=cand)
        refined_list.append(refined)

        # Red-noise corrected SNR
        red_snr = compute_red_noise_snr(
            dual_final.detrended_flux,
            refined.trapezoid_model_curve,
            dual_final.prepared.time_days,
            depth_ppm=refined.measured_depth_ppm,
            duration_hours=refined.duration_hours,
            observed_event_count=cand.observed_event_count or 1,
        )

        seed = int(hashlib.sha256(f"{target_id}_{cand.candidate_id}".encode()).hexdigest()[:8], 16)
        candidate_seeds[cand.candidate_id] = seed

        # The former fixed-phase surrogate test did not repeat the blind search and
        # cannot quantify search-wide significance. Do not report it as such.
        emp_sig = None
        missing_reasons[f"{cand.candidate_id}.search_significance"] = MissingReason.NOT_COMPUTED
        if is_fast_screened:
            missing_reasons[f"{cand.candidate_id}.parameter_intervals"] = (
                MissingReason.NOT_COMPUTED
            )
            intervals_map[cand.candidate_id] = {
                param_name: {
                    "68": Interval(
                        lower=None,
                        upper=None,
                        coverage=0.68,
                        missing_reason=MissingReason.NOT_COMPUTED,
                    ),
                    "95": Interval(
                        lower=None,
                        upper=None,
                        coverage=0.95,
                        missing_reason=MissingReason.NOT_COMPUTED,
                    ),
                }
                for param_name in ("period_days", "epoch_days", "duration_hours", "depth_ppm")
            }
        else:
            # Block-bootstrap intervals
            intervals = compute_parameter_intervals(
                dual_final.prepared.time_days,
                dual_final.detrended_flux,
                dual_final.prepared.flux_error_normalized,
                refined=refined,
                n_boot=settings.bootstrap_replicates,
                random_seed=seed,
            )
            intervals_map[cand.candidate_id] = intervals

        # Re-pack Candidate with refined parameters, red_snr, and empirical significance
        updated_cand = Candidate(
            candidate_id=cand.candidate_id,
            period_days=refined.period_days,
            epoch_days=refined.epoch_days,
            duration_hours=refined.duration_hours,
            depth_ppm=refined.measured_depth_ppm,
            observed_event_count=cand.observed_event_count,
            detection_snr=cand.detection_snr,
            red_noise_snr=red_snr,
            false_alarm_probability=fap_value,
            search_significance=emp_sig,
            aliases_days=cand.aliases_days,
            flags=cand.flags,
        )
        updated_cand = _with_density_diagnostic(
            updated_cand, refined, dual_final, light_curve, settings, teff, crowdsap,
            fit_exposure_days, missing_reasons,
        )
        if settings.eclipse_diagnostics:
            updated_cand = _with_eclipse_diagnostics(
                updated_cand, refined, dual_final, light_curve, teff, missing_reasons,
                settings.odd_even_method,
            )
        if settings.centroid_diagnostic:
            updated_cand = _with_centroid_diagnostic(
                updated_cand, refined, dual_final, missing_reasons,
                light_curve.metadata.get("sector_start_days", ()))
        updated_candidates.append(updated_cand)

        # Extract features, vet source, and classify morphology
        features = extract_features(
            dual_final, refined, detection.variability, light_curve
        )
        features_map[cand.candidate_id] = features
        evidence = vet_source(dual_final, refined, tpf_data=tpf_data)
        vetting_map[cand.candidate_id] = evidence
        if evidence.centroid_shift_sigma is None:
            missing_reasons[f"{cand.candidate_id}.centroid_shift"] = MissingReason.SOURCE_DATA_MISSING
        if crowdsap is None:
            missing_reasons[f"{cand.candidate_id}.dilution_corrected_depth"] = (
                MissingReason.NOT_APPLICABLE
                if light_curve.flux_kind.strip().upper() != "SAP_FLUX"
                else MissingReason.SOURCE_DATA_MISSING
            )
        if evidence.crowdsap is None:
            missing_reasons[f"{cand.candidate_id}.crowdsap"] = MissingReason.SOURCE_DATA_MISSING
        if evidence.sap_to_pdcsap_depth_ratio is None:
            missing_reasons[f"{cand.candidate_id}.sap_to_pdcsap_depth_ratio"] = MissingReason.SOURCE_DATA_MISSING
        if tpf_data is not None and evidence.difference_image_offset_pixels is None:
            missing_reasons[f"{cand.candidate_id}.difference_image_offset"] = MissingReason.INSUFFICIENT_DATA
        if active_model is None:
            missing_reasons[f"{cand.candidate_id}.classification"] = MissingReason.NOT_COMPUTED
            classification = Classification(
                probabilities={}, predicted_class=None, abstained=True,
                source_assessment=evidence.assessment, model_version=None,
            )
        else:
            classification = active_model.predict(features, source_assessment=evidence.assessment)
            extra_flags = []
            if pipeline_mismatch:
                extra_flags.append("model_pipeline_mismatch")
            if model_policy_mismatch:
                extra_flags.append("model_search_policy_mismatch")
            new_flags = [f for f in extra_flags if f not in updated_cand.flags]
            if new_flags:
                updated_cand = replace(updated_cand, flags=(*updated_cand.flags, *new_flags))
                updated_candidates[-1] = updated_cand
        classifications_map[cand.candidate_id] = classification

    _progress("writing_result_bundle", 90)

    analysis_res = AnalysisResult(
        analysis_id=analysis_id,
        status=AnalysisStatus.COMPLETE,
        provenance=light_curve.provenance,
        candidates=tuple(updated_candidates + failed_candidates),
        classifications=classifications_map,
        parameter_intervals=intervals_map,
        missing_reasons=missing_reasons,
        candidate_errors=candidate_errors,
        candidate_seeds=candidate_seeds,
        configuration_version=cfg.version,
        schema_version="3",
        **result_provenance,
    )

    dest_dir = output_dir or (cfg.workspace.results_directory / analysis_id)
    write_result_bundle(
        analysis_res,
        dual_final,
        detection,
        tuple(refined_list),
        dest_dir,
        vetting_map=vetting_map,
        features_map=features_map,
    )

    _progress("complete", 100)
    return analysis_res, dest_dir
