"""Command-line entry point for the Qt-free TransitEye backend."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import URLError

import numpy as np
from requests import RequestException

from transiteye import __version__
from transiteye.classification.models import ModelBundle
from transiteye.config import ensure_workspace, load_config
from transiteye.data import COMPLETENESS_PATH, sample_light_curve_path
from transiteye.datasets.labels import read_labels
from transiteye.datasets.splits import read_split_manifest, validate_labels_against_split
from transiteye.domain.models import AnalysisSettings, as_jsonable
from transiteye.execution.runner import BatchProgress, BatchRunner
from transiteye.execution.service import analyze_light_curve
from transiteye.execution.store import JobStatus, JobStore
from transiteye.io.fits import read_tess_light_curve
from transiteye.io.lookup import (
    ArchiveProduct,
    TargetReference,
    acquire_frozen_target_manifest,
    acquire_target_products,
    discover_target,
    select_search_products,
)
from transiteye.io.manifest import read_manifest, write_manifest
from transiteye.io.mast import (
    AstroqueryMastClient,
    acquire_manifest,
    build_manifest,
    verify_acquisition_receipt,
)
from transiteye.io.observation_set import load_verified_observation_set
from transiteye.logging import configure_logging
from transiteye.reporting.figures import generate_vetting_sheet


def _settings_from_args(args: argparse.Namespace) -> AnalysisSettings:
    """Build the common immutable settings used by single and batch runs."""
    return AnalysisSettings(
        max_candidates=args.max_candidates, snr_threshold=args.snr_threshold,
        screen_snr_threshold=args.screen_snr_threshold, device=args.device,
        baseline_window_days=args.baseline_window_days,
        bootstrap_replicates=args.bootstrap_replicates,
        quality_mask=args.quality_mask, gap_threshold_hours=args.gap_threshold_hours,
        reject_positive_outliers_sigma=args.positive_outlier_sigma,
        bls_min_period_days=args.bls_min_period_days,
        bls_max_period_days=args.bls_max_period_days,
        bls_min_duration_hours=args.bls_min_duration_hours,
        bls_max_duration_hours=args.bls_max_duration_hours,
        bls_num_durations=args.bls_num_durations,
        bls_frequency_factor=args.bls_frequency_factor,
        bls_duration_policy=args.bls_duration_policy,
        bls_snr_noise=args.bls_snr_noise,
        bls_residual_masking=args.bls_residual_masking,
        detrend_estimator=args.detrend_estimator,
        exposure_policy=args.exposure_policy,
        trapezoid_exposure_days=(args.exposure_seconds / 86400.0 if args.exposure_seconds is not None else None),
    )


def _add_analysis_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--screen-snr-threshold", type=float, default=5.0)
    parser.add_argument("--baseline-window-days", type=float, default=0.75)
    parser.add_argument("--bootstrap-replicates", type=int, default=200)
    parser.add_argument("--quality-mask", type=lambda value: int(value, 0), default=0x0BEE)
    parser.add_argument("--gap-threshold-hours", type=float, default=6.0)
    parser.add_argument("--positive-outlier-sigma", type=float, default=5.0)
    parser.add_argument("--bls-min-period-days", type=float, default=0.3)
    parser.add_argument("--bls-max-period-days", type=float)
    parser.add_argument("--bls-min-duration-hours", type=float, default=0.5)
    parser.add_argument("--bls-max-duration-hours", type=float, default=12.0)
    parser.add_argument("--bls-num-durations", type=int, default=15)
    parser.add_argument("--bls-frequency-factor", type=float, default=5.0)
    parser.add_argument(
        "--bls-duration-policy", choices=("physical", "global"), default="physical",
        help="physical: durations grow with period as P^(1/3); global: historical 1.8 h cap",
    )
    parser.add_argument(
        "--bls-snr-noise", choices=("robust_oot", "std"), default="robust_oot",
        help="noise estimate for the BLS detection SNR",
    )
    parser.add_argument(
        "--bls-residual-masking", choices=("exclude", "fill_unity"), default="exclude",
        help="how earlier candidates' transits are removed before residual searches "
        "(fill_unity: historical)",
    )
    parser.add_argument(
        "--detrend-estimator", choices=("transiteye_biweight_v1", "wotan_legacy"),
        default="transiteye_biweight_v1",
        help="biweight definition; wotan_legacy reproduces historical results",
    )
    parser.add_argument(
        "--exposure-policy", choices=("from_fits", "assume_2min"), default="from_fits",
        help="exposure for fitted models: the product's INT_TIME*NUM_FRM, or the legacy 2 min",
    )


def _known_ephemeris(value: str) -> tuple[float, float, float]:
    try:
        epoch, period, hours = (float(part) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected EPOCH,PERIOD,HOURS") from exc
    if not (np.isfinite(epoch) and period > 0 and hours > 0):
        raise argparse.ArgumentTypeError("period and duration must be positive")
    return epoch, period, hours


def _completeness(args: argparse.Namespace) -> int:
    from transiteye.evaluation.completeness import run_completeness

    summary = run_completeness(
        args.config, args.out, workers=args.workers, max_trials=args.max_trials,
        manifest=args.manifest, archive_root=args.archive_root,
    )
    print(json.dumps({key: summary[key] for key in (
        "config_sha256", "trials", "failures", "recovered", "complete")}, sort_keys=True))
    return 0


def _measure_vetting(args: argparse.Namespace) -> int:
    from transiteye.evaluation.vetting_reliability import run_vetting_reliability

    summary = run_vetting_reliability(
        args.config, args.run, args.out, injections=args.injections, workers=args.workers,
        limit=args.limit, archive_root=args.archive_root,
        overrides=({"density_diagnostic_min_snr": args.density_min_snr}
                   if args.density_min_snr is not None else None),
        save_curves=args.save_curves,
    )
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


def _measure_impostors(args: argparse.Namespace) -> int:
    from transiteye.evaluation.impostors import run_impostors

    summary = run_impostors(args.manifest, args.out, half=args.half, workers=args.workers,
                            limit=args.limit, save_curves=args.save_curves)
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


def _measure_joint(args: argparse.Namespace) -> int:
    from transiteye.evaluation.joint_recovery import run_joint_recovery

    summary = run_joint_recovery(args.manifest, args.out, half=args.half, workers=args.workers,
                                 limit=args.limit)
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


def _compare_parameters(args: argparse.Namespace) -> int:
    from transiteye.evaluation.planet_parameters import run_parameter_comparison

    summary = run_parameter_comparison(
        args.audit_rows, args.manifest, args.archive_root, args.archive_table, args.out,
        count=args.count, workers=args.workers, max_steps=args.mcmc_max_steps,
        seed=args.seed, exclude_rows=args.exclude_rows,
    )
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


def _detect_analysis(args: argparse.Namespace) -> Callable[..., Any]:
    """The analysis of one light curve with the options that only the desktop and experts use."""

    def progress(data: dict[str, object]) -> None:
        if args.progress_jsonl:
            print(json.dumps(data, sort_keys=True), flush=True)

    model = ModelBundle.load(
        args.model_dir, expected_calibrator_sha256=args.model_calibrator_sha256,
        require_verified_calibrator=True) if args.model_dir else None

    def analyse(light_curve: Any, **options: Any) -> tuple[Any, Path]:
        result, path = analyze_light_curve(light_curve, tpf_path=args.tpf, model_bundle=model,
                                           progress_callback=progress, **options)
        # The signals can be looked at while their error bars are measured.
        progress({"stage": "Measuring error bars and checks. This can take a few minutes",
                  "preview_bundle": str(path)})
        return result, path

    return analyse


def _detect(args: argparse.Namespace) -> int:
    from transiteye.characterization.mcmc import McmcSettings
    from transiteye.execution.detect import DetectSettings, detect_target

    config = load_config(args.config)
    paths = list(args.fits or ())
    if not paths and bool(args.target) == args.sample:
        print("Name one star, such as \"TIC 307210830\", or use --sample.", file=sys.stderr)
        return 2
    if args.max_sectors is not None and args.max_sectors < 1:
        print("--max-sectors must be at least 1.", file=sys.stderr)
        return 2
    if args.tpf and len(paths) != 1:
        print("--tpf needs exactly one --fits, of the same star and sector.", file=sys.stderr)
        return 2
    if args.sample and paths:
        print("--sample cannot be combined with --fits.", file=sys.stderr)
        return 2
    if args.sample:
        paths = [sample_light_curve_path()]
    if not paths:
        try:
            target = TargetReference.parse(" ".join(args.target), catalog=args.catalog)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 2
        if target.catalog != "TIC":
            print("`detect` searches TESS light curves only. Name the star by its TIC number.",
                  file=sys.stderr)
            return 2
        try:
            products = select_search_products(discover_target(target), args.max_sectors)
            if not products:
                print(json.dumps({"target_id": target.canonical_id, "status": "no_products"}))
                print(f"The MAST archive has no TESS light curve of {target.canonical_id} that "
                      "TransitEye can search.", file=sys.stderr)
                return 1
            ensure_workspace(config)
            _, completed = acquire_target_products(
                target, products, AstroqueryMastClient(), config.workspace.cache_directory,
                config.acquisition,
            )
        except (RequestException, URLError, ConnectionError, TimeoutError) as error:
            print(f"Could not get light curves from the MAST archive: {error}\nCheck the "
                  "connection and try again, or run `transiteye detect --sample`, which needs "
                  "no download.", file=sys.stderr)
            return 1
        except ValueError as error:
            print(f"The MAST archive sent a light curve that TransitEye cannot use: {error}",
                  file=sys.stderr)
            return 1
        paths = sorted(Path(p) for p in completed.values() if str(p).endswith("lc.fits"))
    if args.max_sectors is not None:
        paths = paths[: args.max_sectors]
    light_curves = [read_tess_light_curve(path, flux_preference=args.flux) for path in paths]
    if args.out is None:
        ensure_workspace(config)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
        args.out = (config.workspace.results_directory
                    / f"report_{light_curves[0].provenance.target_id}_{stamp}")
    report = detect_target(
        light_curves, config=config, analysis_settings=_settings_from_args(args),
        detect_settings=DetectSettings(
            mcmc=McmcSettings(max_steps=args.mcmc_max_steps, seed=args.seed),
            mcmc_snr_threshold=args.mcmc_snr_threshold,
            completeness_path=args.completeness or COMPLETENESS_PATH,
            joint=args.joint,
        ),
        output_dir=args.out,
        analyse=_detect_analysis(args),
    )
    print(json.dumps({
        **({"bundle_path": report["sectors"][0]["bundle_path"]} if report["sectors"] else {}),
        "report_html": str(args.out / "report.html"),
        "report_json": str(args.out / "report.json"),
        "sectors": len(report["sectors"]),
        "candidates": [
            {"sector": section["sector"], "candidate_id": entry["candidate"]["candidate_id"],
             "period_days": entry["candidate"]["period_days"],
             "vetting": entry["vetting"]["status"]}
            for section in report["sectors"] for entry in section["candidates"]
        ],
        **({"joint_candidates": [
            {"candidate_id": entry["candidate"]["candidate_id"],
             "period_days": entry["candidate"]["period_days"],
             "other_allowed_periods": len(entry["candidate"]["aliases_days"]),
             "vetting": entry["vetting"]["status"]}
            for entry in report["joint"]["candidates"]],
            "star_signals": report["star_signals"]} if report.get("joint") else {}),
        "note": "candidates are not confirmed planets",
    }, indent=None if args.progress_jsonl else 2))
    return 0


def _compare_completeness(args: argparse.Namespace) -> int:
    from transiteye.evaluation.search_comparison import compare_runs

    result = compare_runs(args.run_a, args.run_b, label_a=args.label_a, label_b=args.label_b)
    text = json.dumps(result, indent=1, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(json.dumps({"overall": result["overall"], "cells": len(result["cells"]),
                      "significant_cells_holm_0.05": sum(
                          c["mcnemar_p_holm"] < 0.05 for c in result["cells"])}, indent=1))
    return 0


def _audit_known_planets(args: argparse.Namespace) -> int:
    from transiteye.evaluation.known_planet_audit import rescore_audit, run_audit

    settings = AnalysisSettings(max_candidates=args.max_candidates,
                                snr_threshold=args.snr_threshold, screen_snr_threshold=5.0,
                                device="cpu")
    if args.rescore:
        completeness = (json.loads(args.completeness.read_text(encoding="utf-8"))
                        if args.completeness else None)
        run = args.completeness.parent if args.completeness else None
        if run is not None and not (run / "substrate.json").exists():
            run = None
        print(json.dumps(rescore_audit(args.out, settings, completeness, run), sort_keys=True))
        return 0
    summary = run_audit(args.manifest, args.archive_root, args.out, settings,
                        workers=args.workers, limit=args.limit, splits=args.splits)
    print(json.dumps(summary, sort_keys=True))
    return 0


def _load_fap_table(path: Path | None):
    if path is None:
        return None
    from transiteye.evaluation.null_calibration import FapTable

    return FapTable.load(path)


def _calibrate_fap(args: argparse.Namespace) -> int:
    """Build a Ledger B false-alarm table from null realisations of local FITS hosts."""
    from transiteye.evaluation.null_calibration import blind_search_statistic, build_fap_table
    from transiteye.preprocessing.representation import prepare_light_curve

    args.null_kind = args.null_kind or ["inverted"]
    settings = _settings_from_args(args)
    paths = sorted(args.hosts.glob("*.fits")) if args.hosts.is_dir() else [args.hosts]
    hosts = []
    for path in paths:
        try:
            light_curve = read_tess_light_curve(path, flux_preference=args.flux)
            hosts.append(prepare_light_curve(
                light_curve, quality_mask=settings.quality_mask,
                gap_threshold_hours=settings.gap_threshold_hours,
                reject_positive_outliers_sigma=settings.reject_positive_outliers_sigma,
            ))
        except Exception as exc:
            print(json.dumps({"host": str(path), "status": "skipped", "error": str(exc)}))
    table = build_fap_table(
        args.label, hosts, blind_search_statistic(settings, device=settings.device), settings,
        realisations_per_host=args.realisations, seed=args.seed, kinds=tuple(args.null_kind),
    )
    table.save(args.output)
    print(json.dumps({"label": table.label, "hosts": len(hosts),
                      "null_maxima": len(table.null_maxima), "output": str(args.output)}))
    return 0


def _analyze_fits(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    light_curve = read_tess_light_curve(args.path, flux_preference=args.flux)

    def _progress(data: dict[str, object]) -> None:
        if args.progress_jsonl:
            print(json.dumps(data, sort_keys=True))

    res, bundle_path = analyze_light_curve(
        light_curve,
        config=config,
        analysis_settings=_settings_from_args(args),
        model_bundle=ModelBundle.load(
            args.model_dir,
            expected_calibrator_sha256=args.model_calibrator_sha256,
            require_verified_calibrator=True,
        ) if args.model_dir else None,
        tpf_path=args.tpf,
        output_dir=args.output_dir,
        progress_callback=_progress,
        fap_table=_load_fap_table(args.fap_table),
        known_events=tuple(args.known_ephemeris or ()),
    )

    summary = {
        "analysis_id": res.analysis_id,
        "status": res.status.value,
        "candidate_count": len(res.candidates),
        "bundle_path": str(bundle_path),
        "analysis_settings": as_jsonable(res.analysis_settings),
        "missing_reasons": as_jsonable(res.missing_reasons),
        "candidate_errors": as_jsonable(res.candidate_errors),
        "candidates": [
            {
                "candidate_id": c.candidate_id,
                "period_days": c.period_days,
                "epoch_days": c.epoch_days,
                "duration_hours": c.duration_hours,
                "depth_ppm": c.depth_ppm,
                "detection_snr": c.detection_snr,
                "red_noise_snr": c.red_noise_snr,
                "false_alarm_probability": c.false_alarm_probability,
                "search_significance": c.search_significance,
                "classification": {
                    "predicted_class": res.classifications[c.candidate_id].predicted_class.value
                    if res.classifications.get(c.candidate_id)
                    and res.classifications[c.candidate_id].predicted_class
                    else None,
                    "abstained": res.classifications[c.candidate_id].abstained
                    if res.classifications.get(c.candidate_id)
                    else False,
                    "source_assessment": res.classifications[c.candidate_id].source_assessment.value
                    if res.classifications.get(c.candidate_id)
                    else "not_assessed",
                    "probabilities": {
                        k.value: v
                        for k, v in res.classifications[c.candidate_id].probabilities.items()
                    }
                    if res.classifications.get(c.candidate_id)
                    else {},
                }
                if c.candidate_id in res.classifications
                else None,
                "flags": list(c.flags),
            }
            for c in res.candidates
        ],
    }
    if args.progress_jsonl:
        print(json.dumps(summary, sort_keys=True))
    else:
        print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _run_batch(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    ensure_workspace(config)

    targets: list[tuple[str, str]] = []
    expected_checksums: dict[str, str] = {}
    source_path = args.source.expanduser().resolve()

    if source_path.is_file() and source_path.suffix == ".json":
        manifest = read_manifest(source_path)
        for entry in manifest.entries:
            candidate_local = config.workspace.cache_directory / manifest.manifest_id / entry.resolved_filename()
            uri = f"file://{candidate_local.resolve()}"
            if entry.expected_sha256:
                expected_checksums[entry.product_id] = entry.expected_sha256
            targets.append((entry.product_id, uri))
    elif source_path.is_dir():
        for f in sorted(source_path.rglob("*_lc.fits")):
            target_id = str(f.relative_to(source_path))
            targets.append((target_id, f"file://{f}"))
    elif source_path.is_file() and source_path.name.endswith(".fits"):
        target_id = source_path.stem
        targets.append((target_id, f"file://{source_path}"))
    else:
        raise ValueError(f"Invalid batch source: {source_path}")

    if not targets:
        raise ValueError(f"No FITS light curves found in batch source: {source_path}")

    db_path = config.workspace.root / "state.db"
    store = JobStore(db_path)

    job_id = args.job_id or f"batch_{uuid.uuid4().hex}"
    try:
        store.get_job(job_id)
    except KeyError:
        store.create_job(
            job_id,
            targets,
            {
                **asdict(_settings_from_args(args)),
                "flux": args.flux,
                "model_dir": str(args.model_dir.expanduser().resolve()) if args.model_dir else None,
                "model_calibrator_sha256": args.model_calibrator_sha256,
                "exposure_seconds": args.exposure_seconds,
                "target_timeout_seconds": args.target_timeout_seconds,
                "expected_checksums": expected_checksums,
            },
        )

    runner = BatchRunner(
        store=store,
        config=config,
        max_workers=args.workers,
        device=args.device,
    )

    def _progress(prog: BatchProgress) -> None:
        if args.progress_jsonl:
            print(json.dumps(asdict(prog), sort_keys=True), flush=True)

    final_job = runner.run_job(job_id, progress_callback=_progress)
    summary = {
        "job_id": final_job.job_id,
        "status": final_job.status.value,
        "total_targets": final_job.total_targets,
        "completed_targets": final_job.completed_targets,
        "failed_targets": final_job.failed_targets,
    }
    if args.progress_jsonl:
        print(json.dumps(summary, sort_keys=True))
    else:
        print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if final_job.status in (JobStatus.COMPLETED, JobStatus.PAUSED, JobStatus.CANCELLED) else 1


def _job_status(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    db_path = config.workspace.root / "state.db"
    store = JobStore(db_path)

    job = store.get_job(args.job_id)
    summary = {
        "job_id": job.job_id,
        "status": job.status.value,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "total_targets": job.total_targets,
        "completed_targets": job.completed_targets,
        "failed_targets": job.failed_targets,
        "error_message": job.error_message,
    }
    if args.tasks:
        summary["tasks"] = [asdict(task) for task in store.list_tasks(
            args.job_id, limit=args.limit, offset=args.offset,
        )]
        summary["task_offset"] = args.offset
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _control_job(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    store = JobStore(config.workspace.root / "state.db")
    store.get_job(args.job_id)
    if args.action == "retry-job":
        changed = store.retry_failed_tasks(args.job_id)
    else:
        destination = JobStatus.PAUSED if args.action == "pause-job" else JobStatus.CANCELLED
        allowed = (JobStatus.PENDING, JobStatus.RUNNING) if destination is JobStatus.PAUSED else (
            JobStatus.PENDING, JobStatus.RUNNING, JobStatus.PAUSED,
        )
        changed = store.transition_job(args.job_id, allowed, destination)
    job = store.get_job(args.job_id)
    print(json.dumps({"job_id": job.job_id, "status": job.status.value, "changed": changed}))
    return 0 if changed else 1


def _resume_job(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    store = JobStore(config.workspace.root / "state.db")
    job = store.get_job(args.job_id)
    settings = json.loads(job.config_json)
    runner = BatchRunner(store, config, max_workers=args.workers, device=settings.get("device", "auto"))
    callback = (lambda event: print(json.dumps(asdict(event), sort_keys=True), flush=True)) if args.progress_jsonl else None
    result = runner.run_job(args.job_id, callback)
    print(json.dumps({"job_id": result.job_id, "status": result.status.value,
                      "total_targets": result.total_targets, "completed_targets": result.completed_targets,
                      "failed_targets": result.failed_targets}, sort_keys=True))
    return 0 if result.status in (JobStatus.COMPLETED, JobStatus.PAUSED, JobStatus.CANCELLED) else 1


def _export_vetting_sheet(args: argparse.Namespace) -> int:
    out_path = generate_vetting_sheet(
        bundle_path=args.bundle,
        output_file=args.output,
        candidate_index=args.candidate_index,
    )
    print(json.dumps({"output_file": str(out_path)}, indent=2, sort_keys=True))
    return 0


def _train_model(args: argparse.Namespace) -> int:
    from transiteye.classification.train import train_from_pilot_cohort

    bundle, comparison = train_from_pilot_cohort(
        pilot_dir=args.pilot_dir,
        labels_path=args.labels,
        splits_path=args.splits,
        output_dir=args.output_dir,
        include_synthetic_augmentation=False,
    )
    summary = {
        "model_id": bundle.metadata.model_id,
        "estimator_name": bundle.metadata.estimator_name,
        "training_sample_count": bundle.metadata.training_sample_count,
        "synthetic_sample_count": bundle.metadata.synthetic_sample_count,
        "cv_macro_f1": bundle.metadata.cv_macro_f1,
        "tau_conf": bundle.metadata.tau_conf,
        "tau_margin": bundle.metadata.tau_margin,
        "cv_comparison": comparison,
        "output_dir": str(args.output_dir),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _inspect_fits(args: argparse.Namespace) -> int:
    light_curve = read_tess_light_curve(args.path, flux_preference=args.flux)
    payload = as_jsonable(light_curve)
    payload["cadence_count"] = len(light_curve.time_days)
    payload.pop("time_days")
    payload.pop("flux")
    payload.pop("flux_error")
    payload.pop("quality")
    payload.pop("cadence_number")
    payload.pop("centroid_column")
    payload.pop("centroid_row")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _inspect_manifest(args: argparse.Namespace) -> int:
    manifest = read_manifest(args.path)
    print(
        json.dumps(
            {"manifest_id": manifest.manifest_id, "entry_count": len(manifest.entries)}, indent=2
        )
    )
    return 0


def _workspace(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    ensure_workspace(config)
    print(config.workspace.root)
    return 0


def _lookup_target(args: argparse.Namespace) -> int:
    target = TargetReference.parse(args.target, catalog=args.catalog)
    products = discover_target(target)
    print(json.dumps({
        "catalog": target.catalog,
        "target_id": target.canonical_id,
        "mission": target.mission,
        "products": [asdict(product) for product in products],
    }, indent=2, sort_keys=True))
    return 0


def _fetch_target(args: argparse.Namespace) -> int:
    target = TargetReference.parse(args.target, catalog=args.catalog)
    products = discover_target(target)
    if not products:
        print(json.dumps({"target_id": target.canonical_id, "mission": target.mission, "status": "no_products"}))
        return 0
    config = load_config(args.config)
    ensure_workspace(config)
    manifest, completed = acquire_target_products(
        target, products, AstroqueryMastClient(), config.workspace.cache_directory,
        config.acquisition,
    )
    print(json.dumps({
        "manifest_id": manifest.manifest_id,
        "manifest_path": str(config.workspace.cache_directory / manifest.manifest_id / "manifest.json"),
        "verified_count": len(completed),
        "products": {key: str(path) for key, path in completed.items()},
    }, indent=2, sort_keys=True))
    return 0


def _inspect_target_set(args: argparse.Namespace) -> int:
    manifest = read_manifest(args.manifest)
    catalog = manifest.query.get("catalog")
    target_id = manifest.query.get("target_id")
    if catalog not in ("TIC", "KIC") or not target_id:
        raise ValueError("Manifest is not a TIC/KIC target lookup inventory.")
    target = TargetReference.parse(target_id, catalog=catalog)
    products: list[ArchiveProduct] = []
    downloaded: dict[str, Path] = {}
    for entry in manifest.entries:
        filename = entry.resolved_filename()
        if Path(filename).name != filename:
            raise ValueError("Manifest contains an unsafe product filename.")
        mission = {
            "tess_light_curve": "TESS",
            "kepler_light_curve": "Kepler",
        }.get(entry.product_type)
        if mission is None:
            raise ValueError(f"Unsupported product type in target inventory: {entry.product_type}")
        products.append(ArchiveProduct(
            entry.data_uri, filename, mission, entry.target_id, entry.sector,
            entry.provider or "unrecorded",
        ))
        path = args.manifest.parent / filename
        verify_acquisition_receipt(manifest, entry, path)
        downloaded[entry.data_uri] = path
    result = load_verified_observation_set(target, tuple(products), downloaded)
    summary = []
    for observation in result.observations:
        valid_time = observation.time_bjd_tdb[np.isfinite(observation.time_bjd_tdb)]
        reason_counts = Counter(observation.selection_reason)
        summary.append({
            "archive_uri": observation.archive_uri,
            "provider": observation.provider,
            "input_sha256": observation.source.provenance.checksum_sha256,
            "observation": observation.source.provenance.sector
            if result.mission == "TESS" else observation.source.provenance.metadata.get("quarter"),
            "cadence_count": len(observation.source.time_days),
            "cadence_days": observation.cadence_days,
            "cadence_source": observation.cadence_source,
            "overlap_winner_count": int(np.count_nonzero(observation.overlap_mask)),
            "selected_cadence_count": observation.selected_count,
            "excluded_cadence_count": observation.excluded_count,
            "selection_reason_counts": dict(sorted(reason_counts.items())),
            "bjd_tdb_start": float(np.min(valid_time)) if len(valid_time) else None,
            "bjd_tdb_end": float(np.max(valid_time)) if len(valid_time) else None,
        })
    unresolved_count = sum(
        item["selection_reason_counts"].get("overlap_unresolved", 0)
        for item in summary
    )
    print(json.dumps({
        "manifest_id": manifest.manifest_id,
        "mission": result.mission,
        "target_id": result.target_id,
        "observation_count": len(summary),
        "selected_cadence_count": sum(item["selected_cadence_count"] for item in summary),
        "overlap_unresolved_count": unresolved_count,
        "observations": summary,
    }, indent=2, sort_keys=True))
    return 0


def _discover_manifest(args: argparse.Namespace) -> int:
    manifest = build_manifest(AstroqueryMastClient(), args.target_id, args.sector)
    write_manifest(manifest, args.output)
    print(
        json.dumps(
            {"manifest_id": manifest.manifest_id, "entry_count": len(manifest.entries)}, indent=2
        )
    )
    return 0


def _acquire_manifest(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    ensure_workspace(config)
    manifest = read_manifest(args.manifest)
    if manifest.schema_version == "2":
        completed = acquire_frozen_target_manifest(
            manifest, AstroqueryMastClient(), config.workspace.cache_directory,
            config.acquisition,
        )
    else:
        completed = acquire_manifest(
            AstroqueryMastClient(), manifest, config.workspace.cache_directory,
            config.acquisition,
        )
    print(
        json.dumps(
            {"manifest_id": manifest.manifest_id, "completed": completed}, indent=2, default=str
        )
    )
    return 0


def _audit_cohort(args: argparse.Namespace) -> int:
    labels = read_labels(args.labels)
    splits = read_split_manifest(args.splits)
    validate_labels_against_split(labels, splits)
    by_label: dict[str, int] = {}
    by_split: dict[str, int] = {}
    assignments = {
        assignment.source_group_id: assignment.split.value for assignment in splits.assignments
    }
    for label in labels:
        by_label[label.label.value] = by_label.get(label.label.value, 0) + 1
        split = assignments[label.source_group_id]
        by_split[split] = by_split.get(split, 0) + 1
    print(
        json.dumps({"label_counts": by_label, "split_counts": by_split}, indent=2, sort_keys=True)
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the stable Phase 1 command surface."""

    parser = argparse.ArgumentParser(prog="transiteye", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--log-level", default="INFO")
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze_fits = subparsers.add_parser(
        "analyze-fits", help="analyze a local TESS FITS light curve end to end"
    )
    analyze_fits.add_argument("path", type=Path)
    analyze_fits.add_argument("--tpf", type=Path, default=None, help="companion Target Pixel File")
    analyze_fits.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    analyze_fits.add_argument("--flux", default="PDCSAP_FLUX")
    analyze_fits.add_argument("--config", type=Path)
    analyze_fits.add_argument("--model-dir", type=Path, help="explicit trusted classifier bundle")
    analyze_fits.add_argument(
        "--model-calibrator-sha256", help="trusted calibrator checksum for legacy model bundles"
    )
    analyze_fits.add_argument("--output-dir", type=Path)
    analyze_fits.add_argument("--max-candidates", type=int, default=3)
    analyze_fits.add_argument("--snr-threshold", type=float, default=6.0)
    analyze_fits.add_argument("--exposure-seconds", type=float, help="known per-cadence exposure duration in seconds")
    _add_analysis_options(analyze_fits)
    analyze_fits.add_argument("--progress-jsonl", action="store_true")
    analyze_fits.add_argument(
        "--fap-table", type=Path, help="Ledger B null table for search-wide false-alarm probability"
    )
    analyze_fits.add_argument(
        "--known-ephemeris", type=_known_ephemeris, action="append", metavar="EPOCH,PERIOD,HOURS",
        help="known transit (BTJD epoch, period in days, duration in hours) masked from the "
        "pass-2 trend for characterisation only; the blind search never sees it (repeatable)",
    )
    analyze_fits.set_defaults(handler=_analyze_fits)
    completeness = subparsers.add_parser(
        "completeness",
        help="injection-recovery completeness map over period and planet radius",
    )
    completeness.add_argument("--config", type=Path, required=True)
    completeness.add_argument("--out", type=Path, required=True)
    completeness.add_argument("--workers", type=int, default=1)
    completeness.add_argument("--max-trials", type=int, help="run at most this many new trials")
    completeness.add_argument("--manifest", type=Path, help="override the config's manifest path")
    completeness.add_argument("--archive-root", type=Path, help="override the FITS archive root")
    completeness.set_defaults(handler=_completeness)
    vetting = subparsers.add_parser(
        "measure-vetting",
        help="false detections rejected and injected planets kept by vetting, on the hosts of a "
             "finished completeness run",
    )
    vetting.add_argument("--config", type=Path, required=True)
    vetting.add_argument("--run", type=Path, required=True, help="output of `completeness`")
    vetting.add_argument("--out", type=Path, required=True)
    vetting.add_argument("--injections", type=int, default=300)
    vetting.add_argument("--workers", type=int, default=1)
    vetting.add_argument("--limit", type=int, help="run at most this many items per arm")
    vetting.add_argument("--archive-root", type=Path, help="override the FITS archive root")
    vetting.add_argument("--save-curves", action="store_true",
                         help="also keep the light curves that the vetting tests see")
    vetting.add_argument("--density-min-snr", type=float,
                         help="lowest SNR at which density and radius are fitted")
    vetting.set_defaults(handler=_measure_vetting)
    impostors = subparsers.add_parser(
        "measure-impostors",
        help="how many eclipsing binaries and rejected candidates pass vetting, and how many "
             "known planets it keeps",
    )
    impostors.add_argument("--manifest", type=Path, required=True,
                           help="impostor_sample.json from scripts/build_impostor_sample.py")
    impostors.add_argument("--out", type=Path, required=True)
    impostors.add_argument("--half", choices=("design", "confirm"), default="design",
                           help="rules are chosen on `design`; `confirm` is for one final run")
    impostors.add_argument("--workers", type=int, default=1)
    impostors.add_argument("--limit", type=int, help="run at most this many stars per arm")
    impostors.add_argument("--save-curves", action="store_true",
                           help="also keep the light curves that the vetting tests see")
    impostors.set_defaults(handler=_measure_impostors)
    joint = subparsers.add_parser(
        "measure-joint",
        help="compare the search of several sectors together with the search one by one, on known "
             "planets and on inverted light curves",
    )
    joint.add_argument("--manifest", type=Path, required=True,
                       help="design_sample.json from scripts/build_multisector_sample.py")
    joint.add_argument("--out", type=Path, required=True)
    joint.add_argument("--half", choices=("design", "confirm"), default="design",
                       help="settings are chosen on `design`; `confirm` is for one final run")
    joint.add_argument("--workers", type=int, default=1)
    joint.add_argument("--limit", type=int, help="run at most this many stars per arm")
    joint.set_defaults(handler=_measure_joint)
    parameters = subparsers.add_parser(
        "compare-parameters",
        help="fit a sample of recovered known planets and compare with published values",
    )
    parameters.add_argument("--audit-rows", type=Path, required=True)
    parameters.add_argument("--manifest", type=Path, required=True)
    parameters.add_argument("--archive-root", type=Path, required=True)
    parameters.add_argument("--archive-table", type=Path, required=True,
                            help="frozen NASA Exoplanet Archive CSV; downloaded if missing")
    parameters.add_argument("--out", type=Path, required=True)
    parameters.add_argument("--count", type=int, default=60)
    parameters.add_argument("--workers", type=int, default=1)
    parameters.add_argument("--mcmc-max-steps", type=int, default=60000)
    parameters.add_argument("--seed", type=int, default=20261223)
    parameters.add_argument("--exclude-rows", type=Path,
                            help="parameter_rows.jsonl of an earlier comparison to leave out")
    parameters.set_defaults(handler=_compare_parameters)
    detect = subparsers.add_parser(
        "detect",
        help="search, vet and characterise a TIC end to end and write an HTML report",
    )
    detect.add_argument("target", nargs="*", help="target, e.g. TIC 307210830")
    detect.add_argument("--sample", action="store_true",
                        help="use the packaged light curve of WASP-154, which hosts a known planet")
    detect.add_argument("--catalog", choices=("TIC", "KIC"), default="TIC")
    detect.add_argument("--fits", type=Path, action="append",
                        help="local light-curve FITS instead of fetching from MAST (repeatable)")
    detect.add_argument("--out", type=Path,
                        help="report folder (default: a new one in the workspace's results)")
    detect.add_argument("--tpf", type=Path, help="target pixel file that goes with one --fits")
    detect.add_argument("--model-dir", type=Path, help="explicit trusted classifier bundle")
    detect.add_argument("--model-calibrator-sha256",
                        help="trusted calibrator checksum for legacy model bundles")
    detect.add_argument("--progress-jsonl", action="store_true",
                        help="print progress and the result as one JSON object per line")
    detect.add_argument("--config", type=Path)
    detect.add_argument("--flux", default="PDCSAP_FLUX")
    detect.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    detect.add_argument("--max-candidates", type=int, default=3)
    detect.add_argument("--snr-threshold", type=float, default=7.0)
    detect.add_argument("--exposure-seconds", type=float)
    detect.add_argument("--max-sectors", type=int)
    detect.add_argument("--joint", action="store_true",
                        help="also search all sectors together and say which signals count for the "
                        "star (slower, finds more planets than single sectors)")
    detect.add_argument("--completeness", type=Path,
                        help="completeness.json from your own `transiteye completeness` run "
                             "(default: the packaged map v3)")
    detect.add_argument("--mcmc-snr-threshold", type=float, default=7.0)
    detect.add_argument("--mcmc-max-steps", type=int, default=60_000)
    detect.add_argument("--seed", type=int, default=20261213)
    _add_analysis_options(detect)
    detect.set_defaults(handler=_detect)
    compare = subparsers.add_parser(
        "compare-completeness",
        help="paired per-cell recovery test of two completeness runs (e.g. BLS vs TLS)",
    )
    compare.add_argument("run_a", type=Path)
    compare.add_argument("run_b", type=Path)
    compare.add_argument("--label-a", default="bls")
    compare.add_argument("--label-b", default="tls")
    compare.add_argument("--out", type=Path)
    compare.set_defaults(handler=_compare_completeness)
    audit_planets = subparsers.add_parser(
        "audit-known-planets",
        help="blind-search confirmed-planet hosts and explain every miss",
    )
    audit_planets.add_argument("--manifest", type=Path, required=True)
    audit_planets.add_argument("--archive-root", type=Path, required=True)
    audit_planets.add_argument("--out", type=Path, required=True)
    audit_planets.add_argument("--workers", type=int, default=1)
    audit_planets.add_argument("--limit", type=int)
    audit_planets.add_argument("--splits", nargs="+", default=["train"],
                               help="manifest partitions whose planet hosts are searched")
    audit_planets.add_argument("--max-candidates", type=int, default=3)
    audit_planets.add_argument("--snr-threshold", type=float, default=7.0)
    audit_planets.add_argument(
        "--rescore", action="store_true",
        help="re-match the saved audit_rows.jsonl in --out with the current matcher (no search)")
    audit_planets.add_argument(
        "--completeness", type=Path,
        help="with --rescore: completeness.json to check the recovered count against "
             "(noise-matched too when the map's substrate.json and trials are beside it)")
    audit_planets.set_defaults(handler=_audit_known_planets)
    calibrate = subparsers.add_parser(
        "calibrate-fap", help="calibrate search-wide false-alarm probability on null light curves"
    )
    calibrate.add_argument("hosts", type=Path, help="a FITS file or a directory of FITS hosts")
    calibrate.add_argument("--output", type=Path, required=True)
    calibrate.add_argument("--label", default="tess_2min_1sector")
    calibrate.add_argument("--realisations", type=int, default=1)
    calibrate.add_argument("--seed", type=int, default=0)
    calibrate.add_argument(
        "--null-kind", action="append", choices=["inverted", "segment_shift"],
        default=None, help="null realisation (repeatable; default inverted; segment_shift "
        "is valid only on signal-free hosts)",
    )
    calibrate.add_argument("--device", default="cpu", choices=["auto", "cuda", "cpu"])
    calibrate.add_argument("--flux", default="PDCSAP_FLUX")
    calibrate.add_argument("--max-candidates", type=int, default=1)
    calibrate.add_argument("--snr-threshold", type=float, default=6.0)
    calibrate.add_argument("--exposure-seconds", type=float)
    _add_analysis_options(calibrate)
    calibrate.set_defaults(handler=_calibrate_fap)
    inspect_fits = subparsers.add_parser(
        "inspect-fits", help="validate and summarize a TESS FITS light curve"
    )
    inspect_fits.add_argument("path", type=Path)
    inspect_fits.add_argument("--flux", default="PDCSAP_FLUX")
    inspect_fits.set_defaults(handler=_inspect_fits)
    inspect_manifest = subparsers.add_parser(
        "inspect-manifest", help="validate and summarize a product manifest"
    )
    inspect_manifest.add_argument("path", type=Path)
    inspect_manifest.set_defaults(handler=_inspect_manifest)
    workspace = subparsers.add_parser(
        "workspace", help="create and print the configured external workspace"
    )
    workspace.add_argument("--config", type=Path)
    workspace.set_defaults(handler=_workspace)
    lookup = subparsers.add_parser("lookup-target", help="find official MAST light curves by TIC or KIC")
    lookup.add_argument("target", help="qualified TIC or KIC ID, or a number with --catalog")
    lookup.add_argument("--catalog", choices=["TIC", "KIC"])
    lookup.set_defaults(handler=_lookup_target)
    fetch = subparsers.add_parser("fetch-target", help="freeze and acquire verified TIC or KIC light curves")
    fetch.add_argument("target", help="qualified TIC or KIC ID, or a number with --catalog")
    fetch.add_argument("--catalog", choices=["TIC", "KIC"])
    fetch.add_argument("--config", type=Path)
    fetch.set_defaults(handler=_fetch_target)
    inspect_set = subparsers.add_parser("inspect-target-set", help="validate a fetched TIC/KIC inventory")
    inspect_set.add_argument("manifest", type=Path)
    inspect_set.set_defaults(handler=_inspect_target_set)
    discover = subparsers.add_parser("discover-manifest", help="freeze MAST light-curve discovery")
    discover.add_argument("target_id")
    discover.add_argument("--sector", type=int)
    discover.add_argument("--output", type=Path, required=True)
    discover.set_defaults(handler=_discover_manifest)
    acquire = subparsers.add_parser(
        "acquire-manifest", help="download a frozen manifest into the workspace"
    )
    acquire.add_argument("manifest", type=Path)
    acquire.add_argument("--config", type=Path)
    acquire.set_defaults(handler=_acquire_manifest)
    audit = subparsers.add_parser(
        "audit-cohort", help="validate labels against a frozen split manifest"
    )
    audit.add_argument("--labels", type=Path, required=True)
    audit.add_argument("--splits", type=Path, required=True)
    audit.set_defaults(handler=_audit_cohort)

    run_batch = subparsers.add_parser(
        "run-batch", help="run persistent batch execution over a manifest or FITS directory"
    )
    run_batch.add_argument("source", type=Path, help="path to manifest.json or directory of FITS files")
    run_batch.add_argument("--job-id", type=str, default=None, help="job ID (resumes if already exists)")
    run_batch.add_argument("--workers", type=int, default=4, help="number of worker processes")
    run_batch.add_argument("--target-timeout-seconds", type=float, default=180.0)
    run_batch.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    run_batch.add_argument("--flux", default="PDCSAP_FLUX", choices=["PDCSAP_FLUX", "SAP_FLUX"])
    run_batch.add_argument("--max-candidates", type=int, default=3)
    run_batch.add_argument("--snr-threshold", type=float, default=6.0)
    run_batch.add_argument("--exposure-seconds", type=float, help="known per-cadence exposure duration in seconds")
    _add_analysis_options(run_batch)
    run_batch.add_argument("--config", type=Path)
    run_batch.add_argument("--model-dir", type=Path, help="explicit trusted classifier bundle")
    run_batch.add_argument("--model-calibrator-sha256", help="trusted calibrator checksum")
    run_batch.add_argument("--progress-jsonl", action="store_true")
    run_batch.set_defaults(handler=_run_batch)

    job_status = subparsers.add_parser(
        "job-status", help="query persistent execution status of a batch job"
    )
    job_status.add_argument("job_id", type=str, help="job ID to inspect")
    job_status.add_argument("--config", type=Path)
    job_status.add_argument("--tasks", action="store_true", help="include a page of persisted target records")
    job_status.add_argument("--limit", type=int, default=500)
    job_status.add_argument("--offset", type=int, default=0)
    job_status.set_defaults(handler=_job_status)

    for action in ("pause-job", "cancel-job", "retry-job"):
        control = subparsers.add_parser(action, help=f"{action.replace('-', ' ')} in the configured workspace")
        control.add_argument("job_id")
        control.add_argument("--config", type=Path)
        control.set_defaults(handler=_control_job, action=action)
    resume = subparsers.add_parser("resume-job", help="resume a saved batch job")
    resume.add_argument("job_id")
    resume.add_argument("--config", type=Path)
    resume.add_argument("--workers", type=int, default=4)
    resume.add_argument("--progress-jsonl", action="store_true")
    resume.set_defaults(handler=_resume_job)

    export_fig = subparsers.add_parser(
        "export-vetting-sheet",
        help="export publication-grade PNG/PDF/SVG vetting summary sheet from a result bundle",
    )
    export_fig.add_argument("bundle", type=Path, help="path to result bundle directory")
    export_fig.add_argument("output", type=Path, help="destination .png, .pdf, or .svg file")
    export_fig.add_argument("--candidate-index", type=int, default=0, help="0-based candidate index")
    export_fig.set_defaults(handler=_export_vetting_sheet)

    train_parser = subparsers.add_parser(
        "train-model",
        help="train and calibrate the morphology classifier on pilot cohort FITS files",
    )
    train_parser.add_argument(
        "--pilot-dir", type=Path, default=Path(".transiteye-workspace/data/pilot")
    )
    train_parser.add_argument(
        "--labels", type=Path, default=Path("manifests/pilot_labels.v1.json")
    )
    train_parser.add_argument(
        "--splits", type=Path, default=Path("manifests/pilot_splits.v1.json")
    )
    train_parser.add_argument(
        "--output-dir", type=Path, default=Path(".transiteye-workspace/models/morphology_v1")
    )
    train_parser.add_argument("--no-synthetic", action="store_true", help="deprecated; training uses real data only")
    train_parser.set_defaults(handler=_train_model)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run a backend command without importing desktop packages."""

    parser = build_parser()
    arguments = parser.parse_args(argv)
    configure_logging(arguments.log_level)
    return arguments.handler(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
