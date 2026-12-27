"""How many false detections does vetting reject, and how many real transits does it keep?

The completeness map measures the search alone, and the inverted-null table counts how often the
search reports something on data without transits. This module sends both kinds of signal through
the vetting that ``transiteye detect`` applies:

* **null arm** - every host of a finished completeness run, sign-inverted (dips become bumps, the
  noise spectrum is unchanged). Any detection is false. The rejected fraction is what vetting
  contributes to reliability.
* **signal arm** - a deterministic sample of the run's *recovered* injections, repeated and vetted.
  The kept fraction is what vetting costs in completeness. Either number alone is meaningless:
  a rule that rejects everything is perfect on the null arm.

MCMC is not run. The only vetting input it can change is the companion radius, for which the
service's own fitted radius is used here, as ``detect`` does without a usable posterior.

Inversion is not a perfect null. An inverted eclipsing binary has bumps at the eclipses and is
otherwise sinusoidal, so the null arm stands for variability and systematics, not for false
positives that are real eclipses (blends, grazing binaries). Those need labelled binaries.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from transiteye.domain.models import AnalysisResult, AnalysisSettings, Candidate, LightCurve
from transiteye.evaluation.completeness import (
    Z_95,
    CompletenessConfig,
    SubstrateHost,
    _config_dict,
    _prepare,
    _read_jsonl,
    load_config,
    match_candidate,
    wilson_interval,
)
from transiteye.evaluation.physical_injection import Host, PlanetInjection, inject_planet
from transiteye.execution.detect import VettingVerdict, duplicate_of, phase_snr, vet_candidate
from transiteye.execution.service import analyze_light_curve
from transiteye.io.fits import read_tess_light_curve

LOGGER = logging.getLogger(__name__)
SCHEMA_VERSION = "transiteye_vetting_reliability.v1"
VETTING_SETTINGS = frozenset({"density_diagnostic_min_snr", "odd_even_method",
                              "resolve_half_period"})
SNR_LEVELS = (7.0, 8.0, 9.0, 10.0, 12.0, 20.0)


def inverted_light_curve(light_curve: LightCurve, settings: AnalysisSettings) -> LightCurve:
    """Delivered light curve whose *prepared* flux is ``2 - f`` on exactly the same cadences.

    Cadences the preparation rejects are blanked first and each segment is reflected about its
    median. Analyse it with positive-outlier rejection off: that step already ran on the upright
    flux, and on the inverted flux it would delete real dips.
    """
    prepared = _prepare(light_curve, settings)
    flux = np.full(len(light_curve.time_days), np.nan)
    valid = np.flatnonzero(prepared.raw_cadence_mask)
    delivered = np.asarray(light_curve.flux, dtype=np.float64)
    for start, end in prepared.segment_slices:
        index = valid[start:end]
        flux[index] = 2.0 * np.median(delivered[index]) - delivered[index]
    return replace(light_curve, flux=flux)


def previous_status(candidate: Candidate, verdict: VettingVerdict) -> str:
    """The verdict of the rules of 2026-12-24, to compare old and new rules on the same stars."""
    density = candidate.stellar_density_z
    density_ok = None if density is None or not math.isfinite(density) else abs(density) < 3.0
    old = replace(verdict, stellar_density=density_ok, above_phase_spread=None,
                  radius=True if verdict.radius is None else verdict.radius)
    return old.status


def _vetted_rows(result: AnalysisResult) -> list[dict[str, Any]]:
    """One row per reported candidate, vetted as ``detect`` vets it; repeats are dropped."""
    rows = []
    for index, candidate in enumerate(result.candidates):
        if duplicate_of(candidate, result.candidates[:index]) is not None:
            continue
        verdict = vet_candidate(candidate, candidate.companion_radius_rearth)
        rows.append({
            "period_days": candidate.period_days, "epoch_days": candidate.epoch_days,
            "duration_hours": candidate.duration_hours, "depth_ppm": candidate.depth_ppm,
            "snr": candidate.detection_snr, "red_noise_snr": candidate.red_noise_snr,
            "events": candidate.observed_event_count, "flags": list(candidate.flags),
            "odd_even_z": candidate.odd_even_depth_z, "secondary_snr": candidate.secondary_snr,
            "centroid_z": candidate.centroid_shift_z, "density_z": candidate.stellar_density_z,
            "radius_rearth": candidate.companion_radius_rearth,
            "phase_snr": phase_snr(candidate),
            "status": verdict.status, "failed": list(verdict.failed),
            "previous_status": previous_status(candidate, verdict),
        })
    return rows


def save_curve(bundle: Path, destination: Path) -> None:
    """Keep the two light curves that the vetting tests see, for designing rules offline."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with np.load(bundle / "arrays.npz") as arrays:
        np.savez_compressed(
            destination, time_days=arrays["time_days"],
            flux_raw=arrays["flux_raw"].astype(np.float32),
            flux_detrended=arrays["flux_detrended"].astype(np.float32))


def _analyse(light_curve: LightCurve, settings: AnalysisSettings,
             curve_path: Path | None = None) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory() as scratch:
        result, bundle = analyze_light_curve(light_curve, analysis_settings=settings,
                                             output_dir=Path(scratch) / "bundle")
        if curve_path is not None and result.candidates:
            save_curve(bundle, curve_path)
    return _vetted_rows(result)


def _run_item(payload: tuple[str, dict[str, Any], dict[str, Any] | None, dict[str, Any],
                             dict[str, Any], str | None]) -> dict[str, Any]:
    arm, host_dict, trial, config_dict, overrides, curves = payload
    config = CompletenessConfig(**config_dict)
    host = SubstrateHost(**host_dict)
    # Bootstrap intervals are not a vetting input; a few replicates keep the run short.
    settings = replace(config.analysis_settings, bootstrap_replicates=10, **overrides)
    key = f"{arm}:{trial['trial_id'] if trial else host.host_id}"
    curve_path = Path(curves) / f"{key.replace(':', '_')}.npz" if curves else None
    row: dict[str, Any] = {"key": key, "arm": arm, "host_id": host.host_id, "failure": None,
                           "host_has_own_signal": bool(host.own_candidates)}
    try:
        light_curve = read_tess_light_curve(Path(config.archive_root) / host.relative_path)
        if trial is None:
            row["candidates"] = _analyse(
                inverted_light_curve(light_curve, settings),
                replace(settings, reject_positive_outliers_sigma=None), curve_path)
            return row
        planet = PlanetInjection(trial["period_days"], trial["epoch_days"],
                                 trial["radius_rearth"], trial["impact_parameter"])
        star = Host(host.radius_rsun, host.density_gcc, config.limb_darkening)
        injected, _, geometry = inject_planet(light_curve, planet, star, host.exposure_days)
        candidates = _analyse(injected, settings, curve_path)
        rank, ratio = match_candidate(candidates, planet.period_days, planet.epoch_days,
                                      geometry.duration_hours, tolerance=config.period_tolerance,
                                      aliases=config.aliases)
        return row | {"candidates": candidates, "matched_rank": rank, "alias_ratio": ratio,
                      **{k: trial.get(k) for k in ("period_days", "radius_rearth",
                                                   "expected_snr", "expected_snr_red")}}
    except Exception as exc:  # recorded per item, never dropped
        return row | {"failure": f"{type(exc).__name__}: {exc}", "candidates": []}


def _fraction(k: int, n: int) -> dict[str, Any]:
    return {"count": k, "of": n, "fraction": k / n if n else None,
            "wilson95": list(wilson_interval(k, n, Z_95))}


def summarise_vetting(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-star false detections before and after vetting, and the fate of injected planets."""
    good = [r for r in rows if r["failure"] is None]
    null = [r for r in good if r["arm"] == "null"]

    def stars(level: float, group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        detected = [[c for c in r["candidates"] if (c["snr"] or 0.0) >= level] for r in group]
        detected = [c for c in detected if c]
        passed = sum(any(c["status"] == "candidate" for c in cs) for cs in detected)
        unvetted = sum(all(c["status"] != "candidate" for c in cs)
                       and any(c["status"] == "insufficient_vetting" for c in cs)
                       for cs in detected)
        return {"detected": _fraction(len(detected), len(group)),
                "pass_vetting": _fraction(passed, len(group)),
                "not_fully_vetted": unvetted,
                "all_rejected": len(detected) - passed - unvetted}

    def levels(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {f"{level:g}": stars(level, group) for level in SNR_LEVELS}

    failed: dict[str, int] = {}
    for r in null:
        for c in r["candidates"]:
            for name in c["failed"]:
                failed[name] = failed.get(name, 0) + 1

    signal = [r for r in good if r["arm"] == "signal"]
    matched = [(r, r["candidates"][r["matched_rank"]]) for r in signal
               if r["matched_rank"] is not None]
    lost: dict[str, int] = {}
    for _, c in matched:
        for name in c["failed"]:
            lost[name] = lost.get(name, 0) + 1
    edges = (0.0, 10.0, 20.0, 50.0, 1e9)
    by_snr = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        group = [c for _, c in matched if low <= (c["snr"] or 0.0) < high]
        by_snr.append({"snr": [low, high],
                       "kept": _fraction(sum(c["status"] == "candidate" for c in group),
                                         len(group))})
    return {
        "schema_version": SCHEMA_VERSION, "rows": len(rows), "failures": len(rows) - len(good),
        "null": {"stars": len(null), "all": levels(null),
                 "no_own_signal": levels([r for r in null if not r["host_has_own_signal"]]),
                 "own_signal": levels([r for r in null if r["host_has_own_signal"]]),
                 "failed_tests": failed},
        "signal": {
            "injections": len(signal), "refound": len(matched),
            "kept": _fraction(sum(c["status"] == "candidate" for _, c in matched), len(matched)),
            "not_fully_vetted": sum(c["status"] == "insufficient_vetting" for _, c in matched),
            "rejected": sum(c["status"] == "likely_false_positive" for _, c in matched),
            "failed_tests": lost, "by_detection_snr": by_snr},
    }


def sample_recovered(trials: Sequence[Mapping[str, Any]], count: int, seed: int
                     ) -> list[Mapping[str, Any]]:
    """Deterministic sample of recovered trials; membership depends only on (seed, trial id)."""
    recovered = [t for t in trials if t.get("recovered") and t.get("failure") is None]
    return sorted(recovered, key=lambda t: hashlib.sha256(
        f"vetting:{seed}:{t['trial_id']}".encode()).hexdigest())[:count]


def run_vetting_reliability(config_path: Path, run_dir: Path, output_dir: Path, *,
                            injections: int = 300, workers: int = 1, limit: int | None = None,
                            archive_root: Path | None = None,
                            overrides: Mapping[str, Any] | None = None,
                            save_curves: bool = False) -> dict[str, Any]:
    """Vet both arms on the hosts and trials of a finished completeness run (resumable).

    ``overrides`` replaces vetting settings of the analysis; the search settings stay those of
    the run. They are written to the summary, and a resumed run must use the same ones.
    """
    changed = dict(overrides or {})
    if set(changed) - VETTING_SETTINGS:
        raise ValueError(f"Not vetting settings: {sorted(set(changed) - VETTING_SETTINGS)}")
    config = load_config(config_path, archive_root=archive_root)
    substrate = json.loads((run_dir / "substrate.json").read_text(encoding="utf-8"))
    if substrate["config_sha256"] != config.identity():
        raise ValueError("The completeness run was made with a different configuration.")
    hosts = {h["host_id"]: h for h in substrate["hosts"]}
    trials = sample_recovered(_read_jsonl(sorted((run_dir / "trials").glob("*.jsonl"))),
                              injections, config.seed)
    config_dict = _config_dict(config)
    curves = str(output_dir / "curves") if save_curves else None
    items = [("null", host, None, config_dict, changed, curves) for host in substrate["hosts"]]
    items += [("signal", hosts[t["host_id"]], dict(t), config_dict, changed, curves)
              for t in trials]
    if limit is not None:
        items = items[:limit] + items[len(hosts):][:limit]
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "vetting_rows.jsonl"
    used = output_dir / "vetting_settings.json"
    if used.exists() and json.loads(used.read_text(encoding="utf-8")) != changed:
        raise ValueError(f"{output_dir} was started with different vetting settings.")
    used.write_text(json.dumps(changed, sort_keys=True), encoding="utf-8")
    done = {r["key"] for r in _read_jsonl([checkpoint])} if checkpoint.exists() else set()
    todo = [i for i in items if f"{i[0]}:{i[2]['trial_id'] if i[2] else i[1]['host_id']}"
            not in done]
    LOGGER.info("Vetting %d signals (%d already done)", len(todo), len(done))
    with ProcessPoolExecutor(max(1, workers)) as pool, checkpoint.open("a") as stream:
        for row in pool.map(_run_item, todo):
            stream.write(json.dumps(row, sort_keys=True, default=float) + "\n")
            stream.flush()
    rows = sorted(_read_jsonl([checkpoint]), key=lambda r: r["key"])
    summary = summarise_vetting(rows) | {
        "vetting_overrides": changed,
        "config_sha256": config.identity(), "manifest_sha256": substrate["manifest_sha256"]}
    (output_dir / "vetting_reliability.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    return summary
