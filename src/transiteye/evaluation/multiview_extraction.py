"""Extract multi-view candidate representations for the frozen event-matched development cohort.

The single-window CNN cohort (``labeled_candidate_sequence_training``) recorded, for every
matched source group, which product's blind BLS candidate matched a catalogue event, but not
the candidate's epoch. This module reproduces that candidate exactly (same preprocessing, same
search, same matching gates, same tie-break), checks that the reproduced period equals the
recorded one, and then builds the multi-view representation twice:

* ``single``: from the matched sector alone, the information the single-window CNN had;
* ``multi``: from every sector of the same TIC in the group, each detrended independently and
  aligned independently at the detected period (sectors years apart cannot be phase-connected),
  then stacked.

The frozen blind search capped the box duration at 1.8 hours (a quarter of its 0.3-day minimum
period), so the candidate's duration is re-measured here as the box-equivalent duration that
maximises the SNR at the detected period.

Catalogue ephemerides are used only by the matching gates, as before; they never enter a view.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from transiteye.classification import multiview
from transiteye.classification.multiview import (
    SCALAR_NAMES,
    VIEW_SHAPES,
    FoldedSeries,
    align_sector,
    build_candidate_views,
    measure_box_duration,
)
from transiteye.detection.peaks import find_candidates
from transiteye.evaluation.labeled_candidate_sequence_training import (
    PARTITIONS,
    _candidate_matches_event,
)
from transiteye.evaluation.labeled_sequence_cohort import sha256_file
from transiteye.io.fits import read_tess_light_curve
from transiteye.preprocessing.detrend import two_pass_detrend
from transiteye.preprocessing.representation import prepare_light_curve

LOGGER = logging.getLogger(__name__)
SCHEMA_VERSION = "multiview_candidate_views_v1"
PERIOD_REPRODUCTION_TOLERANCE = 1e-6
MIN_SECTOR_SNR = 7.0
MAX_DEPTH_RATIO = 3.0


def _detrended_series(product: dict[str, Any]) -> tuple[Any, Any, FoldedSeries]:
    path = Path(product["relative_path"])
    if sha256_file(path) != product["expected_sha256"]:
        raise ValueError("product SHA-256 mismatch")
    light_curve = read_tess_light_curve(path)
    if str(light_curve.provenance.target_id) != str(product["target_id"]):
        raise ValueError("FITS TIC does not match frozen product record")
    if int(light_curve.provenance.sector or -1) != int(product["sector"]):
        raise ValueError("FITS sector does not match frozen product record")
    prepared = prepare_light_curve(light_curve)
    detrended = two_pass_detrend(prepared, baseline_window_days=0.75, device="cpu")
    series = FoldedSeries(
        prepared.time_days,
        detrended.detrended_flux,
        prepared.centroid_column,
        prepared.centroid_row,
    )
    return light_curve, detrended, series


def _reproduce_candidate(product: dict[str, Any], label: str, detrended: Any) -> Any:
    """Re-run the frozen blind search and matching on the matched product."""
    detection = find_candidates(
        detrended,
        max_candidates=3,
        snr_threshold=6.0,
        device="cpu",
        min_period=0.3,
        max_period=None,
        min_duration_hours=0.5,
        max_duration_hours=12.0,
        num_durations=15,
        frequency_factor=5.0,
    )
    usable = [
        item for item in detection.candidates
        if item.observed_event_count is not None and item.observed_event_count >= 2
    ]
    matching = [
        (candidate, event)
        for candidate in usable
        for event in product["event_refs"]
        if _candidate_matches_event(candidate, event, label)
    ]
    if not matching:
        return None
    candidate, _ = max(matching, key=lambda pair: float(pair[0].detection_snr or 0.0))
    return candidate


def extract_group_views(task: dict[str, Any]) -> dict[str, Any]:
    """Build single-sector and multi-sector views for one matched source group."""
    result: dict[str, Any] = {
        "source_group_id": task["source_group_id"],
        "label": task["label"],
        "split": task["split"],
        "status": "error",
    }
    matched = task["matched_product"]
    light_curve, detrended, matched_series = _detrended_series(matched)
    candidate = _reproduce_candidate(matched, task["label"], detrended)
    if candidate is None:
        result["status"] = "candidate_not_reproduced"
        return result
    recorded = float(task["recorded_period_days"])
    if abs(float(candidate.period_days) / recorded - 1.0) > PERIOD_REPRODUCTION_TOLERANCE:
        result["status"] = "candidate_period_mismatch"
        result["reproduced_period_days"] = float(candidate.period_days)
        return result
    period = float(candidate.period_days)
    snr = float(candidate.detection_snr or 0.0)
    stellar = {key: light_curve.metadata.get(key) for key in ("radius", "teff", "logg")}
    box = measure_box_duration(matched_series.time_days, matched_series.flux, period, float(candidate.epoch_days))
    if box is None or box.depth <= 0 or box.snr <= 0:
        result["status"] = "duration_not_measured"
        return result
    epoch, duration = box.epoch_days, box.duration_days

    single = build_candidate_views(
        matched_series, period_days=period, epoch_days=epoch, duration_hours=duration * 24.0,
        detection_snr=snr, stellar=stellar,
    )
    aligned = [(matched_series, 0.0)]
    sectors = [{"sector": int(matched["sector"]), "status": "detection_sector", "snr": box.snr,
                "depth_ratio": 1.0}]
    for product in task["other_products"]:
        record: dict[str, Any] = {"sector": int(product["sector"]), "product_id": product["product_id"]}
        try:
            _, _, series = _detrended_series(product)
            event = align_sector(series.time_days, series.flux, period, duration)
        except Exception as exc:  # one bad sector must not lose the source
            record.update(status="error", error=f"{type(exc).__name__}: {exc}")
            sectors.append(record)
            continue
        if event is None:
            record["status"] = "no_event"
        else:
            ratio = event.depth / box.depth
            record.update(snr=event.snr, depth_ratio=ratio)
            if event.snr >= MIN_SECTOR_SNR and 1.0 / MAX_DEPTH_RATIO <= ratio <= MAX_DEPTH_RATIO:
                record["status"] = "aligned"
                aligned.append((series, (event.epoch_days - epoch + 0.5 * period) % period - 0.5 * period))
            else:
                record["status"] = "rejected"
        sectors.append(record)
    stacked, parity_mask = _stack(aligned)
    multi = build_candidate_views(
        stacked, period_days=period, epoch_days=epoch, duration_hours=duration * 24.0,
        detection_snr=snr, stellar=stellar, parity_mask=parity_mask,
    )
    result.update({
        "status": "extracted",
        "product_id": matched["product_id"],
        "sectors": sectors,
        "sectors_used": len(aligned),
        "candidate_period_days": period,
        "candidate_epoch_days": float(candidate.epoch_days),
        "candidate_duration_hours": float(candidate.duration_hours),
        "candidate_detection_snr": snr,
        "box_epoch_days": epoch,
        "box_duration_hours": duration * 24.0,
        "box_depth": box.depth,
        "box_snr": box.snr,
        "single": {"views": {k: v.tolist() for k, v in single.views.items()}, "scalars": single.scalars.tolist()},
        "multi": {"views": {k: v.tolist() for k, v in multi.views.items()}, "scalars": multi.scalars.tolist()},
        "single_metadata": dict(single.metadata),
        "multi_metadata": dict(multi.metadata),
    })
    return result


def _stack(aligned: list[tuple[FoldedSeries, float]]) -> tuple[FoldedSeries, np.ndarray]:
    """Shift each sector so one ephemeris folds all of them; mark the detection sector's cadences.

    Centroids are median-subtracted per sector (the pixel frame changes between sectors) and
    kept only if every stacked sector has them.
    """
    keep_centroid = all(s.centroid_column is not None and s.centroid_row is not None for s, _ in aligned)

    def centred(values: np.ndarray) -> np.ndarray:
        finite = np.isfinite(values)
        return values - (float(np.median(values[finite])) if finite.any() else 0.0)

    time = np.concatenate([s.time_days - shift for s, shift in aligned])
    flux = np.concatenate([s.flux for s, _ in aligned])
    parity = np.concatenate([np.full(s.time_days.size, i == 0) for i, (s, _) in enumerate(aligned)])
    column = np.concatenate([centred(s.centroid_column) for s, _ in aligned]) if keep_centroid else None  # type: ignore[arg-type]
    row = np.concatenate([centred(s.centroid_row) for s, _ in aligned]) if keep_centroid else None  # type: ignore[arg-type]
    return FoldedSeries(time, flux, column, row), parity


def _safe_extract(task: dict[str, Any]) -> dict[str, Any]:
    try:
        return extract_group_views(task)
    except Exception as exc:
        return {
            "source_group_id": task["source_group_id"],
            "label": task["label"],
            "split": task["split"],
            "status": "extraction_failure",
            "error": f"{type(exc).__name__}: {exc}",
        }


def build_tasks(manifest: dict[str, Any], matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair each matched development group with its matched product and its other same-TIC sectors."""
    by_id = {row["product_id"]: row for row in manifest["products"]}
    by_group: dict[str, list[dict[str, Any]]] = {}
    for row in manifest["products"]:
        by_group.setdefault(row["source_group_id"], []).append(row)
    tasks = []
    for match in sorted(matches, key=lambda row: row["source_group_id"]):
        if match["status"] != "matched":
            continue
        if match["split"] not in PARTITIONS:
            raise ValueError(f"Matched group outside the development partitions: {match['source_group_id']}")
        product = by_id[match["product_id"]]
        if product["source_group_id"] != match["source_group_id"] or product["split"] != match["split"]:
            raise ValueError(f"Matched product does not belong to its group: {match['product_id']}")
        others = sorted(
            (row for row in by_group[match["source_group_id"]]
             if row["product_id"] != product["product_id"] and str(row["target_id"]) == str(product["target_id"])),
            key=lambda row: row["product_id"],
        )
        if any(row["split"] != product["split"] for row in others):
            raise ValueError(f"Group spans partitions: {match['source_group_id']}")
        tasks.append({
            "source_group_id": match["source_group_id"],
            "label": match["label"],
            "split": match["split"],
            "matched_product": product,
            "other_products": others,
            "recorded_period_days": float(match["candidate"]["candidate_period_days"]),
        })
    return tasks


def extraction_identity() -> str:
    source = "".join(inspect.getsource(module) for module in (multiview,)) + inspect.getsource(extract_group_views)
    source += inspect.getsource(_reproduce_candidate) + inspect.getsource(_detrended_series)
    return hashlib.sha256(source.encode()).hexdigest()


def extract_multiview_cache(
    manifest_path: Path,
    matches: list[dict[str, Any]],
    checkpoint_dir: Path,
    output_path: Path,
    *,
    workers: int = 4,
    limit: int | None = None,
) -> dict[str, Any]:
    """Resumably extract every matched group, then write one compressed array cache."""
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    tasks = build_tasks(manifest, matches)
    if limit is not None:
        tasks = tasks[:limit]
    identity = hashlib.sha256(
        (hashlib.sha256(manifest_bytes).hexdigest() + extraction_identity() + SCHEMA_VERSION).encode()
    ).hexdigest()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}
    pending = []
    for task in tasks:
        path = checkpoint_dir / f"{hashlib.sha256(task['source_group_id'].encode()).hexdigest()[:24]}.json"
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if payload.get("identity") == identity:
                    results[task["source_group_id"]] = payload["result"]
                    continue
            except (OSError, json.JSONDecodeError):
                pass
        pending.append((task, path))
    LOGGER.info("Multi-view extraction: %d pending, %d cached (identity %s)", len(pending), len(results), identity[:12])
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = {pool.submit(_safe_extract, task): (task, path) for task, path in pending}
        for done, future in enumerate(as_completed(futures), start=1):
            task, path = futures[future]
            result = future.result()
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps({"identity": identity, "result": result}) + "\n", encoding="utf-8")
            temporary.replace(path)
            results[task["source_group_id"]] = result
            if done == 1 or done % 25 == 0 or done == len(pending):
                LOGGER.info("Multi-view extraction %d/%d", done, len(pending))

    ordered = [results[task["source_group_id"]] for task in tasks]
    extracted = [row for row in ordered if row["status"] == "extracted"]
    arrays: dict[str, Any] = {
        "source_group_id": np.array([row["source_group_id"] for row in extracted]),
        "label": np.array([row["label"] for row in extracted]),
        "split": np.array([row["split"] for row in extracted]),
        "sector_count": np.array([row["sectors_used"] for row in extracted], dtype=np.int16),
        "box_duration_hours": np.array([row["box_duration_hours"] for row in extracted]),
        "scalar_names": np.array(SCALAR_NAMES),
    }
    for mode in ("single", "multi"):
        for name, shape in VIEW_SHAPES.items():
            arrays[f"{mode}_{name}"] = np.array(
                [row[mode]["views"][name] for row in extracted], dtype=np.float32
            ).reshape(len(extracted), *shape)
        arrays[f"{mode}_scalars"] = np.array([row[mode]["scalars"] for row in extracted], dtype=np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **arrays)
    statuses: dict[str, int] = {}
    for row in ordered:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    sector_counts = arrays["sector_count"]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "identity": identity,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "groups": len(tasks),
        "statuses": statuses,
        "extracted_by_split_and_label": {
            f"{split}/{label}": int(np.sum((arrays["split"] == split) & (arrays["label"] == label)))
            for split in PARTITIONS for label in ("transit_like", "eclipse_like")
        },
        "median_sectors": float(np.median(sector_counts)) if sector_counts.size else math.nan,
        "sector_alignment": {
            status: sum(1 for row in extracted for sector in row["sectors"] if sector["status"] == status)
            for status in ("detection_sector", "aligned", "rejected", "no_event", "error")
        },
        "failures": [
            {key: row.get(key) for key in ("source_group_id", "status", "error", "reproduced_period_days")}
            for row in ordered if row["status"] != "extracted"
        ],
        "cache_sha256": sha256_file(output_path),
    }
    output_path.with_suffix(".json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
