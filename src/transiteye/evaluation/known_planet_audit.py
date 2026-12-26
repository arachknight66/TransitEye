"""Known-planet audit: every catalogued planet is recovered by the blind search or its miss has a
measured reason (completeness plan, Phase 3).

Catalogue ephemerides are used only to *score* the blind search, never as its input. For each
planet in a light curve the audit measures, on the same prepared flux the search used:

* how many of its transits fall in valid cadences (at least half covered);
* its true depth, from a detrend with that planet's transits masked from the trend
  (``characterisation_pass`` with ``known_events``), and its expected matched-filter SNR;
* its depth in the search view (pass-1 detrend, the flux the blind search sees).

The first applicable rung of a fixed ladder explains a miss:

1. ``period_outside_search_range`` - outside [bls_min_period, searched maximum];
2. ``fewer_than_two_transits`` - fewer than two covered transits;
3. ``expected_snr_below_threshold`` - true-depth SNR below the detection threshold;
4. ``removed_by_detrending`` - search-view depth below half the true depth;
5. ``found_at_gap_alias`` - a candidate sits on the planet's transits at 3/2 or 2/3 of its
   period. With few covered transits and the others in data gaps both periods fit almost
   equally. The planet still counts as missed: 3/2 is not an accepted alias ratio;
6. ``period_found_epoch_mismatch`` - the period (or an alias) is reported but not at the
   catalogue epoch, which points to ephemeris drift since the catalogue epoch;
7. ``outranked_by_other_signals`` - every candidate slot is taken by other signals;
8. ``unexplained``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from transiteye.detection.search import blind_search, characterisation_pass
from transiteye.domain.models import AnalysisSettings
from transiteye.evaluation.completeness import (
    DEFAULT_ALIASES,
    _candidate_rows,
    _read_jsonl,
    match_candidate,
)
from transiteye.evaluation.physical_injection import R_EARTH_CM, R_SUN_CM, transit_epochs_in_data
from transiteye.io.fits import read_tess_light_curve
from transiteye.preprocessing.representation import prepare_light_curve

LADDER = (
    "period_outside_search_range",
    "fewer_than_two_transits",
    "expected_snr_below_threshold",
    "removed_by_detrending",
    "found_at_gap_alias",
    "period_found_epoch_mismatch",
    "outranked_by_other_signals",
    "unexplained",
)
GAP_ALIASES = (1.5, 2.0 / 3.0)


def _robust_sigma(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(1.4826 * np.median(np.abs(values - np.median(values)))) if values.size else 0.0


def _in_transit(time: np.ndarray, period: float, epoch: float, duration_hours: float,
                fraction: float = 1.0) -> np.ndarray:
    phase = (time - epoch + 0.5 * period) % period - 0.5 * period
    return np.abs(phase) <= 0.5 * fraction * duration_hours / 24.0


def _box_depth(time: np.ndarray, flux: np.ndarray, period: float, epoch: float,
               duration_hours: float) -> tuple[float, int]:
    """Mean depth in the central half of the transit relative to the local out-of-transit level."""
    inner = _in_transit(time, period, epoch, duration_hours, 0.5)
    outer = ~_in_transit(time, period, epoch, duration_hours, 1.5) & _in_transit(
        time, period, epoch, duration_hours, 4.0)
    if np.count_nonzero(inner) < 3 or np.count_nonzero(outer) < 3:
        return float("nan"), int(np.count_nonzero(inner))
    return (float(np.median(flux[outer]) - np.mean(flux[inner])),
            int(np.count_nonzero(_in_transit(time, period, epoch, duration_hours))))


def _at_gap_alias(row: Mapping[str, Any]) -> bool:
    # The two ephemerides share only every second or third transit, and the reported epoch may be
    # one they do not share (it can fall in the gap), so its next events are tried as well.
    shifted = [candidate | {"epoch_days": candidate["epoch_days"] + n * candidate["period_days"]}
               for candidate in row.get("candidates", ()) for n in range(3)]
    rank, _ = match_candidate(shifted, row["period_days"], row.get("epoch_days", 0.0),
                              row.get("duration_hours", 0.0), aliases=GAP_ALIASES)
    return rank is not None


def classify_miss(row: Mapping[str, Any], settings: AnalysisSettings,
                  searched_max_period: float) -> str:
    """First applicable rung of the ladder for a planet the search did not recover."""
    period = row["period_days"]
    if period < settings.bls_min_period_days or period > searched_max_period:
        return "period_outside_search_range"
    if row["transits_in_data"] < 2:
        return "fewer_than_two_transits"
    if not (row["expected_snr"] >= settings.snr_threshold):
        return "expected_snr_below_threshold"
    if row["true_depth_ppm"] > 0 and not (
            row["search_depth_ppm"] >= 0.5 * row["true_depth_ppm"]):
        return "removed_by_detrending"
    if _at_gap_alias(row):
        return "found_at_gap_alias"
    if row["period_only_match"]:
        return "period_found_epoch_mismatch"
    if row["candidate_count"] >= settings.max_candidates:
        return "outranked_by_other_signals"
    return "unexplained"


def audit_product(record: Mapping[str, Any], archive_root: str,
                  settings: AnalysisSettings) -> list[dict[str, Any]]:
    """Run the blind search on one product and score every catalogued planet in it."""
    path = Path(archive_root) / record["relative_path"]
    base = {"source_group_id": record["source_group_id"], "product_id": record["product_id"],
            "sector": record.get("sector")}
    refs = [r for r in record.get("event_refs", []) if r.get("period_days")]
    try:
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["expected_sha256"]:
            return [base | {"record_id": r["record_id"], "failure": "sha256 mismatch"}
                    for r in refs]
        light_curve = read_tess_light_curve(path)
        prepared = prepare_light_curve(
            light_curve, quality_mask=settings.quality_mask,
            gap_threshold_hours=settings.gap_threshold_hours,
            reject_positive_outliers_sigma=settings.reject_positive_outliers_sigma,
        )
        search = blind_search(prepared, settings, device="cpu")
    except Exception as exc:  # recorded per planet, never dropped
        return [base | {"record_id": r["record_id"], "failure": f"{type(exc).__name__}: {exc}"}
                for r in refs]
    time = prepared.time_days
    baseline = float(time[-1] - time[0])
    searched_max = settings.bls_max_period_days or max(settings.bls_min_period_days + 0.1,
                                                       0.5 * baseline)
    candidates = list(_candidate_rows(search.detection))
    sigma = _robust_sigma(np.asarray(search.pass1.detrended_flux) - 1.0)
    try:
        radius_rsun = float(light_curve.metadata.get("radius", "nan"))
    except (TypeError, ValueError):
        radius_rsun = float("nan")
    rows = []
    for ref in refs:
        period = float(ref["period_days"])
        epoch = float(ref["epoch_days_bjd_minus_2457000"])
        duration = float(ref.get("duration_hours") or 0.0)
        row = base | {"record_id": ref["record_id"], "catalog": ref.get("catalog"),
                      "period_days": period, "epoch_days": epoch, "duration_hours": duration,
                      "failure": None, "candidates": candidates,
                      "candidate_count": len(candidates)}
        if duration <= 0:
            rows.append(row | {"failure": "catalogue duration missing"})
            continue
        masked, _ = characterisation_pass(prepared, search.detection, settings,
                                          known_events=((epoch, period, duration),))
        true_depth, n_in = _box_depth(time, np.asarray(masked.detrended_flux), period, epoch,
                                      duration)
        search_depth, _ = _box_depth(time, np.asarray(search.pass1.detrended_flux), period,
                                     epoch, duration)
        expected = true_depth * math.sqrt(max(n_in, 0)) / sigma if sigma > 0 else 0.0
        rank, ratio = match_candidate(candidates, period, epoch, duration,
                                      aliases=DEFAULT_ALIASES)
        period_only = rank is None and any(
            any(abs(c["period_days"] / (a * period) - 1.0) <= 0.01 for a in DEFAULT_ALIASES)
            for c in candidates)
        radius_rearth = (radius_rsun * R_SUN_CM / R_EARTH_CM * math.sqrt(true_depth)
                         if true_depth > 0 and math.isfinite(radius_rsun) else None)
        row.update({
            "transits_in_data": transit_epochs_in_data(time, period, epoch, duration),
            "true_depth_ppm": true_depth * 1e6, "search_depth_ppm": search_depth * 1e6,
            "in_transit_cadences": n_in, "noise_ppm": sigma * 1e6, "expected_snr": expected,
            "recovered": rank is not None, "alias_ratio": ratio, "matched_rank": rank,
            "period_only_match": period_only, "radius_rearth_from_depth": radius_rearth,
            "searched_max_period": searched_max,
        })
        row["reason"] = ("recovered" if rank is not None and ratio == 1.0 else
                         "recovered_at_alias" if rank is not None else
                         classify_miss(row, settings, searched_max))
        rows.append(row)
    return rows


def rescore_rows(rows: Sequence[Mapping[str, Any]], settings: AnalysisSettings
                 ) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Re-match saved audit rows with the current matcher, without searching again.

    A row that stays unmatched keeps its ladder reason (the ladder inputs do not depend on the
    matcher). A row that was recovered but no longer matches is classified again; rows written
    before ``searched_max_period`` was recorded skip the period-range rung, and such flips are
    counted so they can be inspected.
    """
    out: list[dict[str, Any]] = []
    changes: dict[str, int] = {}
    for row in rows:
        new = dict(row)
        if row.get("failure") is None and "reason" in row:
            rank, ratio = match_candidate(row["candidates"], row["period_days"],
                                          row["epoch_days"], row["duration_hours"],
                                          aliases=DEFAULT_ALIASES)
            new.update({"recovered": rank is not None, "alias_ratio": ratio,
                        "matched_rank": rank})
            if rank is not None:
                new["reason"] = "recovered" if ratio == 1.0 else "recovered_at_alias"
            elif row["reason"] in ("recovered", "recovered_at_alias"):
                new["reason"] = classify_miss(
                    new, settings, float(row.get("searched_max_period", math.inf)))
            elif (row["reason"] in LADDER[LADDER.index("found_at_gap_alias"):]
                  and _at_gap_alias(new)):
                new["reason"] = "found_at_gap_alias"
            if new["reason"] != row["reason"]:
                key = f"{row['reason']} -> {new['reason']}"
                changes[key] = changes.get(key, 0) + 1
        out.append(new)
    return out, changes


def map_lookup(completeness: Mapping[str, Any]) -> Callable[[Mapping[str, Any]], float | None]:
    """Map recovery fraction of the cell holding a planet's catalogue period and its radius
    (from its measured depth and the TIC stellar radius); None outside the grid."""
    cells = completeness["cells"]

    def probability(row: Mapping[str, Any]) -> float | None:
        radius = row.get("radius_rearth_from_depth")
        if radius is None:
            return None
        for cell in cells:
            (p_lo, p_hi), (r_lo, r_hi) = cell["period_days"], cell["radius_rearth"]
            if p_lo <= row["period_days"] < p_hi and r_lo <= radius < r_hi:
                return cell["fraction"]
        return None

    return probability


def snr_lookup(completeness: Mapping[str, Any]) -> Callable[[Mapping[str, Any]], float | None]:
    """Map recovery fraction at a planet's expected SNR, for planets the search could cover."""
    curve = completeness["recovery_vs_expected_snr"]

    def probability(row: Mapping[str, Any]) -> float | None:
        if (row["transits_in_data"] < 2
                or row["period_days"] > row.get("searched_max_period", math.inf)):
            return None
        for bin_ in curve:
            low, high = bin_["expected_snr"]
            if low <= row["expected_snr"] < high:
                return bin_["fraction"]
        return None

    return probability


def noise_matched_calibration(
    rows: Sequence[Mapping[str, Any]], hosts: Sequence[Mapping[str, Any]],
    trials: Sequence[Mapping[str, Any]], grid: Sequence[Mapping[str, Any]], *, max_ratio: float = 1.5, min_trials: int = 10,
) -> dict[str, Any]:
    """Map calibration that compares each planet only with map hosts as noisy as its own.

    At fixed period and radius the transit signal depends on the host through ``R*^2 sigma``
    (depth is ``(Rp / R*)^2``, noise is ``sigma`` per cadence). Each planet's probability is the
    recovery fraction of the counted trials in its (period, radius) cell whose host has that
    product within a factor ``max_ratio``; planets with fewer than ``min_trials`` such trials are
    left out and counted. The standard deviation includes the finite number of trials, whose
    errors are shared between planets.
    """
    scale = {h["host_id"]: h["radius_rsun"] ** 2 * h["noise_ppm"] for h in hosts}
    counted = [t for t in trials if t.get("failure") is None and not t.get("excluded")]
    cells: dict[tuple[int, int], list[Mapping[str, Any]]] = {}
    for t in counted:
        cells.setdefault((t["period_bin"], t["radius_bin"]), []).append(t)
    expected = variance = 0.0
    observed = used = unmatched = 0
    weight: dict[str, float] = {}
    probability: dict[str, list[float]] = {}
    planet_scale, plain = [], 0.0
    for row in rows:
        radius = row.get("radius_rearth_from_depth")
        if row.get("failure") is not None or radius is None:
            continue
        cell = next(((c["period_bin"], c["radius_bin"]) for c in grid
                     if c["period_days"][0] <= row["period_days"] < c["period_days"][1]
                     and c["radius_rearth"][0] <= radius < c["radius_rearth"][1]), None)
        if cell not in cells:
            continue
        radius_rsun = radius * R_EARTH_CM / R_SUN_CM / math.sqrt(row["true_depth_ppm"] * 1e-6)
        own = radius_rsun ** 2 * row["noise_ppm"]
        near = [t for t in cells[cell]
                if own > 0 and abs(math.log(scale[t["host_id"]] / own)) <= math.log(max_ratio)]
        if len(near) < min_trials:
            unmatched += 1
            continue
        p = sum(bool(t["recovered"]) for t in near) / len(near)
        used += 1
        observed += bool(row["recovered"])
        expected += p
        variance += p * (1 - p)
        plain += (sum(bool(t["recovered"]) for t in cells[cell]) / len(cells[cell]))
        planet_scale.append(own)
        for t in near:
            weight[t["trial_id"]] = weight.get(t["trial_id"], 0.0) + 1.0 / len(near)
            probability.setdefault(t["trial_id"], []).append(p)
    variance += sum(w * w * np.mean(probability[key]) * (1 - np.mean(probability[key]))
                    for key, w in weight.items())
    return {
        "planets_matched": used, "planets_without_similar_hosts": unmatched,
        "expected_recovered": expected, "expected_sd": math.sqrt(variance),
        "observed_recovered": observed,
        "z": (observed - expected) / math.sqrt(variance) if variance > 0 else None,
        "expected_without_noise_matching": plain,
        "median_host_scale_map": float(np.median([scale[t["host_id"]] for t in counted])),
        "median_host_scale_planets": float(np.median(planet_scale)) if planet_scale else None,
        "max_ratio": max_ratio, "min_trials": min_trials,
    }


def rescore_audit(output_dir: Path, settings: AnalysisSettings,
                  completeness: Mapping[str, Any] | None = None,
                  map_run: Path | None = None) -> dict[str, Any]:
    """Re-score ``audit_rows.jsonl`` into ``audit_rows_rescored.jsonl`` and a new summary.

    With a completeness map the summary adds two calibration checks: ``map_calibration`` at each
    planet's (period, radius), which is the pre-declared one and assumes the audit's hosts are as
    noisy as the map's, and ``snr_calibration`` at its expected SNR, which does not. With the map's run directory it adds ``noise_matched_calibration``.
    """
    rows = [json.loads(line) for line in
            (output_dir / "audit_rows.jsonl").read_text().splitlines() if line.strip()]
    rescored, changes = rescore_rows(rows, settings)
    with (output_dir / "audit_rows_rescored.jsonl").open("w") as stream:
        for row in rescored:
            stream.write(json.dumps(row, sort_keys=True, default=float) + "\n")
    previous = json.loads((output_dir / "audit_summary.json").read_text())
    summary = summarise_audit(
        rescored, map_lookup(completeness) if completeness is not None else None)
    if completeness is not None:
        summary["snr_calibration"] = summarise_audit(
            rescored, snr_lookup(completeness))["map_calibration"]
        if map_run is not None:
            substrate = json.loads((map_run / "substrate.json").read_text())
            trials = _read_jsonl(sorted((map_run / "trials").glob("*.jsonl")))
            summary["noise_matched_calibration"] = noise_matched_calibration(
                rescored, substrate["hosts"], trials, completeness["cells"])
        summary["completeness_config_sha256"] = completeness.get("config_sha256")
    summary |= {
        "manifest_sha256": previous.get("manifest_sha256"),
        "products": previous.get("products"), "rescored_from": "audit_rows.jsonl",
        "reason_changes": changes,
    }
    (output_dir / "audit_summary_rescored.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True))
    return summary


def select_products(manifest: Mapping[str, Any], split: str = "train") -> list[dict[str, Any]]:
    """One product per confirmed-planet source (lowest sector), train partition by default."""
    best: dict[str, dict[str, Any]] = {}
    for product in manifest.get("products", []):
        if product.get("split") != split or product.get("label") != "transit_like":
            continue
        if not any(r.get("catalog", "").startswith("NASA Exoplanet Archive")
                   for r in product.get("event_refs", [])):
            continue
        key = product["source_group_id"]
        current = best.get(key)
        rank = (product.get("sector") or 0, product["product_id"])
        if current is None or rank < (current.get("sector") or 0, current["product_id"]):
            best[key] = product
    return [best[key] for key in sorted(best)]


def summarise_audit(rows: Sequence[Mapping[str, Any]],
                    map_probability: Any | None = None) -> dict[str, Any]:
    """Reason counts and, when a completeness lookup is given, the map calibration check."""
    scored = [r for r in rows if r.get("failure") is None]
    counts = {reason: sum(r["reason"] == reason for r in scored)
              for reason in ("recovered", "recovered_at_alias", *LADDER)}
    summary: dict[str, Any] = {
        "planets": len(rows), "scored": len(scored),
        "failures": len(rows) - len(scored), "reasons": counts,
        "recovered": counts["recovered"] + counts["recovered_at_alias"],
    }
    if map_probability is not None:
        probabilities = [p for p in (map_probability(r) for r in scored) if p is not None]
        covered = [r for r in scored if map_probability(r) is not None]
        mean = float(np.sum(probabilities))
        variance = float(np.sum([p * (1 - p) for p in probabilities]))
        observed = sum(bool(r["recovered"]) for r in covered)
        summary["map_calibration"] = {
            "planets_in_map": len(covered), "expected_recovered": mean,
            "expected_sd": math.sqrt(variance), "observed_recovered": observed,
            "z": (observed - mean) / math.sqrt(variance) if variance > 0 else None,
        }
    return summary


def run_audit(manifest_path: Path, archive_root: Path, output_dir: Path,
              settings: AnalysisSettings, *, workers: int = 1,
              limit: int | None = None, splits: Sequence[str] = ("train",)) -> dict[str, Any]:
    """Audit every selected product (resumable through a JSONL checkpoint)."""
    manifest = json.loads(manifest_path.read_text())
    products = [p for split in splits for p in select_products(manifest, split)]
    if limit is not None:
        products = products[:limit]
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "audit_rows.jsonl"
    done = set()
    if checkpoint.exists():
        for line in checkpoint.read_text().splitlines():
            try:
                done.add(json.loads(line)["product_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    todo = [p for p in products if p["product_id"] not in done]
    with ProcessPoolExecutor(max(1, workers)) as pool, checkpoint.open("a") as stream:
        for rows in pool.map(audit_product, todo, [str(archive_root)] * len(todo),
                             [settings] * len(todo)):
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True, default=float) + "\n")
            stream.flush()
    rows = [json.loads(line) for line in checkpoint.read_text().splitlines() if line.strip()]
    summary = summarise_audit(rows) | {
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "products": len(products),
    }
    (output_dir / "audit_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    return summary
