"""Joint search against the search of the same sectors one by one, on known planets and nulls.

A star of arm ``planet`` keeps its light curves; one of arm ``inverted`` has them turned upside
down, so every signal is false. Both searches then run through the vetting of ``detect``, on the
same sectors. A planet counts as found when a signal has its period, or a small ratio of it, within
1%. The joint search runs at a low threshold, so that thresholds can be compared afterwards.

Every star belongs to the ``design`` or the ``confirm`` half. Settings may be chosen on the first
only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binom

from transiteye.detection.combine import JOINT_FLOOR, combined_signals
from transiteye.detection.multisector import JointSearchSettings
from transiteye.detection.search import JointStage
from transiteye.domain.models import AnalysisSettings, LightCurve
from transiteye.evaluation.vetting_reliability import _vetted_rows, inverted_light_curve
from transiteye.execution.detect import joint_inputs
from transiteye.execution.service import analyze_light_curve
from transiteye.io.fits import read_tess_light_curve, stitch_light_curves

LOGGER = logging.getLogger(__name__)
SCHEMA_VERSION = "transiteye_joint_recovery.v1"
ARMS = ("planet", "inverted")
HALVES = ("design", "confirm")
TOLERANCE = 0.01
RATIOS = (1.0, 0.5, 2.0, 1 / 3, 3.0, 2 / 3, 1.5)
# The search settings of `detect`. Bootstrap intervals are not a vetting input.
SETTINGS = AnalysisSettings(3, 7.0, 5.0, "cpu", bootstrap_replicates=1)
JOINT_THRESHOLDS = (6.0, 6.5, 7.0, 7.5, 8.0, 9.0, 10.0)


def matches(period: float, truth: float, ratios: Sequence[float] = RATIOS) -> bool:
    return any(abs(period / (ratio * truth) - 1.0) <= TOLERANCE for ratio in ratios)


def _vetted(curve: LightCurve, settings: AnalysisSettings, stage: JointStage | None = None
            ) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory() as scratch:
        result, _ = analyze_light_curve(curve, analysis_settings=settings, search_stage=stage,
                                        output_dir=Path(scratch) / "bundle")
    return _vetted_rows(result)


def search_star(star: Mapping[str, Any], settings: AnalysisSettings = SETTINGS) -> dict[str, Any]:
    """Search and vet one star both ways; failures are recorded, never dropped."""
    row: dict[str, Any] = {"star_id": star["star_id"], "arm": star["arm"],
                           "planets": list(star.get("planets", ())), "failure": None}
    try:
        for file in star["files"]:
            if hashlib.sha256(Path(file["path"]).read_bytes()).hexdigest() != file["sha256"]:
                raise ValueError("sha256 mismatch")
        used, _ = joint_inputs([read_tess_light_curve(Path(f["path"])) for f in star["files"]])
        if len(used) < 2:
            raise ValueError("fewer than two usable sectors")
        if star["arm"] == "inverted":
            used = [inverted_light_curve(c, settings) for c in used]
            settings = replace(settings, reject_positive_outliers_sigma=None)
        row["sectors"] = [c.provenance.sector for c in used]

        began = time.perf_counter()
        row["single"] = [c | {"sector": curve.provenance.sector}
                         for curve in used for c in _vetted(curve, settings)]
        row["single_seconds"] = time.perf_counter() - began

        began = time.perf_counter()
        whole = stitch_light_curves(used)
        stage = JointStage(whole.metadata["sector_start_days"],
                           [s if s is not None else i for i, s in enumerate(row["sectors"])],
                           JointSearchSettings(snr_threshold=JOINT_FLOOR), workers=1)
        candidates = _vetted(whole, settings, stage)
        assert stage.result is not None
        row["joint"] = []
        for candidate in candidates:
            signal = min(stage.result.signals,
                         key=lambda s: abs(s.period_days / candidate["period_days"] - 1.0))
            row["joint"].append(candidate | {
                "full_snr": signal.snr, "snr": signal.snr_without_strongest,
                "sectors": list(signal.sectors), "allowed_periods": list(signal.allowed_periods)})
        row["lone_dips"] = len(stage.result.lone_events)
        row["joint_seconds"] = time.perf_counter() - began
        row["baseline_days"] = float(np.ptp(whole.time_days[np.isfinite(whole.time_days)]))
    except Exception as exc:
        row["failure"] = f"{type(exc).__name__}: {exc}"
    return row


def summarise(rows: Sequence[Mapping[str, Any]], joint_threshold: float,
              single_threshold: float = 7.0, passing_only: bool = False) -> dict[str, Any]:
    """Planets found and stars with a false alarm, for one pair of thresholds.

    With ``passing_only`` a signal counts only when vetting calls it a candidate.
    """
    def counted(candidate: Mapping[str, Any], threshold: float) -> bool:
        return candidate["snr"] >= threshold and (
            not passing_only or candidate["status"] == "candidate")

    good = [r for r in rows if r["failure"] is None]
    planets = [(r, p["period_days"]) for r in good if r["arm"] == "planet" for p in r["planets"]]
    nulls = [r for r in good if r["arm"] == "inverted"]

    def found(row: Mapping[str, Any], kind: str, threshold: float, truth: float) -> bool:
        return any(counted(c, threshold) and matches(c["period_days"], truth) for c in row[kind])

    one = [found(r, "single", single_threshold, p) for r, p in planets]
    all_ = [found(r, "joint", joint_threshold, p) for r, p in planets]
    listed = [any(counted(c, joint_threshold)
                  and any(matches(q, p, (1.0,)) for q in c["allowed_periods"])
                  for c in r["joint"]) for r, p in planets]
    return {
        "planets": len(planets), "found_single": sum(one), "found_joint": sum(all_),
        "only_single": sum(a and not b for a, b in zip(one, all_, strict=True)),
        "only_joint": sum(b and not a for a, b in zip(one, all_, strict=True)),
        "true_period_listed": sum(listed), "null_stars": len(nulls),
        "null_stars_with_alarm_single": sum(any(counted(c, single_threshold) for c in r["single"])
                                            for r in nulls),
        "null_stars_with_alarm_joint": sum(any(counted(c, joint_threshold) for c in r["joint"])
                                           for r in nulls),
        "failures": len(rows) - len(good),
    }


def summarise_combined(rows: Sequence[Mapping[str, Any]], single_threshold: float = 7.0
                       ) -> dict[str, Any]:
    """The combined verdict against single sectors alone, after vetting, on the same stars."""
    good = [r for r in rows if r["failure"] is None]
    planets = [(r, p["period_days"]) for r in good if r["arm"] == "planet" for p in r["planets"]]
    nulls = [r for r in good if r["arm"] == "inverted"]

    def alone(row: Mapping[str, Any]) -> list[Mapping[str, Any]]:
        return [c for c in row["single"]
                if c["status"] == "candidate" and c["snr"] >= single_threshold]

    def both(row: Mapping[str, Any]) -> list[dict[str, Any]]:
        return combined_signals(row["single"], row["joint"])

    one = [any(matches(c["period_days"], p) for c in alone(r)) for r, p in planets]
    two = [any(matches(c["period_days"], p) for c in both(r)) for r, p in planets]
    listed = [found and any(matches(q, p, (1.0,)) for c in both(r)
                            for q in c.get("allowed_periods", (c["period_days"],)))
              for (r, p), found in zip(planets, two, strict=True)]
    gained = sum(b and not a for a, b in zip(one, two, strict=True))
    lost = sum(a and not b for a, b in zip(one, two, strict=True))
    return {
        "planets": len(planets), "found_single": sum(one), "found_combined": sum(two),
        "only_combined": gained, "only_single": lost,
        # Chance of at least this many gains if neither were better (exact paired test).
        "p_one_sided": float(binom.sf(gained - 1, gained + lost, 0.5)) if gained + lost else 1.0,
        "true_period_listed": sum(listed), "null_stars": len(nulls),
        "null_stars_with_alarm_single": sum(bool(alone(r)) for r in nulls),
        "null_stars_with_alarm_combined": sum(bool(both(r)) for r in nulls),
        "failures": len(rows) - len(good),
    }


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def run_joint_recovery(manifest_path: Path, output_dir: Path, *, half: str = "design",
                       workers: int = 1, limit: int | None = None) -> dict[str, Any]:
    """Search every star of one half both ways (resumable through a JSONL checkpoint)."""
    if half not in HALVES:
        raise ValueError(f"half must be one of {HALVES}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    arms = [[s for s in manifest["stars"] if s["half"] == half and s["arm"] == arm][:limit]
            for arm in ARMS]
    # The arms take turns, so that an unfinished run holds stars of both.
    stars = [arm[i] for i in range(max(map(len, arms))) for arm in arms if i < len(arm)]
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / f"{half}_rows.jsonl"
    done = {(r["arm"], r["star_id"]) for r in read_rows(checkpoint)}
    todo = [s for s in stars if (s["arm"], s["star_id"]) not in done]
    LOGGER.info("Searching %d stars (%d already done)", len(todo), len(done))
    with ProcessPoolExecutor(max(1, workers)) as pool, checkpoint.open(
            "a", encoding="utf-8") as stream:
        for future in as_completed([pool.submit(search_star, star) for star in todo]):
            stream.write(json.dumps(future.result(), sort_keys=True, default=float) + "\n")
            stream.flush()
    rows = read_rows(checkpoint)
    summary = {
        "schema_version": SCHEMA_VERSION, "half": half, "stars": len(rows),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "combined": summarise_combined(rows, SETTINGS.snr_threshold),
        **{name: {f"{t:g}": summarise(rows, t, SETTINGS.snr_threshold, passing_only=only)
                  for t in JOINT_THRESHOLDS}
           for name, only in (("before_vetting", False), ("after_vetting", True))}}
    (output_dir / f"{half}_summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    return summary
