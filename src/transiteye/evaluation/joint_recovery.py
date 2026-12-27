"""Joint search against the search of the same sectors one by one, on known planets and nulls.

A star of arm ``planet`` keeps its light curves; one of arm ``inverted`` has them turned upside
down, so every signal is false. A planet counts as found when a signal has its period, or a small
ratio of it, within 1%. Both searches are judged by the same rule on the same sectors.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from transiteye.detection.search import JointStage, blind_search
from transiteye.domain.models import AnalysisSettings, LightCurve
from transiteye.evaluation.null_calibration import make_null
from transiteye.execution.detect import joint_inputs
from transiteye.io.fits import read_tess_light_curve, stitch_light_curves
from transiteye.preprocessing.representation import PreparedLightCurve, prepare_light_curve

TOLERANCE = 0.01
RATIOS = (1.0, 0.5, 2.0, 1 / 3, 3.0, 2 / 3, 1.5)
SETTINGS = AnalysisSettings(max_candidates=3, snr_threshold=6.0, screen_snr_threshold=5.0,
                            device="cpu")


def matches(period: float, truth: float, ratios: Sequence[float] = RATIOS) -> bool:
    return any(abs(period / (ratio * truth) - 1.0) <= TOLERANCE for ratio in ratios)


def search_star(star: Mapping[str, Any], settings: AnalysisSettings = SETTINGS,
                workers: int = 1) -> dict[str, Any]:
    """Both searches at a low threshold, so that thresholds can be compared afterwards."""
    row: dict[str, Any] = {"star_id": star["star_id"], "arm": star["arm"],
                           "planets": list(star.get("planets", ())), "failure": None}
    try:
        used, _ = joint_inputs([read_tess_light_curve(Path(p)) for p in star["paths"]])
        if len(used) < 2:
            raise ValueError("fewer than two usable sectors")
        null = star["arm"] == "inverted"
        began = time.perf_counter()
        row["single"] = []
        for curve in used:
            found = blind_search(_prepared(curve, settings, null), settings).detection.candidates
            row["single"] += [{"sector": curve.provenance.sector, "period_days": c.period_days,
                               "snr": c.detection_snr, "events": c.observed_event_count,
                               "duration_hours": c.duration_hours} for c in found]
        row["single_seconds"] = time.perf_counter() - began
        began = time.perf_counter()
        whole = stitch_light_curves(used)
        stage = JointStage(whole.metadata["sector_start_days"],
                           [c.provenance.sector if c.provenance.sector is not None else i for i, c in enumerate(used)],
                           workers=workers)
        stage.settings = replace(stage.settings, snr_threshold=settings.snr_threshold)
        stage.blind(_prepared(whole, settings, null), settings, "cpu")
        assert stage.result is not None
        row["joint"] = [{"period_days": s.period_days, "snr": s.snr_without_strongest, "events": s.events,
                         "full_snr": s.snr, "epoch_days": s.epoch_days,
                         "duration_hours": 24.0 * s.duration_days, "depth_ppm": 1e6 * s.depth,
                         "sectors": list(s.sectors), "allowed_periods": list(s.allowed_periods)}
                        for s in stage.result.signals]
        row["lone_dips"] = len(stage.result.lone_events)
        row["joint_seconds"] = time.perf_counter() - began
        row["sectors"] = [c.provenance.sector for c in used]
        row["baseline_days"] = float(np.ptp(whole.time_days[np.isfinite(whole.time_days)]))
    except Exception as exc:  # recorded, never hidden
        row["failure"] = f"{type(exc).__name__}: {exc}"
    return row


def _prepared(curve: LightCurve, settings: AnalysisSettings, null: bool) -> PreparedLightCurve:
    prepared = prepare_light_curve(
        curve, quality_mask=settings.quality_mask, gap_threshold_hours=settings.gap_threshold_hours,
        reject_positive_outliers_sigma=settings.reject_positive_outliers_sigma)
    return make_null(prepared, "inverted", np.random.default_rng(0)) if null else prepared


def summarise(rows: Sequence[Mapping[str, Any]], joint_threshold: float,
              single_threshold: float = 7.0) -> dict[str, Any]:
    """Planets found and stars with a false alarm, for one pair of thresholds."""
    good = [r for r in rows if r["failure"] is None]
    planets = [(r, p["period_days"]) for r in good if r["arm"] == "planet" for p in r["planets"]]
    nulls = [r for r in good if r["arm"] == "inverted"]

    def found(row: Mapping[str, Any], kind: str, threshold: float, truth: float) -> bool:
        return any(c["snr"] >= threshold and matches(c["period_days"], truth) for c in row[kind])

    one = [found(r, "single", single_threshold, p) for r, p in planets]
    all_ = [found(r, "joint", joint_threshold, p) for r, p in planets]
    listed = [any(c["snr"] >= joint_threshold and any(matches(q, p, (1.0,))
                                                     for q in c["allowed_periods"])
                  for c in r["joint"]) for r, p in planets]
    return {
        "planets": len(planets), "found_single": sum(one), "found_joint": sum(all_),
        "only_single": sum(a and not b for a, b in zip(one, all_, strict=True)),
        "only_joint": sum(b and not a for a, b in zip(one, all_, strict=True)),
        "true_period_listed": sum(listed), "null_stars": len(nulls),
        "null_stars_with_alarm_single": sum(any(c["snr"] >= single_threshold for c in r["single"])
                                            for r in nulls),
        "null_stars_with_alarm_joint": sum(any(c["snr"] >= joint_threshold for c in r["joint"])
                                           for r in nulls),
        "failures": len(rows) - len(good),
    }


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
