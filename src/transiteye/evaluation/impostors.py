"""How many real impostors pass vetting, and how many known planets does it reject?

Inverted light curves stand for noise and variability. They cannot stand for an eclipse, which is a
real dip with the wrong cause. This module sends light curves of catalogued stars through the same
search and vetting as ``transiteye detect``, in three arms:

* ``binary`` - catalogued eclipsing binaries;
* ``rejected`` - TESS objects of interest that follow-up rejected. They passed the mission's own
  vetting first, so they are the hardest impostors available;
* ``planet`` - known planets that the audit's blind search found, which vetting should keep.

The catalogue is used only to score what the blind search returned. For the impostor arms a
candidate belongs to the catalogued signal when its period is a small-integer ratio of the
catalogued one; its epoch is not compared, because a search may lock on the secondary eclipse. For
planets the audit's rule applies (period and epoch).

Every star belongs to the ``design`` or the ``confirm`` half. Rules may be chosen on the first only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from transiteye.domain.models import AnalysisSettings
from transiteye.evaluation.completeness import _read_jsonl, match_candidate
from transiteye.evaluation.vetting_reliability import _fraction, _vetted_rows, save_curve
from transiteye.execution.service import analyze_light_curve
from transiteye.io.fits import read_tess_light_curve

LOGGER = logging.getLogger(__name__)
SCHEMA_VERSION = "transiteye_impostors.v1"
ARMS = ("binary", "rejected", "planet")
HALVES = ("design", "confirm")
PERIOD_RATIOS = (1.0, 0.5, 2.0, 1.0 / 3.0, 3.0, 2.0 / 3.0, 1.5)
STATUSES = ("candidate", "insufficient_vetting", "likely_false_positive")
# The search settings of `detect`. Bootstrap intervals are not a vetting input.
SETTINGS = AnalysisSettings(3, 7.0, 5.0, "cpu", bootstrap_replicates=10)


def half_of(source: str, seed: str = "impostors-v1") -> str:
    """The half a star belongs to; it depends on nothing but the star's name."""
    return HALVES[hashlib.sha256(f"{seed}:{source}".encode()).digest()[0] % 2]


def match_period(candidates: Sequence[Mapping[str, Any]], period_days: float,
                 tolerance: float = 0.01) -> tuple[int | None, float | None]:
    """First candidate whose period is a small-integer ratio of ``period_days``."""
    for index, candidate in enumerate(candidates):
        for ratio in PERIOD_RATIOS:
            if abs(candidate["period_days"] / (ratio * period_days) - 1.0) <= tolerance:
                return index, ratio
    return None, None


def analyse_star(star: Mapping[str, Any], curves: str | None) -> dict[str, Any]:
    """Search and vet one light curve; failures are recorded, never dropped."""
    row: dict[str, Any] = {k: star.get(k) for k in (
        "star_id", "arm", "half", "period_days", "epoch_days", "duration_hours", "disposition")}
    row |= {"failure": None, "candidates": [], "matched_rank": None, "period_ratio": None}
    try:
        path = Path(star["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != star["sha256"]:
            raise ValueError("sha256 mismatch")
        light_curve = read_tess_light_curve(path)
        with tempfile.TemporaryDirectory() as scratch:
            result, bundle = analyze_light_curve(light_curve, analysis_settings=SETTINGS,
                                                 output_dir=Path(scratch) / "bundle")
            if curves is not None and result.candidates:
                save_curve(bundle, Path(curves) / f"{star['arm']}_{star['star_id']}.npz")
        candidates = _vetted_rows(result)
        if star["arm"] == "planet":
            rank, ratio = match_candidate(candidates, star["period_days"], star["epoch_days"],
                                          star["duration_hours"])
        else:
            rank, ratio = match_period(candidates, star["period_days"])
        return row | {"candidates": candidates, "matched_rank": rank, "period_ratio": ratio}
    except Exception as exc:
        return row | {"failure": f"{type(exc).__name__}: {exc}"}


def summarise(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per arm: how many catalogued signals were found, and the verdict on each."""
    summary: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "stars": len(rows),
                               "failures": sum(r["failure"] is not None for r in rows)}
    groups = {arm: [r for r in rows if r["arm"] == arm] for arm in ARMS}
    groups |= {f"rejected_{d}": [r for r in groups["rejected"] if r["disposition"] == d]
               for d in ("FP", "FA")}
    for name, group in groups.items():
        good = [r for r in group if r["failure"] is None]
        matched = [r["candidates"][r["matched_rank"]] for r in good
                   if r["matched_rank"] is not None]
        failed: dict[str, int] = {}
        for candidate in matched:
            for test in candidate["failed"]:
                failed[test] = failed.get(test, 0) + 1
        summary[name] = {
            "stars": len(good), "found": _fraction(len(matched), len(good)),
            **{status: _fraction(sum(c["status"] == status for c in matched), len(matched))
               for status in STATUSES},
            "failed_tests": failed,
            "stars_with_any_passing_signal": _fraction(
                sum(any(c["status"] == "candidate" for c in r["candidates"]) for r in good),
                len(good)),
        }
    return summary


def run_impostors(manifest_path: Path, output_dir: Path, *, half: str = "design",
                  workers: int = 1, limit: int | None = None, save_curves: bool = False
                  ) -> dict[str, Any]:
    """Vet every star of one half (resumable through a JSONL checkpoint)."""
    if half not in HALVES:
        raise ValueError(f"half must be one of {HALVES}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stars = [s for s in manifest["stars"] if s["half"] == half]
    if limit is not None:
        stars = [s for arm in ARMS for s in [s for s in stars if s["arm"] == arm][:limit]]
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / f"{half}_rows.jsonl"
    done = ({(r["arm"], r["star_id"]) for r in _read_jsonl([checkpoint])}
            if checkpoint.exists() else set())
    todo = [s for s in stars if (s["arm"], s["star_id"]) not in done]
    LOGGER.info("Vetting %d stars (%d already done)", len(todo), len(done))
    curves = str(output_dir / "curves") if save_curves else None
    with ProcessPoolExecutor(max(1, workers)) as pool, checkpoint.open("a") as stream:
        for row in pool.map(analyse_star, todo, [curves] * len(todo)):
            stream.write(json.dumps(row, sort_keys=True, default=float) + "\n")
            stream.flush()
    rows = sorted(_read_jsonl([checkpoint]), key=lambda r: (r["arm"], r["star_id"]))
    summary = summarise(rows) | {
        "half": half, "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest()}
    (output_dir / f"{half}_summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    return summary
