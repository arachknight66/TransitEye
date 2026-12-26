"""Test the per-star recovery probability (PLAN.md, "Read a silence").

    curve      measure f(S) from a completeness run's trials
    injections compare predictions with the injected planets of another run (period and radius only)
    predict    write predictions for catalogued planets BEFORE their light curves are searched
    score      compare saved predictions with the rows of `transiteye audit-known-planets`

`predict` never reads a search result, and `score` never changes a prediction.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from transiteye.domain.models import AnalysisSettings
from transiteye.evaluation.completeness import _read_jsonl
from transiteye.evaluation.known_planet_audit import select_products
from transiteye.evaluation.sensitivity import (
    describe_star,
    expected_snr,
    fit_recovery_curve,
    load_recovery_curve,
    predicted_count,
)
from transiteye.execution.detect import completeness_at
from transiteye.io.fits import read_tess_light_curve

SETTINGS = AnalysisSettings(max_candidates=3, snr_threshold=7.0, screen_snr_threshold=5.0,
                            device="cpu")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    print(path, _sha256(path))


def _star_rows(job: tuple[str, str | None, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """S over (b, t0) for every (period, radius) asked of one light curve."""
    path, expected, planets = job
    try:
        if expected is not None and _sha256(Path(path)) != expected:
            raise ValueError("sha256 mismatch")
        star = describe_star(read_tess_light_curve(Path(path)), SETTINGS)
    except Exception as exc:  # recorded per planet, never dropped
        return [p | {"failure": f"{type(exc).__name__}: {exc}"} for p in planets]
    rows = []
    for planet in planets:
        if not planet.get("radius_rearth"):
            rows.append(planet | {"failure": "no catalogue radius"})
            continue
        snr = expected_snr(star, planet["period_days"], planet["radius_rearth"])
        rows.append(planet | {
            "failure": None if snr is not None else "outside the injected range",
            "noise_scale": star.noise_scale, "radius_rsun": star.radius_rsun,
            "snr": None if snr is None else [float(f"{v:.6g}") for v in snr.ravel()]})
    return rows


def _run(jobs: list[Any], workers: int) -> list[dict[str, Any]]:
    with ProcessPoolExecutor(workers) as pool:
        return [row for rows in pool.map(_star_rows, jobs, chunksize=4) for row in rows]


def compare(rows: list[dict[str, Any]], curve: Any) -> dict[str, Any]:
    """Found against predicted: all planets, thirds of host noise, and wider diagnostics."""
    def group(chosen: list[dict[str, Any]]) -> dict[str, Any]:
        mean, sd = predicted_count([np.asarray(r["snr"]) for r in chosen], curve)
        found = sum(bool(r["recovered"]) for r in chosen)
        return {"planets": len(chosen), "found": found, "predicted": round(mean, 2),
                "sd": round(sd, 2), "z": round((found - mean) / sd, 2) if sd > 0 else None,
                "inside_95": bool(abs(found - mean) <= 1.959964 * sd)}

    usable = [r for r in rows if r["failure"] is None]
    edges = np.quantile([r["noise_scale"] for r in usable], [1 / 3, 2 / 3])
    thirds = [[r for r in usable if int(np.searchsorted(edges, r["noise_scale"])) == k]
              for k in range(3)]
    p = [float(np.mean(curve(np.asarray(r["snr"])))) for r in usable]
    bands = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.7), (0.7, 0.9), (0.9, 1.01)]
    return {"all": group(usable), "quietest_third": group(thirds[0]),
            "middle_third": group(thirds[1]), "noisiest_third": group(thirds[2]),
            "by_prediction": {f"{lo}-{hi}": group(
                [r for r, v in zip(usable, p, strict=True) if lo <= v < hi]) for lo, hi in bands},
            "left_out": sorted({r["failure"].split(":")[0] for r in rows if r["failure"]}),
            "left_out_count": sum(bool(r["failure"]) for r in rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("curve")
    one.add_argument("--run", type=Path, required=True)
    two = sub.add_parser("injections")
    two.add_argument("--run", type=Path, required=True)
    two.add_argument("--archive-root", type=Path, required=True)
    three = sub.add_parser("predict")
    three.add_argument("--manifest", type=Path, required=True)
    three.add_argument("--archive-root", type=Path, required=True)
    three.add_argument("--splits", nargs="+", required=True)
    three.add_argument("--catalogue", type=Path, required=True,
                       help="CSV with pl_name and pl_rade (NASA Exoplanet Archive pscomppars)")
    four = sub.add_parser("score")
    four.add_argument("--predictions", type=Path, required=True)
    four.add_argument("--rows", type=Path, required=True)
    for p in (one, two, three, four):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--workers", type=int, default=4)
    four.add_argument("--completeness", type=Path, required=True,
                      help="map summary, for the average-star prediction on the same planets")
    for p in (two, four):
        p.add_argument("--curve", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "curve":
        curve = fit_recovery_curve(_read_jsonl(sorted((args.run / "trials").glob("*.jsonl"))))
        summary = json.loads((args.run / "completeness.json").read_text(encoding="utf-8"))
        rounded = {k: [float(f"{v:.6g}") for v in values] for k, values in asdict(curve).items()}
        _write(args.out, rounded | {"trials": list(curve.trials),
                                    "config_sha256": summary["config_sha256"],
                                    "completeness_sha256": _sha256(args.run / "completeness.json")})
    elif args.command == "injections":
        hosts = json.loads((args.run / "substrate.json").read_text(encoding="utf-8"))["hosts"]
        jobs = []
        for host in hosts:
            trials = _read_jsonl([args.run / "trials" / f"{host['host_id']}.jsonl"])
            jobs.append((str(args.archive_root / host["relative_path"]), host["sha256"], [
                {k: t[k] for k in ("trial_id", "period_days", "radius_rearth", "recovered")}
                for t in trials if t["failure"] is None and not t.get("excluded")]))
        rows = _run(jobs, args.workers)
        _write(args.out, compare(rows, load_recovery_curve(args.curve)))
    elif args.command == "predict":
        with args.catalogue.open(encoding="utf-8", newline="") as stream:
            radii = {r["pl_name"]: float(r["pl_rade"]) for r in csv.DictReader(stream)
                     if r.get("pl_rade") and math.isfinite(float(r["pl_rade"]))}
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        jobs = [(str(args.archive_root / p["relative_path"]), p["expected_sha256"], [
            {"record_id": r["record_id"], "product_id": p["product_id"],
             "period_days": float(r["period_days"]), "radius_rearth": radii.get(r["record_id"])}
            for r in p.get("event_refs", []) if r.get("period_days")])
            for split in args.splits for p in select_products(manifest, split)]
        _write(args.out, {"rows": _run(jobs, args.workers), "splits": args.splits,
                          "catalogue_sha256": _sha256(args.catalogue),
                          "manifest_sha256": _sha256(args.manifest)})
    else:
        saved = json.loads(args.predictions.read_text(encoding="utf-8"))
        found = {(r["product_id"], r["record_id"]): r for r in _read_jsonl([args.rows])}
        rows = []
        for row in saved["rows"]:
            result = found.get((row["product_id"], row["record_id"]))
            if row["failure"] is None and (result is None or result["failure"] is not None):
                row = row | {"failure": "not searched"}
            rows.append(row | {"recovered": bool(result and result.get("recovered"))})
        # For comparison only: what the map's average over stars predicts for the same planets.
        summary = json.loads(args.completeness.read_text(encoding="utf-8"))
        cells = [(r, completeness_at(summary, r["period_days"], r["radius_rearth"])["fraction"])
                 for r in rows if r["failure"] is None]
        inside = [(r, p) for r, p in cells if p is not None]
        average = {"planets": len(inside), "found": sum(r["recovered"] for r, _ in inside),
                   "predicted": round(sum(p for _, p in inside), 2),
                   "sd": round(math.sqrt(sum(p * (1 - p) for _, p in inside)), 2)}
        _write(args.out, compare(rows, load_recovery_curve(args.curve)) | {
            "average_star_map": average,
            "predictions_sha256": _sha256(args.predictions), "rows_sha256": _sha256(args.rows),
            "curve_sha256": _sha256(args.curve)})


if __name__ == "__main__":
    main()
