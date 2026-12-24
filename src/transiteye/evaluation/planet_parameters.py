"""Fitted parameters of recovered known planets against their published values (Phase 4).

For a deterministic sample of planets that the blind search recovered, the tool's own chain runs
unchanged (search, characterisation, emcee) and each posterior is compared with the NASA Exoplanet
Archive's default parameter set. The *default* set of the ``ps`` table is used, not the composite
table: a composite row can mix papers, so its period, impact parameter and density need not
belong to one solution.

The pull of a parameter is ``(ours - published) / sqrt(sigma_ours^2 + sigma_published^2)``, each
sigma taken on the side facing the other value. For independent Gaussian errors the median |pull|
is 0.67. Two limits: published values derived from the same TESS data are correlated with ours,
which makes pulls smaller, and published errors that ignore systematics make them larger.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import tempfile
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np

from transiteye.characterization.mcmc import McmcSettings
from transiteye.domain.models import AnalysisSettings
from transiteye.evaluation.completeness import _read_jsonl, match_candidate
from transiteye.execution.detect import _mcmc_row, candidate_posterior, usable_posterior
from transiteye.execution.service import analyze_light_curve
from transiteye.io.fits import read_tess_light_curve
from transiteye.reporting.bundles import read_result_bundle

LOGGER = logging.getLogger(__name__)
ARCHIVE_TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
BTJD_OFFSET = 2457000.0
# Our posterior name -> archive column. The transit time is handled separately.
COLUMNS = {"period": "pl_orbper", "k": "pl_ratror", "b": "pl_imppar", "rho_star": "st_dens"}
GATED = ("period", "t0", "k", "b", "rho_star")
QUERY = ("select pl_name,pl_refname,pl_tsystemref,pl_ratrorlim,pl_impparlim," + ",".join(
    f"{c},{c}err1,{c}err2" for c in (*COLUMNS.values(), "pl_tranmid"))
    + " from ps where default_flag=1 and pl_ratrorerr1 is not null")


def load_archive(path: Path) -> dict[str, dict[str, str]]:
    """Archive rows by planet name; downloaded once to ``path`` and then frozen."""
    if not path.is_file():
        with urlopen(f"{ARCHIVE_TAP}?{urlencode({'query': QUERY, 'format': 'csv'})}",
                     timeout=180) as response:
            raw = response.read()
        if not raw.startswith(b"pl_name,"):
            raise ValueError("The NASA Exoplanet Archive did not return the requested table.")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        partial.write_bytes(raw)
        os.replace(partial, path)
    with path.open(encoding="utf-8", newline="") as stream:
        return {row["pl_name"]: row for row in csv.DictReader(stream)}


def published(row: Mapping[str, str], column: str) -> tuple[float, float, float] | None:
    """(value, lower sigma, upper sigma), or None unless both errors are given and positive."""
    if row.get(f"{column}lim") not in (None, "", "0"):
        return None  # an upper or lower limit, not a measurement
    try:
        value, up, down = (float(row[f"{column}{s}"]) for s in ("", "err1", "err2"))
    except (KeyError, ValueError):
        return None
    if not (math.isfinite(value) and up > 0 and down < 0):
        return None
    return value, -down, up


def pull(ours: Sequence[float], theirs: tuple[float, float, float]) -> float:
    """Difference in units of the combined error; ``ours`` holds the five stored percentiles."""
    median, value = ours[2], theirs[0]
    if median >= value:
        own, other = median - ours[1], theirs[2]
    else:
        own, other = ours[3] - median, theirs[1]
    return (median - value) / math.hypot(own, other)


def compare(posterior: Mapping[str, Sequence[float]], row: Mapping[str, str]) -> dict[str, float]:
    """Pulls of every parameter the archive measures.

    The published transit time is carried to ours with the published period, whose error grows
    with the number of cycles. Only times stated in BJD-TDB are compared: UTC differs by about
    69 s, and an unstated system cannot be corrected.
    """
    pulls = {}
    for name, column in COLUMNS.items():
        theirs = published(row, column)
        if theirs is not None:
            pulls[name] = pull(posterior[name], theirs)
    epoch, period = published(row, "pl_tranmid"), published(row, "pl_orbper")
    if epoch is not None and period is not None and row.get("pl_tsystemref") == "BJD-TDB":
        cycles = round((posterior["t0"][2] + BTJD_OFFSET - epoch[0]) / period[0])
        value = epoch[0] - BTJD_OFFSET + cycles * period[0]
        low, high = (math.hypot(epoch[i], cycles * period[i]) for i in (1, 2))
        # Beyond a quarter period of drift the cycle count itself is uncertain.
        if max(low, high) < 0.25 * period[0]:
            pulls["t0"] = pull(posterior["t0"], (value, low, high))
    return pulls


def select_planets(rows: Sequence[Mapping[str, Any]], archive: Mapping[str, Mapping[str, str]],
                   count: int, seed: int, exclude: Collection[str] = ()) -> list[dict[str, Any]]:
    """Deterministic sample of planets recovered at their own period with published Rp/R*.

    ``exclude`` names planets of an earlier comparison, so that a repeat after a change of the
    method is made on planets that did not prompt the change.
    """
    eligible = {r["record_id"]: dict(r) for r in rows
                if r.get("failure") is None and r.get("reason") == "recovered"
                and r["record_id"] in archive and r["record_id"] not in exclude
                and published(archive[r["record_id"]], "pl_ratror") is not None
                and published(archive[r["record_id"]], "pl_orbper") is not None}
    return sorted(eligible.values(), key=lambda r: hashlib.sha256(
        f"parameters:{seed}:{r['record_id']}".encode()).hexdigest())[:count]


def _fit(payload: tuple[dict[str, Any], str, dict[str, str], AnalysisSettings, McmcSettings]
         ) -> dict[str, Any]:
    planet, path, archive_row, settings, mcmc = payload
    row: dict[str, Any] = {"record_id": planet["record_id"], "product_id": planet["product_id"],
                           "reference": archive_row.get("pl_refname"), "failure": None}
    try:
        light_curve = read_tess_light_curve(Path(path))
        with tempfile.TemporaryDirectory() as scratch:
            result, bundle = analyze_light_curve(light_curve, analysis_settings=settings,
                                                 output_dir=Path(scratch) / "bundle")
            arrays = read_result_bundle(bundle)["arrays"]
        rank, _ = match_candidate(
            [{"period_days": c.period_days, "epoch_days": c.epoch_days,
              "duration_hours": c.duration_hours} for c in result.candidates],
            planet["period_days"], planet["epoch_days"], planet["duration_hours"], aliases=(1.0,))
        if rank is None:
            return row | {"failure": "not matched after characterisation"}
        candidate = result.candidates[rank]
        fit = _mcmc_row(candidate_posterior(arrays, candidate, result.fit_exposure_days
                                            or 2.0 / 1440.0, mcmc, None))
        return row | {"snr": candidate.detection_snr, "usable": usable_posterior(fit), "mcmc": fit,
                      "published": dict(archive_row),
                      "pulls": compare(fit["summary"], archive_row)}
    except Exception as exc:  # recorded per planet, never dropped
        return row | {"failure": f"{type(exc).__name__}: {exc}"}


def summarise_pulls(rows: Sequence[Mapping[str, Any]], limit: float = 1.0) -> dict[str, Any]:
    """Median |pull| per parameter over usable posteriors, and the Phase 4 (b) verdict."""
    fitted = [r for r in rows if r["failure"] is None]
    usable = [r for r in fitted if r["usable"]]
    parameters = {}
    for name in GATED:
        values = np.array([r["pulls"][name] for r in usable if name in r["pulls"]])
        parameters[name] = {
            "planets": int(values.size),
            "median_abs_pull": float(np.median(np.abs(values))) if values.size else None,
            "median_pull": float(np.median(values)) if values.size else None,
            "beyond_3_sigma": sorted(r["record_id"] for r in usable
                                     if abs(r["pulls"].get(name, 0.0)) > 3.0),
        }
    return {
        "planets": len(rows), "failures": len(rows) - len(fitted), "usable": len(usable),
        "unusable": sorted(r["record_id"] for r in fitted if not r["usable"]),
        "parameters": parameters, "limit": limit,
        "passes": all(p["median_abs_pull"] is not None and p["median_abs_pull"] < limit
                      for p in parameters.values()),
    }


def run_parameter_comparison(audit_rows: Path, manifest: Path, archive_root: Path,
                             archive_table: Path, output_dir: Path, *, count: int = 60,
                             seed: int = 20261223, workers: int = 1, max_steps: int = 60000,
                             exclude_rows: Path | None = None) -> dict[str, Any]:
    """Fit the sampled planets (resumable) and compare them with the archive."""
    archive = load_archive(archive_table)
    products = {p["product_id"]: p for p in json.loads(manifest.read_text())["products"]}
    exclude = ({r["record_id"] for r in _read_jsonl([exclude_rows])}
               if exclude_rows is not None else set())
    planets = select_planets(_read_jsonl([audit_rows]), archive, count, seed, exclude)
    settings = AnalysisSettings(3, 7.0, 5.0, "cpu", bootstrap_replicates=10)
    mcmc = McmcSettings(max_steps=max_steps, seed=seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "parameter_rows.jsonl"
    done = {r["record_id"] for r in _read_jsonl([checkpoint])} if checkpoint.exists() else set()
    payloads = [(p, str(archive_root / products[p["product_id"]]["relative_path"]),
                 dict(archive[p["record_id"]]), settings, mcmc)
                for p in planets if p["record_id"] not in done]
    with ProcessPoolExecutor(max(1, workers)) as pool, checkpoint.open("a") as stream:
        for row in pool.map(_fit, payloads):
            stream.write(json.dumps(row, sort_keys=True, default=float) + "\n")
            stream.flush()
            LOGGER.info("%s: %s", row["record_id"], row["failure"] or row["pulls"])
    chosen = {p["record_id"] for p in planets}
    rows = sorted((r for r in _read_jsonl([checkpoint]) if r["record_id"] in chosen),
                  key=lambda r: r["record_id"])
    summary = summarise_pulls(rows) | {
        "archive_sha256": hashlib.sha256(archive_table.read_bytes()).hexdigest(),
        "archive_query": QUERY, "seed": seed, "excluded": sorted(exclude), "mcmc_settings": asdict(mcmc)}
    (output_dir / "parameter_comparison.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    return summary
