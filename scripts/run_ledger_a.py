"""Ledger A on real TESS hosts: depth transfer function of the detrender under default settings.

Hosts are given as a JSON list of {product_id, relative_path, expected_sha256, source_group_id}
records (the deterministic sample is chosen by the caller and recorded with the result). Every
FITS file is SHA-256 verified before use. Hosts are split into quiet and active halves by the
robust scatter of their 0.75-day biweight trend, so the gate is checked where it is hardest.

Usage:
    uv run python scripts/run_ledger_a.py --hosts hosts.json --root <archive root> --out result.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from transiteye import __version__
from transiteye.domain.models import AnalysisSettings
from transiteye.evaluation.transfer_function import (
    Injection,
    measure_injection,
    summarise_retention,
)
from transiteye.io.fits import read_tess_light_curve
from transiteye.preprocessing.detrend import detrend_biweight
from transiteye.preprocessing.representation import prepare_light_curve

LOGGER = logging.getLogger("ledger_a")
SETTINGS = AnalysisSettings(max_candidates=1, snr_threshold=7.0, screen_snr_threshold=5.0,
                            device="cpu")
PERIODS = (3.0, 8.0, 15.0)
DURATIONS = (1.0, 2.0, 4.0, 8.0, 13.0)
DEPTH_PPM = 1000.0
EPOCH_OFFSETS = (0.37, 0.71)


def _grid() -> tuple[Injection, ...]:
    return tuple(
        Injection(p, t, DEPTH_PPM, epoch_offset_fraction=e)
        for p in PERIODS for t in DURATIONS for e in EPOCH_OFFSETS if t / 24.0 < 0.25 * p
    )


def _host(record: dict, root: Path) -> dict:
    path = root / record["relative_path"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != record["expected_sha256"]:
        return {"host": record["source_group_id"], "failure": "sha256 mismatch", "rows": []}
    light_curve = read_tess_light_curve(path)
    prepared = prepare_light_curve(
        light_curve, quality_mask=SETTINGS.quality_mask,
        gap_threshold_hours=SETTINGS.gap_threshold_hours,
        reject_positive_outliers_sigma=SETTINGS.reject_positive_outliers_sigma,
    )
    _, trend = detrend_biweight(prepared.time_days, prepared.flux_normalized,
                                segment_slices=prepared.segment_slices,
                                window_days=SETTINGS.baseline_window_days, device="cpu",
                                estimator=SETTINGS.detrend_estimator)
    deviation = trend - np.median(trend)
    activity = float(1.4826 * np.median(np.abs(deviation - np.median(deviation))))
    rows = [asdict(measure_injection(record["source_group_id"], prepared, injection, SETTINGS,
                                     search=False)) for injection in _grid()]
    return {"host": record["source_group_id"], "product_id": record["product_id"],
            "sha256": digest, "activity_ppm": activity * 1e6, "failure": None, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hosts", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    records = json.loads(args.hosts.read_text())
    with ProcessPoolExecutor(args.workers) as pool:
        hosts = list(pool.map(_host, records, [args.root] * len(records)))
    good = [h for h in hosts if h["failure"] is None]
    median_activity = float(np.median([h["activity_ppm"] for h in good]))
    from transiteye.evaluation.transfer_function import TransferRow

    def summary(subset: list[dict]) -> dict:
        rows = [TransferRow(**row) for h in subset for row in h["rows"]]
        return {str(k): v for k, v in summarise_retention(rows).items()}

    quiet = [h for h in good if h["activity_ppm"] <= median_activity]
    active = [h for h in good if h["activity_ppm"] > median_activity]
    result = {
        "schema": "ledger_a_real_hosts.v1",
        "code_version": __version__,
        "settings": {"detrend_estimator": SETTINGS.detrend_estimator,
                     "baseline_window_days": SETTINGS.baseline_window_days,
                     "bls_duration_policy": SETTINGS.bls_duration_policy},
        "grid": {"periods_days": PERIODS, "durations_hours": DURATIONS, "depth_ppm": DEPTH_PPM,
                 "epoch_offsets": EPOCH_OFFSETS},
        "hosts": [{k: h.get(k) for k in ("host", "product_id", "sha256", "activity_ppm",
                                        "failure")} for h in hosts],
        "median_activity_ppm": median_activity,
        "all": summary(good), "quiet": summary(quiet), "active": summary(active),
        "gate_passes": all(v["passes_gate"] for v in summarise_retention(
            [TransferRow(**row) for h in good for row in h["rows"]]).values()),
        "rows": [row | {"activity_ppm": h["activity_ppm"]} for h in good for row in h["rows"]],
    }
    args.out.write_text(json.dumps(result, indent=1, default=float))
    LOGGER.info("gate passes: %s", result["gate_passes"])


if __name__ == "__main__":
    main()
