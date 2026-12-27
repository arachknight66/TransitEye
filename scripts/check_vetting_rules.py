"""Try the present vetting rules on the saved design curves, without a new search (PLAN, Phase 3).

``measure-vetting`` and ``measure-impostors`` with ``--save-curves`` keep the detrended curve and
the measurements of every candidate. The rules of 2026-12-24 had not recorded the spread of box
depths over the other phases, so it is measured again here with the vetting's own search.

    uv run python scripts/check_vetting_rules.py --design .transiteye-workspace/impostors_v1/design \
        --null .transiteye-workspace/impostors_v1/null_v2 .transiteye-workspace/impostors_v1/null_v3
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from transiteye.diagnostics.eclipse import search_secondary
from transiteye.execution.detect import DENSITY_Z_MINIMUM, PHASE_SNR_MINIMUM


def _candidates(args: argparse.Namespace) -> Iterator[tuple[str, str, Path, dict]]:
    for folder in args.null:
        for line in (folder / "vetting_rows.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["arm"] == "null":
                for candidate in row["candidates"]:
                    yield ("inverted", row["host_id"],
                           folder / "curves" / f"null_{row['host_id']}.npz", candidate)
    for line in (args.design / "design_rows.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["half"] != "design":
            raise SystemExit("Rules may be tried on design stars only.")
        if row["matched_rank"] is not None:
            yield (row["arm"], row["star_id"],
                   args.design / "curves" / f"{row['arm']}_{row['star_id']}.npz",
                   row["candidates"][row["matched_rank"]])


def phase_snr(curve: Path, candidate: dict) -> float | None:
    with np.load(curve) as arrays:
        time = arrays["time_days"].astype(float)
        flux = arrays["flux_detrended"].astype(float)
    good = np.isfinite(time) & np.isfinite(flux)
    result = search_secondary(time[good], flux[good], candidate["period_days"],
                              candidate["epoch_days"], candidate["duration_hours"] / 24.0)
    return None if result is None else candidate["depth_ppm"] * 1e-6 / result.depth_sigma


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--null", type=Path, nargs="+", required=True)
    parser.add_argument("--strong", type=float, default=10.0, help="least SNR of a false alarm")
    args = parser.parse_args()
    groups: dict[str, list[dict]] = {}
    for arm, star, curve, candidate in _candidates(args):
        if candidate["status"] != "candidate" or (
                arm == "inverted" and candidate["snr"] < args.strong):
            continue
        spread = phase_snr(curve, candidate)
        density = candidate["density_z"]
        groups.setdefault(arm, []).append({
            "star": star, "phase_snr": spread, "density_z": density,
            "period_days": candidate["period_days"], "snr": candidate["snr"],
            "low_phase_snr": spread is not None and spread < PHASE_SNR_MINIMUM,
            "too_long": density is not None and density <= DENSITY_Z_MINIMUM,
            "no_radius": candidate["radius_rearth"] is None})
    report = {}
    for arm, found in groups.items():
        tests = ("low_phase_snr", "too_long", "no_radius")
        lost = [f for f in found if any(f[t] for t in tests)]
        report[arm] = {
            "passing_signals_before": len(found), "still_passing": len(found) - len(lost),
            "stars_before": len({f["star"] for f in found}),
            "stars_after": len({f["star"] for f in found if f not in lost}),
            **{t: sum(f[t] for f in found) for t in tests},
            "lowest_phase_snr": sorted(round(f["phase_snr"], 2) for f in found
                                       if f["phase_snr"] is not None)[:12]}
        if arm in ("inverted", "planet"):
            report[arm]["lost" if arm == "planet" else "kept"] = (
                lost if arm == "planet" else [f for f in found if f not in lost])
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
