"""Paired comparison of two completeness runs on identical injections (e.g. BLS vs TLS).

Two runs of the same configuration (seed, grid, substrate) that differ only in the search back end
inject identical planets into identical hosts, so each trial is a matched pair. The test for a
difference in recovery is McNemar's exact test on the discordant pairs: under the null hypothesis
that both detectors recover equally often, a trial recovered by exactly one of them is equally
likely to be either, so the count recovered only by B is Binomial(b + c, 1/2). Per-cell p values
are Holm-adjusted for the number of cells tested.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from scipy.stats import binomtest

from transiteye.evaluation.completeness import Z_95, wilson_interval


def _load_trials(run_dir: Path) -> dict[str, Mapping[str, Any]]:
    rows: dict[str, Mapping[str, Any]] = {}
    for path in sorted((run_dir / "trials").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line:
                row = json.loads(line)
                rows[row["trial_id"]] = row
    return rows


def _counted(row: Mapping[str, Any]) -> bool:
    return not row.get("failure") and not row.get("excluded")


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p value; 1.0 when there are no discordant pairs."""
    n = only_a + only_b
    return 1.0 if n == 0 else float(binomtest(only_b, n, 0.5).pvalue)


def holm(p_values: Iterable[float]) -> list[float]:
    """Holm-Bonferroni adjusted p values, in the input order."""
    values = list(p_values)
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted = [1.0] * len(values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = running
    return adjusted


def _pair_stats(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    n = len(pairs)
    a = sum(x for x, _ in pairs)
    b = sum(y for _, y in pairs)
    only_a = sum(x and not y for x, y in pairs)
    only_b = sum(y and not x for x, y in pairs)
    return {
        "paired": n, "recovered_a": a, "recovered_b": b, "only_a": only_a, "only_b": only_b,
        "fraction_a": a / n if n else None, "fraction_b": b / n if n else None,
        "wilson95_a": wilson_interval(a, n, Z_95), "wilson95_b": wilson_interval(b, n, Z_95),
        "difference_b_minus_a": (b - a) / n if n else None,
        "mcnemar_p": mcnemar_exact(only_a, only_b),
    }


def compare_runs(run_a: Path, run_b: Path, label_a: str = "bls", label_b: str = "tls",
                 ) -> dict[str, Any]:
    """Per-cell and overall paired recovery comparison of two completeness runs."""
    config_a = json.loads((run_a / "config.json").read_text(encoding="utf-8"))
    config_b = json.loads((run_b / "config.json").read_text(encoding="utf-8"))
    shared = ("seed", "period_edges_days", "radius_edges_rearth", "trials_per_cell",
              "max_impact_parameter", "limb_darkening", "split", "substrate_size", "settings")
    mismatched = [k for k in shared if config_a.get(k) != config_b.get(k)]
    if mismatched:
        raise ValueError(f"Runs are not paired: configurations differ in {mismatched}.")
    trials_a, trials_b = _load_trials(run_a), _load_trials(run_b)
    common = sorted(set(trials_a) & set(trials_b))
    cells: dict[tuple[int, int], list[tuple[bool, bool]]] = {}
    unpaired = 0
    for trial_id in common:
        a, b = trials_a[trial_id], trials_b[trial_id]
        if not (_counted(a) and _counted(b)):
            unpaired += 1
            continue
        key = (int(a["period_bin"]), int(a["radius_bin"]))
        cells.setdefault(key, []).append((bool(a["recovered"]), bool(b["recovered"])))
    rows = []
    for (period_bin, radius_bin), pairs in sorted(cells.items()):
        rows.append({"period_bin": period_bin, "radius_bin": radius_bin,
                     "period_days": config_a["period_edges_days"][period_bin:period_bin + 2],
                     "radius_rearth": config_a["radius_edges_rearth"][radius_bin:radius_bin + 2],
                     **_pair_stats(pairs)})
    for row, adjusted in zip(rows, holm(r["mcnemar_p"] for r in rows), strict=True):
        row["mcnemar_p_holm"] = adjusted
    every = [pair for pairs in cells.values() for pair in pairs]
    return {
        "a": label_a, "b": label_b,
        "config_sha256_a": config_a.get("config_sha256"),
        "config_sha256_b": config_b.get("config_sha256"),
        "trials_only_in_one_run": len(set(trials_a) ^ set(trials_b)),
        "pairs_with_failure_or_exclusion": unpaired,
        "overall": _pair_stats(every),
        "cells": rows,
    }
