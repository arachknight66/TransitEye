"""Real impostors and known planets go through the vetting that `detect` applies."""

import gzip
import hashlib
import json

import numpy as np
import pytest

from transiteye.data import sample_light_curve_path, settings_differing_from_map
from transiteye.evaluation.impostors import (
    SETTINGS,
    half_of,
    match_period,
    run_impostors,
    summarise,
)


def test_settings_are_those_of_detect_and_halves_are_fixed():
    assert settings_differing_from_map(SETTINGS) == ()
    halves = [half_of(f"tic-{i}") for i in range(400)]
    assert halves == [half_of(f"tic-{i}") for i in range(400)]
    assert 150 < halves.count("design") < 250


def test_an_impostor_matches_at_the_period_of_its_secondary_or_an_alias():
    found = [{"period_days": 9.0}, {"period_days": 1.004}]
    assert match_period(found, 2.0) == (1, 0.5)
    assert match_period(found, 9.05) == (0, 1.0)
    assert match_period(found, 5.0) == (None, None)


def _row(arm, status, rank=0, disposition=None, failure=None):
    return {"arm": arm, "disposition": disposition, "failure": failure, "matched_rank": rank,
            "candidates": [{"status": status, "failed": ["odd_even"] * (status[0] == "l")}]}


def test_summary_separates_the_arms():
    summary = summarise([
        _row("binary", "candidate"), _row("binary", "likely_false_positive"),
        _row("binary", "candidate", rank=None), _row("planet", "candidate"),
        _row("rejected", "insufficient_vetting", disposition="FP"),
        _row("rejected", "candidate", disposition="FA"),
        _row("planet", "candidate", failure="ValueError: x")])
    binary = summary["binary"]
    assert (binary["found"]["count"], binary["found"]["of"]) == (2, 3)
    assert binary["candidate"]["count"] == 1 and binary["failed_tests"] == {"odd_even": 1}
    assert binary["stars_with_any_passing_signal"]["count"] == 2
    assert summary["rejected_FA"]["candidate"]["count"] == 1
    assert summary["planet"]["stars"] == 1 and summary["failures"] == 1


def test_run_on_the_sample_star(tmp_path):
    path = tmp_path / "wasp154_lc.fits"
    path.write_bytes(gzip.decompress(sample_light_curve_path().read_bytes()))
    star = {"star_id": "tic-857186", "arm": "planet", "half": "design", "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "period_days": 3.811678,
            "epoch_days": 1.0, "duration_hours": 2.5, "disposition": "planet"}
    manifest = tmp_path / "sample.json"
    # The epoch above is wrong, so as a planet it does not match; as an impostor it does.
    manifest.write_text(json.dumps({"stars": [
        star, star | {"arm": "rejected", "disposition": "FP"},
        star | {"arm": "binary", "sha256": "0"}, star | {"half": "confirm"}]}))
    summary = run_impostors(manifest, tmp_path / "out", save_curves=True)
    assert summary["stars"] == 3 and summary["failures"] == 1
    assert summary["planet"]["found"]["count"] == 0
    assert summary["rejected"]["candidate"]["count"] == 1
    with np.load(tmp_path / "out" / "curves" / "planet_tic-857186.npz") as arrays:
        assert arrays["time_days"].size == arrays["flux_detrended"].size > 15000
    rows = (tmp_path / "out" / "design_rows.jsonl").read_text()
    assert run_impostors(manifest, tmp_path / "out", save_curves=True) == summary
    assert (tmp_path / "out" / "design_rows.jsonl").read_text() == rows
    with pytest.raises(ValueError, match="half"):
        run_impostors(manifest, tmp_path / "out", half="all")
