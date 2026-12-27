"""Real impostors and known planets go through the vetting that `detect` applies."""

import gzip
import hashlib
import json

import numpy as np
import pytest

from transiteye.data import sample_light_curve_path, settings_differing_from_map
from transiteye.evaluation.impostors import (
    SETTINGS,
    compare_rules,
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


def _compared(arm, old, new, snr=20.0):
    return {"arm": arm, "failure": None, "matched_rank": None if arm == "inverted" else 0,
            "candidates": [{"status": new, "previous_status": old, "snr": snr}]}


@pytest.mark.parametrize(("alarms_left", "planets_lost", "passed"),
                         [(5, 5, True), (6, 5, False), (5, 6, False)])
def test_the_pass_rule(alarms_left, planets_lost, passed):
    good, bad = "candidate", "insufficient_vetting"
    rows = ([_compared("inverted", good, good if i < alarms_left else bad) for i in range(10)]
            + [_compared("inverted", good, good, snr=9.9)] * 3  # weak: not part of the rule
            + [_compared("planet", good, bad if i < planets_lost else good) for i in range(100)]
            + [_compared("planet", bad, bad)] * 9)
    result = compare_rules(rows)
    assert result["strong_false_alarm_stars"] == {"previous": 10, "present": alarms_left}
    assert result["planets_kept"] == {"previous": 100, "present": 100 - planets_lost}
    assert result["passed"] is passed
    assert compare_rules([])["passed"] is False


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
        star | {"arm": "binary", "sha256": "0"}, star | {"half": "confirm"},
        star | {"arm": "inverted", "period_days": None, "epoch_days": None}]}))
    summary = run_impostors(manifest, tmp_path / "out", save_curves=True)
    assert summary["stars"] == 4 and summary["failures"] == 1
    assert summary["inverted"]["stars"] == 1 and summary["inverted"]["found"]["count"] == 0
    assert summary["planet"]["found"]["count"] == 0
    assert summary["rejected"]["candidate"]["count"] == 1
    with np.load(tmp_path / "out" / "curves" / "planet_tic-857186.npz") as arrays:
        assert arrays["time_days"].size == arrays["flux_detrended"].size > 15000
    rows = (tmp_path / "out" / "design_rows.jsonl").read_text()
    assert run_impostors(manifest, tmp_path / "out", save_curves=True) == summary
    assert (tmp_path / "out" / "design_rows.jsonl").read_text() == rows
    with pytest.raises(ValueError, match="half"):
        run_impostors(manifest, tmp_path / "out", half="all")
