"""Scoring of the joint search against the search of single sectors."""

import json
from concurrent.futures import Future

from transiteye.evaluation import joint_recovery
from transiteye.evaluation.joint_recovery import (
    matches,
    run_joint_recovery,
    summarise,
    summarise_combined,
)


def _row(arm, single=(), joint=(), planets=(), failure=None):
    return {"star_id": "1", "arm": arm, "failure": failure,
            "planets": [{"period_days": p} for p in planets],
            "single": [{"period_days": p, "snr": s} for p, s in single],
            "joint": [{"period_days": p, "snr": s, "allowed_periods": a} for p, s, a in joint]}


def test_matches_small_ratios_only():
    assert matches(10.05, 10.0) and matches(5.0, 10.0) and matches(15.0, 10.0)
    assert not matches(10.2, 10.0) and not matches(12.5, 10.0)


def test_summary_counts_both_searches_by_the_same_rule():
    summary = summarise([
        _row("planet", single=[(4.0, 9.0)], joint=[(4.0, 12.0, [4.0])], planets=[4.0, 20.0]),
        _row("planet", single=[(4.0, 6.5)], joint=[(30.0, 8.0, [15.0, 30.0])], planets=[15.0]),
        _row("inverted", single=[(3.0, 8.0)]),
        _row("inverted", joint=[(3.0, 6.9, [3.0])]),
        _row("planet", planets=[2.0], failure="ValueError: x"),
    ], joint_threshold=7.0)
    assert (summary["planets"], summary["found_single"], summary["found_joint"]) == (3, 1, 2)
    assert (summary["only_joint"], summary["only_single"], summary["true_period_listed"]) == (1, 0, 2)
    assert summary["null_stars_with_alarm_single"] == 1
    assert summary["null_stars_with_alarm_joint"] == 0 and summary["failures"] == 1


def test_vetted_summary_counts_only_passing_signals():
    row = _row("planet", single=[(4.0, 9.0)], joint=[(4.0, 12.0, [4.0])], planets=[4.0])
    row["single"][0]["status"], row["joint"][0]["status"] = "likely_false_positive", "candidate"
    summary = summarise([row], joint_threshold=7.0, passing_only=True)
    assert (summary["found_single"], summary["found_joint"]) == (0, 1)


def test_combined_summary_pairs_planets_and_counts_alarms():
    rows = [
        _row("planet", joint=[(8.0, 7.5, [4.0, 8.0])], planets=[4.0]),  # gained, true period listed
        _row("planet", single=[(3.0, 7.5)], planets=[3.0]),  # lost: weak, in one sector only
        _row("planet", single=[(5.0, 9.0)], planets=[10.0]),  # both; the true period is not listed
        _row("inverted", single=[(3.0, 7.5)]),
        _row("inverted", joint=[(3.0, 7.5, [3.0])]),
    ]
    for row in rows:
        for signal in row["single"] + row["joint"]:
            signal |= {"status": "candidate", "sector": 1}
    summary = summarise_combined(rows)
    assert (summary["found_single"], summary["found_combined"]) == (2, 2)
    assert (summary["only_combined"], summary["only_single"], summary["p_one_sided"]) == (1, 1, 0.75)
    assert summary["true_period_listed"] == 1
    assert summary["null_stars_with_alarm_single"] == 1
    assert summary["null_stars_with_alarm_combined"] == 1


def test_run_resumes_and_keeps_to_one_half(tmp_path, monkeypatch):
    class InlinePool:
        def __init__(self, _workers): ...
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def submit(self, function, star):
            future = Future()
            future.set_result(function(star))
            return future

    searched = []

    def fake(star):
        searched.append(star["star_id"])
        return _row(star["arm"]) | {"star_id": star["star_id"]}

    monkeypatch.setattr(joint_recovery, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(joint_recovery, "search_star", fake)
    manifest = tmp_path / "design_sample.json"
    manifest.write_text(json.dumps({"stars": [
        {"star_id": "1", "arm": "planet", "half": "design"},
        {"star_id": "2", "arm": "inverted", "half": "design"},
        {"star_id": "3", "arm": "planet", "half": "confirm"}]}))
    run_joint_recovery(manifest, tmp_path / "out", limit=1)
    summary = run_joint_recovery(manifest, tmp_path / "out")
    assert sorted(searched) == ["1", "2"]
    assert summary["stars"] == 2 and summary["after_vetting"]["7"]["null_stars"] == 1


def test_unreadable_star_is_recorded_as_a_failure(tmp_path):
    path = tmp_path / "x.fits"
    path.write_bytes(b"x")
    row = joint_recovery.search_star({"star_id": "1", "arm": "planet",
                                      "files": [{"path": str(path), "sha256": "0"}]})
    assert "sha256" in row["failure"]
