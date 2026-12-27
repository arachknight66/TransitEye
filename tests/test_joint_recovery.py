"""Scoring of the joint search against the search of single sectors."""

from transiteye.evaluation.joint_recovery import matches, summarise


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
