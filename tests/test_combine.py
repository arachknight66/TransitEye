"""The verdict from single sectors and all sectors together."""

from transiteye.detection.combine import REPEATS, STRONG, TOGETHER, combined_signals


def _signal(period, snr, sector=None, status="candidate"):
    return {"period_days": period, "snr": snr, "sector": sector, "status": status}


def test_weak_signal_of_one_sector_needs_a_second_sector():
    assert combined_signals([_signal(3.0, 7.5, 1)], []) == []
    assert combined_signals([_signal(3.0, 7.5, 1), _signal(3.5, 7.5, 2)], []) == []
    both = combined_signals([_signal(3.0, 7.5, 1), _signal(3.01, 7.2, 2)], [])
    assert [s["reason"] for s in both] == [REPEATS, REPEATS]
    # A second signal of the same sector does not confirm the first, nor does one below 7.
    assert combined_signals([_signal(3.0, 7.5, 1), _signal(3.0, 7.2, 1)], []) == []
    assert combined_signals([_signal(3.0, 7.5, 1), _signal(3.0, 6.9, 2)], []) == []


def test_strong_and_joint_signals_count_alone():
    signals = combined_signals([_signal(3.0, 8.0, 1)], [_signal(20.0, 7.0), _signal(9.0, 6.9)])
    assert [(s["period_days"], s["reason"]) for s in signals] == [(20.0, TOGETHER), (3.0, STRONG)]


def test_signals_that_fail_vetting_neither_count_nor_confirm():
    failed = "likely_false_positive"
    assert combined_signals([_signal(3.0, 20.0, 1, failed), _signal(3.0, 7.5, 2)],
                            [_signal(3.0, 30.0, status=failed)]) == []
