import pytest

from transiteye.evaluation.triage import TargetOutcome, triage_metrics


def test_recovery_includes_missed_and_failed_targets():
    rows = [TargetOutcome('a', True, 'scored', .7), TargetOutcome('b', True, 'failed'),
            TargetOutcome('c', False, 'scored', .8), TargetOutcome('d', True, 'no_detection')]
    metrics = triage_metrics(rows, .7)
    assert metrics['target_recovery'] == 1 / 3
    assert metrics['alert_precision'] == .5
    assert metrics['false_alerts_per_100'] == 25
    assert metrics['target_f1'] == .4


def test_duplicate_sources_or_invalid_probability_rejected():
    row = TargetOutcome('a', True, 'scored', .5)
    with pytest.raises(ValueError):
        triage_metrics([row, row], .5)
    with pytest.raises(ValueError):
        triage_metrics([TargetOutcome('a', False, 'scored', float('nan'))], .5)
