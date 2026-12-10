"""Target-level metrics for a frozen, independently adjudicated batch."""
from dataclasses import dataclass
from math import isfinite
from typing import Literal


@dataclass(frozen=True)
class TargetOutcome:
    source_group_id: str
    has_transit: bool
    status: Literal["scored", "abstained", "no_detection", "failed"]
    transit_score: float | None = None


def triage_metrics(rows: list[TargetOutcome], threshold: float) -> dict[str, float | int | None]:
    """Count one alert per star, retaining all failures in the denominator."""
    if not rows or not 0 <= threshold <= 1:
        raise ValueError("Expected a populated target manifest and probability threshold")
    if len({r.source_group_id for r in rows}) != len(rows):
        raise ValueError("Expected exactly one outcome per target")
    true_alerts = false_alerts = 0
    for row in rows:
        if row.status not in {"scored", "abstained", "no_detection", "failed"}:
            raise ValueError("Unknown outcome")
        if row.status == "scored":
            score = row.transit_score
            if score is None or not isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Expected a finite calibrated probability")
            if score >= threshold:
                true_alerts += int(row.has_transit)
                false_alerts += int(not row.has_transit)
        elif row.transit_score is not None:
            raise ValueError("Unscored outcome has a probability")
    positives = sum(r.has_transit for r in rows)
    alerts = true_alerts + false_alerts
    return {
        "targets": len(rows), "alerts": alerts, "false_alerts": false_alerts,
        "false_alerts_per_100": 100 * false_alerts / len(rows),
        "target_recovery": true_alerts / positives if positives else None,
        "alert_precision": true_alerts / alerts if alerts else None,
        "target_f1": 2 * true_alerts / (alerts + positives) if alerts + positives else None,
        "failures": sum(r.status == "failed" for r in rows),
        "abstentions": sum(r.status == "abstained" for r in rows),
        "no_detections": sum(r.status == "no_detection" for r in rows),
    }
