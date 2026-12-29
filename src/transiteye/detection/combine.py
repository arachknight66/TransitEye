"""One verdict per star from the search of each sector and the search of all sectors together.

Each search finds planets that the other misses: the joint search adds up weak events, and the search of
one sector keeps those whose transits change or shift between sectors. Taking everything from both would
also add up their false alarms. So a weak signal of one sector, SNR 7 to 8, counts only when the same
period passes in a second sector.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

JOINT_FLOOR = 6.0  # the joint search runs down to this; the verdict needs JOINT_SNR
JOINT_SNR = 7.0  # without the strongest event
SINGLE_SNR = 7.0
STRONG_SNR = 8.0  # enough in one sector alone
TOLERANCE = 0.01

TOGETHER = "all sectors together"
STRONG = "strong in one sector"
REPEATS = "repeats between sectors"


def _same(a: float, b: float, tolerance: float) -> bool:
    return abs(a / b - 1.0) <= tolerance


def combined_signals(single: Iterable[Mapping[str, Any]], joint: Iterable[Mapping[str, Any]],
                     tolerance: float = TOLERANCE) -> list[dict[str, Any]]:
    """The signals that count for the star, each with the ``reason``.

    A signal has ``period_days``, ``snr``, ``status``, and ``sector`` when it is of one sector. Only
    signals that vetting calls a candidate count.
    """
    counted = [dict(s) | {"reason": TOGETHER} for s in joint
               if s["status"] == "candidate" and s["snr"] >= JOINT_SNR]
    passing = [s for s in single if s["status"] == "candidate" and s["snr"] >= SINGLE_SNR]
    for signal in passing:
        repeats = any(other["sector"] != signal["sector"]
                      and _same(other["period_days"], signal["period_days"], tolerance)
                      for other in passing)
        if repeats or signal["snr"] >= STRONG_SNR:
            counted.append(dict(signal) | {"reason": REPEATS if repeats else STRONG})
    return counted
