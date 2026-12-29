"""Reads the report that `transiteye detect` writes next to its result bundles.

The verdict, error bars and chances of being found are taken from the report as they stand, so the
desktop and the command line give one answer.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VERDICTS = {
    "candidate": ("Planet candidate: it passed every check made.", "good"),
    "likely_false_positive": ("Probably not a planet.", "bad"),
    "insufficient_vetting": ("Not fully checked.", "caution"),
}
SHORT_VERDICTS = {
    "candidate": "Candidate",
    "likely_false_positive": "Probably not a planet",
    "insufficient_vetting": "Not fully checked",
}
CHECKS = {
    "odd_even": "odd and even events differ in depth",
    "secondary": "there is a second dip, as from a companion star",
    "centroid": "the light moves during the dip, so another star may cause it",
    "stellar_density": "the shape of the dip does not fit this star",
    "radius": "the companion is too large for a planet",
}


@dataclass(frozen=True, slots=True)
class LoadedReport:
    """The section of a report that belongs to one result bundle, and what holds for the star."""

    folder: Path
    section: dict[str, Any]
    sections: list[tuple[str, Path]]  # (name, bundle) of every section, for switching
    index: int
    star_signals: list[dict[str, Any]] | None

    @property
    def html_path(self) -> Path:
        return self.folder / "report.html"

    def entry(self, candidate_id: str) -> dict[str, Any] | None:
        """What the report says about one signal; also for a repeat of an earlier one."""
        for entry in [*self.section.get("candidates", ()), *self.section.get("duplicates", ())]:
            if entry["candidate"].get("candidate_id") == candidate_id:
                return entry
        return None


def load_report(bundle_dir: Path | str) -> LoadedReport | None:
    """The report beside a bundle, or None for a bundle made without one.

    Bundles are matched by folder name, so a report still opens after its folder has moved.
    """
    bundle = Path(bundle_dir).expanduser().resolve()
    path = bundle.parent / "report.json"
    if not path.is_file():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        joint = report.get("joint") or {}
        parts = list(report["sectors"])
        names = [f"Sector {p['sector']}" if p.get("sector") is not None else Path(p["bundle_path"]).name
                 for p in parts]
        if joint.get("bundle_path"):
            parts.append(joint)
            names.append("All sectors together")
        folders = [bundle.parent / Path(p["bundle_path"]).name for p in parts]
        index = folders.index(bundle)
    except (ValueError, KeyError, TypeError):
        return None
    return LoadedReport(bundle.parent, parts[index], list(zip(names, folders, strict=True)), index,
                        report.get("star_signals"))


def verdict_text(entry: dict[str, Any] | None) -> tuple[str, str]:
    """The verdict in words, and its tone."""
    if entry is None:
        return "No verdict: this result was made without a full report.", "neutral"
    if entry.get("duplicate_of"):
        return f"The same signal as {entry['duplicate_of']}, found again.", "neutral"
    vetting = entry["vetting"]
    text, tone = VERDICTS.get(vetting["status"], (vetting["status"].replace("_", " "), "neutral"))
    if vetting["status"] == "likely_false_positive":
        text += " Reason: " + "; ".join(CHECKS.get(f, f.replace("_", " ")) for f in vetting["failed"]) + "."
    elif vetting["status"] == "insufficient_vetting":
        missing = [note for note in vetting.get("notes", ())
                   if "not computed" in note or "too low" in note or "not unique" in note]
        if missing:
            text += " " + "; ".join(missing) + "."
    return text, tone


def error_bar(entry: dict[str, Any] | None, name: str) -> str | None:
    """Median and 68% range of one fitted value, to two figures of the smaller error."""
    row = (entry or {}).get("mcmc") or {}
    q = (row.get("summary") or {}).get(name)
    if not q or (entry or {}).get("mcmc_withheld"):
        return None
    hpd = (row.get("hpd") or {}).get(name)
    low, high = (hpd[0], hpd[1]) if hpd else (q[1], q[3])
    errors = [e for e in (q[2] - low, high - q[2]) if e > 0]
    decimals = min(8, max(0, 1 - math.floor(math.log10(min(errors))))) if errors else 4
    return f"{q[2]:.{decimals}f} (−{max(q[2] - low, 0):.{decimals}f} / +{max(high - q[2], 0):.{decimals}f})"


def fit_note(entry: dict[str, Any] | None) -> str | None:
    """Why there are no error bars, or None when there are."""
    if entry is None or entry.get("duplicate_of"):
        return None
    if entry.get("mcmc"):
        reason = entry.get("mcmc_withheld")
        return f"Error bars withheld: {reason}." if reason else None
    return f"Error bars {entry.get('mcmc_error') or 'not measured'}."


def found_chance(entry: dict[str, Any] | None) -> str | None:
    value = (entry or {}).get("completeness_this_star")
    return None if value is None else f"{value:.0%} for a planet of this size and period"


def smallest_planets(section: dict[str, Any]) -> str:
    """One sentence on what the search could have found around this star."""
    sensitivity = section.get("sensitivity") or {}
    table = sensitivity.get("smallest_radius_rearth")
    if not table:
        note = sensitivity.get("note")
        return f"What could have been found: {note}" if note else ""
    parts = [f"{radius:.1f} Earth radii at {period:g} d"
             for period, radius in zip(table["period_days"], table["found_nine_times_in_ten"], strict=True)
             if radius is not None]
    if not parts:
        return "Planets of up to 16 Earth radii would often be missed around this star."
    return "Smallest planets found nine times in ten around this star: " + ", ".join(parts) + "."


def star_summary(report: LoadedReport) -> str:
    """What counts once all sectors are used, when they were searched together."""
    if report.star_signals is None:
        return ""
    if not report.star_signals:
        return "Over all sectors, no signal counts."
    periods = ", ".join(f"{s['period_days']:.4f} d ({' and '.join(s['reasons'])})"
                        for s in report.star_signals)
    return f"Over all sectors, these count: {periods}."
