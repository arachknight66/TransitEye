"""Checks of the survey's signals, for the eye (PLAN, Phase 5).

Runs only when every star of the list has its line in ``survey_rows.jsonl``. For each signal that counts it
measures or looks up four things: the star's rotation, dips of other survey stars at the same time, stars
near enough and bright enough to make the dip, and entries in lists of candidates and eclipsing binaries.
The findings are notes. They remove no signal, and the user decides about each.

Writes ``review.json``, ``review.html`` (the short list, with links to the full reports) and ``limits.csv``
(the smallest planet that each star would have shown).

    uv run python scripts/survey_review.py --out W/survey_v1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import logging
import math
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from astropy.io import fits
from build_multisector_sample import BUCKET, _get
from numpy.typing import NDArray

from transiteye.io.fits import read_tess_light_curve

LOGGER = logging.getLogger("survey_review")
# Fixed before any signal of the survey was read.
SAME_PERIOD = 0.01
ROTATION_MATCH, ROTATION_POWER = 0.05, 0.1  # a sine takes away at least a tenth of the variance
DIP_Z = 3.0
SHARED_STARS, SHARED_FRACTION = 2, 0.1  # this many other stars, and this part of them, dip too
APERTURE_ARCSEC = 42.0  # two TESS pixels
EXPECTED_FALSE_ALARMS = (33, 18, 59)  # of 500 stars; second Phase 4 test, 10 of 150 and its 95% range
LIMIT_PERIODS = (1.0, 3.0, 10.0)
TOI_TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
CTOI = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"
# Prsa et al. 2022, sectors 1 to 26 only
EBS = "https://archive.stsci.edu/hlsps/tess-ebs/hlsp_tess-ebs_tess_lcf-ffi_s0001-s0026_tess_v1.0_cat.csv"
MAST = "https://mast.stsci.edu/api/v0/invoke"


def read_survey(out: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """The listed stars and their rows, refusing a survey that is not complete."""
    stars = {s["star_id"]: s for s in
             json.loads((out / "survey_list.json").read_text(encoding="utf-8"))["stars"]}
    lines = (out / "survey_rows.jsonl").read_text(encoding="utf-8").splitlines()
    rows = {row["star_id"]: row for row in map(json.loads, lines)}
    if len(lines) != len(rows) or set(rows) != set(stars):
        raise SystemExit(f"The survey is not complete: {len(lines)} lines for {len(stars)} stars. "
                         "No signal is read before every star is done.")
    return stars, rows


def related(a: float, b: float, tolerance: float = SAME_PERIOD) -> bool:
    """The same period, or half or twice as long."""
    return any(abs(a / (b * ratio) - 1.0) <= tolerance for ratio in (0.5, 1.0, 2.0))


def ephemerides(report: dict[str, Any], signal: dict[str, Any]) -> list[dict[str, Any]]:
    """When the signal dips, as each search that counted it found it.

    A period from one sector is not exact enough to be carried years ahead, so it is used in that
    sector only. The search of all sectors together gives one ephemeris for all of them.
    """
    joint, single = report["joint"] or {}, report["sectors"]
    sections = [(joint, joint.get("sectors") or [])] if "all sectors together" in signal["reasons"] else [
        (s, [s["sector"]]) for s in single if s["sector"] in signal["sectors"]]
    found = []
    for section, sectors in sections:
        near = [c["candidate"] for c in section["candidates"] if c["vetting"]["status"] == "candidate"
                and abs(c["candidate"]["period_days"] / signal["period_days"] - 1.0) <= SAME_PERIOD]
        if near:
            best = max(near, key=lambda c: c["detection_snr"] or 0.0)
            found.append({"sectors": sectors} | {k: best[k] for k in (
                "period_days", "epoch_days", "duration_hours", "depth_ppm", "companion_radius_rearth")})
    return found


def rotation(report: dict[str, Any], folder: Path) -> list[dict[str, float]]:
    """The strongest slow variation of each sector: its period and the part of the variance it takes."""
    peaks = []
    for section in report["sectors"]:
        with np.load(folder / Path(section["bundle_path"]).name / "arrays.npz") as arrays:
            periods, powers = arrays["ls_periods"], arrays["ls_powers"]
        if powers.size:
            best = int(np.argmax(powers))
            peaks.append({"sector": section["sector"], "period_days": float(periods[best]),
                          "power": float(powers[best])})
    return peaks


def dip_depths(time: NDArray[np.float64], flux: NDArray[np.float64], centres: NDArray[np.float64],
               duration: float) -> NDArray[np.float64]:
    """How far the light drops at each time, against its level just before and after; NaN without data."""
    depths = np.full(len(centres), np.nan)
    for i, centre in enumerate(centres):
        low, high = np.searchsorted(time, [centre - 1.5 * duration, centre + 1.5 * duration])
        t, f = np.abs(time[low:high] - centre), flux[low:high]
        inside, before, after = (t < 0.5 * duration, time[low:high] < centre - 0.6 * duration,
                                 time[low:high] > centre + 0.6 * duration)
        if min(inside.sum(), before.sum(), after.sum()) >= 5:
            depths[i] = 1.0 - np.median(f[inside]) / (0.5 * (np.median(f[before]) + np.median(f[after])))
    return depths


def dip_significance(time: NDArray[np.float64], flux: NDArray[np.float64], centres: NDArray[np.float64],
                     duration: float) -> NDArray[np.float64]:
    """Each dip in units of the scatter of such dips anywhere in this light curve."""
    everywhere = dip_depths(time, flux, np.arange(time[0], time[-1], 0.5 * duration), duration)
    everywhere = everywhere[np.isfinite(everywhere)]
    if everywhere.size < 20:
        return np.full(len(centres), np.nan)
    middle = np.median(everywhere)
    scatter = 1.4826 * np.median(np.abs(everywhere - middle))
    return (dip_depths(time, flux, centres, duration) - middle) / scatter


class LightCurves:
    """Light curves of listed stars, fetched once and kept in a folder."""

    def __init__(self, stars: dict[str, dict[str, Any]], folder: Path) -> None:
        self.folder = folder
        self.by_sector: dict[int, dict[str, str]] = defaultdict(dict)
        for tic, star in stars.items():
            for file in star["files"]:
                self.by_sector[file["sector"]][tic] = file["key"]
        folder.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        path = self.folder / key.rsplit("/", 1)[1]
        if not path.exists():
            partial_file = path.with_suffix(".part")
            partial_file.write_bytes(_get(f"{BUCKET}/{key}"))
            partial_file.replace(path)
        return path

    def read(self, key: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        curve = read_tess_light_curve(self.path(key))
        good = np.isfinite(curve.time_days) & np.isfinite(curve.flux)
        if curve.quality is not None:
            good &= curve.quality == 0
        return curve.time_days[good], curve.flux[good]


def shared_dips(tic: str, ephemeris: dict[str, Any], curves: LightCurves) -> list[dict[str, Any]]:
    """Every dip of the signal with data, and how many other survey stars dip at that time."""
    dips = []
    duration = ephemeris["duration_hours"] / 24.0
    for sector in ephemeris["sectors"]:
        keys = curves.by_sector[sector]
        time, flux = curves.read(keys[tic])
        period, epoch = ephemeris["period_days"], ephemeris["epoch_days"]
        cycles = np.arange(math.ceil((time[0] - epoch) / period), math.floor((time[-1] - epoch) / period) + 1)
        centres = epoch + cycles * period
        own = dip_significance(time, flux, centres, duration)
        with ThreadPoolExecutor(8) as pool:
            others = [dip_significance(*pair, centres, duration) for pair in pool.map(
                curves.read, [key for other, key in keys.items() if other != tic])]
        table = np.array(others).reshape(len(others), len(centres))
        for i, centre in enumerate(centres):
            if np.isfinite(own[i]):
                seen = int(np.isfinite(table[:, i]).sum())
                dipping = int((table[:, i] >= DIP_Z).sum())
                dips.append({"sector": sector, "time_days": float(centre), "z": float(own[i]),
                             "others": seen, "others_dipping": dipping,
                             "shared": dipping >= SHARED_STARS and dipping >= SHARED_FRACTION * seen})
    return dips


def bright_enough(neighbours: list[dict[str, Any]], tic: str, tmag: float, depth_ppm: float
                  ) -> list[dict[str, Any]]:
    """Stars in the aperture that would make the dip if they were eclipsed completely."""
    found = []
    for star in neighbours:
        if (str(star["ID"]) == tic or star["Tmag"] is None or star["dstArcSec"] > APERTURE_ARCSEC
                or star.get("disposition") in ("DUPLICATE", "ARTIFACT")):
            continue
        share = 10.0 ** (-0.4 * (star["Tmag"] - tmag))
        if share / (1.0 + share) >= depth_ppm * 1e-6:
            found.append({"tic": str(star["ID"]), "arcsec": round(star["dstArcSec"], 1),
                          "tmag": round(star["Tmag"], 2)})
    return sorted(found, key=lambda s: s["arcsec"])


def ask_mast(ra: float, dec: float) -> list[dict[str, Any]]:
    request = {"service": "Mast.Catalogs.Tic.Cone", "format": "json", "pagesize": 500, "page": 1,
               "params": {"ra": ra, "dec": dec, "radius": 1.5 * APERTURE_ARCSEC / 3600.0}}
    body = urlencode({"request": json.dumps(request)}).encode()
    with urlopen(Request(MAST, data=body), timeout=120) as reply:
        answer = json.load(reply)
    if answer.get("status") != "COMPLETE":
        raise OSError(f"MAST answered {answer.get('status')}: {answer.get('msg')}")
    return list(answer["data"])


def _table(text: str, source: str, tic: str, period: str, note: str) -> dict[str, list[dict[str, Any]]]:
    """A catalogue as TIC number to entries, whatever its columns are called."""
    entries: dict[str, list[dict[str, Any]]] = defaultdict(list)
    reader = csv.DictReader(io.StringIO(text))
    if not {tic, period} <= set(reader.fieldnames or ()):
        raise SystemExit(f"{source} has no columns {tic!r} and {period!r}: {reader.fieldnames}")
    for row in reader:
        number = re.search(r"\d+", row[tic] or "")
        try:
            days = float(row[period])
        except (TypeError, ValueError):
            days = None
        if number:
            entries[str(int(number.group()))].append(
                {"list": source, "period_days": days or None, "note": row.get(note) or ""})
    return entries


def catalogues(folder: Path) -> tuple[list[dict[str, list[dict[str, Any]]]], dict[str, str]]:
    """The lists as they are today, each kept in a folder; and their SHA-256."""
    query = urlencode({"query": "select toi,tid,tfopwg_disp,pl_orbper from toi", "format": "csv"})
    folder.mkdir(parents=True, exist_ok=True)
    tables, digests = [], {}
    for name, url, columns in (
            ("TESS objects of interest", f"{TOI_TAP}?{query}", ("tid", "pl_orbper", "tfopwg_disp")),
            ("community candidates", CTOI, ("TIC ID", "Period (days)", "CTOI")),
            ("eclipsing binaries", EBS, ("tess_id", "period", "source"))):
        content = _get(url)
        tables.append(_table(content.decode("utf-8-sig", errors="replace"), name, *columns))
        (folder / f"{name.replace(' ', '_')}.csv").write_bytes(content)
        digests[name] = hashlib.sha256(content).hexdigest()
    return tables, digests


def review_signal(tic: str, signal: dict[str, Any], report: dict[str, Any], folder: Path,
                  curves: LightCurves, neighbours: list[dict[str, Any]] | None, tmag: float,
                  listed: list[dict[str, Any]]) -> dict[str, Any]:
    """The measurements for one signal, and the notes that follow from them."""
    period = signal["period_days"]
    found = ephemerides(report, signal)
    if not found:
        return {**signal, "star_id": tic, "notes": ["The full report does not show this signal: compare by hand."]}
    slow = rotation(report, folder)
    dips = [dip for ephemeris in found for dip in shared_dips(tic, ephemeris, curves)]
    depth = float(np.median([e["depth_ppm"] for e in found]))
    near = None if neighbours is None else bright_enough(neighbours, tic, tmag, depth)
    notes = []
    turning = [p for p in slow if p["power"] >= ROTATION_POWER and related(period, p["period_days"], ROTATION_MATCH)]
    if turning:
        notes.append(f"The star's brightness varies with this period, or half or twice it, in "
                     f"{len(turning)} of {len(slow)} sectors.")
    shared = sum(d["shared"] for d in dips)
    if shared:
        notes.append(f"Other stars dip at the same time in {shared} of {len(dips)} events.")
    clear = sum(d["z"] >= DIP_Z and not d["shared"] for d in dips)
    if clear < 3:
        notes.append(f"Only {clear} of {len(dips)} events stand out by themselves and are not shared.")
    if near is None:
        notes.append("Neighbouring stars could not be looked up.")
    elif near:
        notes.append(f"Neighbours within {APERTURE_ARCSEC:.0f} arcseconds that are bright enough to make this "
                     f"dip: {len(near)}. The nearest is {near[0]['arcsec']} arcseconds away.")
    for entry in listed:
        same = entry["period_days"] and related(period, entry["period_days"])
        notes.append(f"Listed in {entry['list']} {entry['note']}".rstrip()
                     + (", at this period or half or twice it." if same else ", at another or no period."))
    return {**signal, "star_id": tic, "ephemerides": found, "depth_ppm": depth,
            "radius_rearth": found[0]["companion_radius_rearth"], "rotation": slow, "dips": dips,
            "neighbours": near, "listed": listed, "notes": notes}


def limits(row: dict[str, Any]) -> dict[str, float | None]:
    """The smallest planet that the star's best single sector shows nine times in ten, per period."""
    best: dict[str, float | None] = {}
    for period in LIMIT_PERIODS:
        radii = []
        for sector in row.get("sensitivity", []):
            table = sector.get("smallest_radius_rearth")
            if table and period in table["period_days"]:
                radii.append(table["found_nine_times_in_ten"][table["period_days"].index(period)])
        best[f"smallest_radius_rearth_{period:g}d"] = min((r for r in radii if r is not None), default=None)
    return best


def page(summary: dict[str, Any], signals: list[dict[str, Any]], failed: list[dict[str, Any]]) -> str:
    def number(value: float | None, digits: int) -> str:
        return "unknown" if value is None else f"{value:.{digits}f}"

    expected, low, high = EXPECTED_FALSE_ALARMS
    out = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>Survey: signals to look at</title>",
           "<style>body{font:16px/1.5 system-ui;max-width:70rem;margin:2rem auto;padding:0 1rem}"
           "table{border-collapse:collapse}td,th{padding:.4rem .7rem;border-bottom:1px solid #ccc;"
           "text-align:left;vertical-align:top}</style><h1>Survey: signals to look at</h1>",
           f"<p>{summary['stars']} stars, {summary['failed']} failed. {summary['stars_with_signals']} stars show "
           f"{summary['signals']} signals that count. In 500 ordinary stars, about {expected} ({low} to {high}) "
           "would show one by chance alone. None of these is called a planet.</p>",
           "<table><tr><th>Star<th>Period (days)<th>SNR<th>Depth (ppm)<th>Radius (Earths)<th>Notes</tr>"]
    for s in sorted(signals, key=lambda s: (len(s["notes"]), -s["snr"])):
        notes = "".join(f"<li>{html.escape(n)}" for n in s["notes"]) or "<li>Nothing found against it."
        out.append(f"<tr><td><a href='reports/{s['star_id']}/report.html'>TIC {s['star_id']}</a>"
                   f"<td>{s['period_days']:.4f}<td>{s['snr']:.1f}<td>{number(s.get('depth_ppm'), 0)}"
                   f"<td>{number(s.get('radius_rearth'), 2)}<td><ul>{notes}</ul></tr>")
    out.append("</table>")
    if failed:
        out.append("<h2>Failed stars</h2><ul>" + "".join(
            f"<li>TIC {row['star_id']}: {html.escape(row['failure'][:300])}" for row in failed) + "</ul>")
    return "\n".join(out) + "</html>\n"


def review(args: argparse.Namespace) -> None:
    stars, rows = read_survey(args.out)
    failed = [row for row in rows.values() if row["failure"]]
    lists, digests = catalogues(args.out / "review_lists")
    curves = LightCurves(stars, args.out / "review_curves")
    signals: list[dict[str, Any]] = []
    marked = [row for row in rows.values() if row.get("star_signals")]
    for count, row in enumerate(marked, start=1):
        tic, folder = row["star_id"], args.out / "reports" / row["star_id"]
        listed = [entry for table in lists for entry in table.get(tic, [])]
        if not (folder / "report.json").exists():  # the search worked and the full report failed
            signals += [{**s, "star_id": tic, "notes": ["No full report: this star failed."]}
                        for s in row["star_signals"]]
            continue
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        header = fits.getheader(curves.path(stars[tic]["files"][-1]["key"]))
        try:
            neighbours = ask_mast(header["RA_OBJ"], header["DEC_OBJ"])
        except OSError as error:
            LOGGER.warning("TIC %s: neighbours not found out: %s", tic, error)
            neighbours = None
        check = partial(review_signal, tic, report=report, folder=folder, curves=curves, neighbours=neighbours,
                        tmag=header["TESSMAG"], listed=listed)
        signals += [check(signal) for signal in row["star_signals"]]
        LOGGER.info("%d of %d stars with signals checked", count, len(marked))
    summary = {"stars": len(rows), "failed": len(failed), "stars_with_signals": len(marked),
               "signals": len(signals), "expected_false_alarm_stars": EXPECTED_FALSE_ALARMS}
    _write(args.out / "review.json", json.dumps(
        {"schema": "survey_review.v1", "summary": summary, "lists_sha256": digests, "signals": signals,
         "failed": [{"star_id": r["star_id"], "failure": r["failure"]} for r in failed]},
        indent=1, default=float))
    _write(args.out / "review.html", page(summary, signals, failed))
    table = io.StringIO()
    writer = csv.DictWriter(table, ["star_id", *limits({})], lineterminator="\n")
    writer.writeheader()
    writer.writerows({"star_id": tic, **limits(row)} for tic, row in rows.items())
    _write(args.out / "limits.csv", table.getvalue())
    LOGGER.info("%s", summary)


def _write(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="the survey's folder")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    review(args)


if __name__ == "__main__":
    main()
