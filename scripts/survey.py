"""The first survey: a fixed list of small, quiet stars without a known transiting planet (PLAN, Phase 5).

``list`` freezes the stars. It indexes every two-minute light curve in the public TESS bucket, goes
through the stars in a fixed random order, and reads the star's data from the header of one file. No
brightness measurement is opened. Stars with an object of interest, known
planet hosts and stars used in earlier tests are left out.

``run`` searches every star as ``transiteye detect --joint`` does, on at most six sectors spread over all
that exist, and writes one line per star in ``survey_rows.jsonl``. ``reports`` then
makes the full report of every star with a signal that counts. Rerunning resumes; a failed star is recorded and counted.

    uv run python scripts/survey.py list --toi W/impostors_v1/toi.csv --used HOSTS.json SAMPLE.json --out W/survey_v1
    uv run python scripts/survey.py run --out W/survey_v1 --workers 3
    uv run python scripts/survey.py reports --out W/survey_v1 --workers 3
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import numpy as np
from build_multisector_sample import BUCKET, LAST_SECTOR, _get

from transiteye.io.lookup import ArchiveProduct, verify_downloaded_product

LOGGER = logging.getLogger("survey")
SEED = "survey-v1"
MIN_SECTORS, MAX_SECTORS = 3, 6
RADIUS_RSUN = (0.1, 0.6)  # small stars: a small planet leaves a deep dip
TEFF_K = (2500.0, 4300.0)  # leaves out white dwarfs and hot subdwarfs
FAINTEST_TMAG = 12.5
MIN_CROWDSAP = 0.8  # at least this share of the light is the star's own
SEARCH_ONLY = ["--mcmc-snr-threshold", "1e9", "--bootstrap-replicates", "1"]
USED_STAR = r'"(?:star_id|source_group_id|host_id|tic_id)": "(?:tic-|TIC )?(\d+)"'
HEADER_KEYS = ("OBJECT", "RADIUS", "TEFF", "LOGG", "TESSMAG", "CROWDSAP", "CDPP2_0")


def _order(tic: str) -> str:
    return hashlib.sha256(f"{SEED}:{tic}".encode()).hexdigest()


def sector_index(sector: int) -> dict[str, str]:
    """TIC number to file key, for every SPOC two-minute light curve of a sector."""
    found: dict[str, str] = {}
    token = None
    while True:
        query = {"list-type": "2", "prefix": f"tess/public/tid/s{sector:04d}/"}
        if token:
            query["continuation-token"] = token
        page = _get(f"{BUCKET}/?{urlencode(query)}").decode("utf-8")
        for key in re.findall(r"<Key>([^<]*-s_lc\.fits)</Key>", page):
            found[str(int(key.rsplit("/", 1)[1].split("-")[2]))] = key
        more = re.search(r"<NextContinuationToken>([^<]*)<", page)
        if not more:
            return found
        token = more.group(1).replace("&amp;", "&")


def header_values(header: bytes) -> dict[str, float | str]:
    """The star's data from the first header cards of a light-curve file."""
    values: dict[str, float | str] = {}
    for start in range(0, len(header) - 79, 80):
        card = header[start:start + 80].decode("ascii", errors="replace")
        name = card[:8].strip()
        if name in HEADER_KEYS and name not in values and card[8] == "=":
            text = card[10:].split("/")[0].strip().strip("'").strip()
            try:
                values[name] = float(text)
            except ValueError:
                values[name] = text
    return values


def wanted(star: dict[str, float | str]) -> bool:
    def number(name: str) -> float:
        value = star.get(name)
        return value if isinstance(value, float) else float("nan")

    return bool(RADIUS_RSUN[0] <= number("RADIUS") <= RADIUS_RSUN[1]
                and TEFF_K[0] <= number("TEFF") <= TEFF_K[1]
                and number("TESSMAG") <= FAINTEST_TMAG and number("CROWDSAP") >= MIN_CROWDSAP)


def spread(items: list[Any], count: int) -> list[Any]:
    index = np.unique(np.linspace(0, len(items) - 1, min(count, len(items))).round())
    return [items[int(i)] for i in index]


def build_list(args: argparse.Namespace) -> None:
    with args.toi.open(encoding="utf-8", newline="") as stream:
        spent = {row["tid"] for row in csv.DictReader(stream)}
    for path in args.used:
        text = path.read_text(encoding="utf-8")
        spent |= set(re.findall(USED_STAR, text))
    files: dict[str, list[tuple[int, str]]] = defaultdict(list)
    with ThreadPoolExecutor(args.downloads) as pool:
        for sector, found in enumerate(pool.map(sector_index, range(1, LAST_SECTOR + 1)), start=1):
            for tic, key in found.items():
                files[tic].append((sector, key))
        pool_stars = sorted((t for t, f in files.items() if len(f) >= MIN_SECTORS and t not in spent),
                            key=_order)
        LOGGER.info("%d stars, %d with %d sectors or more and unused", len(files), len(pool_stars),
                    MIN_SECTORS)
        stars: list[dict[str, Any]] = []
        looked = 0
        while len(stars) < args.stars and looked < len(pool_stars):
            batch = pool_stars[looked:looked + 400]
            headers = pool.map(lambda t: header_values(_get(
                f"{BUCKET}/{files[t][-1][1]}", {"Range": "bytes=0-30000"})), batch)
            for tic, star in zip(batch, headers, strict=True):
                looked += 1
                if wanted(star) and len(stars) < args.stars:
                    stars.append({"star_id": tic, "star": star, "sectors_available": len(files[tic]),
                                  "files": [{"sector": s, "key": k}
                                            for s, k in spread(files[tic], MAX_SECTORS)]})
                if len(stars) == args.stars:
                    break
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "survey_list.json"
    path.write_text(json.dumps({
        "schema": "survey_list.v1", "seed": SEED, "sectors": [MIN_SECTORS, MAX_SECTORS],
        "radius_rsun": RADIUS_RSUN, "teff_k": TEFF_K, "faintest_tmag": FAINTEST_TMAG, "min_crowdsap": MIN_CROWDSAP,
        "toi_sha256": hashlib.sha256(args.toi.read_bytes()).hexdigest(),
        "stars_looked_at": looked, "stars": stars}, indent=1), encoding="utf-8")
    LOGGER.info("%d stars from %d looked at, sha256 %s", len(stars), looked,
                hashlib.sha256(path.read_bytes()).hexdigest())


def survey_star(star: dict[str, Any], out: Path) -> dict[str, Any]:
    """Fetch one star, run ``transiteye detect --joint`` on it, and keep no light curve."""
    row: dict[str, Any] = {"star_id": star["star_id"], "star": star["star"], "failure": None}
    try:
        with tempfile.TemporaryDirectory() as scratch:
            files = [_fetch(star["star_id"], file, Path(scratch)) for file in star["files"]]
            # The search as Phase 4 tested it, without error bars, which take most of the time.
            begin = time.monotonic()
            report = _detect(files, Path(scratch) / "search", SEARCH_ONLY)
            row |= signals(report) | {"search_seconds": round(time.monotonic() - begin)}
            if row["star_signals"]:  # keep its figures; ``reports`` adds the error bars
                kept = out / "searches" / star["star_id"]
                kept.mkdir(parents=True, exist_ok=True)
                for name in ("report.json", "report.html"):
                    shutil.copy(Path(scratch) / "search" / name, kept)
    except Exception as error:  # failures of many types; recorded and counted
        row["failure"] = f"{type(error).__name__}: {error}"
    return row


def report_star(star: dict[str, Any], out: Path) -> str | None:
    """The full report with error bars; returns why it failed, if it did."""
    try:
        with tempfile.TemporaryDirectory() as scratch:
            files = [_fetch(star["star_id"], file, Path(scratch)) for file in star["files"]]
            _detect(files, out / "reports" / star["star_id"], [])
    except Exception as error:  # failures of many types; logged
        return f"{type(error).__name__}: {error}"
    return None


def _fetch(tic: str, file: dict[str, Any], folder: Path) -> Path:
    url, path = f"{BUCKET}/{file['key']}", folder / file["key"].rsplit("/", 1)[1]
    path.write_bytes(_get(url))
    verify_downloaded_product(ArchiveProduct(url, path.name, "TESS", tic, file["sector"], "SPOC"), path)
    return path


def _detect(files: list[Path], folder: Path, options: list[str]) -> dict[str, Any]:
    command = [sys.executable, "-m", "transiteye", "detect", "--joint", "--device", "cpu",
               "--out", str(folder), *options]
    for path in files:
        command += ["--fits", str(path)]
    done = subprocess.run(command, capture_output=True, text=True, cwd=files[0].parent, env=os.environ | {
        "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    if done.returncode:
        raise RuntimeError(done.stderr[-1000:])
    return json.loads((folder / "report.json").read_text(encoding="utf-8"))


def signals(report: dict[str, Any]) -> dict[str, Any]:
    """What a report says about the star: every signal, those that count, and the star's limits."""
    sections = [*report["sectors"], {**(report["joint"] or {"candidates": []}), "sector": "all"}]
    return {
        "star_signals": report["star_signals"],
        "signals": [{"sector": section["sector"], "period_days": entry["candidate"]["period_days"],
                     "snr": entry["candidate"]["detection_snr"], "joint_snr": entry.get("joint_snr"),
                     "vetting": entry["vetting"]["status"]}
                    for section in sections for entry in section["candidates"]],
        "sensitivity": [{"sector": section["sector"], **(section.get("sensitivity") or {})}
                        for section in report["sectors"]]}


def run(args: argparse.Namespace) -> None:
    stars = json.loads((args.out / "survey_list.json").read_text(encoding="utf-8"))["stars"]
    path = args.out / "survey_rows.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    done = {row["star_id"] for row in rows}
    todo = [s for s in stars if s["star_id"] not in done][:args.limit]
    with ThreadPoolExecutor(args.workers) as pool, path.open("a", encoding="utf-8") as stream:
        for count, future in enumerate(as_completed(
                [pool.submit(survey_star, star, args.out) for star in todo]), start=1):
            stream.write(json.dumps(future.result(), sort_keys=True, default=float) + "\n")
            stream.flush()
            LOGGER.info("%d of %d stars searched", len(done) + count, len(stars))


def reports(args: argparse.Namespace) -> None:
    """Full reports of the stars with a signal that counts, once the whole list is searched."""
    stars = json.loads((args.out / "survey_list.json").read_text(encoding="utf-8"))["stars"]
    rows = [json.loads(line) for line in
            (args.out / "survey_rows.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(rows) < len(stars):
        raise SystemExit(f"Only {len(rows)} of {len(stars)} stars are searched.")
    found = {row["star_id"] for row in rows if row.get("star_signals")}
    todo = [s for s in stars if s["star_id"] in found
            and not (args.out / "reports" / s["star_id"] / "report.json").exists()]
    with ThreadPoolExecutor(args.workers) as pool:
        for star, failure in zip(todo, pool.map(lambda s: report_star(s, args.out), todo), strict=True):
            LOGGER.info("report of %s: %s", star["star_id"], failure or "done")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(required=True)
    build = commands.add_parser("list")
    build.add_argument("--toi", type=Path, required=True, help="table of TESS objects of interest")
    build.add_argument("--used", type=Path, nargs="*", default=[], help="files naming stars to leave out")
    build.add_argument("--stars", type=int, default=500)
    build.add_argument("--downloads", type=int, default=24)
    build.set_defaults(handler=build_list)
    search = commands.add_parser("run")
    search.add_argument("--workers", type=int, default=1)
    search.add_argument("--limit", type=int, help="search at most this many more stars")
    search.set_defaults(handler=run)
    full = commands.add_parser("reports")
    full.add_argument("--workers", type=int, default=1)
    full.set_defaults(handler=reports)
    for command in (build, search, full):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.handler(args)


if __name__ == "__main__":
    main()
