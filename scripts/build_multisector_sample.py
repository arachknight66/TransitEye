"""Freeze the stars on which the joint search is compared with single sectors (PLAN, Phase 4).

* ``planet``: stars of the known-planet audit with a planet of expected SNR 4 to 12 in one sector,
  the range where adding sectors can matter. Every audited planet of the star is listed.
* ``inverted``: random stars of the vetting runs, whose light curves the run turns upside down.

``--toi`` builds the sample of the second confirming run instead. Its ``planet`` arm is stars whose
TESS objects of interest are all planets or planet candidates, one of them with an expected SNR of 4 to
12 in one sector, judged from the catalogued depth and the noise stated in the star's first file. Stars
of the audit and of every sample given with ``--used`` are left out.

Only stars with at least two SPOC two-minute sectors are kept, with up to ``--sectors`` of them
spread evenly over all that exist. Halves are fixed by a hash of the star's name; stars of the first
trial are always ``design``. Only the light curves of the chosen half are fetched. A file found under
``--existing`` is used in place of a download. Rerunning resumes.

    uv run python scripts/build_multisector_sample.py --half design \
        --audit W/audit_v2_mapv3_noise/audit_rows_rescored.jsonl \
        --null W/impostors_v1/null_v2 W/impostors_v1/null_v3 --out W/multisector_v1

    uv run python scripts/build_multisector_sample.py --half confirm --stars 150 \
        --audit ... --null ... --toi W/impostors_v1/toi.csv --out W/multisector_v2 \
        --used W/multisector_v1/design_sample.json W/multisector_v1/confirm_sample.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import re
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

from transiteye.evaluation.impostors import half_of
from transiteye.evaluation.joint_recovery import ARMS, HALVES
from transiteye.io.lookup import ArchiveProduct, verify_downloaded_product

LOGGER = logging.getLogger("multisector_sample")
BUCKET = "https://stpubdata.s3.amazonaws.com"
LAST_SECTOR = 110
SEED = "multisector-v1"
NEW_SEED = "multisector-v2"
EXPECTED_SNR = (4.0, 12.0)
MIN_PERIOD, MAX_PERIOD = 0.5, 100.0  # the range of the joint search
# Stars of the trial of 2026-12-27, on which the present version of the search was chosen.
TRIAL = frozenset("""
    287152027 350619392 120896927 268159861 59128183 353173952 21496569 272485179 184085929
    199572211 272491981 279479997 63368895 51032328 272944990 333605244 342336561 271537790
    220392279 158487005 59490344 233192197 198387299 278415929""".split())


def _half(tic: str) -> str:
    return "design" if tic in TRIAL else half_of(f"tic-{tic}", SEED)


def _order(tic: str, seed: str = SEED) -> str:
    return hashlib.sha256(f"{seed}-order:{tic}".encode()).hexdigest()


def _get(url: str, headers: dict[str, str] | None = None) -> bytes:
    for attempt in range(5):
        try:
            with urlopen(Request(url, headers=headers or {}), timeout=60) as reply:
                return reply.read()
        except OSError:
            if attempt == 4:
                raise
            time.sleep(0.5 * 2 ** attempt)
    raise AssertionError


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _tic(name: str) -> str | None:
    return name[4:] if re.fullmatch(r"tic-\d+", name) else None


def choose(audit: list[dict], null_hosts: list[str]) -> dict[str, dict[str, list[dict]]]:
    """Stars of both arms with their audited planets, in a fixed random order."""
    planets: dict[str, dict[str, dict]] = defaultdict(dict)
    wanted = set()
    for row in audit:
        tic = _tic(row["source_group_id"])
        if tic is None or not MIN_PERIOD <= row["period_days"] <= MAX_PERIOD:
            continue
        snr = row["expected_snr"] or 0.0
        planets[tic][row["record_id"]] = {
            "name": row["record_id"], "period_days": row["period_days"], "expected_snr": snr}
        if EXPECTED_SNR[0] <= snr <= EXPECTED_SNR[1]:
            wanted.add(tic)
    known = {t for r in audit if (t := _tic(r["source_group_id"]))}
    nulls = {t for name in null_hosts if (t := _tic(name))} - known
    return {"planet": {t: list(planets[t].values()) for t in sorted(wanted, key=_order)},
            "inverted": {t: [] for t in sorted(nulls, key=_order)}}


def choose_new(toi: list[dict], audit: list[dict], null_hosts: list[str], used: set[str]
               ) -> dict[str, dict[str, list[dict]]]:
    """Stars of both arms that no earlier test of the joint search has seen, in a new fixed order."""
    def number(row: dict, key: str) -> float:
        return float(row[key] or 0.0)

    by_star: dict[str, list[dict]] = defaultdict(list)
    for row in toi:
        by_star[row["tid"]].append(row)
    spent = used | TRIAL | {t for r in audit if (t := _tic(r["source_group_id"]))}
    planets = {}
    for tic, rows in by_star.items():
        if tic in spent or any(r["tfopwg_disp"] not in ("PC", "CP", "KP") for r in rows):
            continue
        listed = [{"name": f"TOI-{r['toi']}", "period_days": number(r, "pl_orbper"),
                   "depth_ppm": number(r, "pl_trandep"), "duration_hours": number(r, "pl_trandurh")}
                  for r in rows if MIN_PERIOD <= number(r, "pl_orbper") <= MAX_PERIOD
                  and number(r, "pl_trandep") > 0 and number(r, "pl_trandurh") > 0]
        if listed:
            planets[tic] = listed
    nulls = {t for name in null_hosts if (t := _tic(name))} - spent - set(by_star)
    return {"planet": {t: planets[t] for t in sorted(planets, key=lambda t: _order(t, NEW_SEED))},
            "inverted": {t: [] for t in sorted(nulls, key=lambda t: _order(t, NEW_SEED))}}


def noise_ppm(product: ArchiveProduct) -> float | None:
    """The two-hour noise that the TESS pipeline states in the header of the file."""
    header = _get(product.data_uri, {"Range": "bytes=0-30000"})
    found = re.search(rb"CDPP2_0 =\s+([\d.]+)", header)
    return float(found.group(1)) if found else None


def one_sector_snr(planet: dict, noise: float) -> float:
    """Depth over noise, for the transits that fall in the 24 days of data of one sector."""
    return (planet["depth_ppm"] / noise * math.sqrt(planet["duration_hours"] / 2.0)
            * math.sqrt(max(1.0, 24.0 / planet["period_days"])))


def products(tic: str) -> list[ArchiveProduct]:
    """The star's SPOC two-minute light curves, by sector."""
    name = f"{int(tic):016d}"
    folders = "/".join(name[i:i + 4] for i in range(0, 16, 4))

    def one(sector: int) -> ArchiveProduct | None:
        query = urlencode({"list-type": 2, "prefix": f"tess/public/tid/s{sector:04d}/{folders}/"})
        keys = re.findall(rf"<Key>([^<]*/tess\d+-s{sector:04d}-{name}-\d+-s_lc\.fits)</Key>",
                          _get(f"{BUCKET}/?{query}").decode("utf-8"))
        if not keys:
            return None
        key = min(keys)
        return ArchiveProduct(f"{BUCKET}/{key}", key.rsplit("/", 1)[1], "TESS", tic, sector, "SPOC")

    with ThreadPoolExecutor(12) as pool:
        return [p for p in pool.map(one, range(1, LAST_SECTOR + 1)) if p]


def fetch(tic: str, arm: str, planets: list[dict], out: Path, existing: dict[str, Path],
          sectors: int, half: str | None = None) -> dict:
    note = out / "stars" / f"{arm}_{tic}.json"
    if note.exists():
        return json.loads(note.read_text(encoding="utf-8"))
    for attempt in range(4):
        try:
            found = products(tic)
            if len(found) >= 2 and any("depth_ppm" in p for p in planets):
                noise = noise_ppm(found[0])
                planets = [p | {"expected_snr": one_sector_snr(p, noise) if noise else None}
                           for p in planets]
                if not any(p["expected_snr"] and EXPECTED_SNR[0] <= p["expected_snr"]
                           <= EXPECTED_SNR[1] for p in planets):
                    found = found[:1]  # outside the range: counted as a star that does not qualify
            index = np.unique(np.linspace(0, len(found) - 1, min(sectors, len(found))).round())
            files = []
            for product in ([found[int(i)] for i in index] if len(found) >= 2 else []):
                path = existing.get(product.filename, out / "fits" / product.filename)
                if not path.exists():
                    with tempfile.TemporaryDirectory(dir=out) as scratch:
                        temporary = Path(scratch) / product.filename
                        with urlopen(product.data_uri, timeout=120) as reply:
                            temporary.write_bytes(reply.read())
                        verify_downloaded_product(product, temporary)
                        temporary.replace(path)
                files.append({"path": str(path.resolve()), "sector": product.observation,
                              "sha256": verify_downloaded_product(product, path)})
            star = {"star_id": tic, "arm": arm, "half": half or _half(tic), "planets": planets,
                    "sectors_available": len(found), "files": files}
            note.write_text(json.dumps(star), encoding="utf-8")
            return star
        except Exception as error:  # archive failures of many types; retried, then counted
            LOGGER.warning("TIC %s attempt %d: %s", tic, attempt + 1, error)
    return {"failed": tic}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--null", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--half", choices=HALVES, default="design")
    parser.add_argument("--stars", type=int, default=120, help="per arm, with two sectors or more")
    parser.add_argument("--sectors", type=int, default=6, help="at most this many per star")
    parser.add_argument("--existing", type=Path, help="folder that may already hold the files")
    parser.add_argument("--downloads", type=int, default=4, help="stars fetched at the same time")
    parser.add_argument("--toi", type=Path, help="table of TESS objects of interest: new stars only")
    parser.add_argument("--used", type=Path, nargs="*", default=[], help="samples to leave out")
    args = parser.parse_args()
    if bool(args.toi) != bool(args.used) or (args.toi and args.half != "confirm"):
        parser.error("--toi needs --used and --half confirm")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for folder in ("stars", "fits"):
        (args.out / folder).mkdir(parents=True, exist_ok=True)
    existing = ({name: Path(root) / name for root, _, names in os.walk(args.existing)
                 for name in names if name.endswith("_lc.fits")} if args.existing else {})
    audit = _rows(args.audit)
    hosts = [r["host_id"] for f in args.null for r in _rows(f / "vetting_rows.jsonl")]
    if args.toi:
        with args.toi.open(encoding="utf-8", newline="") as stream:
            table = list(csv.DictReader(stream))
        used = {s["star_id"] for path in args.used
                for s in json.loads(path.read_text(encoding="utf-8"))["stars"]}
        chosen = choose_new(table, audit, hosts, used)
    else:
        chosen = choose(audit, hosts)
    stars: list[dict] = []
    for arm in ARMS:
        pool = [t for t in chosen[arm] if args.toi or _half(t) == args.half]
        kept: list[dict] = []
        with ThreadPoolExecutor(args.downloads) as threads:
            while pool and len(kept) < args.stars:
                size = min(args.stars - len(kept), 4 * args.downloads)
                batch, pool = pool[:size], pool[size:]
                found = list(threads.map(lambda t, arm=arm: fetch(
                    t, arm, chosen[arm][t], args.out, existing, args.sectors,
                    args.half if args.toi else None), batch))
                failed = [f["failed"] for f in found if "failed" in f]
                if failed:
                    raise SystemExit(f"{len(failed)} stars could not be fetched; run again: "
                                     f"{failed[:10]}")
                kept += [f for f in found if f["files"]]
                LOGGER.info("%s: %d stars, %d left to look at", arm, len(kept), len(pool))
        stars += kept
    path = args.out / f"{args.half}_sample.json"
    path.write_text(json.dumps({
        "schema": "multisector_sample.v1", "seed": NEW_SEED if args.toi else SEED, "half": args.half,
        "expected_snr": EXPECTED_SNR, "sectors": args.sectors,
        "audit_sha256": hashlib.sha256(args.audit.read_bytes()).hexdigest(),
        "toi_sha256": hashlib.sha256(args.toi.read_bytes()).hexdigest() if args.toi else None,
        "stars": stars},
        indent=1), encoding="utf-8")
    LOGGER.info("%s sha256 %s", dict(Counter(s["arm"] for s in stars)),
                hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
