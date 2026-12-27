"""Freeze the real impostors and known planets on which vetting is measured (PLAN, Phase 3).

* ``binary``: catalogued eclipsing binaries of the development manifest, one light curve per star
  (lowest sector). Design stars come from the ``train`` partition, confirming stars from
  ``selection`` and ``calibration``.
* ``planet``: known planets that the audit's blind search found at their own period, one per star.
* ``rejected``: TESS objects of interest with the follow-up disposition FP (false positive) or FA
  (false alarm), on stars that hold no other object of interest and are in neither the development
  manifest nor a completeness substrate. Their SPOC two-minute light curve is downloaded.

Halves are fixed by a hash of the star's name. Rerunning resumes the downloads.

    uv run python scripts/build_impostor_sample.py --workspace .transiteye-workspace \
        --out .transiteye-workspace/impostors_v1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import re
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from transiteye.evaluation.impostors import half_of
from transiteye.io.lookup import ArchiveProduct, verify_downloaded_product

LOGGER = logging.getLogger("impostor_sample")
TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
# MAST's public copy of the archive. Its own query service took a minute or more per star.
BUCKET = "https://stpubdata.s3.amazonaws.com"
LAST_SECTOR = 110
QUERY = ("select toi,tid,tfopwg_disp,pl_orbper,pl_tranmid,pl_trandurh,pl_trandep,pl_rade,st_rad "
         "from toi")
MIN_PERIOD, MAX_PERIOD = 0.3, 13.0  # what a one-sector search covers


def _order(star: str) -> str:
    return hashlib.sha256(f"impostors-v1-order:{star}".encode()).hexdigest()


def _number(value: str | float | None) -> float:
    try:
        return float(value or 0.0)
    except ValueError:
        return 0.0


def _star(arm: str, product: dict, root: Path, half: str, event: dict, **extra) -> dict:
    return {"star_id": product["source_group_id"], "arm": arm, "half": half,
            "path": str(root / product["relative_path"]), "sha256": product["expected_sha256"],
            "sector": product["sector"], "period_days": float(event["period_days"]),
            "epoch_days": event["epoch_days"], "duration_hours": event["duration_hours"], **extra}


def catalogued(args: argparse.Namespace, manifest: dict, root: Path) -> list[dict]:
    first: dict[str, dict] = {}
    by_id = {p["product_id"]: p for p in manifest["products"]}
    for product in manifest["products"]:
        if product["label"] != "eclipse_like":
            continue
        events = [e for e in product["event_refs"]
                  if e.get("period_days") and MIN_PERIOD <= e["period_days"] <= MAX_PERIOD]
        known = first.get(product["source_group_id"])
        if events and (known is None or (product["sector"], product["product_id"])
                       < (known["sector"], known["product_id"])):
            first[product["source_group_id"]] = product | {"event_refs": events}
    stars = []
    for half, splits in (("design", ("train",)), ("confirm", ("selection", "calibration"))):
        pool = sorted((p for p in first.values() if p["split"] in splits),
                      key=lambda p: _order(p["source_group_id"]))[:args.binaries]
        for product in pool:
            event = product["event_refs"][0]
            stars.append(_star("binary", product, root, half, {
                "period_days": event["period_days"],
                "epoch_days": event["epoch_days_bjd_minus_2457000"],
                "duration_hours": event.get("duration_hours")}, disposition="EB"))
    best: dict[str, dict] = {}
    with args.audit.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("reason") == "recovered" and (
                    row["source_group_id"] not in best
                    or row["expected_snr"] > best[row["source_group_id"]]["expected_snr"]):
                best[row["source_group_id"]] = row
    for star, row in sorted(best.items()):
        stars.append(_star("planet", by_id[row["product_id"]], root, half_of(star), row,
                           disposition="planet"))
    return stars


def first_product(tic: int) -> ArchiveProduct | None:
    """The star's SPOC two-minute light curve from its lowest sector, if it has one."""
    name = f"{tic:016d}"
    folders = "/".join(name[i:i + 4] for i in range(0, 16, 4))
    for sector in range(1, LAST_SECTOR + 1):
        query = urlencode({"list-type": 2, "prefix": f"tess/public/tid/s{sector:04d}/{folders}/"})
        with urlopen(f"{BUCKET}/?{query}", timeout=60) as reply:
            keys = re.findall(rf"<Key>([^<]*/tess\d+-s{sector:04d}-{name}-\d+-s_lc\.fits)</Key>",
                              reply.read().decode("utf-8"))
        if keys:
            key = min(keys)
            return ArchiveProduct(f"{BUCKET}/{key}", key.rsplit("/", 1)[1], "TESS", str(tic),
                                  sector, "SPOC")
    return None


def rejected(args: argparse.Namespace, known: set[int]) -> list[dict]:
    table = args.out / "toi.csv"
    if not table.exists():
        with urlopen(f"{TAP}?{urlencode({'query': QUERY, 'format': 'csv'})}", timeout=300) as reply:
            table.write_bytes(reply.read())
    by_star: dict[int, list[dict]] = defaultdict(list)
    for row in csv.DictReader(io.StringIO(table.read_text(encoding="utf-8"))):
        by_star[int(row["tid"])].append(row)
    chosen = [rows[0] | {"tid": tic} for tic, rows in by_star.items()
              if len(rows) == 1 and tic not in known
              and rows[0]["tfopwg_disp"] in ("FP", "FA")
              and MIN_PERIOD <= _number(rows[0]["pl_orbper"]) <= MAX_PERIOD]
    chosen.sort(key=lambda r: _order(f"tic-{r['tid']}"))
    LOGGER.info("%d rejected objects of interest qualify", len(chosen))
    def fetch(row: dict) -> dict | None:
        tic = row["tid"]
        note = args.out / "stars" / f"{tic}.json"
        if note.exists():
            return json.loads(note.read_text(encoding="utf-8"))
        star = None
        for attempt in range(4):
            try:
                product = first_product(tic)
                if product is not None:
                    target = args.out / "fits" / product.filename
                    with tempfile.TemporaryDirectory(dir=args.out) as scratch:
                        temporary = Path(scratch) / product.filename
                        with urlopen(product.data_uri, timeout=120) as reply:
                            temporary.write_bytes(reply.read())
                        digest = verify_downloaded_product(product, temporary)
                        temporary.replace(target)
                    star = _star("rejected", {
                        "source_group_id": f"tic-{tic}", "relative_path": f"fits/{product.filename}",
                        "expected_sha256": digest, "sector": product.observation},
                        args.out.resolve(), half_of(f"tic-{tic}"), {
                            "period_days": row["pl_orbper"],
                            "epoch_days": _number(row["pl_tranmid"]) - 2457000.0,
                            "duration_hours": _number(row["pl_trandurh"]) or None},
                        disposition=row["tfopwg_disp"], toi=row["toi"])
                note.write_text(json.dumps(star), encoding="utf-8")
                return star
            except Exception as error:  # archive failures of many types; retried, then counted
                LOGGER.warning("TIC %s attempt %d: %s", tic, attempt + 1, error)
        return {"failed": tic}

    for folder in ("stars", "fits"):
        (args.out / folder).mkdir(exist_ok=True)
    with ThreadPoolExecutor(args.downloads) as pool:
        found = list(pool.map(fetch, chosen))
    failed = [f["failed"] for f in found if f and "failed" in f]
    if failed:
        raise SystemExit(f"{len(failed)} stars could not be fetched; run again: {failed[:10]}")
    LOGGER.info("%d of %d have a SPOC two-minute light curve",
                sum(f is not None for f in found), len(found))
    return [f for f in found if f]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binaries", type=int, default=400, help="per half")
    parser.add_argument("--downloads", type=int, default=16)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.audit = args.workspace / "audit_v2_mapv3" / "audit_rows_rescored.jsonl"
    args.out.mkdir(parents=True, exist_ok=True)
    root = (args.workspace / "colab" / "TransitEye-FITS").resolve()
    manifest = json.loads((root / "development.json").read_text(encoding="utf-8"))
    known = {int(p["target_id"]) for p in manifest["products"]}
    known |= {int("".join(c for c in g if c.isdigit()) or 0)
              for g in manifest["excluded_prior_partition_groups"]}
    for name in ("completeness_substrate", "completeness_substrate_v3_frozen"):
        substrate = json.loads((args.workspace / name / "substrate_manifest.json").read_text())
        known |= {int(p["target_id"]) for p in substrate["products"]}
    stars = catalogued(args, manifest, root) + rejected(args, known)
    path = args.out / "impostor_sample.json"
    path.write_text(json.dumps({
        "schema": "impostor_sample.v1", "period_days": [MIN_PERIOD, MAX_PERIOD],
        "development_sha256": hashlib.sha256((root / "development.json").read_bytes()).hexdigest(),
        "toi_sha256": hashlib.sha256((args.out / "toi.csv").read_bytes()).hexdigest(),
        "stars": stars}, indent=1), encoding="utf-8")
    counts: dict[str, int] = defaultdict(int)
    for star in stars:
        counts[f"{star['arm']}/{star['half']}/{star['disposition']}"] += 1
    LOGGER.info("%s sha256 %s", dict(counts), hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
