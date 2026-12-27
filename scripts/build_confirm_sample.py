"""Freeze the stars of Phase 3's confirming run (PLAN, "Trust a candidate").

They are the confirm half of ``impostor_sample.json`` plus new random stars whose light curves are
turned upside down. The random stars are SPOC two-minute targets drawn in hash order from a fixed
list of sectors, one light curve per star. A star is not drawn if the development manifest, an
earlier completeness substrate or the impostor sample holds it, or if its file lacks the star's
radius, log g or temperature (as in the earlier inverted sets). Rerunning resumes.

    uv run python scripts/build_confirm_sample.py --workspace .transiteye-workspace \
        --sample .transiteye-workspace/impostors_v1/impostor_sample.json \
        --out .transiteye-workspace/impostors_v1/confirm_sample
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree

from transiteye.io.fits import read_tess_light_curve
from transiteye.io.lookup import ArchiveProduct, verify_downloaded_product

LOGGER = logging.getLogger("confirm_sample")
BUCKET = "https://stpubdata.s3.amazonaws.com"
SECTORS = (20, 37, 49, 63, 80)
KEY = re.compile(r"^tess/public/tid/s\d{4}/.*/tess\d+-s(\d{4})-(\d{16})-\d+-s_lc\.fits$")
NAMESPACE = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def _order(tic: int) -> str:
    return hashlib.sha256(f"impostors-confirm-inverted-v1:{tic}".encode()).hexdigest()


def _get(url: str, attempts: int = 5) -> bytes:
    for attempt in range(1, attempts + 1):
        try:
            with urlopen(url, timeout=120) as reply:
                return reply.read()
        except OSError as error:
            LOGGER.warning("attempt %d of %d: %s", attempt, attempts, error)
    raise SystemExit(f"Could not fetch {url}; run again.")


def light_curves(sector: int) -> dict[int, str]:
    """Bucket key of every two-minute light curve of a sector, by TIC number."""
    found: dict[int, str] = {}
    query = {"list-type": 2, "prefix": f"tess/public/tid/s{sector:04d}/"}
    while True:
        page = ElementTree.fromstring(_get(f"{BUCKET}/?{urlencode(query)}"))
        for item in page.iter(f"{NAMESPACE}Key"):
            match = KEY.match(item.text or "")
            if match and int(match[1]) == sector:
                found[int(match[2])] = str(item.text)
        token = page.findtext(f"{NAMESPACE}NextContinuationToken")
        if not token:
            return found
        query["continuation-token"] = token


def _used(workspace: Path, sample: dict) -> set[int]:
    manifest = json.loads(
        (workspace / "colab" / "TransitEye-FITS" / "development.json").read_text(encoding="utf-8"))
    used = {int(p["target_id"]) for p in manifest["products"]}
    used |= {int("".join(c for c in g if c.isdigit()) or 0)
             for g in manifest["excluded_prior_partition_groups"]}
    for path in workspace.glob("completeness_substrate*/substrate_manifest.json"):
        used |= {int(p["target_id"]) for p in json.loads(path.read_text())["products"]}
    return used | {int(s["star_id"].removeprefix("tic-")) for s in sample["stars"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True, help="impostor_sample.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-sector", type=int, default=100)
    parser.add_argument("--downloads", type=int, default=16)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sample = json.loads(args.sample.read_text(encoding="utf-8"))
    used = _used(args.workspace, sample)
    LOGGER.info("%d stars were used before", len(used))
    fits = args.out.resolve() / "fits"
    fits.mkdir(parents=True, exist_ok=True)

    def fetch(item: tuple[int, int, str]) -> dict | None:
        sector, tic, key = item
        product = ArchiveProduct(f"{BUCKET}/{key}", key.rsplit("/", 1)[1], "TESS", str(tic),
                                 sector, "SPOC")
        path = fits / product.filename
        if not path.exists():
            partial = path.with_suffix(".partial")
            partial.write_bytes(_get(product.data_uri))
            partial.replace(path)
        digest = verify_downloaded_product(product, path)
        metadata = read_tess_light_curve(path).metadata
        for name in ("radius", "logg", "teff"):
            try:
                if not float(metadata.get(name) or "nan") > 0:
                    return None
            except ValueError:
                return None
        return {"star_id": f"tic-{tic}", "arm": "inverted", "half": "confirm", "path": str(path),
                "sha256": digest, "sector": sector, "period_days": None, "epoch_days": None,
                "duration_hours": None, "disposition": "inverted"}

    stars: list[dict] = []
    for sector in SECTORS:
        eligible = {t: k for t, k in light_curves(sector).items() if t not in used}
        queue = sorted(eligible, key=_order)
        LOGGER.info("sector %d: %d eligible stars", sector, len(queue))
        taken: list[dict] = []
        while queue and len(taken) < args.per_sector:
            batch, queue = queue[:args.downloads], queue[args.downloads:]
            with ThreadPoolExecutor(args.downloads) as pool:
                taken += [s for s in pool.map(fetch, [(sector, t, eligible[t]) for t in batch]) if s]
        stars += taken[:args.per_sector]
        used |= set(eligible) & {int(s["star_id"][4:]) for s in taken}
        LOGGER.info("sector %d: %d stars", sector, min(len(taken), args.per_sector))
    confirm = [s for s in sample["stars"] if s["half"] == "confirm"]
    path = args.out / "confirm_sample.json"
    path.write_text(json.dumps({
        "schema": "impostor_sample.v1", "sectors": SECTORS, "per_sector": args.per_sector,
        "impostor_sample_sha256": hashlib.sha256(args.sample.read_bytes()).hexdigest(),
        "stars": confirm + stars}, indent=1), encoding="utf-8")
    LOGGER.info("%d catalogued and %d inverted stars; sha256 %s", len(confirm), len(stars),
                hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
