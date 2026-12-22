"""Freeze and download a representative substrate of TESS 2-minute light curves for injections.

The completeness map must describe the detector on the stars it will be used on. The development
cohort is a poor substrate: its stars were chosen because they host catalogued eclipsing binaries
or TOIs, so their own signals dominate the noise (a pilot on 28 of them found robust scatter from
380 ppm to 19% and strong own signals in 20 of 28). This script draws SPOC 2-minute light curves
uniformly at random (deterministic hash order) from the observations of a fixed list of sectors,
one product per star, and excludes every TIC that appears anywhere in the development manifest,
so no held-out or spent source can be injected into.

Run on a machine with MAST access (it downloads about 2 MB per product):

    uv run python scripts/build_completeness_substrate.py \
        --development .transiteye-workspace/colab/TransitEye-FITS/development.json \
        --out .transiteye-workspace/completeness_substrate --per-sector 80

Output: ``<out>/substrate_manifest.json`` (products with relative_path and expected_sha256,
split "completeness_substrate") and the FITS files under ``<out>/fits/xx/<sha256>.fits``.
Rerunning resumes and verifies existing files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import tempfile
import time
from pathlib import Path

LOGGER = logging.getLogger("completeness_substrate")
DEFAULT_SECTORS = (14, 27, 40, 55, 67)
SEED = "completeness-substrate-v1"
OBS_PATTERN = re.compile(r"^tess\d{13}-s(\d{4})-(\d{16})-\d{4}-s$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _excluded_tics(development: Path) -> set[int]:
    manifest = json.loads(development.read_text())
    tics: set[int] = set()
    for product in manifest.get("products", []):
        try:
            tics.add(int(product["target_id"]))
        except (KeyError, TypeError, ValueError):
            continue
    for group in manifest.get("excluded_prior_partition_groups", {}):
        digits = re.sub(r"\D", "", str(group))
        if digits:
            tics.add(int(digits))
    return tics


def _retry(call, what: str, attempts: int = 6):
    """Call a MAST request with exponential backoff; return None after the last failure."""
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except Exception as exc:  # astroquery raises several unrelated exception types
            wait = min(300, 10 * 2 ** (attempt - 1))
            LOGGER.warning("%s failed (attempt %d/%d): %s; retrying in %d s", what, attempt,
                           attempts, exc, wait)
            if attempt < attempts:
                time.sleep(wait)
    return None


def _write_manifest(path: Path, args: argparse.Namespace, excluded: int, products: list) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "schema": "completeness_substrate.v1", "seed": SEED, "sectors": args.sectors,
        "per_sector": args.per_sector, "excluded_development_tics": excluded,
        "products": products,
    }, indent=1))
    temporary.replace(path)


def _order(obs_id: str) -> str:
    return hashlib.sha256(f"{SEED}:{obs_id}".encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sectors", type=int, nargs="+", default=list(DEFAULT_SECTORS))
    parser.add_argument("--per-sector", type=int, default=80)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[],
                        help="earlier substrate manifest whose stars must not be drawn again")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from astroquery.mast import Observations

    excluded = _excluded_tics(args.development)
    for path in args.exclude_manifest:
        excluded |= {int(p["target_id"]) for p in json.loads(path.read_text())["products"]}
    LOGGER.info("excluding %d TICs (development and earlier substrates)", len(excluded))
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "substrate_manifest.json"
    previous = {p["product_id"]: p for p in json.loads(manifest_path.read_text())["products"]} \
        if manifest_path.exists() else {}
    chosen_tics: set[int] = set()
    products: list[dict] = []
    for sector in args.sectors:
        table = _retry(lambda sector=sector: Observations.query_criteria(
            obs_collection="TESS", dataproduct_type="timeseries", provenance_name="SPOC",
            sequence_number=sector, t_exptime=120,
        ), f"sector {sector} query")
        if table is None:
            raise RuntimeError(f"MAST query for sector {sector} failed repeatedly")
        rows = []
        for row in table:
            match = OBS_PATTERN.match(str(row["obs_id"]))
            if match is None:
                continue
            tic = int(match.group(2))
            if tic in excluded:
                continue
            rows.append((str(row["obs_id"]), tic, row))
        rows.sort(key=lambda item: _order(item[0]))
        LOGGER.info("sector %d: %d eligible observations", sector, len(rows))
        taken = 0
        for obs_id, tic, row in rows:
            if taken >= args.per_sector:
                break
            if tic in chosen_tics:
                continue
            product_id = f"{obs_id}_lc"
            if product_id in previous and (args.out / previous[product_id]["relative_path"]).is_file():
                entry = previous[product_id]
                if _sha256(args.out / entry["relative_path"]) == entry["expected_sha256"]:
                    products.append(entry)
                    chosen_tics.add(tic)
                    taken += 1
                    continue
            obsid = str(row["obsid"])
            files = _retry(lambda obsid=obsid: Observations.get_product_list(obsid), f"{product_id} list")
            if files is None:
                continue
            files = [f for f in files if str(f["productFilename"]) == f"{product_id}.fits"]
            if not files:
                continue
            uri = str(files[0]["dataURI"])
            with tempfile.TemporaryDirectory(dir=args.out) as scratch:
                temporary = Path(scratch) / f"{product_id}.fits"
                def _download(uri: str = uri, temporary: Path = temporary) -> None:
                    status, message, _ = Observations.download_file(
                        uri, local_path=str(temporary), cache=False, verbose=False)
                    if status != "COMPLETE":
                        raise RuntimeError(f"{status}: {message}")

                if _retry(lambda: (_download(), True)[1], f"{product_id} download") is None:
                    continue
                digest = _sha256(temporary)
                relative = Path("fits") / digest[:2] / f"{digest}.fits"
                (args.out / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(temporary), args.out / relative)
            products.append({
                "product_id": product_id, "data_uri": uri, "relative_path": str(relative),
                "expected_sha256": digest, "source_group_id": f"tic-{tic}", "target_id": str(tic),
                "sector": sector, "split": "completeness_substrate", "label": None,
            })
            chosen_tics.add(tic)
            taken += 1
            _write_manifest(manifest_path, args, len(excluded), products)
            if taken % 20 == 0:
                LOGGER.info("sector %d: %d/%d", sector, taken, args.per_sector)
        _write_manifest(manifest_path, args, len(excluded), products)
    LOGGER.info("substrate: %d products; manifest sha256 %s", len(products),
                _sha256(manifest_path))


if __name__ == "__main__":
    main()
