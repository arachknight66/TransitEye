"""Rebuild the files shipped inside the package from the frozen map v3 run and one SPOC product.

    uv run python scripts/build_packaged_data.py --run <completeness_v3_frozen> --sample <s_lc.fits>

* ``completeness_v3/completeness.json`` is the run's summary, copied byte for byte.
* ``completeness_v3/matched_trials.json`` holds the four numbers per trial that the similar-star
  estimate needs, and the search settings the map was measured with.
* ``sample_wasp154_s0092.fits.gz`` keeps the SPOC product's headers and the columns the reader uses.
  Values are unchanged; the other columns and the aperture image are left out to keep it small.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from dataclasses import fields
from pathlib import Path

import pyarrow.parquet as pq
from astropy.io import fits

from transiteye.data import (
    COMPLETENESS_SHA256,
    MAP_DIRECTORY,
    MAP_SETTING_NAMES,
    SAMPLE_PATH,
    SAMPLE_SOURCE_SHA256,
)
from transiteye.domain.models import AnalysisSettings

COLUMNS = ("TIME", "CADENCENO", "SAP_FLUX", "SAP_FLUX_ERR", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR",
           "QUALITY", "MOM_CENTR1", "MOM_CENTR2")


def _verified(path: Path, expected: str) -> bytes:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"{path} is not the frozen input.")
    return content


def build_map(run: Path) -> None:
    summary = _verified(run / "completeness.json", COMPLETENESS_SHA256)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))["settings"]
    settings = AnalysisSettings(**config)
    names = {f.name for f in fields(settings)}
    hosts = json.loads((run / "substrate.json").read_text(encoding="utf-8"))["hosts"]
    scale = {h["host_id"]: h["radius_rsun"] ** 2 * h["noise_ppm"] for h in hosts}
    rows = pq.read_table(run / "trials.parquet", columns=[
        "trial_id", "host_id", "period_bin", "radius_bin", "recovered", "failure", "excluded",
    ]).to_pylist()
    trials = [[r["period_bin"], r["radius_bin"], float(f"{scale[r['host_id']]:.6g}"),
               int(r["recovered"])]
              for r in sorted(rows, key=lambda r: r["trial_id"])
              if r["failure"] is None and not r["excluded"] and r["host_id"] in scale]
    document = {
        "completeness_sha256": COMPLETENESS_SHA256,
        "columns": ["period_bin", "radius_bin", "radius_rsun_squared_times_noise_ppm", "recovered"],
        "search_settings": {n: getattr(settings, n) for n in MAP_SETTING_NAMES if n in names},
        "trials": trials,
    }
    MAP_DIRECTORY.mkdir(parents=True, exist_ok=True)
    (MAP_DIRECTORY / "completeness.json").write_bytes(summary)
    (MAP_DIRECTORY / "matched_trials.json").write_text(
        json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


def build_sample(product: Path) -> None:
    content = _verified(product, SAMPLE_SOURCE_SHA256)
    with fits.open(io.BytesIO(content), memmap=False) as hdul:
        primary, table = hdul[0], hdul[1]
        kept = fits.BinTableHDU.from_columns(
            fits.ColDefs([table.columns[name] for name in COLUMNS]), name="LIGHTCURVE")
        structural = ("XTENSION", "BITPIX", "NAXIS", "PCOUNT", "GCOUNT", "TFIELDS", "TTYPE", "TFORM",
                      "TUNIT", "TDISP", "TNULL", "CHECKSUM", "DATASUM", "EXTNAME", "COMMENT", "")
        for card in table.header.cards:
            root = card.keyword.rstrip("0123456789")
            if card.keyword not in structural and root not in structural and card.keyword not in kept.header:
                kept.header.append(card)
        head = primary.header.copy()
        for keyword in ("CHECKSUM", "DATASUM"):
            head.remove(keyword, ignore_missing=True)
        head.add_history("Reduced copy for TransitEye: unused columns and the aperture removed.")
        head.add_history(f"Source SHA-256 {SAMPLE_SOURCE_SHA256}")
        plain = io.BytesIO()
        fits.HDUList([fits.PrimaryHDU(header=head), kept]).writeto(plain)
    packed = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=packed, mtime=0, compresslevel=9) as stream:
        stream.write(plain.getvalue())
    SAMPLE_PATH.write_bytes(packed.getvalue())
    print("sample sha256", hashlib.sha256(packed.getvalue()).hexdigest())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, help="output of the frozen completeness v3 run")
    parser.add_argument("--sample", type=Path, help="SPOC light curve of TIC 857186, sector 92")
    args = parser.parse_args()
    if args.run:
        build_map(args.run)
    if args.sample:
        build_sample(args.sample)


if __name__ == "__main__":
    main()
