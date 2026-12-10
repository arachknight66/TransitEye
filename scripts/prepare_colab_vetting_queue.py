"""Join ExoFOP variability/instrumental dispositions with same-sector SPOC products."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

TARGET = re.compile(r"(tess\d+-s(\d+)-(\d+)-\d+-s_lc\.fits)")
PROPOSED = {"V": "stellar_variability", "IS": "other_artifact"}


def build_queue(catalog: Path, inventories: Path) -> dict:
    events = defaultdict(list)
    with catalog.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["TESS Disposition"] in PROPOSED:
                events[row["TIC ID"]].append(row)
    available = defaultdict(set)
    files = sorted(inventories.glob("tesscurl_sector_*_lc.sh"))
    if not files:
        raise ValueError("No SPOC inventories found")
    for path in files:
        with path.open() as stream:
            for line in stream:
                match = TARGET.search(line)
                if match and (tic := str(int(match[3]))) in events:
                    available[tic, int(match[2])].add(match[1])
    rows = []
    for tic, records in sorted(events.items()):
        for record in records:
            sectors = {int(s) for s in record["Sectors"].split(",") if s.strip().isdigit()}
            products = sorted({p for s in sectors for p in available[tic, s]})
            rows.append(dict(tic=tic, toi=record["TOI"], proposed_class=PROPOSED[record["TESS Disposition"]],
                             followup=record["TFOPWG Disposition"], notes=record["Comments"],
                             period_days=record["Period (days)"], epoch_bjd=record["Epoch (BJD)"],
                             duration_hours=record["Duration (hours)"], sectors=sorted(sectors),
                             archive_products=products, review_status="pending", training_label=None))
    return {"schema_version": 1, "catalog_sha256": hashlib.sha256(catalog.read_bytes()).hexdigest(),
            "events": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "inventories", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(build_queue(args.catalog, args.inventories), indent=2))
