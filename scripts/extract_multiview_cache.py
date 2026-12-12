"""Extract the multi-view candidate cache for the frozen event-matched development cohort.

Run from the directory that the manifest's ``relative_path`` entries are relative to (for the
Colab/Drive layout, the TransitEye-FITS folder). The matched products come either from the
training run's ``candidate_matching_results.parquet`` or from its extraction checkpoints.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from transiteye.evaluation.multiview_extraction import extract_multiview_cache


def _load_matches(matches: Path | None, checkpoints: Path | None) -> list[dict[str, Any]]:
    if (matches is None) == (checkpoints is None):
        raise SystemExit("Give exactly one of --matches or --sequence-checkpoints.")
    if matches is not None:
        import pyarrow.parquet as pq

        return pq.read_table(matches).to_pylist()
    rows = []
    for path in sorted(checkpoints.glob("*.json")):  # type: ignore[union-attr]
        result = json.loads(path.read_text(encoding="utf-8"))["result"]
        rows.append(result)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--matches", type=Path, help="candidate_matching_results.parquet")
    parser.add_argument("--sequence-checkpoints", type=Path, help="single-window extraction checkpoint directory")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="output .npz (a .json summary is written beside it)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="extract only the first N groups (smoke test)")
    parser.add_argument("--groups", type=Path, default=None, help="JSON list of source_group_id to extract")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    matches = _load_matches(args.matches, args.sequence_checkpoints)
    if args.groups is not None:
        wanted = set(json.loads(args.groups.read_text(encoding="utf-8")))
        matches = [row for row in matches if row["source_group_id"] in wanted]
    summary = extract_multiview_cache(
        args.manifest, matches, args.checkpoint_dir, args.output, workers=args.workers, limit=args.limit
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "failures"}, indent=2, sort_keys=True))
    print(json.dumps(summary["failures"][:20], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
