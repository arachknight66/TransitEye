"""Grouped nested cross-validation of the hybrid random forest on a cached candidate cohort.

Inputs are the artefacts written by ``scripts/train_labeled_candidate_sequence.py``:

* ``matched_candidate_sequences.npz``: one 3x256 candidate-centred sequence per matched source,
  with its label, partition and source group;
* ``candidate_matching_results.parquet``: the blind-search candidate behind each sequence.

All development partitions (train, calibration, selection) are pooled and split by source group
into outer folds; the fresh holdout is not in these files. The blocks scored are:

* ``depth``: the deepest median bin of each flux channel inside +/-1 candidate duration, in MAD
  units (clipped at 10 by the sequence builder). This is the "is it only depth?" control.
* ``detection``: blind-search quantities measured on the light curve (log10 period, duration,
  duty cycle, detection SNR and observed event count). These are measurements, not catalogue
  ephemerides; catalogue fields and identifiers are never features.
* ``bins``: the 768 sequence bins (the frozen same-candidate forest baseline's input).
* ``embedding``: out-of-fold penultimate activations of ``CandidateSequenceEmbedder``.

The CNN alone is scored on the same outer folds for comparison. Results, per-fold scores and
out-of-fold predictions go to ``--output-dir``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import confusion_matrix, f1_score

from transiteye.classification.hybrid import FeatureBlocks, _grouped_folds, nested_hybrid_cv
from transiteye.classification.sequence_embedder import CandidateSequenceEmbedder

LOGGER = logging.getLogger("hybrid_cv")
CLASSES = ("transit_like", "eclipse_like")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [math.nan, math.nan]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def _summary(y: np.ndarray, predicted: np.ndarray, per_fold: list[float]) -> dict[str, object]:
    cm = confusion_matrix(y, predicted, labels=[0, 1])
    tp, fn, fp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0])
    values = np.asarray(per_fold)
    return {
        "macro_f1_fold_mean": float(values.mean()),
        "macro_f1_fold_standard_error": float(values.std(ddof=1) / math.sqrt(values.size)),
        "macro_f1_per_fold": [float(v) for v in values],
        "macro_f1_pooled": float(f1_score(y, predicted, average="macro")),
        "confusion_matrix": cm.tolist(),
        "class_order": list(CLASSES),
        "transit_recall": [tp, tp + fn, *_wilson(tp, tp + fn)],
        "transit_precision": [tp, tp + fp, *_wilson(tp, tp + fp)],
        "eclipse_recall": [int(cm[1, 1]), int(cm[1].sum()), *_wilson(int(cm[1, 1]), int(cm[1].sum()))],
    }


def _detection_block(groups: np.ndarray, parquet: Path) -> np.ndarray:
    table = pq.read_table(parquet).to_pylist()
    by_group = {row["source_group_id"]: row["candidate"] for row in table if row["status"] == "matched"}
    rows = []
    for group in groups:
        c = by_group[str(group)]
        period = float(c["candidate_period_days"])
        duration_h = float(c["candidate_duration_hours"])
        rows.append(
            [
                math.log10(period),
                math.log10(duration_h),
                math.log10(duration_h / 24.0 / period),
                math.log10(max(float(c["candidate_detection_snr"]), 1e-3)),
                math.log10(max(float(c["candidate_observed_event_count"]), 1.0)),
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sequences", type=Path, required=True)
    parser.add_argument("--matching", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    data = np.load(args.sequences, allow_pickle=False)
    x = data["sequence"].astype(np.float32)
    y = np.asarray([CLASSES.index(str(label)) for label in data["label"]], dtype=np.int64)
    groups = np.asarray(data["source_group_id"]).astype(str)
    if len(set(groups)) != len(groups):
        raise RuntimeError("Expected one sequence per source group.")

    centre = slice(128 - 26, 128 + 27)  # +/-1 duration: the window spans 10 durations in 256 bins
    depth = np.stack([x[:, 0, centre].min(axis=1), x[:, 1, centre].min(axis=1)], axis=1).astype(np.float64)
    detection = _detection_block(groups, args.matching)
    tabular = FeatureBlocks(
        blocks={"depth": depth, "detection": detection, "bins": x.reshape(len(x), -1).astype(np.float64)},
        names={
            "depth": ("delivered_min_mad", "detrended_min_mad"),
            "detection": ("log10_period_d", "log10_duration_h", "log10_duty_cycle", "log10_snr", "log10_events"),
            "bins": tuple(f"b{i}" for i in range(x.shape[1] * x.shape[2])),
        },
    )
    block_sets = [
        ("depth",),
        ("detection",),
        ("bins",),
        ("embedding",),
        ("detection", "embedding"),
        ("depth", "detection", "embedding"),
    ]

    def factory() -> CandidateSequenceEmbedder:
        return CandidateSequenceEmbedder(seed=args.seed, device=args.device)

    scores = nested_hybrid_cv(
        tabular,
        y,
        groups.tolist(),
        sequences=x,
        embedder_factory=factory,
        block_sets=block_sets,
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
        seed=args.seed,
    )

    # The CNN alone on the same outer folds (same seed gives the same grouped assignment).
    cnn_prediction = np.full(len(y), -1, dtype=np.int64)
    cnn_per_fold, cnn_epochs = [], []
    for train_idx, val_idx in _grouped_folds(y, groups.tolist(), args.outer_splits, args.seed):
        embedder = factory().fit(x[train_idx], y[train_idx])
        cnn_prediction[val_idx] = embedder.logits(x[val_idx]).argmax(axis=1)
        cnn_per_fold.append(float(f1_score(y[val_idx], cnn_prediction[val_idx], average="macro")))
        cnn_epochs.append(embedder.selected_epoch)

    results: dict[str, object] = {
        "protocol": "grouped_nested_cv_on_pooled_development_partitions_v1",
        "sequences_sha256": _sha256(args.sequences),
        "matching_sha256": _sha256(args.matching),
        "rows": int(len(y)),
        "class_counts": {name: int((y == i).sum()) for i, name in enumerate(CLASSES)},
        "outer_splits": args.outer_splits,
        "inner_splits": args.inner_splits,
        "seed": args.seed,
        "fresh_holdout_opened": False,
        "scores": {"+".join(k): _summary(y, s.out_of_fold_prediction, s.macro_f1_per_fold) for k, s in scores.items()},
        "cnn_alone": {**_summary(y, cnn_prediction, cnn_per_fold), "selected_epochs": cnn_epochs},
        "elapsed_seconds": time.time() - started,
    }
    (args.output_dir / "hybrid_cv_report.json").write_text(json.dumps(results, indent=1))
    np.savez_compressed(
        args.output_dir / "hybrid_cv_predictions.npz",
        source_group_id=groups,
        label=y,
        cnn_alone=cnn_prediction,
        **{"+".join(k): s.out_of_fold_prediction for k, s in scores.items()},
    )
    LOGGER.info("wrote %s", args.output_dir / "hybrid_cv_report.json")


if __name__ == "__main__":
    main()
