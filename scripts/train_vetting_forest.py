"""Random forests on measured candidate scalars, alone or with out-of-fold CNN embeddings (hybrid).

* ``cv``: stratified 5-fold cross-validation inside the train partition (the folds of
  ``train_multiview_cnn.py``). For the hybrid, each train star's CNN log-odds comes from a
  network that never saw that star (``train_multiview_cnn.py oof``), so the forest is fitted on
  honest CNN outputs; the forest's own folds reuse them (standard stacking). Raw embeddings
  are not used: networks from different folds have unrelated embedding coordinates (a first
  attempt with them scored 0.49 macro-F1).
* ``final``: fit on the whole train partition and predict the held-out stars. The hybrid uses
  the held-out log-odds of the network trained on the whole train partition. Several forest
  seeds are saved as (seeds, n, 2) for ``evaluate_vetting_models.py``.

The forest settings are fixed in advance (500 trees, sqrt features, leaves of at least two
stars, no class weights) and are not tuned.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold

CLASSES = ["transit_like", "eclipse_like"]
SIGNAL_COUNT = 12


def forest(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=2, n_jobs=-1,
                                  random_state=seed)


def features(cache: Path, mode: str, block: str, embeddings: Path | None) -> tuple[np.ndarray, ...]:
    z = np.load(cache, allow_pickle=False)
    scalars = z[f"{mode}_scalars"].astype(np.float64)
    if block == "signal":
        scalars = scalars[:, :SIGNAL_COUNT]
    labels = np.array([CLASSES.index(str(v)) for v in z["label"]], dtype=np.int64)
    split, groups = z["split"].astype(str), z["source_group_id"].astype(str)
    train, held = np.flatnonzero(split == "train"), np.flatnonzero(split != "train")
    x_train, x_held = scalars[train], scalars[held]
    if embeddings is not None:
        e = np.load(embeddings, allow_pickle=False)
        if not (np.array_equal(e["source_group_id"].astype(str), groups) and np.array_equal(e["train_rows"], train)
                and np.array_equal(e["held_rows"], held)):
            raise SystemExit("Embedding file is not aligned with the cache")
        # The CNN's eclipse-like log-odds, not its embedding: each out-of-fold network has its
        # own arbitrary embedding coordinates, so embeddings from different folds are not on a
        # common axis, while the log-odds mean the same thing for every network.
        def log_odds(p: np.ndarray) -> np.ndarray:
            return (np.log(np.clip(p[:, 1], 1e-6, 1)) - np.log(np.clip(p[:, 0], 1e-6, 1)))[:, None]

        x_train = np.hstack([x_train, log_odds(e["oof_probabilities"])])
        x_held = np.hstack([x_held, log_odds(e["held_probabilities"])])
    return x_train, labels[train], x_held, labels[held], split[held], groups[held]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["cv", "final"])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--input-mode", default="multi", choices=["multi", "single"])
    parser.add_argument("--block", default="all", choices=["all", "signal"])
    parser.add_argument("--embeddings", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    x_train, y_train, x_held, y_held, split_held, groups_held = features(
        args.cache, args.input_mode, args.block, args.embeddings)
    if args.mode == "cv":
        p = np.zeros((y_train.size, 2))
        for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(x_train, y_train)):
            p[te] = forest(fold).fit(x_train[tr], y_train[tr]).predict_proba(x_train[te])
        pred = p.argmax(1)
        row = dict(name=args.name, input_mode=args.input_mode, block=args.block,
                   embeddings=str(args.embeddings) if args.embeddings else None,
                   f1=float(f1_score(y_train, pred, average="macro")),
                   logloss=float(log_loss(y_train, np.clip(p, 1e-6, 1))),
                   transit_recall=float((pred[y_train == 0] == 0).mean()),
                   transit_precision=float((y_train[pred == 0] == 0).mean()))
        with args.out.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row))
        return
    runs = np.stack([forest(1000 + s).fit(x_train, y_train).predict_proba(x_held) for s in range(args.seeds)])
    np.savez_compressed(args.out, source_group_id=groups_held, split=split_held, label=y_held, probabilities=runs)


if __name__ == "__main__":
    main()
