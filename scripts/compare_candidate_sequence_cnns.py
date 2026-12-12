"""Compare candidate-sequence CNNs on the held-out selection and calibration stars.

Reads the probabilities written by ``tune_candidate_sequence_cnn.py final`` (seed runs are
averaged into an ensemble) and, optionally, a frozen v1 state for reference. Reports macro-F1 with
bootstrap intervals, Wilson intervals for transit recall and precision, log-loss, a temperature
fitted on the calibration stars with the resulting selection ECE, and paired comparisons (exact
McNemar test, paired-bootstrap macro-F1 difference) for the requested model pairs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score, log_loss

from transiteye.classification.sequence_model import CandidateSequenceCNN

RNG = np.random.default_rng(0)


def _wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [math.nan, math.nan]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def _temperature(p: np.ndarray, y: np.ndarray) -> float:
    logp = np.log(np.clip(p, 1e-7, 1))

    def loss(t: float) -> float:
        q = np.exp(logp / t)
        q /= q.sum(1, keepdims=True)
        return float(log_loss(y, np.clip(q, 1e-7, 1), labels=[0, 1]))

    return float(minimize_scalar(loss, bounds=(0.05, 20), method="bounded").x)


def _ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf, correct = p.max(1), p.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            total += s.mean() * abs(correct[s].mean() - conf[s].mean())
    return float(total)


def _stats(p: np.ndarray, y: np.ndarray) -> dict[str, object]:
    pred = p.argmax(1)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    boots = [
        f1_score(y[i], pred[i], average="macro")
        for i in (RNG.integers(0, len(y), len(y)) for _ in range(4000))
    ]
    return {
        "n": int(len(y)),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "macro_f1_boot95": [round(float(v), 4) for v in np.percentile(boots, [2.5, 97.5])],
        "confusion_matrix": cm.tolist(),
        "transit_recall": [int(cm[0, 0]), int(cm[0].sum()), *_wilson(int(cm[0, 0]), int(cm[0].sum()))],
        "transit_precision": [int(cm[0, 0]), int(cm[:, 0].sum()), *_wilson(int(cm[0, 0]), int(cm[:, 0].sum()))],
        "eclipse_recall": [int(cm[1, 1]), int(cm[1].sum())],
        "log_loss": round(float(log_loss(y, np.clip(p, 1e-7, 1), labels=[0, 1])), 4),
    }


def _paired(pa: np.ndarray, pb: np.ndarray, y: np.ndarray) -> dict[str, object]:
    a, b = pa.argmax(1), pb.argmax(1)
    only_a = int(((a == y) & (b != y)).sum())
    only_b = int(((b == y) & (a != y)).sum())
    diffs = [
        f1_score(y[i], a[i], average="macro") - f1_score(y[i], b[i], average="macro")
        for i in (RNG.integers(0, len(y), len(y)) for _ in range(4000))
    ]
    return {
        "first_right_second_wrong": only_a,
        "second_right_first_wrong": only_b,
        "mcnemar_exact_p": float(binomtest(only_a, only_a + only_b).pvalue) if only_a + only_b else 1.0,
        "macro_f1_difference": round(float(np.mean(diffs)), 4),
        "macro_f1_difference_boot95": [round(float(v), 4) for v in np.percentile(diffs, [2.5, 97.5])],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--probabilities", type=Path, required=True)
    parser.add_argument("--sequences", type=Path, help="needed with --v1-state")
    parser.add_argument("--v1-state", type=Path, help="frozen labeled_candidate_sequence_cnn_binary_v1 state")
    parser.add_argument("--pair", nargs=2, action="append", default=[], metavar=("FIRST", "SECOND"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    data = np.load(args.probabilities, allow_pickle=False)
    split, y = data["split"], data["label"]
    models = {
        name: data[name].mean(axis=0)
        for name in data.files
        if name not in {"split", "label", "source_group_id"}
    }
    if args.v1_state is not None:
        sequences = np.load(args.sequences, allow_pickle=False)
        held = sequences["split"] != "train"
        if not np.array_equal(sequences["source_group_id"][held], data["source_group_id"]):
            raise RuntimeError("Held-out rows of the sequence cache do not match the probabilities.")
        model = CandidateSequenceCNN(2)
        model.load_state_dict(torch.load(args.v1_state, map_location="cpu"))
        model.eval()
        with torch.no_grad():
            models["v1"] = model(torch.from_numpy(sequences["sequence"][held].astype(np.float32))).softmax(1).numpy()

    report: dict[str, object] = {"models": {}, "paired": {}}
    calibration = split == "calibration"
    for name, p in models.items():
        entry = {
            part: _stats(p[mask], y[mask])
            for part, mask in (
                ("selection", split == "selection"),
                ("calibration", calibration),
                ("pooled", np.ones(len(y), dtype=bool)),
            )
        }
        t = _temperature(p[calibration], y[calibration])
        q = np.exp(np.log(np.clip(p[~calibration], 1e-7, 1)) / t)
        q /= q.sum(1, keepdims=True)
        entry["temperature_from_calibration"] = round(t, 3)
        entry["selection_ece10_after_temperature"] = round(_ece(q, y[~calibration]), 4)
        report["models"][name] = entry
    for first, second in args.pair:
        report["paired"][f"{first}_vs_{second}"] = _paired(models[first], models[second], y)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
