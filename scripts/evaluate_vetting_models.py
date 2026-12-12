"""Compare vetting models on the untouched held-out stars: accuracy, uncertainty and reliability.

Every model is given as ``name=path`` to an ``.npz`` with ``source_group_id``, ``split``,
``label`` (0 transit-like, 1 eclipse-like) and either ``probabilities`` or one named array of
shape (seeds, n, 2) or (n, 2) (``--key name=array`` selects it). Rows are aligned by
``source_group_id``; only stars present for every model are scored, and the count is reported.

Reported per model:

* macro-F1 (pooled selection + calibration, and per partition) with a stratified bootstrap 95%
  interval, transit-like recall and precision with Wilson intervals, log-loss and Brier score;
* calibration: a temperature fitted on the calibration partition only, then expected calibration
  error (10 bins) on the selection partition before and after scaling;
* seed stability: macro-F1 of each seed's model alone;
* strata from the multi-view cache scalars: detection SNR, depth, duration, sectors stacked;
* paired comparison with the reference model: exact McNemar test and paired-bootstrap delta-F1.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, stats
from sklearn.metrics import f1_score, log_loss

BOOTSTRAP = 4000
SEED = 20261213


def wilson(successes: int, total: int) -> list[float]:
    if total == 0:
        return [math.nan, math.nan]
    z = 1.959964
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [centre - half, centre + half]


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    return float(f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0))


def bootstrap_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Resample within each class so every replicate keeps the observed class counts."""
    parts = [rng.choice(np.flatnonzero(y == c), size=int(np.sum(y == c))) for c in (0, 1)]
    return np.concatenate(parts)


def interval(y: np.ndarray, pred: np.ndarray, rng: np.random.Generator) -> list[float]:
    draws = [macro_f1(y[i], pred[i]) for i in (bootstrap_indices(y, rng) for _ in range(BOOTSTRAP))]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def fit_temperature(p: np.ndarray, y: np.ndarray) -> float:
    logit = np.log(np.clip(p[:, 1], 1e-7, 1)) - np.log(np.clip(p[:, 0], 1e-7, 1))

    def loss(log_t: float) -> float:
        q = 1 / (1 + np.exp(-logit / math.exp(log_t)))
        return float(log_loss(y, np.clip(np.c_[1 - q, q], 1e-7, 1), labels=[0, 1]))

    return float(math.exp(optimize.minimize_scalar(loss, bounds=(-3, 3), method="bounded").x))


def apply_temperature(p: np.ndarray, t: float) -> np.ndarray:
    logit = np.log(np.clip(p[:, 1], 1e-7, 1)) - np.log(np.clip(p[:, 0], 1e-7, 1))
    q = 1 / (1 + np.exp(-logit / t))
    return np.c_[1 - q, q]


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    confidence, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0.5, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        inside = (confidence > lo) & (confidence <= hi) if lo > 0.5 else (confidence >= lo) & (confidence <= hi)
        if inside.any():
            total += inside.mean() * abs(float((pred[inside] == y[inside]).mean()) - float(confidence[inside].mean()))
    return total


def load_model(path: Path, key: str | None) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    names = [k for k in z.files if k not in {"source_group_id", "split", "label"}]
    chosen = key or ("probabilities" if "probabilities" in names else names[0])
    p = z[chosen].astype(np.float64)
    seeds = p if p.ndim == 3 else p[None]
    return {"source_group_id": z["source_group_id"].astype(str), "split": z["split"].astype(str),
            "label": z["label"].astype(np.int64), "seeds": seeds}


def summarise(name: str, seeds: np.ndarray, y: np.ndarray, split: np.ndarray, rng: np.random.Generator,
              strata: dict[str, np.ndarray]) -> dict[str, Any]:
    p = seeds.mean(0)
    pred = p.argmax(1)
    calibration, selection = split == "calibration", split == "selection"
    t = fit_temperature(p[calibration], y[calibration])
    scaled = apply_temperature(p, t)
    transit = y == 0
    tp = int(np.sum(pred[transit] == 0))
    predicted_transit = int(np.sum(pred == 0))
    out: dict[str, Any] = {
        "stars": int(y.size),
        "macro_f1": macro_f1(y, pred),
        "macro_f1_95": interval(y, pred, rng),
        "selection_macro_f1": macro_f1(y[selection], pred[selection]),
        "calibration_macro_f1": macro_f1(y[calibration], pred[calibration]),
        "transit_recall": [tp, int(transit.sum()), *wilson(tp, int(transit.sum()))],
        "transit_precision": [tp, predicted_transit, *wilson(tp, predicted_transit)],
        "eclipse_recall": float(np.mean(pred[~transit] == 1)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1), labels=[0, 1])),
        "brier": float(np.mean((p[:, 1] - y) ** 2)),
        "temperature_from_calibration": t,
        "selection_ece_raw": ece(p[selection], y[selection]),
        "selection_ece_scaled": ece(scaled[selection], y[selection]),
        "seed_macro_f1": [macro_f1(y, s.argmax(1)) for s in seeds],
        "strata": {},
    }
    for stratum, values in strata.items():
        # Tercile edges of the transit-like stars, so each bin holds transits to score.
        edges = np.unique(np.quantile(values[transit], [0, 1 / 3, 2 / 3, 1])) if stratum != "sectors" else None
        if edges is not None:
            edges[0], edges[-1] = min(edges[0], values.min()), max(edges[-1], values.max())
        groups = (
            {"1 sector": values == 1, "2+ sectors": values >= 2}
            if stratum == "sectors"
            else {f"{lo:.2f}..{hi:.2f}": (values >= lo) & (values <= hi) for lo, hi in zip(edges[:-1], edges[1:], strict=True)}
        )
        out["strata"][stratum] = {
            label: {"stars": int(m.sum()), "transits": int((m & transit).sum()), "macro_f1": macro_f1(y[m], pred[m]),
                    "transit_recall": [int(np.sum(pred[m & transit] == 0)), int((m & transit).sum())],
                    "eclipse_recall": [int(np.sum(pred[m & ~transit] == 1)), int((m & ~transit).sum())]}
            for label, m in groups.items() if m.any()
        }
    return out


def paired(y: np.ndarray, a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    right_a, right_b = a == y, b == y
    only_a, only_b = int(np.sum(right_a & ~right_b)), int(np.sum(~right_a & right_b))
    p_value = float(stats.binomtest(only_a, only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0
    deltas = []
    for _ in range(BOOTSTRAP):
        i = bootstrap_indices(y, rng)
        deltas.append(macro_f1(y[i], a[i]) - macro_f1(y[i], b[i]))
    return {"fixed": only_a, "broken": only_b, "mcnemar_p": p_value,
            "delta_macro_f1": macro_f1(y, a) - macro_f1(y, b),
            "delta_95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+", help="name=path.npz")
    parser.add_argument("--key", action="append", default=[], help="name=array inside that model's npz")
    parser.add_argument("--reference", required=True, help="name of the reference model for paired tests")
    parser.add_argument("--cache", type=Path, required=True, help="multi-view cache (for strata)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    keys = dict(item.split("=", 1) for item in args.key)
    models = {name: load_model(Path(path), keys.get(name)) for name, path in (m.split("=", 1) for m in args.models)}
    common = set.intersection(*(set(m["source_group_id"]) for m in models.values()))
    order = sorted(common)
    aligned: dict[str, np.ndarray] = {}
    y = split = None
    for name, model in models.items():
        index = {g: i for i, g in enumerate(model["source_group_id"])}
        rows = np.array([index[g] for g in order])
        aligned[name] = model["seeds"][:, rows]
        if y is None:
            y, split = model["label"][rows], model["split"][rows]
        elif not (np.array_equal(y, model["label"][rows]) and np.array_equal(split, model["split"][rows])):
            raise SystemExit(f"Labels or partitions disagree for model {name}")
    if np.any(split == "train"):
        raise SystemExit("Training-partition stars found among the evaluated rows")
    cache = np.load(args.cache, allow_pickle=False)
    names = list(cache["scalar_names"].astype(str))
    position = {g: i for i, g in enumerate(cache["source_group_id"].astype(str))}
    rows = np.array([position[g] for g in order])
    scalars = cache["multi_scalars"][rows]
    strata = {
        "detection_snr": 10 ** scalars[:, names.index("log10_detection_snr")],
        "depth_ppm": 10 ** scalars[:, names.index("log10_depth_ppm")],
        "duration_hours": 10 ** scalars[:, names.index("log10_duration_hours")],
        "sectors": cache["sector_count"][rows].astype(int),
    }
    rng = np.random.default_rng(SEED)
    report: dict[str, Any] = {"stars_scored": len(order), "stars_per_model": {n: int(m["seeds"].shape[1]) for n, m in models.items()},
                              "transit_like": int(np.sum(y == 0)), "eclipse_like": int(np.sum(y == 1)), "models": {}, "paired": {}}
    for name, seeds in aligned.items():
        report["models"][name] = summarise(name, seeds, y, split, rng, strata)
    reference = aligned[args.reference].mean(0).argmax(1)
    for name, seeds in aligned.items():
        if name != args.reference:
            report["paired"][f"{name} vs {args.reference}"] = paired(y, seeds.mean(0).argmax(1), reference, rng)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for name, r in report["models"].items():
        lo, hi = r["macro_f1_95"]
        print(f"{name:28s} F1 {r['macro_f1']:.3f} [{lo:.3f},{hi:.3f}] sel {r['selection_macro_f1']:.3f} "
              f"cal {r['calibration_macro_f1']:.3f} T-recall {r['transit_recall'][0]}/{r['transit_recall'][1]} "
              f"T-prec {r['transit_precision'][0]}/{r['transit_precision'][1]} logloss {r['log_loss']:.3f} "
              f"ECE {r['selection_ece_raw']:.3f}->{r['selection_ece_scaled']:.3f}")
    for pair, r in report["paired"].items():
        print(f"{pair:40s} fixed {r['fixed']} broken {r['broken']} p={r['mcnemar_p']:.3g} "
              f"dF1 {r['delta_macro_f1']:+.3f} [{r['delta_95'][0]:+.3f},{r['delta_95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
