"""Stress tests of a trained multi-view CNN ensemble on the held-out stars.

Each test perturbs the inputs in one physically meaningful way and reports macro-F1, the
transit-like recall and the fraction of stars whose predicted class changes:

* ephemeris error: every view shifted by k bins (k = 2, 4, 8 of the 256-bin local view, and the
  same fraction of the other grids);
* missing centroids (no MOM_CENTR columns, as in some products): centroid view zeroed and the
  centroid scalars set to their missing values;
* missing stellar parameters (no TIC values in the header): stellar scalars set to their
  missing values;
* extra white noise in the noise-gauge channels (0.5 and 1 per-cadence sigma per bin);
* time reversal without test-time averaging (consistency of the learned symmetry).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from transiteye.classification.multiview import SCALAR_NAMES, VIEW_SHAPES
from transiteye.classification.multiview_model import MultiViewCNN, reverse_time

CLASSES = ["transit_like", "eclipse_like"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(0)
    z = np.load(args.cache, allow_pickle=False)
    split = z["split"].astype(str)
    y_all = np.array([CLASSES.index(str(v)) for v in z["label"]])
    train, held = split == "train", split != "train"
    scalars = z["multi_scalars"].astype(np.float32)
    mean, std = scalars[train].mean(0), scalars[train].std(0)
    std[std < 1e-6] = 1.0
    base = {name: z[f"multi_{name}"][held].astype(np.float32) for name in VIEW_SHAPES}
    base["scalars"] = scalars[held]
    y = y_all[held]
    models = []
    for path in args.weights:
        model = MultiViewCNN(2)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        models.append(model.eval())

    def predict(inputs: dict[str, np.ndarray], symmetrise: bool = True) -> np.ndarray:
        x = {k: torch.from_numpy(v.copy()) for k, v in inputs.items()}
        x["scalars"] = (x["scalars"] - torch.from_numpy(mean)) / torch.from_numpy(std)
        with torch.no_grad():
            p = sum(m(x).softmax(1) for m in models) / len(models)
            if symmetrise:
                p = 0.5 * (p + sum(m(reverse_time(x)).softmax(1) for m in models) / len(models))
        return p.numpy()

    reference = predict(base).argmax(1)

    def record(name: str, p: np.ndarray) -> dict[str, float]:
        pred = p.argmax(1)
        return {"test": name, "macro_f1": float(f1_score(y, pred, average="macro")),
                "transit_recall": f"{int(np.sum(pred[y == 0] == 0))}/{int(np.sum(y == 0))}",
                "eclipse_recall": float(np.mean(pred[y == 1] == 1)),
                "changed_fraction": float(np.mean(pred != reference))}

    results = [record("unperturbed", predict(base))]
    for k in (2, 4, 8):
        shifted = dict(base)
        for name, (_, bins) in VIEW_SHAPES.items():
            shifted[name] = np.roll(base[name], int(round(k * bins / 256)), axis=-1)
        results.append(record(f"ephemeris shift {k}/256 of local window", predict(shifted)))
    no_centroid = dict(base)
    no_centroid["centroid"] = np.zeros_like(base["centroid"])
    no_centroid["scalars"] = base["scalars"].copy()
    no_centroid["scalars"][:, SCALAR_NAMES.index("centroid_shift_z")] = 0.0
    no_centroid["scalars"][:, SCALAR_NAMES.index("centroid_missing")] = 1.0
    results.append(record("centroids missing", predict(no_centroid)))
    no_star = dict(base)
    no_star["scalars"] = base["scalars"].copy()
    for name, value in (("log10_stellar_radius_rsun", 0.0), ("teff_over_5778", 1.0), ("logg_cgs", 4.4),
                        ("log10_companion_radius_rearth", 0.0), ("ln_density_ratio", 0.0), ("stellar_missing", 1.0)):
        no_star["scalars"][:, SCALAR_NAMES.index(name)] = value
    results.append(record("stellar parameters missing", predict(no_star)))
    rng = np.random.default_rng(0)
    for sigma in (0.5, 1.0):
        noisy = dict(base)
        for name in ("global", "local", "secondary"):
            values = base[name].copy()
            values[:, 1] += rng.normal(0.0, sigma / 10.0, values[:, 1].shape).astype(np.float32)
            noisy[name] = values
        results.append(record(f"noise-gauge white noise {sigma} sigma", predict(noisy)))
    forward = predict(base, symmetrise=False)
    flipped = {k: (v if k == "scalars" else v[..., ::-1].copy()) for k, v in base.items()}
    flipped["scalars"] = base["scalars"].copy()
    phase = SCALAR_NAMES.index("secondary_phase")
    flipped["scalars"][:, phase] = (1.0 - flipped["scalars"][:, phase]) % 1.0
    reverse = predict(flipped, symmetrise=False)
    results.append({"test": "time reversal (no averaging)", "class_agreement": float(np.mean(forward.argmax(1) == reverse.argmax(1))),
                    "mean_abs_probability_change": float(np.mean(np.abs(forward[:, 1] - reverse[:, 1])))})
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    for row in results:
        print(row)


if __name__ == "__main__":
    main()
