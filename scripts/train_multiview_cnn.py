"""Cross-validate, ablate and finally train the multi-view CNN on the multi-view candidate cache.

Protocol (fixed before any held-out star is read, identical to the single-window CNN search):

* ``cv``: each named configuration is scored by stratified 5-fold cross-validation inside the
  **train** partition only (one row per TIC source, so a row split is a group split). Branch
  ablations are configurations with a branch removed. The selection and calibration partitions
  are never read.
* ``final``: a chosen configuration is trained on the whole train partition with several seeds
  and its class probabilities on the untouched selection and calibration stars are saved in the
  format read by ``scripts/compare_candidate_sequence_cnns.py``.

The optimiser recipe is the tuned single-window recipe (AdamW, one-epoch warm-up then cosine
decay, batch 64, no class weights, time-reversal augmentation with test-time averaging, white
noise on the noise-gauge channels).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from torch import nn

from transiteye.classification.multiview import VIEW_SHAPES
from transiteye.classification.multiview_model import BRANCHES, MultiViewCNN, reverse_time

CLASSES = ["transit_like", "eclipse_like"]
NOISE_GAUGE_VIEWS = ("global", "local", "secondary")
RECIPE: dict[str, Any] = dict(width=32, embedding=64, dropout=0.25, lr=1e-3, wd=1e-4, batch=64, epochs=20,
                              flip=True, noise=0.1, mode="multi", branches=list(BRANCHES), stellar=True)


def configurations() -> dict[str, dict[str, Any]]:
    """The full model, single-sector input, each branch removed, no stellar scalars, local only."""
    configs = {"full": dict(RECIPE), "full_single_sector": dict(RECIPE, mode="single")}
    for branch in BRANCHES:
        configs[f"without_{branch}"] = dict(RECIPE, branches=[b for b in BRANCHES if b != branch])
    configs["without_stellar_scalars"] = dict(RECIPE, stellar=False)
    configs["local_only"] = dict(RECIPE, branches=["local"])
    configs["local_and_scalars"] = dict(RECIPE, branches=["local", "scalars"])
    return configs


def load(cache: Path, mode: str) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(cache, allow_pickle=False)
    inputs = {name: z[f"{mode}_{name}"].astype(np.float32) for name in VIEW_SHAPES}
    scalars = z[f"{mode}_scalars"].astype(np.float32)
    inputs["scalars"] = scalars
    labels = np.array([CLASSES.index(str(v)) for v in z["label"]], dtype=np.int64)
    return inputs, labels, z["split"], z["source_group_id"]


def standardise(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """Scale scalars by the training fold's mean and standard deviation only."""
    mean, std = train.mean(0), train.std(0)
    std[std < 1e-6] = 1.0
    return [(a - mean) / std for a in (train, *others)]


def _subset(inputs: dict[str, np.ndarray], index: np.ndarray) -> dict[str, torch.Tensor]:
    return {name: torch.from_numpy(values[index]) for name, values in inputs.items()}


def augment(batch: dict[str, torch.Tensor], cfg: dict[str, Any], gen: torch.Generator) -> dict[str, torch.Tensor]:
    if cfg["flip"]:
        flipped = reverse_time(batch)
        chosen = torch.rand(len(batch["scalars"]), generator=gen) < 0.5
        batch = {name: torch.where(chosen.view(-1, *([1] * (value.ndim - 1))), flipped[name], value)
                 for name, value in batch.items()}
    if cfg["noise"] > 0:
        batch = dict(batch)
        for name in NOISE_GAUGE_VIEWS:
            value = batch[name].clone()
            value[:, 1] += torch.randn(value[:, 1].shape, generator=gen) * cfg["noise"] / 10.0
            batch[name] = value
    return batch


DEVICE = torch.device("cpu")


def train_predict(cfg: dict[str, Any], inputs: dict[str, np.ndarray], labels: np.ndarray, train: np.ndarray,
                  test: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, MultiViewCNN]:
    """Train on ``train`` rows; return test probabilities, test fusion embeddings and the model.

    With time reversal on, probabilities and embeddings average the input and its reversal.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    inputs = dict(inputs)
    scaled_train, scaled_test = standardise(inputs["scalars"][train], inputs["scalars"][test])
    model = MultiViewCNN(2, width=cfg["width"], embedding=cfg["embedding"], dropout=cfg["dropout"],
                         branches=cfg["branches"], stellar_scalars=cfg["stellar"]).to(DEVICE)
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    criterion = nn.CrossEntropyLoss()
    x_train = _subset(inputs, train)
    x_train["scalars"] = torch.from_numpy(scaled_train)
    y_train = torch.from_numpy(labels[train])
    steps = math.ceil(len(train) / cfg["batch"])
    total = steps * cfg["epochs"]

    def factor(step: int) -> float:
        return min(1.0, (step + 1) / steps) * 0.5 * (1 + math.cos(math.pi * min(step, total) / total))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, factor)
    for _ in range(cfg["epochs"]):
        model.train()
        order = torch.randperm(len(train), generator=gen)
        for start in range(0, len(train), cfg["batch"]):
            index = order[start:start + cfg["batch"]]
            batch = augment({name: value[index] for name, value in x_train.items()}, cfg, gen)
            batch = {name: value.to(DEVICE, non_blocking=True) for name, value in batch.items()}
            optimiser.zero_grad(set_to_none=True)
            criterion(model(batch), y_train[index].to(DEVICE)).backward()
            optimiser.step()
            schedule.step()
    model.eval()
    x_test = _subset(inputs, test)
    x_test["scalars"] = torch.from_numpy(scaled_test)
    x_test = {name: value.to(DEVICE) for name, value in x_test.items()}
    with torch.no_grad():
        embedding = model.embed(x_test)
        probabilities = model.head(embedding).softmax(1)
        if cfg["flip"]:
            reversed_embedding = model.embed(reverse_time(x_test))
            probabilities = 0.5 * (probabilities + model.head(reversed_embedding).softmax(1))
            embedding = 0.5 * (embedding + reversed_embedding)
    return probabilities.cpu().numpy(), embedding.cpu().numpy(), model.cpu()


def scores(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predicted = probabilities.argmax(1)
    return dict(
        f1=float(f1_score(labels, predicted, average="macro")),
        logloss=float(log_loss(labels, np.clip(probabilities, 1e-6, 1), labels=[0, 1])),
        transit_recall=float((predicted[labels == 0] == 0).mean()),
        transit_precision=float((labels[predicted == 0] == 0).mean()) if (predicted == 0).any() else 0.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["cv", "final", "oof"])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--configs", nargs="*", default=None, help="names from configurations()")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    global DEVICE
    DEVICE = torch.device(args.device)
    if DEVICE.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    available = configurations()
    names = args.configs or list(available)
    if args.mode == "cv":
        with args.out.open("a") as log:
            for name in names:
                cfg = available[name]
                inputs, labels, split, _ = load(args.cache, cfg["mode"])
                rows = np.flatnonzero(split == "train")
                y = labels[rows]
                probabilities = np.zeros((rows.size, 2))
                started = time.time()
                for seed in range(args.seeds):
                    folds = StratifiedKFold(args.folds, shuffle=True, random_state=0).split(rows, y)
                    for fold, (tr, te) in enumerate(folds):
                        probabilities[te] += train_predict(cfg, inputs, labels, rows[tr], rows[te], seed * 100 + fold)[0]
                probabilities /= args.seeds
                log.write(json.dumps(dict(name=name, cfg=cfg, folds=args.folds, seeds=args.seeds,
                                          **scores(y, probabilities), seconds=time.time() - started)) + "\n")
                log.flush()
        return
    if args.mode == "oof":
        # Out-of-fold fusion embeddings and probabilities on the train partition (same folds as
        # cv), plus held-out embeddings from a model trained on the whole train partition, for
        # the hybrid random forest. One seed per configuration.
        args.out.mkdir(parents=True, exist_ok=True)
        for name in names:
            cfg = available[name]
            inputs, labels, split, groups = load(args.cache, cfg["mode"])
            rows, held = np.flatnonzero(split == "train"), np.flatnonzero(split != "train")
            y = labels[rows]
            oof_p, oof_e = np.zeros((rows.size, 2)), None
            for fold, (tr, te) in enumerate(StratifiedKFold(args.folds, shuffle=True, random_state=0).split(rows, y)):
                p, e, _ = train_predict(cfg, inputs, labels, rows[tr], rows[te], fold)
                oof_e = np.zeros((rows.size, e.shape[1]), dtype=np.float32) if oof_e is None else oof_e
                oof_p[te], oof_e[te] = p, e
            held_p, held_e, _ = train_predict(cfg, inputs, labels, rows, held, 1000)
            np.savez_compressed(args.out / f"{name}_embeddings.npz", train_rows=rows, held_rows=held,
                                source_group_id=groups, split=split, label=labels,
                                oof_probabilities=oof_p, oof_embeddings=oof_e,
                                held_probabilities=held_p, held_embeddings=held_e)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    held_probabilities: dict[str, np.ndarray] = {}
    for name in names:
        cfg = available[name]
        inputs, labels, split, groups = load(args.cache, cfg["mode"])
        train, held = np.flatnonzero(split == "train"), np.flatnonzero(split != "train")
        runs = []
        for seed in range(args.seeds):
            probabilities, _, model = train_predict(cfg, inputs, labels, train, held, 1000 + seed)
            runs.append(probabilities)
            torch.save(model.state_dict(), args.out / f"{name}_seed{seed}.pt")
        held_probabilities[name] = np.stack(runs)
    (args.out / "configs.json").write_text(json.dumps({n: available[n] for n in names}, indent=1))
    np.savez_compressed(args.out / "heldout_probabilities.npz", split=split[held], label=labels[held],
                        source_group_id=groups[held], **held_probabilities)


if __name__ == "__main__":
    main()
