"""Hyperparameter search and final training for the candidate-sequence CNN.

Protocol (frozen before the search was run):

* ``search``: every configuration is scored by stratified k-fold cross-validation inside the
  **train** partition only (one row per TIC source, so a row split is a group split). The
  selection and calibration partitions are never read. Configurations are ranked by pooled
  out-of-fold macro-F1, ties broken by log-loss.
* ``final``: the chosen configuration is trained on the whole train partition with several seeds
  and its class probabilities on the untouched selection and calibration stars are saved, for
  ``scripts/compare_candidate_sequence_cnns.py``.

Augmentations are physically motivated: time reversal (transit and eclipse profiles are symmetric
about mid-event to first order), small circular shifts (ephemeris error), and white noise in MAD
units on the two flux channels. With time reversal on, predictions average the sequence and its
reversal.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from torch import nn

from transiteye.classification.sequence_model import CandidateSequenceCNN

CL = ["transit_like", "eclipse_like"]


def augment(xb, cfg, gen):
    if cfg["flip"]:
        m = torch.rand(len(xb), generator=gen) < 0.5
        xb = xb.clone()
        xb[m] = xb[m].flip(-1)
    if cfg["shift"] > 0:
        s = int(torch.randint(-cfg["shift"], cfg["shift"] + 1, (1,), generator=gen))
        xb = torch.roll(xb, s, dims=-1)
    if cfg["noise"] > 0:
        n = torch.randn(xb.shape, generator=gen) * cfg["noise"]
        n[:, 2] = 0
        xb = xb + n
    return xb


def train_predict(cfg, xtr, ytr, xte, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    m = CandidateSequenceCNN(2, dropout=cfg["dropout"], width=cfg["width"], extra_blocks=cfg["depth"] - 3)
    sup = np.bincount(ytr, minlength=2).astype(float)
    w = (sup.sum() / sup) ** cfg["cw_power"]
    w = w / w.mean()
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32), label_smoothing=cfg["smooth"])
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    X = torch.from_numpy(xtr)
    Y = torch.from_numpy(ytr)
    steps_per = math.ceil(len(X) / cfg["batch"])
    total = steps_per * cfg["epochs"]
    warm = steps_per

    def lr_factor(step: int) -> float:
        # One epoch of linear warm-up, then cosine decay to zero (or constant).
        decay = 0.5 * (1 + math.cos(math.pi * min(step, total) / total)) if cfg["cosine"] else 1.0
        return min(1.0, (step + 1) / warm) * decay

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    for _epoch in range(cfg["epochs"]):
        m.train()
        perm = torch.randperm(len(X), generator=gen)
        for i in range(0, len(X), cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            xb = augment(X[idx], cfg, gen)
            opt.zero_grad(set_to_none=True)
            crit(m(xb), Y[idx]).backward()
            opt.step()
            sched.step()
    m.eval()
    with torch.no_grad():
        xt = torch.from_numpy(xte)
        lg = m(xt)
        if cfg["flip"]:  # test-time symmetrisation: average with the time-reversed sequence
            lg = 0.5 * (lg.softmax(1) + m(xt.flip(-1)).softmax(1))
            return lg.numpy(), m
        return lg.softmax(1).numpy(), m


def cv(cfg, x, y, folds, seeds):
    p = np.zeros((len(y), 2))
    for seed in seeds:
        for k, (tr, te) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=0).split(x, y)):
            p[te] += train_predict(cfg, x[tr], y[tr], x[te], seed * 100 + k)[0]
    p /= len(seeds)
    pred = p.argmax(1)
    return dict(f1=float(f1_score(y, pred, average="macro")), logloss=float(log_loss(y, np.clip(p, 1e-6, 1))),
                transit_recall=float((pred[y == 0] == 0).mean()), transit_precision=float((y[pred == 0] == 0).mean())), p


def sample(rng):
    return dict(width=int(rng.choice([24, 32, 48, 64])), dropout=float(rng.choice([0.1, 0.25, 0.4])),
                depth=int(rng.choice([3, 4])), lr=float(rng.choice([3e-4, 1e-3, 2e-3])),
                wd=float(rng.choice([1e-4, 1e-3, 1e-2, 5e-2])), batch=int(rng.choice([32, 64])),
                epochs=int(rng.choice([20, 30, 45])), cosine=bool(rng.choice([True, False])),
                cw_power=float(rng.choice([0.0, 0.5, 1.0])), smooth=float(rng.choice([0.0, 0.05, 0.1])),
                flip=bool(rng.choice([True, False])), shift=int(rng.choice([0, 2, 4])),
                noise=float(rng.choice([0.0, 0.1, 0.3])))


BASELINE = dict(width=32, dropout=0.25, depth=3, lr=1e-3, wd=1e-4, batch=32, epochs=20, cosine=False,
                cw_power=0.5, smooth=0.0, flip=False, shift=0, noise=0.0)
# The configuration chosen in stage 2 (5-fold CV, two seeds) before the held-out stars were read.
TUNED_V2 = dict(width=32, dropout=0.25, depth=4, lr=1e-3, wd=1e-4, batch=64, epochs=20, cosine=True,
                cw_power=0.0, smooth=0.0, flip=True, shift=0, noise=0.1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Tune or finally train the candidate-sequence CNN.")
    ap.add_argument("mode", choices=["search", "final"])
    ap.add_argument("--sequences", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--configs", type=Path, help="JSON list (search) or name->config map (final)")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    z = np.load(a.sequences, allow_pickle=False)
    labels = np.array([CL.index(str(v)) for v in z["label"]], dtype=np.int64)
    x_all = z["sequence"].astype(np.float32)
    train = z["split"] == "train"
    if a.mode == "search":
        x, y = x_all[train], labels[train]
        if a.configs:
            cfgs = json.loads(a.configs.read_text())
        else:
            rng = np.random.default_rng(12345)
            cfgs = ([BASELINE] + [sample(rng) for _ in range(200)])[a.start:a.start + a.n]
        with a.out.open("a") as fh:
            for cfg in cfgs:
                t = time.time()
                res, _ = cv(cfg, x, y, a.folds, list(range(a.seeds)))
                fh.write(json.dumps(dict(cfg=cfg, folds=a.folds, seeds=a.seeds, **res, seconds=time.time() - t)) + "\n")
                fh.flush()
        return
    configs = json.loads(a.configs.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    held = ~train
    probabilities = {}
    for name, cfg in configs.items():
        runs = []
        for seed in range(a.seeds):
            p, model = train_predict(cfg, x_all[train], labels[train], x_all[held], 1000 + seed)
            runs.append(p)
            torch.save(model.state_dict(), a.out / f"{name}_seed{seed}.pt")
        probabilities[name] = np.stack(runs)
    (a.out / "configs.json").write_text(json.dumps(configs, indent=1))
    np.savez_compressed(a.out / "heldout_probabilities.npz", split=z["split"][held], label=labels[held],
                        source_group_id=z["source_group_id"][held], **probabilities)


if __name__ == "__main__":
    main()
