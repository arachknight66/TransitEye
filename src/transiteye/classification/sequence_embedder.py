"""CNN embedder for the hybrid random forest.

``CandidateSequenceEmbedder`` trains a ``CandidateSequenceCNN`` on candidate-centred sequences and
exposes the penultimate 128-unit activation as a fixed-width embedding. It satisfies the
``Embedder`` protocol of :mod:`transiteye.classification.hybrid` (``fit(x, y)`` and
``transform(x)``), so the out-of-fold and nested cross-validation machinery there decides which
rows each embedder may see.

The training recipe is the frozen one of ``labeled_candidate_sequence_cnn_binary_v1`` (AdamW,
learning rate 1e-3, weight decay 1e-4, square-root inverse-frequency class weights, batch 32),
with one difference forced by nesting: there is no external selection partition inside a fold.
The epoch is therefore chosen on a stratified internal validation split of the rows passed to
``fit``. Each row is a distinct TIC source (the cohort keeps one observation per star), so a row
split is also a group split. Nothing outside the rows passed to ``fit`` influences the embedder.

PyTorch is imported lazily so that the core package does not depend on it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(slots=True)
class CandidateSequenceEmbedder:
    """Train a candidate-sequence CNN and embed sequences with its penultimate layer."""

    maximum_epochs: int = 40
    patience: int = 8
    validation_fraction: float = 0.15
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    device: str = "cpu"
    selected_epoch: int = field(default=0, init=False)
    validation_macro_f1: float = field(default=float("nan"), init=False)
    _model: Any = field(default=None, init=False, repr=False)

    def fit(self, x: NDArray[np.float32], y: NDArray[np.int64]) -> CandidateSequenceEmbedder:
        import torch
        from sklearn.metrics import f1_score
        from sklearn.model_selection import train_test_split
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        from transiteye.classification.sequence_model import CandidateSequenceCNN

        values = np.asarray(x, dtype=np.float32)
        labels = np.asarray(y, dtype=np.int64)
        if values.ndim != 3 or values.shape[0] != labels.shape[0]:
            raise ValueError("Expected sequences shaped (rows, channels, bins) aligned with y.")
        class_count = int(labels.max()) + 1
        if class_count < 2 or np.bincount(labels).min() < 2:
            raise ValueError("Each class needs at least two rows to train the embedder.")

        fit_idx, val_idx = train_test_split(
            np.arange(len(labels)),
            test_size=self.validation_fraction,
            stratify=labels,
            random_state=self.seed,
        )
        torch.manual_seed(self.seed)
        model = CandidateSequenceCNN(class_count=class_count).to(self.device)
        support = torch.bincount(torch.from_numpy(labels[fit_idx]), minlength=class_count).float()
        weights = torch.sqrt(support.sum() / support.clamp_min(1.0))
        weights /= weights.mean()
        criterion = nn.CrossEntropyLoss(weight=weights.to(self.device))
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        loader = DataLoader(
            TensorDataset(torch.from_numpy(values[fit_idx]), torch.from_numpy(labels[fit_idx])),
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
        )
        x_val = torch.from_numpy(values[val_idx]).to(self.device)
        best_score, best_epoch, best_state, stale = -1.0, 0, None, 0
        for epoch in range(1, self.maximum_epochs + 1):
            model.train()
            for batch_x, batch_y in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(batch_x.to(self.device)), batch_y.to(self.device))
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                predicted = model(x_val).argmax(dim=1).cpu().numpy()
            score = float(f1_score(labels[val_idx], predicted, average="macro", zero_division=0))
            if score > best_score:
                best_score, best_epoch, stale = score, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= self.patience:
                    break
        assert best_state is not None
        model.load_state_dict(best_state)
        model.eval()
        self._model = model
        self.selected_epoch = best_epoch
        self.validation_macro_f1 = best_score
        return self

    def _penultimate(self, x: NDArray[np.float32], *, logits: bool) -> NDArray[np.float64]:
        import torch

        if self._model is None:
            raise RuntimeError("Call fit before transform.")
        model = self._model
        values = np.asarray(x, dtype=np.float32)
        head = model.classifier if logits else model.classifier[:2]  # Linear + GELU
        out = []
        with torch.no_grad():
            for start in range(0, len(values), 512):
                batch = torch.from_numpy(values[start : start + 512]).to(self.device)
                encoded = model.encoder(batch)
                pooled = encoded.reshape(
                    encoded.shape[0], encoded.shape[1], 8, encoded.shape[-1] // 8
                ).mean(dim=-1).flatten(start_dim=1)
                out.append(head(pooled).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def transform(self, x: NDArray[np.float32]) -> NDArray[np.float64]:
        """Penultimate-layer activations, shape (rows, 128)."""
        return self._penultimate(x, logits=False)

    def logits(self, x: NDArray[np.float32]) -> NDArray[np.float64]:
        """Uncalibrated class logits of the trained CNN, for comparing the CNN alone."""
        return self._penultimate(x, logits=True)
