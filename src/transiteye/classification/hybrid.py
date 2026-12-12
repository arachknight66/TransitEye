"""Hybrid random forest: physics diagnostics, engineered features and learned embeddings.

The final classifier is a random forest whose design matrix is the concatenation of three
feature blocks:

* ``engineered``: the registered light-curve features (``MORPHOLOGY_FEATURE_NAMES``);
* ``physics``: dimensionless vetting diagnostics with a physical meaning (stellar-density
  consistency, odd/even depth difference, secondary eclipse, centroid motion);
* ``embedding``: the penultimate-layer representation of a sequence model (the CNN on the
  candidate-centred light curve), or any other learned map.

A learned embedding that saw a row's label during its own training carries that label into
the forest: the forest then learns the embedder's memory, not the physics, and every
cross-validated score is biased upwards. This is the stacking leak described by Wolpert (1992,
Neural Networks 5, 241). Two rules close it here:

1. Training rows for the forest receive *out-of-fold* embeddings: the embedder that produced
   row i was trained on folds that exclude i's group (a TIC star, so that sectors of one star
   never straddle a fold boundary).
2. Performance estimates are *nested*: for each outer fold, the inner out-of-fold embeddings
   and the embedder that maps the outer held-out rows are built from the outer training rows
   only. A single shared fold assignment is not enough, because the embedders that produced
   the forest's training features were themselves trained on the outer validation rows.

Missing physics diagnostics stay NaN. ``RandomForestClassifier`` (scikit-learn >= 1.4) routes
missing values at each split to whichever side lowers the impurity, so "diagnostic not
computed" (for example, density below its SNR gate) is learnt as information rather than
replaced by a median that pretends it was measured.

This module does not import PyTorch: embedders are any object with ``fit(x, y)`` and
``transform(x)``, so the CNN wrapper can live in the optional sequence-model workflow.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

# Diagnostic features computed from a refined candidate. Each is dimensionless and has a sign
# convention or scale with a physical reading; see ``physics_feature_vector``.
PHYSICS_FEATURE_NAMES: tuple[str, ...] = (
    "stellar_density_z",
    "abs_odd_even_depth_z",
    "secondary_snr",
    "secondary_to_primary_depth",
    "log10_companion_radius_rearth",
    "secondary_phase_offset",
    "centroid_shift_z",
)


class Embedder(Protocol):
    """Anything that learns a fixed-width representation from labelled inputs."""

    def fit(self, x: Any, y: NDArray[np.int64]) -> Embedder: ...

    def transform(self, x: Any) -> NDArray[np.float64]: ...


EmbedderFactory = Callable[[], Embedder]


def _finite_or_nan(value: object) -> float:
    if value is None:
        return math.nan
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def physics_feature_vector(candidate: object) -> NDArray[np.float64]:
    """Return ``PHYSICS_FEATURE_NAMES`` for a candidate, with NaN where not computed.

    * ``stellar_density_z``: signed z of ln(rho_implied / rho_catalogue). Strongly negative values
      mean the transit is too long for the star (a blend or a larger, eclipsing companion's
      ingress), strongly positive values too short (an eccentric orbit or a wrong catalogue star).
    * ``abs_odd_even_depth_z``: |odd - even| depth difference in Gaussian sigma; an eclipsing
      binary at twice the period has unequal alternate eclipses.
    * ``secondary_snr``: significance of the deepest dip away from the primary.
    * ``secondary_to_primary_depth``: secondary/primary depth. Close to 1 means similar stars;
      a planet's thermal secondary is ~1e-4 to 1e-3 of the transit at most.
    * ``log10_companion_radius_rearth``: radius of the occulter; planets stop near 25 Earth radii.
    * ``secondary_phase_offset``: |phase - 0.5|, zero for a circular orbit.
    * ``centroid_shift_z``: significance of the in-transit photocentre motion; read from the
      candidate when the centroid diagnostic is available, NaN otherwise.
    """
    density_z = _finite_or_nan(getattr(candidate, "stellar_density_z", None))
    odd_even = _finite_or_nan(getattr(candidate, "odd_even_depth_z", None))
    secondary_snr = _finite_or_nan(getattr(candidate, "secondary_snr", None))
    secondary_depth = _finite_or_nan(getattr(candidate, "secondary_depth_ppm", None))
    primary_depth = _finite_or_nan(getattr(candidate, "depth_ppm", None))
    radius = _finite_or_nan(getattr(candidate, "companion_radius_rearth", None))
    phase = _finite_or_nan(getattr(candidate, "secondary_phase", None))
    centroid_z = _finite_or_nan(getattr(candidate, "centroid_shift_z", None))

    depth_ratio = (
        secondary_depth / primary_depth
        if math.isfinite(secondary_depth) and math.isfinite(primary_depth) and primary_depth > 0
        else math.nan
    )
    log_radius = math.log10(radius) if math.isfinite(radius) and radius > 0 else math.nan
    phase_offset = abs(phase - 0.5) if math.isfinite(phase) else math.nan
    return np.array(
        [
            density_z,
            abs(odd_even),
            secondary_snr,
            depth_ratio,
            log_radius,
            phase_offset,
            centroid_z,
        ],
        dtype=np.float64,
    )


def _grouped_folds(
    y: NDArray[np.int64], groups: Sequence[str], n_splits: int, seed: int
) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
    """Stratified folds that never split a group, with a fold count the data can support."""
    y_arr = np.asarray(y, dtype=np.int64)
    group_arr = np.asarray(groups)
    if y_arr.shape[0] != group_arr.shape[0]:
        raise ValueError("y and groups must have the same length.")
    unique_groups = np.unique(group_arr).size
    smallest_class = int(np.min(np.bincount(y_arr)[np.unique(y_arr)]))
    splits = min(n_splits, unique_groups, smallest_class)
    if splits < 2:
        raise ValueError(
            "Grouped cross-validation needs at least two groups and two rows per class; "
            f"got {unique_groups} groups and a smallest class of {smallest_class}."
        )
    splitter = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=seed)
    folds = []
    for train_idx, val_idx in splitter.split(np.zeros(len(y_arr)), y_arr, groups=group_arr):
        overlap = set(group_arr[train_idx]) & set(group_arr[val_idx])
        if overlap:  # pragma: no cover - guaranteed by StratifiedGroupKFold
            raise RuntimeError(f"Groups cross the fold boundary: {sorted(overlap)[:5]}")
        folds.append((train_idx.astype(np.int64), val_idx.astype(np.int64)))
    return folds


def _take(x: Any, index: NDArray[np.int64]) -> Any:
    return x[index] if isinstance(x, np.ndarray) else [x[i] for i in index]


@dataclass(frozen=True, slots=True)
class OutOfFoldEmbedding:
    """Embeddings for training rows that never saw their own group, plus a full-data embedder."""

    embeddings: NDArray[np.float64]
    fold_of_row: NDArray[np.int64]
    final_embedder: Embedder | None


def out_of_fold_embeddings(
    x: Any,
    y: NDArray[np.int64],
    groups: Sequence[str],
    embedder_factory: EmbedderFactory,
    *,
    n_splits: int = 5,
    seed: int = 42,
    fit_final: bool = True,
) -> OutOfFoldEmbedding:
    """Embed every row with an embedder trained only on the other groups' folds.

    ``final_embedder`` is trained on all rows; it is the one shipped with the model and applied
    to new targets, whose labels it has never seen. It must not be used to embed the training
    rows themselves.
    """
    y_arr = np.asarray(y, dtype=np.int64)
    folds = _grouped_folds(y_arr, groups, n_splits, seed)
    embeddings: NDArray[np.float64] | None = None
    fold_of_row = np.full(len(y_arr), -1, dtype=np.int64)
    for fold, (train_idx, val_idx) in enumerate(folds):
        embedder = embedder_factory().fit(_take(x, train_idx), y_arr[train_idx])
        block = np.asarray(embedder.transform(_take(x, val_idx)), dtype=np.float64)
        if block.ndim != 2 or block.shape[0] != len(val_idx):
            raise ValueError("Embedder.transform must return an array shaped (rows, width).")
        if embeddings is None:
            embeddings = np.full((len(y_arr), block.shape[1]), np.nan, dtype=np.float64)
        elif block.shape[1] != embeddings.shape[1]:
            raise ValueError("Embedding width changed between folds.")
        embeddings[val_idx] = block
        fold_of_row[val_idx] = fold
    assert embeddings is not None
    if np.any(fold_of_row < 0):  # pragma: no cover - folds partition the rows
        raise RuntimeError("Some rows were not assigned to a validation fold.")
    final = embedder_factory().fit(x, y_arr) if fit_final else None
    return OutOfFoldEmbedding(embeddings=embeddings, fold_of_row=fold_of_row, final_embedder=final)


def default_forest(seed: int = 42) -> RandomForestClassifier:
    """The hybrid forest's estimator: balanced classes, NaN-aware splits, bounded leaves.

    ``min_samples_leaf=2`` and ``max_features="sqrt"`` keep trees decorrelated on the few hundred
    labelled targets available; ``class_weight="balanced_subsample"`` reweights inside each
    bootstrap so rare classes are not lost to resampling.
    """
    return RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )


@dataclass(frozen=True, slots=True)
class FeatureBlocks:
    """Named tabular blocks of the hybrid design matrix, one row per candidate."""

    blocks: Mapping[str, NDArray[np.float64]]
    names: Mapping[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        rows = {block.shape[0] for block in self.blocks.values()}
        if len(rows) > 1:
            raise ValueError(f"Feature blocks have different row counts: {sorted(rows)}")
        for key, block in self.blocks.items():
            if block.ndim != 2 or block.shape[1] != len(self.names[key]):
                raise ValueError(f"Block {key!r} does not match its {len(self.names[key])} names.")

    def matrix(self, keys: Sequence[str]) -> tuple[NDArray[np.float64], tuple[str, ...]]:
        columns = [np.asarray(self.blocks[key], dtype=np.float64) for key in keys]
        names = tuple(f"{key}:{name}" for key in keys for name in self.names[key])
        return np.hstack(columns), names


@dataclass(slots=True)
class NestedScore:
    """Outer-fold scores of one feature-block combination."""

    blocks: tuple[str, ...]
    macro_f1_per_fold: list[float] = field(default_factory=list)
    # Out-of-fold class prediction for every row (-1 until its outer fold is scored), so pooled
    # confusion matrices and per-class rates can be reported alongside the fold mean.
    out_of_fold_prediction: NDArray[np.int64] | None = None

    @property
    def macro_f1(self) -> float:
        return float(np.mean(self.macro_f1_per_fold))

    @property
    def macro_f1_standard_error(self) -> float:
        values = np.asarray(self.macro_f1_per_fold)
        if values.size < 2:
            return math.nan
        return float(np.std(values, ddof=1) / math.sqrt(values.size))


def nested_hybrid_cv(
    tabular: FeatureBlocks,
    y: NDArray[np.int64],
    groups: Sequence[str],
    *,
    sequences: Any | None = None,
    embedder_factory: EmbedderFactory | None = None,
    block_sets: Sequence[Sequence[str]] | None = None,
    outer_splits: int = 5,
    inner_splits: int = 3,
    seed: int = 42,
    forest_factory: Callable[[int], Any] = default_forest,
) -> dict[tuple[str, ...], NestedScore]:
    """Grouped nested cross-validation of the hybrid forest and its block ablations.

    For every outer fold the embedding block is rebuilt from the outer-training rows only:
    out-of-fold (inner) embeddings for the forest's training rows and a fresh embedder, fitted on
    all outer-training rows, for the outer-validation rows. The outer-validation labels therefore
    reach neither the embedder nor the forest. ``block_sets`` lists the combinations to score; the
    default is every tabular block alone, the embedding alone, and everything together.
    """
    y_arr = np.asarray(y, dtype=np.int64)
    group_arr = np.asarray(groups)
    use_embedding = sequences is not None and embedder_factory is not None
    tabular_keys = tuple(tabular.blocks)
    if block_sets is None:
        sets: list[tuple[str, ...]] = [(key,) for key in tabular_keys]
        if use_embedding:
            sets.append(("embedding",))
            sets.append((*tabular_keys, "embedding"))
        elif len(tabular_keys) > 1:
            sets.append(tabular_keys)
    else:
        sets = [tuple(item) for item in block_sets]
    for block_set in sets:
        unknown = [key for key in block_set if key not in tabular.blocks and key != "embedding"]
        if unknown or ("embedding" in block_set and not use_embedding):
            raise ValueError(f"Cannot score block set {block_set}: unknown or missing blocks.")

    scores = {
        block_set: NestedScore(block_set, out_of_fold_prediction=np.full(len(y_arr), -1, np.int64))
        for block_set in sets
    }
    for fold, (train_idx, val_idx) in enumerate(
        _grouped_folds(y_arr, group_arr.tolist(), outer_splits, seed)
    ):
        train_blocks = {key: value[train_idx] for key, value in tabular.blocks.items()}
        val_blocks = {key: value[val_idx] for key, value in tabular.blocks.items()}
        names = dict(tabular.names)
        if use_embedding and any("embedding" in block_set for block_set in sets):
            assert embedder_factory is not None
            train_x = _take(sequences, train_idx)
            inner = out_of_fold_embeddings(
                train_x,
                y_arr[train_idx],
                group_arr[train_idx].tolist(),
                embedder_factory,
                n_splits=inner_splits,
                seed=seed + 1000 + fold,
            )
            assert inner.final_embedder is not None
            val_embedding = np.asarray(
                inner.final_embedder.transform(_take(sequences, val_idx)), dtype=np.float64
            )
            train_blocks["embedding"] = inner.embeddings
            val_blocks["embedding"] = val_embedding
            names["embedding"] = tuple(f"e{i}" for i in range(inner.embeddings.shape[1]))
        train_set = FeatureBlocks(train_blocks, names)
        val_set = FeatureBlocks(val_blocks, names)
        for block_set, score in scores.items():
            x_train, _ = train_set.matrix(block_set)
            x_val, _ = val_set.matrix(block_set)
            forest = forest_factory(seed + fold)
            forest.fit(x_train, y_arr[train_idx])
            predicted = forest.predict(x_val)
            assert score.out_of_fold_prediction is not None
            score.out_of_fold_prediction[val_idx] = predicted
            score.macro_f1_per_fold.append(
                float(f1_score(y_arr[val_idx], predicted, average="macro", zero_division=0))
            )
    return scores
