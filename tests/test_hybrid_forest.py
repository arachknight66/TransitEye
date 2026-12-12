"""Leakage, grouping and missing-value invariants of the hybrid random forest."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from transiteye.classification.hybrid import (
    PHYSICS_FEATURE_NAMES,
    FeatureBlocks,
    nested_hybrid_cv,
    out_of_fold_embeddings,
    physics_feature_vector,
)


class NearestLabelEmbedder:
    """One-hot label of the nearest training row: a perfect memoriser, like an overfit CNN."""

    def __init__(self, classes: int = 2) -> None:
        self.classes = classes

    def fit(self, x: np.ndarray, y: np.ndarray) -> NearestLabelEmbedder:
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.int64)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        distances = ((np.asarray(x)[:, None, :] - self.x[None, :, :]) ** 2).sum(axis=-1)
        nearest = self.y[np.argmin(distances, axis=1)]
        return np.eye(self.classes)[nearest]


class ClassMeanEmbedder:
    """Projection onto the class-mean difference: an honest, learnable embedding."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> ClassMeanEmbedder:
        self.direction = x[y == 1].mean(axis=0) - x[y == 0].mean(axis=0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x @ self.direction)[:, None]


def _forest(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)


def _dataset(rows_per_group: int = 3, n_groups: int = 60, seed: int = 0):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"TIC{i}" for i in range(n_groups)], rows_per_group)
    # Labels are a property of the star, so all sectors of one star share a label.
    star_labels = rng.integers(0, 2, n_groups)
    y = np.repeat(star_labels, rows_per_group).astype(np.int64)
    return rng, groups, y


def test_physics_vector_reads_diagnostics_and_keeps_missing_as_nan() -> None:
    candidate = SimpleNamespace(
        stellar_density_z=-4.0,
        odd_even_depth_z=-2.5,
        secondary_snr=12.0,
        secondary_depth_ppm=500.0,
        depth_ppm=2000.0,
        companion_radius_rearth=100.0,
        secondary_phase=0.62,
        centroid_shift_z=None,
    )
    vector = physics_feature_vector(candidate)
    assert vector.shape == (len(PHYSICS_FEATURE_NAMES),)
    expected = [-4.0, 2.5, 12.0, 0.25, 2.0, 0.12]
    np.testing.assert_allclose(vector[:6], expected, rtol=1e-12)
    assert math.isnan(vector[6])

    empty = physics_feature_vector(SimpleNamespace(depth_ppm=None, secondary_depth_ppm=10.0))
    assert np.all(np.isnan(empty))


def test_out_of_fold_embeddings_never_see_their_own_group() -> None:
    rng, groups, y = _dataset()
    x = rng.normal(size=(len(y), 4))
    seen: list[set[str]] = []

    class RecordingEmbedder(ClassMeanEmbedder):
        def fit(self, x_fit: np.ndarray, y_fit: np.ndarray) -> RecordingEmbedder:
            row_ids = {tuple(row) for row in x_fit}
            seen.append({g for g, row in zip(groups, x, strict=True) if tuple(row) in row_ids})
            return super().fit(x_fit, y_fit)  # type: ignore[return-value]

    result = out_of_fold_embeddings(x, y, groups.tolist(), RecordingEmbedder, n_splits=5)
    assert result.embeddings.shape == (len(y), 1)
    assert np.all(np.isfinite(result.embeddings))
    # One fit per fold, then a final fit on everything.
    assert len(seen) == 6 and seen[-1] == set(groups)
    for fold, trained_on in enumerate(seen[:-1]):
        validated = set(groups[result.fold_of_row == fold])
        assert validated and not (validated & trained_on)


def test_memorising_embedder_leaks_in_sample_but_not_when_nested() -> None:
    """On pure-noise labels, only the leaky protocol reports skill."""
    rng, groups, y = _dataset(n_groups=80)
    x = rng.normal(size=(len(y), 5))  # independent of y

    # Leaky protocol: embed with an embedder that saw every label, then cross-validate the forest.
    leaked = NearestLabelEmbedder().fit(x, y).transform(x)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=1)
    leaky_scores = []
    for train_idx, val_idx in splitter.split(leaked, y, groups):
        forest = _forest(0).fit(leaked[train_idx], y[train_idx])
        leaky_scores.append(f1_score(y[val_idx], forest.predict(leaked[val_idx]), average="macro"))
    assert np.mean(leaky_scores) > 0.95

    blocks = FeatureBlocks({"noise": rng.normal(size=(len(y), 2))}, {"noise": ("a", "b")})
    scores = nested_hybrid_cv(
        blocks,
        y,
        groups.tolist(),
        sequences=x,
        embedder_factory=NearestLabelEmbedder,
        block_sets=[("embedding",)],
        forest_factory=_forest,
    )
    nested = scores[("embedding",)]
    assert len(nested.macro_f1_per_fold) == 5
    # Chance for balanced binary labels is 0.5; allow three standard errors plus fold noise.
    assert nested.macro_f1 < 0.5 + 3 * nested.macro_f1_standard_error + 0.05


def test_nested_cv_finds_real_signal_in_embedding_and_reports_ablations() -> None:
    rng, groups, y = _dataset(n_groups=80)
    signal = (2 * y - 1)[:, None] * np.array([[0.8, 0.0, 0.0, 0.0]])
    sequences = signal + rng.normal(size=(len(y), 4))
    blocks = FeatureBlocks(
        {"engineered": rng.normal(size=(len(y), 3)), "physics": rng.normal(size=(len(y), 2))},
        {"engineered": ("f0", "f1", "f2"), "physics": ("p0", "p1")},
    )
    scores = nested_hybrid_cv(
        blocks,
        y,
        groups.tolist(),
        sequences=sequences,
        embedder_factory=ClassMeanEmbedder,
        forest_factory=_forest,
    )
    assert set(scores) == {
        ("engineered",),
        ("physics",),
        ("embedding",),
        ("engineered", "physics", "embedding"),
    }
    # A d' = 1.6 separation gives an optimal accuracy near Phi(0.8) = 0.79.
    assert scores[("embedding",)].macro_f1 > 0.65
    assert scores[("engineered",)].macro_f1 < 0.65


def test_forest_learns_from_missingness_of_a_diagnostic() -> None:
    """A diagnostic that is computed only for one class is information, not a gap to impute."""
    rng, groups, y = _dataset(n_groups=60)
    physics = rng.normal(size=(len(y), 1))
    physics[y == 0, 0] = np.nan
    blocks = FeatureBlocks({"physics": physics}, {"physics": ("density_z",)})
    scores = nested_hybrid_cv(blocks, y, groups.tolist(), forest_factory=_forest)
    assert scores[("physics",)].macro_f1 > 0.95


def test_block_validation_and_fold_requirements() -> None:
    with pytest.raises(ValueError, match="different row counts"):
        FeatureBlocks({"a": np.zeros((3, 1)), "b": np.zeros((4, 1))}, {"a": ("x",), "b": ("y",)})
    with pytest.raises(ValueError, match="does not match"):
        FeatureBlocks({"a": np.zeros((3, 2))}, {"a": ("x",)})
    blocks = FeatureBlocks({"a": np.zeros((4, 1))}, {"a": ("x",)})
    with pytest.raises(ValueError, match="embedding"):
        nested_hybrid_cv(blocks, np.array([0, 1, 0, 1]), ["s1", "s2", "s3", "s4"],
                         block_sets=[("embedding",)])
    with pytest.raises(ValueError, match="at least two groups"):
        nested_hybrid_cv(blocks, np.array([0, 1, 0, 1]), ["s"] * 4)


def test_nested_cv_records_every_rows_out_of_fold_prediction() -> None:
    rng = np.random.default_rng(3)
    n = 90
    y = np.repeat([0, 1], n // 2).astype(np.int64)
    groups = [f"TIC{i}" for i in range(n)]
    signal = (y[:, None] + rng.normal(0, 0.5, (n, 2))).astype(np.float64)
    tabular = FeatureBlocks({"engineered": signal}, {"engineered": ("a", "b")})
    scores = nested_hybrid_cv(tabular, y, groups, outer_splits=3, forest_factory=_forest)
    prediction = scores[("engineered",)].out_of_fold_prediction
    assert prediction is not None and prediction.shape == (n,)
    assert set(np.unique(prediction)) <= {0, 1}
    # The pooled out-of-fold predictions are the ones the fold scores were computed from.
    assert f1_score(y, prediction, average="macro") > 0.7
