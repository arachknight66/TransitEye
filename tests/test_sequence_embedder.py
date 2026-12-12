"""The CNN embedder satisfies the hybrid forest's Embedder protocol and is deterministic."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from transiteye.classification.sequence_embedder import CandidateSequenceEmbedder  # noqa: E402


def _sequences(n: int = 48, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Box-shaped dips (transit-like) versus V-shaped dips (eclipse-like) in noise."""
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n // 2).astype(np.int64)
    phase = np.linspace(-5, 5, 256)
    box = np.where(np.abs(phase) < 0.5, -3.0, 0.0)
    vee = np.clip(-3.0 + 6.0 * np.abs(phase), -3.0, 0.0)
    x = np.zeros((n, 3, 256), dtype=np.float32)
    for i, label in enumerate(y):
        shape = box if label == 0 else vee
        x[i, 0] = shape + rng.normal(0, 0.3, 256)
        x[i, 1] = shape + rng.normal(0, 0.3, 256)
        x[i, 2] = 1.0
    return x, y


def test_embedding_shape_logits_and_determinism() -> None:
    x, y = _sequences()
    first = CandidateSequenceEmbedder(maximum_epochs=3, patience=2).fit(x, y)
    second = CandidateSequenceEmbedder(maximum_epochs=3, patience=2).fit(x, y)
    embedding = first.transform(x)
    assert embedding.shape == (len(x), 128)
    assert np.all(np.isfinite(embedding))
    assert first.logits(x).shape == (len(x), 2)
    assert 1 <= first.selected_epoch <= 3
    np.testing.assert_allclose(embedding, second.transform(x), rtol=1e-5, atol=1e-6)


def test_transform_before_fit_and_bad_input_are_refused() -> None:
    x, y = _sequences()
    with pytest.raises(RuntimeError):
        CandidateSequenceEmbedder().transform(x)
    with pytest.raises(ValueError):
        CandidateSequenceEmbedder().fit(x[:, 0, :], y)


def test_cnn_defaults_keep_the_frozen_v1_architecture_and_options_change_depth() -> None:
    from transiteye.classification.sequence_model import CandidateSequenceCNN

    v1 = CandidateSequenceCNN(class_count=2)
    assert sum(p.numel() for p in v1.parameters()) == 324_130
    deeper = CandidateSequenceCNN(class_count=2, width=32, extra_blocks=1)
    assert deeper(torch.zeros(4, 3, 256)).shape == (4, 2)
    assert set(v1.state_dict()) < set(deeper.state_dict())
    with pytest.raises(ValueError):
        CandidateSequenceCNN(class_count=2, width=20)
