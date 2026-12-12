"""Multi-branch CNN over the candidate views of :mod:`transiteye.classification.multiview`.

Each view has its own convolutional branch, because each lives on its own coordinate (orbital
phase, time from mid-event in durations, time from the secondary) and carries different physics.
The odd and even views share one encoder (a Siamese pair): the network sees their sum and the
absolute difference of their embeddings, which is invariant under swapping odd and even. That
symmetry is physical, because which cycle is called "odd" is an arbitrary choice of epoch.

A small MLP embeds the scalar vector. The branch embeddings are concatenated and a fusion head
produces class logits. Any branch can be switched off at construction, which is how the branch
ablations are trained.

Import this module only from the optional deep-learning workflow; it requires PyTorch.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import torch
from torch import Tensor, nn

from transiteye.classification.multiview import SCALAR_NAMES, SIGNAL_SCALARS, VIEW_SHAPES
from transiteye.classification.sequence_model import _ResidualBlock

_SECONDARY_PHASE = SCALAR_NAMES.index("secondary_phase")
BRANCHES = ("global", "local", "odd_even", "secondary", "centroid", "scalars")


class _Encoder(nn.Module):
    """Residual 1-D encoder ending in segment pooling, so coarse position survives pooling."""

    def __init__(self, channels: int, width: int, stages: int, segments: int, embedding: int, dropout: float):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv1d(channels, width, kernel_size=9, padding=4, bias=False),
            nn.GroupNorm(8, width),
            nn.GELU(),
            _ResidualBlock(width, width, stride=1, kernel_size=7),
        ]
        current = width
        for stage in range(stages):
            target = min(4 * width, current * 2)
            layers.append(_ResidualBlock(current, target, stride=2, kernel_size=7 if stage == 0 else 5))
            current = target
        layers.append(_ResidualBlock(current, current, stride=1, kernel_size=5))
        self.body = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(segments)
        self.project = nn.Sequential(
            nn.Flatten(),
            nn.Linear(current * segments, embedding),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, values: Tensor) -> Tensor:
        return self.project(self.pool(self.body(values)))


class MultiViewCNN(nn.Module):
    """Fuse global, local, odd/even, secondary, centroid and scalar branches into class logits."""

    def __init__(
        self,
        class_count: int = 2,
        width: int = 32,
        embedding: int = 64,
        dropout: float = 0.25,
        branches: Iterable[str] = BRANCHES,
        stellar_scalars: bool = True,
    ) -> None:
        super().__init__()
        self.branches = tuple(branch for branch in BRANCHES if branch in set(branches))
        unknown = set(branches) - set(BRANCHES)
        if unknown or not self.branches:
            raise ValueError(f"Unknown or empty branch selection: {sorted(unknown)}")
        if class_count < 2 or width < 8 or width % 8 or embedding < 2 or not 0 <= dropout < 1:
            raise ValueError("Invalid class count, width, embedding size or dropout.")
        self.scalar_count = len(SCALAR_NAMES) if stellar_scalars else len(SIGNAL_SCALARS)
        stages = {"global": 4, "local": 3, "odd_even": 2, "secondary": 2, "centroid": 2}
        segments = {"global": 16, "local": 8, "odd_even": 4, "secondary": 4, "centroid": 4}
        self.encoders = nn.ModuleDict()
        fused = 0
        for name in self.branches:
            if name == "scalars":
                self.encoders[name] = nn.Sequential(
                    nn.Linear(self.scalar_count, 64), nn.GELU(), nn.Linear(64, embedding), nn.GELU()
                )
                fused += embedding
            elif name == "odd_even":
                self.encoders[name] = _Encoder(2, width, stages[name], segments[name], embedding, dropout)
                fused += 2 * embedding
            else:
                channels = VIEW_SHAPES[name][0]
                self.encoders[name] = _Encoder(channels, width, stages[name], segments[name], embedding, dropout)
                fused += embedding
        self.head = nn.Sequential(
            nn.LayerNorm(fused),
            nn.Linear(fused, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, class_count),
        )

    def embed(self, inputs: Mapping[str, Tensor]) -> Tensor:
        """Concatenated branch embeddings (the fusion head's input)."""
        parts: list[Tensor] = []
        for name in self.branches:
            if name == "scalars":
                parts.append(self.encoders[name](inputs["scalars"][:, : self.scalar_count]))
            elif name == "odd_even":
                pair = inputs["odd_even"]
                odd = self.encoders[name](pair[:, 0:2])
                even = self.encoders[name](pair[:, 2:4])
                parts += [odd + even, (odd - even).abs()]
            else:
                parts.append(self.encoders[name](inputs[name]))
        return torch.cat(parts, dim=1)

    def forward(self, inputs: Mapping[str, Tensor]) -> Tensor:
        """Return uncalibrated class logits."""
        return self.head(self.embed(inputs))


def reverse_time(inputs: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Time-reverse every view (phase -> -phase) and the secondary phase scalar with it.

    The global view spans phase [-0.5, 0.5) with an even bin count, so flipping maps phase 0 to
    itself and a secondary at phase phi to 1 - phi; the scalar is mapped the same way so the
    views and scalars stay one consistent, time-reversed observation.
    """
    output = {name: (value if name == "scalars" else value.flip(-1)) for name, value in inputs.items()}
    if "scalars" in inputs:
        scalars = inputs["scalars"].clone()
        scalars[:, _SECONDARY_PHASE] = torch.remainder(1.0 - scalars[:, _SECONDARY_PHASE], 1.0)
        output["scalars"] = scalars
    return output
