"""One-hidden-layer predictor for one sensor group.

The network reads the previous ``lag`` timestamps of the channels in its group
and predicts the next value of each of those channels. The anomaly score is
the absolute residual in training-set standard deviations. Channels outside
the group are not inputs and are not scored.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from spec2detect.cav import CHANNELS

MLP_LAG = 10
MLP_EPOCHS = 40
MLP_BATCH = 512
MLP_SEED = 0
HIDDEN_GRID = (16, 32)
LR_GRID = (1e-3, 1e-2)


class _ResidualNet(nn.Module):
    def __init__(self, width_in: int, hidden: int, width_out: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, width_out),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


class GroupMLP:
    """Compact MLP autoregression for one group of channels."""

    def __init__(
        self,
        channels: tuple[int, ...],
        lag: int = MLP_LAG,
        hidden: int = 16,
        learning_rate: float = 1e-3,
        epochs: int = MLP_EPOCHS,
        batch_size: int = MLP_BATCH,
        seed: int = MLP_SEED,
        outputs: tuple[int, ...] | None = None,
    ) -> None:
        if lag < 1:
            raise ValueError("lag must be positive")
        if not channels:
            raise ValueError("a group needs at least one channel")
        self.channels = tuple(channels)
        self.outputs = self.channels if outputs is None else tuple(outputs)
        if not self.outputs or any(index not in self.channels for index in self.outputs):
            raise ValueError("outputs must be a non-empty subset of the inputs")
        self.lag = lag
        self.hidden = hidden
        self.learning_rate = float(learning_rate)
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.net_: _ResidualNet | None = None

    def _windows(self, series: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        targets = np.asarray(targets, dtype=np.int64)
        if targets.size == 0 or np.any(targets < self.lag):
            raise ValueError("every target needs a full history inside the series")
        frames = [
            series[targets - step][:, self.channels] for step in range(1, self.lag + 1)
        ]
        history = np.concatenate(frames, axis=1).astype(np.float32, copy=False)
        observed = series[targets][:, self.outputs].astype(np.float32, copy=False)
        return history, observed

    def fit(
        self,
        series: np.ndarray,
        targets: np.ndarray,
        *,
        deadline: float | None = None,
        time_fn=None,
    ) -> "GroupMLP":
        """Fit the network. ``deadline`` is an absolute ``time.perf_counter`` value."""

        history, observed = self._windows(series, targets)
        torch.manual_seed(self.seed)
        net = _ResidualNet(history.shape[1], self.hidden, observed.shape[1])
        optimizer = torch.optim.Adam(net.parameters(), lr=self.learning_rate)
        inputs = torch.from_numpy(history)
        labels = torch.from_numpy(observed)
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        clock = time.perf_counter if time_fn is None else time_fn
        net.train()
        count = inputs.shape[0]
        for _ in range(self.epochs):
            if deadline is not None and clock() > deadline:
                raise TimeoutError("MLP fit exceeded the construction-time limit")
            order = torch.randperm(count, generator=generator)
            for start in range(0, count, self.batch_size):
                if deadline is not None and clock() > deadline:
                    raise TimeoutError("MLP fit exceeded the construction-time limit")
                batch = order[start : start + self.batch_size]
                predicted = net(inputs[batch])
                loss = torch.mean((predicted - labels[batch]) ** 2)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        if deadline is not None and clock() > deadline:
            raise TimeoutError("MLP fit exceeded the construction-time limit")
        net.eval()
        self.net_ = net
        return self

    def score(self, series: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Absolute residuals, shape ``(n_targets, n_outputs)``."""

        if self.net_ is None:
            raise RuntimeError("model is not fit")
        history, observed = self._windows(series, targets)
        with torch.no_grad():
            predicted = self.net_(torch.from_numpy(history)).numpy()
        return np.abs(observed - predicted).astype(np.float64)

    @property
    def parameter_count(self) -> int:
        if self.net_ is None:
            raise RuntimeError("model is not fit")
        return sum(parameter.numel() for parameter in self.net_.parameters())

    @property
    def parameter_bytes(self) -> int:
        if self.net_ is None:
            raise RuntimeError("model is not fit")
        return sum(parameter.numel() * parameter.element_size() for parameter in self.net_.parameters())


class GroupingMLP:
    """One MLP per group, covering every sensor once."""

    def __init__(
        self,
        groups: tuple[tuple[int, ...], ...],
        lag: int = MLP_LAG,
        hidden: int = 16,
        learning_rate: float = 1e-3,
        epochs: int = MLP_EPOCHS,
        batch_size: int = MLP_BATCH,
        seed: int = MLP_SEED,
    ) -> None:
        covered = [channel for group in groups for channel in group]
        if sorted(covered) != list(range(len(CHANNELS))) or len(covered) != len(CHANNELS):
            raise ValueError(f"groups must partition the sensors, got {groups}")
        self.groups = groups
        self.models = [
            GroupMLP(group, lag, hidden, learning_rate, epochs, batch_size, seed)
            for group in groups
        ]

    def fit(self, series: np.ndarray, targets: np.ndarray) -> "GroupingMLP":
        for model in self.models:
            model.fit(series, targets)
        return self

    def score(self, series: np.ndarray, targets: np.ndarray) -> np.ndarray:
        scores = np.empty((len(targets), len(CHANNELS)), dtype=np.float64)
        for model in self.models:
            scores[:, model.channels] = model.score(series, targets)
        return scores

    @property
    def parameter_count(self) -> int:
        return sum(model.parameter_count for model in self.models)

    @property
    def parameter_bytes(self) -> int:
        return sum(model.parameter_bytes for model in self.models)
