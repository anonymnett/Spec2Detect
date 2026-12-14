"""One-step linear autoregression on a chosen sensor group.

Each sensor in the group is predicted from the recent history of every sensor
in that group. The anomaly score is the absolute residual, in training-set
standard deviations. Sensors outside the group are not read and not scored.
"""

from __future__ import annotations

import time

import numpy as np

from spec2detect.cav import CHANNELS


class ChannelScaler:
    """Per-channel z-score fit on one set of clean sample indices."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, samples: np.ndarray) -> "ChannelScaler":
        if samples.ndim != 2 or samples.shape[1] != len(CHANNELS):
            raise ValueError(f"expected (n, {len(CHANNELS)}) samples, got {samples.shape}")
        mean = samples.mean(axis=0)
        scale = samples.std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
        self.mean_ = mean.astype(np.float64, copy=False)
        self.scale_ = scale.astype(np.float64, copy=False)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("scaler is not fit")
        return (values - self.mean_) / self.scale_


class GroupAR:
    """Ridge autoregression for one group of channels."""

    def __init__(
        self,
        channels: tuple[int, ...],
        lag: int,
        ridge: float,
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
        self.ridge = float(ridge)
        self.beta_: np.ndarray | None = None

    @property
    def parameter_count(self) -> int:
        if self.beta_ is None:
            raise RuntimeError("model is not fit")
        return int(self.beta_.size)

    @property
    def parameter_bytes(self) -> int:
        if self.beta_ is None:
            raise RuntimeError("model is not fit")
        return int(self.beta_.nbytes)

    def _design(self, series: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        targets = np.asarray(targets, dtype=np.int64)
        n_targets = targets.size
        width = 1 + len(self.channels) * self.lag
        design = np.empty((n_targets, width), dtype=np.float64)
        design[:, 0] = 1.0
        column = 1
        for step in range(1, self.lag + 1):
            history = series[targets - step][:, self.channels]
            design[:, column : column + len(self.channels)] = history
            column += len(self.channels)
        observed = series[targets][:, self.outputs]
        return design, observed

    def fit(
        self,
        series: np.ndarray,
        targets: np.ndarray,
        *,
        deadline: float | None = None,
        time_fn=None,
    ) -> "GroupAR":
        """Fit the ridge model. ``deadline`` is an absolute ``time.perf_counter`` value."""

        clock = time.perf_counter if time_fn is None else time_fn
        if deadline is not None and clock() > deadline:
            raise TimeoutError("linear fit exceeded the construction-time limit")
        design, observed = self._design(series, targets)
        if deadline is not None and clock() > deadline:
            raise TimeoutError("linear fit exceeded the construction-time limit")
        count, width = design.shape
        gram = (design.T @ design) / count
        if deadline is not None and clock() > deadline:
            raise TimeoutError("linear fit exceeded the construction-time limit")
        penalty = np.eye(width, dtype=np.float64)
        penalty[0, 0] = 0.0
        gram = gram + self.ridge * penalty
        rhs = (design.T @ observed) / count
        if deadline is not None and clock() > deadline:
            raise TimeoutError("linear fit exceeded the construction-time limit")
        self.beta_ = np.linalg.solve(gram, rhs)
        if deadline is not None and clock() > deadline:
            raise TimeoutError("linear fit exceeded the construction-time limit")
        return self

    def score(self, series: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Absolute residuals, shape ``(n_targets, n_outputs)``."""

        if self.beta_ is None:
            raise RuntimeError("model is not fit")
        design, observed = self._design(series, targets)
        return np.abs(observed - design @ self.beta_)


class GroupingModel:
    """One or more group models that together score every sensor once."""

    def __init__(
        self,
        groups: tuple[tuple[int, ...], ...],
        lag: int,
        ridge: float,
    ) -> None:
        covered = [channel for group in groups for channel in group]
        if sorted(covered) != list(range(len(CHANNELS))) or len(covered) != len(CHANNELS):
            raise ValueError(f"groups must partition the sensors, got {groups}")
        self.groups = groups
        self.models = [GroupAR(group, lag, ridge) for group in groups]

    def fit(self, series: np.ndarray, targets: np.ndarray) -> "GroupingModel":
        for model in self.models:
            model.fit(series, targets)
        return self

    def score(self, series: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Absolute residuals for all sensors, shape ``(n_targets, 3)``."""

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
