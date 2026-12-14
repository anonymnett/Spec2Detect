"""HAI 21.03 manifest, label rules, and process-level candidate costs.

This module does not read confirmation files. Detection scores are not an input
to the split or to the proposed budgets.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DATA_ROOT = Path(os.environ.get("HAI_DATA_ROOT", "data/hai-21.03"))
TRAIN_FILES = ("train1.csv", "train2.csv", "train3.csv")
DEVELOPMENT_FILES = ("test1.csv", "test2.csv", "test3.csv")
PERMITTED_FILES = TRAIN_FILES + DEVELOPMENT_FILES
FORBIDDEN_FILES = ("test4.csv", "test5.csv")

TIME_COLUMN = "time"
LABEL_COLUMNS = ("attack", "attack_P1", "attack_P2", "attack_P3")
SYSTEM_LABEL = "attack"
PROCESS_LABELS = ("attack_P1", "attack_P2", "attack_P3")
PROCESS_NAMES = ("P1", "P2", "P3", "P4")

LAG = 10
GAP = LAG
RIDGE = 0.001
MLP_HIDDEN = 32
MLP_LEARNING_RATE = 0.01
MLP_EPOCHS = 40
MLP_BATCH = 512
MLP_SEED = 0
CALIBRATION_FPR_LIMIT = 0.01
PILOT_PROCESS = "P1"

LOW_CARDINALITY_LIMIT = 20


def assert_permitted(name: str) -> None:
    if name in FORBIDDEN_FILES:
        raise PermissionError(f"{name} is a confirmation file and stays unopened")
    if name not in PERMITTED_FILES:
        raise PermissionError(f"{name} is not in the Spec2Detect HAI manifest")


def process_of(channel: str) -> str:
    prefix = channel.split("_", 1)[0]
    if prefix not in PROCESS_NAMES:
        raise ValueError(f"{channel} is not a P1–P4 channel")
    return prefix


def groups_from_channels(channels: list[str]) -> dict[str, tuple[str, ...]]:
    grouped = {name: [] for name in PROCESS_NAMES}
    for channel in channels:
        grouped[process_of(channel)].append(channel)
    if any(not grouped[name] for name in PROCESS_NAMES):
        raise ValueError(f"a process has no channels: {grouped}")
    result = {name: tuple(grouped[name]) for name in PROCESS_NAMES}
    result["all"] = tuple(channels)
    return result


def linear_active(n_inputs: int, n_kept: int, lag: int = LAG) -> int:
    """Active coefficients of a ridge autoregression after output pruning.

    A shared model is counted once. Keeping ``n_kept`` outputs costs
    ``(1 + n_inputs * lag) * n_kept``, which is the intercept and the lagged
    inputs for each kept output.
    """

    if n_inputs < 1 or n_kept < 1 or n_kept > n_inputs:
        raise ValueError("kept outputs must be a non-empty subset of the inputs")
    return (1 + n_inputs * lag) * n_kept


def mlp_active(n_inputs: int, n_kept: int, lag: int = LAG, hidden: int = MLP_HIDDEN) -> int:
    """Active coefficients of the one-hidden-layer network after output pruning.

    The hidden layer stays when only one output is kept. Two outputs of the
    same network therefore cost less than two copies of a one-output network.
    """

    if n_inputs < 1 or n_kept < 1 or n_kept > n_inputs:
        raise ValueError("kept outputs must be a non-empty subset of the inputs")
    width_in = n_inputs * lag
    return width_in * hidden + hidden + hidden * n_kept + n_kept


def training_intervals(n_rows: int, gap: int = GAP, lag: int = LAG) -> dict[str, list[list[int]]]:
    """Split one normal training file into fit, gap, and normal calibration.

    The two roles are disjoint. The gap is at least the lag, so a calibration
    window cannot read a fit timestamp. Nothing in this split uses a label
    beyond the caller's guarantee that the file is normal.
    """

    if n_rows <= 2 * lag + gap:
        raise ValueError(f"{n_rows} rows cannot hold a fit role, a gap, and a calibration role")
    fit_end = (n_rows - gap) // 2
    calibration_start = fit_end + gap
    if fit_end <= lag or n_rows - calibration_start <= lag:
        raise ValueError("a role would have no target with a full causal window")
    return {
        "fit": [[0, fit_end]],
        "gap": [[fit_end, calibration_start]],
        "normal_calibration": [[calibration_start, n_rows]],
    }


def development_intervals(
    n_rows: int,
    events: list[tuple[int, int]],
    gap: int = GAP,
) -> dict[str, list[list[int]]]:
    """Split one development file without cutting an annotated attack event.

    The cut starts at the midpoint. An event that contains the cut stays in
    development-selection. The following gap must also stay clear of events.
    If the next event starts inside that gap and the normal rows before it
    cannot hold the gap, that event stays in selection as well. Check receives
    only whole events.
    """

    if gap < 1:
        raise ValueError("gap must be positive")
    ordered = tuple(sorted(tuple(event) for event in events))
    for start, end in ordered:
        if start < 0 or end > n_rows or start >= end:
            raise ValueError(f"event {(start, end)} is outside the file")
    for (start, end), (next_start, _) in zip(ordered, ordered[1:]):
        if end > next_start:
            raise ValueError("attack events overlap")
    cut = n_rows // 2
    while cut < n_rows:
        covering = _event_covering(ordered, cut)
        if covering is not None:
            cut = covering[1]
            continue
        blocker = _event_overlapping(ordered, cut, min(n_rows, cut + gap))
        if blocker is None:
            break
        pulled = blocker[0] - gap
        if pulled >= 0 and _event_overlapping(ordered, pulled, blocker[0]) is None:
            cut = pulled
            break
        cut = blocker[1]
    gap_end = min(n_rows, cut + gap)
    return {
        "development_selection": [] if cut == 0 else [[0, cut]],
        "gap": [] if gap_end == cut else [[cut, gap_end]],
        "development_check": [] if gap_end >= n_rows else [[gap_end, n_rows]],
    }


def events_stay_intact(intervals: dict[str, list[list[int]]], events: list[tuple[int, int]]) -> bool:
    selection = _covers(intervals["development_selection"])
    check = _covers(intervals["development_check"])
    gap = _covers(intervals["gap"])
    for start, end in events:
        in_selection = _span_inside(start, end, selection)
        in_check = _span_inside(start, end, check)
        if in_selection == in_check or _overlaps(start, end, gap):
            return False
    return True


def target_indices(intervals: list[list[int]], lag: int, breaks_after: list[int] | None = None) -> np.ndarray:
    """Targets whose lag history stays inside one interval and does not cross a time break."""

    breaks = set(breaks_after or [])
    parts = []
    for start, end in intervals:
        for target in range(start + lag, end):
            if any(index in breaks for index in range(target - lag, target)):
                continue
            parts.append(target)
    if not parts:
        return np.empty(0, dtype=np.int64)
    return np.asarray(parts, dtype=np.int64)


def channel_kind(unique_count: int) -> str:
    if unique_count <= 1:
        return "constant"
    if unique_count <= 2:
        return "binary"
    if unique_count <= LOW_CARDINALITY_LIMIT:
        return "low_cardinality"
    return "high_cardinality"


def catalog_costs(groups: dict[str, tuple[str, ...]]) -> dict:
    """Deployment costs from architecture only. Detection scores are not an input."""

    rows = []
    for name in (*PROCESS_NAMES, "all"):
        width = len(groups[name])
        rows.append(
            {
                "group": name,
                "n_inputs": width,
                "linear_one_output": linear_active(width, 1),
                "linear_full_export": linear_active(width, width),
                "mlp_one_output": mlp_active(width, 1),
                "mlp_full_export": mlp_active(width, width),
            }
        )
    process_rows = [row for row in rows if row["group"] != "all"]
    return {
        "candidates": rows,
        "deployment_budgets": {
            "process_linear_full_export": max(row["linear_full_export"] for row in process_rows),
            "process_mlp_one_output": max(row["mlp_one_output"] for row in process_rows),
            "rule": (
                "process_linear_full_export is the largest full linear export among P1–P4. "
                "process_mlp_one_output is the largest single-output MLP among P1–P4. "
                "A single exported output is a complete system-level detector. "
                "The all-channels model is listed separately and is not admitted by these two caps. "
                "Development average precision is not an input."
            ),
        },
    }


def propose_budgets(measurements: dict, costs: dict) -> dict:
    """Turn the training-only pilot into construction and deployment budgets.

    Timeouts are multiples of the measured P1 fits. The all-channels multiples
    are an unverified allowance, not a second measurement. No detection score
    enters this function.
    """

    linear_fit = float(measurements["linear_fit_seconds"])
    mlp_fit = float(measurements["mlp_fit_seconds"])
    load = float(measurements["load_seconds"])
    profile = float(measurements["profile_seconds"])
    infer = float(measurements["inference_batch_seconds"])
    calibration_rows = int(measurements["normal_calibration_targets"])
    batches = max(1, int(np.ceil(calibration_rows / MLP_BATCH)))
    linear_process_timeout = max(60.0, 5.0 * linear_fit)
    mlp_process_timeout = max(300.0, 5.0 * mlp_fit)
    linear_all_timeout = max(120.0, 10.0 * linear_fit)
    mlp_all_timeout = max(600.0, 10.0 * mlp_fit)
    n_process = 4
    fitting_allowance = (
        n_process * linear_process_timeout
        + n_process * mlp_process_timeout
        + linear_all_timeout
        + mlp_all_timeout
    )
    validation_allowance = 10.0 * batches * infer
    search_allowance = 60.0
    llm_episodes = 8
    llm_seconds_per_episode = 180.0
    llm_allowance = llm_episodes * llm_seconds_per_episode
    llm_prompt_token_cap = llm_episodes * 50_000
    return {
        "development_average_precision_used": False,
        "construction_time_budget_seconds": (
            load + profile + fitting_allowance + validation_allowance + search_allowance + llm_allowance
        ),
        "accounts": {
            "loading_seconds": load,
            "profiling_seconds": profile,
            "fitting_allowance_seconds": fitting_allowance,
            "validation_allowance_seconds": validation_allowance,
            "search_allowance_seconds": search_allowance,
            "llm_allowance_seconds": llm_allowance,
            "llm_prompt_token_cap": llm_prompt_token_cap,
            "llm_episodes_capped": llm_episodes,
        },
        "candidate_timeouts_seconds": {
            "linear_process": linear_process_timeout,
            "mlp_process": mlp_process_timeout,
            "linear_all_channels": linear_all_timeout,
            "mlp_all_channels": mlp_all_timeout,
            "all_channels_timeout_is_a_measurement": False,
        },
        "failed_fit": (
            "A candidate that raises or exceeds its timeout is marked failed. "
            "The elapsed time, up to the timeout, counts toward the construction budget. "
            "The candidate is not retried with a new architecture and is not available "
            "to the constructor. A later query of a model that already fitted is free."
        ),
        "deployment_budgets": costs["deployment_budgets"],
        "deployment_memory": {
            "process_model_peak_rss_mebibytes": measurements["peak_rss_mebibytes"],
            "process_model_memory_limit_mebibytes": 2.0 * float(measurements["peak_rss_mebibytes"]),
            "all_channels_memory_limit": "not established; the all-channels model was not fit",
        },
        "inference_batch_size": MLP_BATCH,
    }


def _event_covering(events: tuple[tuple[int, int], ...], index: int) -> tuple[int, int] | None:
    for start, end in events:
        if start <= index < end:
            return (start, end)
    return None


def _event_overlapping(
    events: tuple[tuple[int, int], ...],
    start: int,
    end: int,
) -> tuple[int, int] | None:
    for event_start, event_end in events:
        if event_start < end and event_end > start:
            return (event_start, event_end)
    return None


def _covers(spans: list[list[int]]) -> list[tuple[int, int]]:
    return [(start, end) for start, end in spans]


def _span_inside(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start >= span_start and end <= span_end for span_start, span_end in spans)


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < span_end and end > span_start for span_start, span_end in spans)
