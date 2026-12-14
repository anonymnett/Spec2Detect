"""System-score aggregations over per-channel residual grids.

Each aggregation defines its own score scale and must be calibrated independently.
A max residual exceeding a *mean*-calibrated threshold is only a diagnostic clue.

``AggPolicy`` is the bounded edit space for the aggregation-policy agent (paper lever
supported by SWaT diagnosis: aggregation can hide / reveal channel responses).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, Sequence

import numpy as np

AggName = Literal["mean", "max", "topk_mean", "stage_max_of_means", "stage_max_of_topk"]


@dataclass(frozen=True)
class AggPolicy:
    """One structured aggregation edit (LLM/deterministic proposer output)."""

    policy_id: str
    mode: AggName
    topk: int = 3
    # If non-empty, restrict to these column indices into the residual grid
    channel_indices: tuple[int, ...] | None = None
    # If set, stage_max_* only uses these stage names (subset stage-max)
    active_stages: tuple[str, ...] | None = None
    source: str = "catalog"  # catalog | diagnostic_heuristic | llm

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_agg_catalog(n_channels: int) -> list[AggPolicy]:
    """Small fixed catalog — same action space for deterministic and LLM arms."""
    policies = [
        AggPolicy("mean", "mean"),
        AggPolicy("max", "max"),
    ]
    for k in (1, 2, 3, 5):
        if k <= n_channels:
            policies.append(AggPolicy(f"topk_{k}", "topk_mean", topk=k))
    policies.append(AggPolicy("stage_max_means", "stage_max_of_means"))
    policies.append(AggPolicy("stage_max_topk3", "stage_max_of_topk", topk=3))
    return policies


def stage_subset_catalog(stage_names: Sequence[str]) -> list[AggPolicy]:
    """Bounded stage-masks for stage_max_of_means — upgrade over full stage_max.

    Keeps P1 in most masks (raw-water / LIT101 path) plus a few ablations.
    """
    names = list(stage_names)
    masks: list[tuple[str, ...]] = [tuple(names)]  # full == stage_max_means
    if "P1" in names:
        masks.append(("P1",))
        for other in names:
            if other != "P1":
                masks.append(("P1", other))
        # compact multi-stage
        for extra in (("P1", "P3", "P5"), ("P1", "P3", "P4"), ("P1", "P2", "P3")):
            if all(s in names for s in extra):
                masks.append(extra)
        # drop one peripheral stage from full
        for drop in ("P6", "P2", "P5"):
            if drop in names and len(names) > 2:
                masks.append(tuple(s for s in names if s != drop))
    # de-dup
    seen: set[tuple[str, ...]] = set()
    out: list[AggPolicy] = []
    for m in masks:
        m = tuple(sorted(m, key=lambda s: names.index(s) if s in names else 99))
        if m in seen:
            continue
        seen.add(m)
        tag = "all" if m == tuple(names) else "_".join(m)
        out.append(
            AggPolicy(
                f"stage_max_means__{tag}",
                "stage_max_of_means",
                active_stages=m,
                source="stage_subset_catalog",
            )
        )
    return out


def aggregate_channel_scores(
    channel_scores: np.ndarray,
    *,
    mode: AggName,
    topk: int = 3,
    stage_slices: Sequence[slice] | None = None,
) -> np.ndarray:
    """channel_scores: (T, C) -> system scores (T,)."""
    x = np.asarray(channel_scores, dtype=np.float64)
    assert x.ndim == 2
    if mode == "mean":
        return np.mean(x, axis=1)
    if mode == "max":
        return np.max(x, axis=1)
    if mode == "topk_mean":
        k = min(int(topk), x.shape[1])
        part = np.partition(x, x.shape[1] - k, axis=1)[:, -k:]
        return np.mean(part, axis=1)
    if mode in ("stage_max_of_means", "stage_max_of_topk"):
        if not stage_slices:
            raise ValueError(f"{mode} requires stage_slices")
        parts = []
        for sl in stage_slices:
            block = x[:, sl]
            if block.shape[1] == 0:
                continue
            if mode == "stage_max_of_means":
                parts.append(np.mean(block, axis=1))
            else:
                k = min(int(topk), block.shape[1])
                parts.append(np.mean(np.partition(block, block.shape[1] - k, axis=1)[:, -k:], axis=1))
        return np.maximum.reduce(parts)
    raise ValueError(f"Unknown aggregation {mode}")


def apply_agg_policy(
    channel_scores: np.ndarray,
    policy: AggPolicy,
    *,
    stage_slices: Sequence[slice] | None = None,
    stage_names: Sequence[str] | None = None,
) -> np.ndarray:
    x = np.asarray(channel_scores, dtype=np.float64)
    if policy.channel_indices is not None:
        x = x[:, list(policy.channel_indices)]
        # stage policies need remapped slices — fall back to global modes on subset
        if policy.mode.startswith("stage_"):
            return aggregate_channel_scores(x, mode="topk_mean", topk=policy.topk)
        return aggregate_channel_scores(x, mode=policy.mode, topk=policy.topk)

    slices = list(stage_slices) if stage_slices is not None else None
    if (
        policy.active_stages is not None
        and slices is not None
        and stage_names is not None
        and policy.mode.startswith("stage_")
    ):
        name_to_sl = {n: sl for n, sl in zip(stage_names, slices)}
        slices = [name_to_sl[n] for n in policy.active_stages if n in name_to_sl]
        if not slices:
            raise ValueError(f"No stages resolved for {policy.policy_id}")
    return aggregate_channel_scores(
        x, mode=policy.mode, topk=policy.topk, stage_slices=slices
    )


def threshold_for_far(cal_scores: np.ndarray, far_budget: float) -> dict[str, float]:
    """Threshold on calibration scores targeting empirical FAR ≈ budget (alarm if score >= thr).

    Primary rule: thr = percentile(scores, 100 * (1 - far_budget)).
    If ties push FAR above budget, walk upward through unique values until FAR <= budget.
    """
    s = np.asarray(cal_scores, dtype=np.float64)
    n = len(s)
    if n == 0:
        return {"threshold": float("inf"), "achieved_far": 0.0}
    far_budget = float(np.clip(far_budget, 0.0, 1.0))
    if far_budget <= 0.0:
        thr = float(np.max(s)) + 1e-12
        return {"threshold": thr, "achieved_far": float(np.mean(s >= thr))}
    if far_budget >= 1.0:
        thr = float(np.min(s)) - 1e-12
        return {"threshold": thr, "achieved_far": float(np.mean(s >= thr))}

    q = 100.0 * (1.0 - far_budget)
    thr = float(np.percentile(s, q))
    achieved = float(np.mean(s >= thr))
    if achieved > far_budget + 1e-12:
        # Percentile slightly overshot due to ties/interpolation. Search unique
        # thresholds and keep the *loosest* (lowest) thr with FAR <= budget.
        # Iterating high→low and breaking at first hit would wrongly select ~max.
        uniq = np.unique(s)[::-1]
        best_thr, best_far = thr, achieved
        for cand in uniq:
            far = float(np.mean(s >= cand))
            if far <= far_budget + 1e-12:
                best_thr, best_far = float(cand), far
            elif best_far <= far_budget + 1e-12:
                break
        if best_far <= far_budget + 1e-12:
            thr, achieved = best_thr, best_far
        else:
            # Inclusive >= cannot hit (0, budget] on a single-value mass.
            thr = float(np.nextafter(float(np.max(s)), float("inf")))
            achieved = float(np.mean(s >= thr))
    return {"threshold": thr, "achieved_far": achieved}
