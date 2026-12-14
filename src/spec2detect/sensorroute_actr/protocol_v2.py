"""Protocol v2: the single authoritative definition of calibration, warm-up, validity, eligibility and ranking.

Everything that decides *which threshold is used* or *which policy is chosen* lives here and is imported by the batch
evaluator (search), the streaming monitor (deployment) and the exporter. Nothing else may re-implement these rules.

Evidence-status policy (a conservative rule, NOT a standard three-valued logic)
-------------------------------------------------------------------------------
Each sample of each node is either VALID (it carries a robustness value) or UNKNOWN (it carries no value). Nothing is
imputed. The rules are:

* stage s        : valid at t iff the stage model has seen ``depth(s)`` consecutive samples with every input available.
* and / or       : valid iff EVERY argument is valid; the value is min / max of the values. There is no short-circuit: a
                   definite branch never overrides an unknown one. (Kleene logic would let ``true or unknown`` be true; this
                   policy does not.) No truth tables of a standard three-valued logic are implemented or claimed.
* hist / once w  : valid iff the argument was valid at each of the last ``w`` samples (full window, no partial window).
* policy         : valid iff every clause is valid; margin = max_c (rho_c - thr_c).
* decision       : ALARM / CLEAR only when the policy is valid, UNKNOWN otherwise (paper Figure 1). UNKNOWN is never reported as CLEAR.

Consequences, defined once here:

* ``formula_need`` is the number of fresh consecutive valid input samples before a formula's first valid output
  (``need = depth`` for a stage, ``max(args)`` for and/or, ``need(arg) + w - 1`` for hist/once). The first valid index
  of a stream that starts fully available is ``need - 1``.
* Batch evaluation of a stream that starts at row 0 treats rows ``[0, need-1)`` as UNKNOWN (startup prefix). In metrics an UNKNOWN
  row is a non-alarm (it can neither be a detection nor a false alarm) and it stays in every denominator; the counts are reported.
  In margin arrays the prefix carries ``SENTINEL`` so that AP ranks it below every valid row.
* Calibration uses only the VALID rows of the clean-calibration stream, for the policy being calibrated.
* A stream that continues an earlier stream may be given ``offset`` context rows; the startup prefix is then counted
  from the first context row.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

SEMANTICS_VERSION = "v2"
BETA = 0.01
FAR_GATE = 0.05
LOSS_SLACK = 0.15
SENTINEL = -1.0e6  # margin value of an UNKNOWN row (finite, below every valid margin)
FAMILY_DEPTH = {"ar": 6, "rolling_var": 60}  # AR lag 5 -> 6 samples; rolling variance window 60 (asserted against StreamComp.depth in tests)
VALID, UNAVAILABLE, INSUFFICIENT = "valid", "unavailable_input", "insufficient_history"
ALARM, CLEAR, UNKNOWN = "ALARM", "CLEAR", "UNKNOWN"
NORMAL = CLEAR  # same valid non-alarm; Figure 1 uses CLEAR


def protocol_loss(recall: float, fa_per_h: float, fa_ref: float) -> float:
    """Paper eq. (3) / supplement (S1): L = (1 - R_sel) + 0.1 * (FA/h_sel) / fa_ref."""
    ref = float(fa_ref) if float(fa_ref) > 0 else 1.0
    return (1.0 - float(recall)) + 0.1 * float(fa_per_h) / ref


# ---------------------------------------------------------------------------
# Validity / warm-up
# ---------------------------------------------------------------------------
def formula_need(f: dict[str, Any], depth: dict[str, int]) -> int:
    op = f["op"]
    if op == "stage":
        return int(depth[f["name"]])
    if op in ("and", "or"):
        return max(formula_need(a, depth) for a in f["args"])
    return formula_need(f["arg"], depth) + int(f["w"]) - 1


def policy_need(clauses: Sequence[dict[str, Any]], depth: dict[str, int]) -> int:
    return max(formula_need(c, depth) for c in clauses)


def valid_start(clauses: Sequence[dict[str, Any]], depth: dict[str, int]) -> int:
    """Index of the first VALID row of a stream that starts fully available."""
    return policy_need(clauses, depth) - 1


# ---------------------------------------------------------------------------
# Calibration (the only implementation)
# ---------------------------------------------------------------------------
def _inclusive_far(ss: np.ndarray, thr: float) -> float:
    """Empirical FAR under the deployed alarm ``score >= thr``."""
    n = len(ss)
    if n == 0:
        return 0.0
    return float(np.mean(ss >= thr))


def thr_sorted(ss: np.ndarray, p: float) -> float:
    """Interpolated (1-p) quantile, then clamped so inclusive FAR is feasible.

    Alarm uses ``score >= threshold``. A nominal β is not a universal empirical
    guarantee under ties (supplement). If every valid score is equal, no finite
    threshold on that mass has 0 < FAR ≤ p under ``>=``; we place the threshold
    strictly above the mass (nextafter) so FAR is 0 rather than 1.
    """
    n = len(ss)
    q = np.true_divide(100.0 * (1.0 - p), 100)
    vi = (n - 1) * q
    lo = int(np.floor(vi))
    hi = min(lo + 1, n - 1)
    t = vi - lo
    a, b = ss[lo], ss[hi]
    d = b - a
    thr = b - d * (1 - t) if t >= 0.5 else a + d * t
    if a == b:
        thr = a
    thr = float(thr)
    achieved = _inclusive_far(ss, thr)
    if achieved > p + 1e-12:
        c_max = int(math.floor((p + 1e-12) * n))
        while c_max > 0 and (c_max / n) > p + 1e-12:
            c_max -= 1
        if c_max > 0:
            v = ss[n - c_max]
            if n - np.searchsorted(ss, v, "left") > c_max:
                i = int(np.searchsorted(ss, v, "right"))
                if i >= n:
                    v = None
                else:
                    v = ss[i]
            if v is not None:
                thr = float(v)
                achieved = _inclusive_far(ss, thr)
        if achieved > p + 1e-12:
            # Inclusive tail infeasible on this mass (all-tie / top-tie).
            thr = float(np.nextafter(float(ss[-1]), float("inf")))
    return thr



def calibrate(rho_valid: Sequence[np.ndarray], sorted_valid: Sequence[np.ndarray] | None = None, beta: float = BETA) -> tuple[list[float], float]:
    """Thresholds for one policy from the robustness of each clause on the VALID clean-calibration rows.

    One clause: ``thr = thr_sorted(rho, beta)``. β is a nominal clean-calibration target, not a
    universal empirical FAR under ties. K > 1 clauses: one common per-clause tail level ``p`` in [beta/K, beta], the
    largest of an 18-step bisection for which the OR of the clauses has clean-calibration FAR <= beta. Returns (thresholds, p).
    """
    K = len(rho_valid)
    ss = list(sorted_valid) if sorted_valid is not None else [np.sort(r) for r in rho_valid]
    if K == 1:
        return [thr_sorted(ss[0], beta)], beta
    lo, hi = beta / K, beta
    best = [thr_sorted(s, lo) for s in ss]
    bp = lo
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        thr = [thr_sorted(s, mid) for s in ss]
        far = float(np.mean(np.logical_or.reduce([r >= t for r, t in zip(rho_valid, thr)])))
        if far <= beta + 1e-12:
            lo, best, bp = mid, thr, mid
        else:
            hi = mid
    return best, bp


# ---------------------------------------------------------------------------
# Selection: one eligibility rule and one ranking for every arm (uses selection-split quantities only)
# ---------------------------------------------------------------------------
def eligible(row: dict[str, Any], base: dict[str, Any]) -> bool:
    """Not worse than the A1 baseline on the selection split: detects at least as many events with no higher labelled-normal FAR."""
    return bool(row["detected"] >= base["detected"] and row["far"] <= base["far"] + 1e-12)


def rank_key(row: dict[str, Any]) -> tuple:
    """Lower is better: FA episodes per normal hour, labelled-normal FAR, median delay, complexity (clauses, nodes, temporal ops), key."""
    return (row["fa_per_h"], row["far"], row["median_delay"], *row["complexity"], row["key"])


def select_final(rows: Sequence[dict[str, Any]], base_row: dict[str, Any]) -> dict[str, Any]:
    """Best eligible row by ``rank_key``; if none is eligible, the A1 baseline row. Never reads check/sealed data or AP."""
    pool = [r for r in rows if r["eligible"]]
    return min(pool, key=rank_key) if pool else base_row


def violation(row: dict[str, Any], base: dict[str, Any], n_events: int) -> float:
    """Feasibility shortfall used only to order *ineligible* candidates inside a search (0 = eligible).

    missed-event shortfall (in events) + relative excess of the labelled-normal FAR over the baseline. Selection-split only.
    """
    miss = max(0, base["detected"] - row["detected"]) / max(1, n_events)
    far = max(0.0, row["far"] - base["far"]) / max(base["far"], 1e-9)
    return float(miss + far)
