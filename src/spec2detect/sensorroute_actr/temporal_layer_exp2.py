"""Experiment 2 support: alarm layers on top of the locked Experiment 1 detectors.

The base detector is frozen (models, normalization, per-stage scores z_s = stage score / clean-cal q99). Only the
*alarm layer* changes:

    A1 fixed        alarm = max_s z_s >= thr                       (Experiment 1 alarm)
    A2 persist      alarm = H[0,w] max_s z_s >= thr_w              (debounce on the same aggregate; w in WINDOWS)
    A3 stage        bounded grammar WITHOUT temporal operators (stage masks, and / or)
    A4 temporal     bounded grammar WITH hist / once operators (existing ``stl_monitor`` grammar)

Alarm semantics (all arms): a policy is 1..MAX_SEARCH_CLAUSES clauses; clause robustness rho_c(t) is computed causally
(trailing windows, window includes the current sample, partial windows at the start of a stream); the alarm is
OR_c (rho_c(t) >= thr_c). Thresholds are calibrated on the clean-calibration rows only, with one common per-clause
FAR level p chosen so that the *final alarm* has clean-calibration FAR <= beta (largest p on a bisection grid). With one
clause p = beta and the threshold is exactly ``threshold_for_far`` (checked in the script).

Episode accounting (declared in PROTOCOL.json): an alarm run is a maximal run of consecutive alarm samples over the whole
contiguous split. It is a *false-alarm episode* iff it contains no attack-labelled sample. Runs that overlap attack rows
are reported separately as lead-in / attack-tail / spanning / inside runs. Experiment 1 counted rising edges of
(alarm AND normal), which also counts attack tails and the normal parts of spanning runs; both are reported.

Everything here is P101-free by inheritance: the inputs are the Experiment 1 stage streams.
"""

from __future__ import annotations

import collections
import json
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from spec2detect.sensorroute_actr import protocol_v2 as P
from spec2detect.sensorroute_actr import stl_monitor as M
from spec2detect.sensorroute_actr.construction_exp1 import StreamSystem

STAGES = ("P1", "P2", "P3", "P4", "P5", "P6")
BETA = 0.01
WINDOWS = M.TEMPORAL_WINDOWS
CTX = M.MAX_WINDOW  # rows of preceding stream fed to the layer when a split continues another one
NEAR_TRANSITION_S = 60
GAP_SET = (5, 30, 60)
MAX_SEARCH_CLAUSES = 2
REL_TOL = 0.10  # verdict tolerance on rates (frozen)
ACTUATOR_RE = r"^(MV|P)\d{3}$"

fkey, validate, canon, size, to_text = M.fkey, M.validate, M.canon, M.size, M.to_text
OR, AND, H, O, st = M.OR, M.AND, M.H, M.O, M.st


# ---------------------------------------------------------------------------
# Calibration (fast equivalent of ``threshold_for_far`` on a pre-sorted calibration array)
# ---------------------------------------------------------------------------
thr_sorted = P.thr_sorted  # single authoritative implementation (protocol_v2)


# ---------------------------------------------------------------------------
# Runs / episodes / metrics
# ---------------------------------------------------------------------------
def runs(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.diff(np.pad(np.asarray(a, dtype=np.int8), (1, 1)))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


RUN_KINDS = ("false_alarm", "lead_into_attack", "attack_tail", "spans_normal_gap", "spans_attack", "inside_attack")


def classify_runs(alarm: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Classify every alarm run by its overlap with attack-labelled rows."""
    s, e = runs(alarm)
    y = np.asarray(y, dtype=np.int64)
    cs = np.concatenate([[0], np.cumsum(y)])
    ov = cs[e] - cs[s]
    ln = e - s
    kind = np.empty(len(s), dtype=object)
    for i in range(len(s)):
        if ov[i] == 0:
            kind[i] = "false_alarm"
        elif ov[i] == ln[i]:
            kind[i] = "inside_attack"
        else:
            s_att, e_att = y[s[i]] == 1, y[e[i] - 1] == 1
            if not s_att and e_att:
                kind[i] = "lead_into_attack"
            elif s_att and not e_att:
                kind[i] = "attack_tail"
            elif not s_att and not e_att:
                kind[i] = "spans_attack"
            else:
                kind[i] = "spans_normal_gap"
    return {"s": s, "e": e, "len": ln, "kind": kind, "attack_overlap": ov}


def pct(x: np.ndarray, qs=(50, 75, 90, 95, 99, 100)) -> dict[str, float | None]:
    if len(x) == 0:
        return {f"p{q}": None for q in qs}
    return {f"p{q}": float(np.percentile(x, q)) for q in qs}


def event_table(y: np.ndarray) -> list[tuple[int, int]]:
    s, e = runs(y)
    return list(zip(s.tolist(), e.tolist()))


def alarm_metrics(alarm: np.ndarray, margin: np.ndarray, y: np.ndarray, *, with_ap: bool = True) -> dict[str, Any]:
    """All reported metrics for one alarm stream on one split (1 sample = 1 s)."""
    y = np.asarray(y, dtype=np.int64)
    eps = event_table(y)
    cs = np.concatenate([[0], np.cumsum(alarm, dtype=np.int64)])
    hit = [i for i, (s, e) in enumerate(eps) if cs[e] - cs[s] > 0]
    delays = [int(np.argmax(alarm[eps[i][0] : eps[i][1]])) for i in hit]
    normal = y == 0
    n_normal_h = normal.sum() / 3600.0
    cl = classify_runs(alarm, y)
    fa = cl["kind"] == "false_alarm"
    fa_len = cl["len"][fa]
    kinds = collections.Counter(cl["kind"].tolist())
    fa_rise = int(np.sum(np.diff(np.concatenate([[0], (alarm & normal).astype(np.int8)])) == 1))  # Experiment 1 definition
    out = {
        "events": len(eps),
        "detected": len(hit),
        "detected_ids": [f"E{i + 1:02d}" for i in hit],
        "missed_ids": [f"E{i + 1:02d}" for i in range(len(eps)) if i not in hit],
        "recall": len(hit) / len(eps) if eps else 0.0,
        "labelled_normal_far": float(alarm[normal].mean()) if normal.any() else 0.0,
        "fa_episodes": int(fa.sum()),
        "fa_per_normal_hour": float(fa.sum() / n_normal_h) if n_normal_h else 0.0,
        "fa_episodes_exp1_definition": fa_rise,
        "fa_duration_s": {"median": float(np.median(fa_len)) if len(fa_len) else None, "mean": float(fa_len.mean()) if len(fa_len) else None,
                          "p90": float(np.percentile(fa_len, 90)) if len(fa_len) else None, "max": int(fa_len.max()) if len(fa_len) else None},
        "fa_alarm_samples": int(fa_len.sum()),
        "run_kinds": {k: int(kinds.get(k, 0)) for k in RUN_KINDS},
        "alarm_samples_total": int(alarm.sum()),
        "alarm_samples_in_normal": int((alarm & normal).sum()),
        "alarm_fraction_all": float(alarm.mean()),
        "median_delay_s": float(np.median(delays)) if delays else None,
        "delays_s": delays,
        "normal_hours": float(n_normal_h),
        "runs_touching_split_edge": int((cl["s"] == 0).sum() + (cl["e"] == len(alarm)).sum()),
    }
    if with_ap:
        out["ap"] = float(average_precision_score(y, margin)) if y.sum() else 0.0
    return out


def light_metrics(alarm: np.ndarray, y_cs: np.ndarray, eps: Sequence[tuple[int, int]], normal: np.ndarray, normal_hours: float) -> dict[str, Any]:
    """Cheap metrics used inside the search (no AP). ``y_cs`` is the cumulative sum of y with a leading 0."""
    cs = np.concatenate([[0], np.cumsum(alarm, dtype=np.int64)])
    hit = [i for i, (s, e) in enumerate(eps) if cs[e] - cs[s] > 0]
    delays = [int(np.argmax(alarm[eps[i][0] : eps[i][1]])) for i in hit]
    s, e = runs(alarm)
    fa = int(np.sum((y_cs[e] - y_cs[s]) == 0)) if len(s) else 0
    return {"detected": len(hit), "recall": len(hit) / len(eps) if eps else 0.0, "far": float(alarm[normal].mean()),
            "fa_episodes": fa, "fa_per_h": fa / normal_hours, "median_delay": float(np.median(delays)) if delays else float("inf"),
            "hit": hit}


# ---------------------------------------------------------------------------
# Policy evaluation on stage streams
# ---------------------------------------------------------------------------
def _roll(x: np.ndarray, w: int, how: str) -> np.ndarray:
    r = pd.Series(x).rolling(window=int(w), min_periods=1)
    return (r.min() if how == "min" else r.max()).to_numpy()


class Evaluator:
    """Robustness / calibration / metrics for policies over normalized stage streams.

    ``z[split]`` is (n, 6) float64 normalized stage streams. A split may carry ``offset[split]`` leading context rows
    (the previous stream's last rows) that feed the temporal operators and are dropped from every output.
    """

    def __init__(self, z: dict[str, np.ndarray], y: dict[str, np.ndarray], offset: dict[str, int] | None = None, stages: Sequence[str] = STAGES, beta: float = BETA,
                 *, strict: bool = False, stage_depth: dict[str, int] | None = None):
        self.z, self.stages, self.beta = z, list(stages), float(beta)
        self.strict = bool(strict)
        self.depth = dict(stage_depth) if stage_depth else None
        if self.strict and self.depth is None:
            raise ValueError("strict (protocol v2) evaluation needs stage_depth")
        self.idx = {s: i for i, s in enumerate(self.stages)}
        self.offset = {k: 0 for k in z} | (offset or {})
        self.y = {k: np.asarray(v, dtype=np.int64) for k, v in y.items()}
        self.eps = {k: event_table(v) for k, v in self.y.items()}
        self.ycs = {k: np.concatenate([[0], np.cumsum(v)]) for k, v in self.y.items()}
        self.normal = {k: v == 0 for k, v in self.y.items()}
        self.nh = {k: float(self.normal[k].sum() / 3600.0) for k in self.y}
        self._node: dict[tuple[str, str], np.ndarray] = {}
        self._lru: collections.OrderedDict = collections.OrderedDict()
        self._sorted: collections.OrderedDict = collections.OrderedDict()
        self._thr: dict[str, tuple[list[float], float]] = {}
        self._met: dict[tuple[str, str], dict[str, Any]] = {}

    # -- robustness ---------------------------------------------------------------------------------
    def rho(self, f: dict[str, Any], split: str) -> np.ndarray:
        k = (split, fkey(f))
        hit = self._node.get(k)
        if hit is not None:
            return hit
        hit = self._lru.get(k)
        if hit is not None:
            self._lru.move_to_end(k)
            return hit
        op = f["op"]
        if op == "stage":
            arr = self.z[split][:, self.idx[f["name"]]]
        elif op == "and":
            arr = np.minimum.reduce([self.rho(a, split) for a in f["args"]])
        elif op == "or":
            arr = np.maximum.reduce([self.rho(a, split) for a in f["args"]])
        elif op == "hist":
            arr = _roll(self.rho(f["arg"], split), f["w"], "min")
        elif op == "once":
            arr = _roll(self.rho(f["arg"], split), f["w"], "max")
        else:  # pragma: no cover
            raise ValueError(op)
        if op in ("stage",) or (op in ("hist", "once") and f["arg"]["op"] == "stage"):
            self._node[k] = arr
        else:
            self._lru[k] = arr
            if len(self._lru) > 24:
                self._lru.popitem(last=False)
        return arr

    def start(self, clauses: Sequence[dict[str, Any]]) -> int:
        """First VALID row index (0 in legacy mode, where partial windows count)."""
        return P.valid_start(clauses, self.depth) if self.strict else 0

    def sorted_cal(self, f: dict[str, Any], s0: int | None = None) -> np.ndarray:
        s0 = self.start([f]) if s0 is None else s0
        k = (fkey(f), s0)
        s = self._sorted.get(k)
        if s is None:
            s = np.sort(self.rho(f, "cal")[s0:])
            self._sorted[k] = s
            if len(self._sorted) > 24:
                self._sorted.popitem(last=False)
        else:
            self._sorted.move_to_end(k)
        return s

    # -- calibration (delegates to protocol_v2.calibrate; valid clean-calibration rows only in strict mode) ----------
    def calibrate(self, clauses: Sequence[dict[str, Any]]) -> tuple[list[float], float]:
        pk = M.policy_key(clauses)
        got = self._thr.get(pk)
        if got is not None:
            return got
        s0 = self.start(clauses)
        ss = [self.sorted_cal(c, s0) for c in clauses]
        rc = [self.rho(c, "cal")[s0:] for c in clauses] if len(clauses) > 1 else None
        res = P.calibrate(rc if rc is not None else [ss[0]], ss, self.beta)
        self._thr[pk] = res
        return res

    def margin(self, clauses: Sequence[dict[str, Any]], split: str) -> np.ndarray:
        thr, _ = self.calibrate(clauses)
        off = self.offset[split]
        m = np.maximum.reduce([self.rho(c, split) - t for c, t in zip(clauses, thr)])
        if self.strict:
            m = m.copy()
            m[: min(self.start(clauses), len(m))] = P.SENTINEL  # UNKNOWN startup prefix (counted from the first context row)
        return m[off:] if off else m

    def n_unknown(self, clauses: Sequence[dict[str, Any]], split: str) -> int:
        """UNKNOWN (startup-prefix) rows inside the reported part of ``split``."""
        return max(0, min(self.start(clauses), len(self.z[split])) - self.offset[split])

    def alarm(self, clauses: Sequence[dict[str, Any]], split: str) -> np.ndarray:
        return self.margin(clauses, split) >= 0

    def clean_cal_far(self, clauses: Sequence[dict[str, Any]]) -> float:
        m = self.margin(clauses, "cal")
        return float(np.mean(m[self.start(clauses):] >= 0))  # over the valid rows (the rows the threshold was calibrated on)

    def light(self, clauses: Sequence[dict[str, Any]], split: str) -> dict[str, Any]:
        ck = (M.policy_key(clauses), split)
        got = self._met.get(ck)
        if got is None:
            got = light_metrics(self.alarm(clauses, split), self.ycs[split], self.eps[split], self.normal[split], self.nh[split])
            self._met[ck] = got
        return got

    def full(self, clauses: Sequence[dict[str, Any]], split: str) -> dict[str, Any]:
        m = self.margin(clauses, split)
        out = alarm_metrics(m >= 0, m, self.y[split])
        thr, p = self.calibrate(clauses)
        out.update(thresholds=thr, per_clause_far_level=p, clean_cal_far=self.clean_cal_far(clauses))
        return out


# ---------------------------------------------------------------------------
# Policy bookkeeping
# ---------------------------------------------------------------------------
def n_temporal_ops(f: dict[str, Any]) -> int:
    op = f["op"]
    if op == "stage":
        return 0
    if op in ("and", "or"):
        return sum(n_temporal_ops(a) for a in f["args"])
    return 1 + n_temporal_ops(f["arg"])


def stages_in(f: dict[str, Any]) -> set[str]:
    op = f["op"]
    if op == "stage":
        return {f["name"]}
    if op in ("and", "or"):
        return set().union(*[stages_in(a) for a in f["args"]])
    return stages_in(f["arg"])


def complexity(clauses: Sequence[dict[str, Any]]) -> tuple[int, int, int]:
    return (len(clauses), sum(size(c) for c in clauses), sum(n_temporal_ops(c) for c in clauses))


def policy_stages(clauses: Sequence[dict[str, Any]]) -> list[str]:
    return sorted(set().union(*[stages_in(c) for c in clauses]))


def baseline_formula(stages: Sequence[str] = STAGES) -> dict[str, Any]:
    return validate(OR(*[st(s) for s in stages]), stages)


def rank_key(row: dict[str, Any]) -> tuple:
    """Selection ranking among eligible policies: fewer FA episodes/normal hour, then FAR, delay, complexity."""
    return P.rank_key(row)


class Search:
    """One search arm on one base config. Counts every *new unique* candidate scored on the selection split."""

    def __init__(self, ev: Evaluator, base: dict[str, Any], name: str):
        self.ev, self.base, self.name = ev, base, name
        self.rows: dict[str, dict[str, Any]] = {}

    def consider(self, clauses: Sequence[dict[str, Any]]) -> dict[str, Any]:
        key = M.policy_key(clauses)
        got = self.rows.get(key)
        if got is not None:
            return got
        m = self.ev.light(clauses, "sel")
        thr, p = self.ev.calibrate(clauses)
        row = {"key": key, "text": M.policy_text(clauses), "clauses": [dict(c) for c in clauses], "n_clauses": len(clauses), "complexity": complexity(clauses),
               "detected": m["detected"], "recall": m["recall"], "far": m["far"], "fa_episodes": m["fa_episodes"], "fa_per_h": m["fa_per_h"],
               "median_delay": m["median_delay"], "clean_cal_far": self.ev.clean_cal_far(clauses), "p": p,
               "eligible": False}
        row["eligible"] = P.eligible(row, self.base)
        self.rows[key] = row
        return row

    @property
    def n_evals(self) -> int:
        return len(self.rows)

    def best(self, *, single_only: bool = False) -> dict[str, Any]:
        pool = [r for r in self.rows.values() if r["eligible"] and (r["n_clauses"] == 1 or not single_only)]
        return min(pool, key=rank_key)


def arm_persist(s: Search, base_f: dict[str, Any], windows: Sequence[int] = WINDOWS) -> None:
    s.consider([base_f])
    for w in windows:
        s.consider([validate(H(w, base_f), STAGES)])


def arm_grid(s: Search, temporal: bool, windows: Sequence[int] = WINDOWS) -> dict[str, Any]:
    """Exhaustive single-clause template grid, then second-clause completion around the best single clause."""
    grid = M.template_grid(STAGES, windows, temporal)
    for f in grid:
        s.consider([f])
    n_single = s.n_evals
    inc = s.best(single_only=True)["clauses"]
    for f in grid:
        if fkey(f) != fkey(inc[0]):
            s.consider(inc + [f])
    return {"grid_size": len(grid), "single_clause_evals": n_single, "completion_evals": s.n_evals - n_single, "completion_incumbent": M.policy_text(inc)}


# ---------------------------------------------------------------------------
# Diagnostics of a frozen base detector (no change to the detector)
# ---------------------------------------------------------------------------
def near_mask(change: np.ndarray, half_width: int) -> np.ndarray:
    n = len(change)
    cs = np.concatenate([[0], np.cumsum(change, dtype=np.int64)])
    lo = np.clip(np.arange(n) - half_width, 0, n)
    hi = np.clip(np.arange(n) + half_width + 1, 0, n)
    return (cs[hi] - cs[lo]) > 0


def actuator_change(X_raw: np.ndarray, channels: Sequence[str], carry: np.ndarray | None = None) -> np.ndarray:
    import re

    idx = [i for i, c in enumerate(channels) if re.match(ACTUATOR_RE, c)]
    A = X_raw[:, idx]
    prev = np.vstack([A[:1] if carry is None else carry[idx][None, :], A[:-1]])
    return (A != prev).any(axis=1)


def diagnose(zmat: np.ndarray, zcal: np.ndarray, y: np.ndarray, thr: float, stages: Sequence[str], near_transition: np.ndarray | None = None) -> dict[str, Any]:
    """Characterize false alarms of max_s z_s >= thr: durations, rate, crossings, stage contribution, transitions."""
    y = np.asarray(y, dtype=np.int64)
    agg = zmat.max(axis=1)
    alarm = agg >= thr
    normal = y == 0
    cl = classify_runs(alarm, y)
    fa = cl["kind"] == "false_alarm"
    s, e, ln = cl["s"][fa], cl["e"][fa], cl["len"][fa]
    nh = normal.sum() / 3600.0
    out: dict[str, Any] = {
        "threshold": float(thr), "normal_hours": float(nh), "labelled_normal_far": float(alarm[normal].mean()),
        "run_kinds": {k: int((cl["kind"] == k).sum()) for k in RUN_KINDS},
        "fa_episodes": int(fa.sum()), "fa_per_normal_hour": float(fa.sum() / nh),
        "fa_episodes_exp1_definition": int(np.sum(np.diff(np.concatenate([[0], (alarm & normal).astype(np.int8)])) == 1)),
        "fa_duration_s": pct(ln.astype(float)), "fa_fraction_single_sample": float(np.mean(ln == 1)) if len(ln) else None,
        "fa_fraction_le5s": float(np.mean(ln <= 5)) if len(ln) else None,
        "fa_alarm_samples": int(ln.sum()),
        "fa_share_of_normal_alarm_samples": float(ln.sum() / max(int((alarm & normal).sum()), 1)),
        "runs_touching_split_edge": int((cl["s"] == 0).sum() + (cl["e"] == len(alarm)).sum()),
    }
    # fragmentation: how many false-alarm episodes remain after merging episodes closer than g seconds (no attack row between)
    cs = np.concatenate([[0], np.cumsum(y)])
    merged = {}
    for g in GAP_SET:
        if len(s) == 0:
            merged[str(g)] = 0
            continue
        gaps = s[1:] - e[:-1]
        clean = (cs[s[1:]] - cs[e[:-1]]) == 0
        merged[str(g)] = int(1 + np.sum(~((gaps <= g) & clean)))
    out["fa_episodes_after_merging_gaps_le_s"] = merged
    # score / threshold crossing: peak margin of each false-alarm episode, as a ratio of the threshold
    peak = np.array([agg[a:b].max() for a, b in zip(s, e)]) / thr if len(s) else np.array([])
    out["fa_peak_over_threshold"] = pct(peak, (5, 25, 50, 75, 90, 99))
    out["fa_fraction_peak_below_1.1x_threshold"] = float(np.mean(peak < 1.1)) if len(peak) else None
    # stage contribution
    am = zmat.argmax(axis=1)
    stage_peak = np.array([am[a + int(np.argmax(agg[a:b]))] for a, b in zip(s, e)], dtype=int) if len(s) else np.array([], dtype=int)
    out["stage_of_episode_peak"] = {st_: int(np.sum(stage_peak == i)) for i, st_ in enumerate(stages)}
    out["stage_exceed_samples_in_normal"] = {st_: int(np.sum((zmat[:, i] >= thr) & normal)) for i, st_ in enumerate(stages)}
    out["stage_exceed_rate_normal"] = {st_: float(np.mean(zmat[normal, i] >= thr)) for i, st_ in enumerate(stages)}
    out["stage_exceed_rate_clean_cal"] = {st_: float(np.mean(zcal[:, i] >= thr)) for i, st_ in enumerate(stages)}
    out["stage_exceed_rate_ratio_normal_over_cal"] = {st_: (out["stage_exceed_rate_normal"][st_] / out["stage_exceed_rate_clean_cal"][st_] if out["stage_exceed_rate_clean_cal"][st_] > 0 else None)
                                                         for st_ in stages}
    if near_transition is not None:
        out["operating_transitions"] = {
            "window_s": NEAR_TRANSITION_S,
            "definition": "an actuator channel (MV***, P*** except the excluded P101) changes value; a sample is 'near' if within +-window_s of a change",
            "fraction_of_normal_samples_near_transition": float(near_transition[normal].mean()),
            "fraction_of_fa_episode_starts_near_transition": float(near_transition[s].mean()) if len(s) else None,
            "fa_episode_starts_near_transition": int(near_transition[s].sum()) if len(s) else 0,
        }
    return out


# ---------------------------------------------------------------------------
# Deployed (batch-1) alarm layer + composed system
# ---------------------------------------------------------------------------
class StreamLayer:
    """Causal streaming evaluation of a policy. State: one float64 ring per distinct hist/once node + (pos, count)."""

    def __init__(self, clauses: Sequence[dict[str, Any]], thr: Sequence[float], stages: Sequence[str] = STAGES):
        self.stage_idx = {s: i for i, s in enumerate(stages)}
        self.nodes: list[tuple] = []
        self.index: dict[str, int] = {}
        self.rings: list[np.ndarray | None] = []
        self.roots = [self._add(c) for c in clauses]
        self.thr = np.asarray(thr, dtype=np.float64)
        self.pos = [0] * len(self.nodes)
        self.cnt = [0] * len(self.nodes)
        self.referenced = sorted(set().union(*[stages_in(c) for c in clauses]))

    def _add(self, f: dict[str, Any]) -> int:
        k = fkey(f)
        if k in self.index:
            return self.index[k]
        op = f["op"]
        if op == "stage":
            node, ring = ("stage", self.stage_idx[f["name"]]), None
        elif op in ("and", "or"):
            node, ring = (op, tuple(self._add(a) for a in f["args"])), None
        else:
            node, ring = (op, self._add(f["arg"]), int(f["w"])), np.zeros(int(f["w"]), dtype=np.float64)
        self.nodes.append(node)
        self.rings.append(ring)
        self.index[k] = len(self.nodes) - 1
        return len(self.nodes) - 1

    def reset(self) -> None:
        for r in self.rings:
            if r is not None:
                r[:] = 0.0
        self.pos = [0] * len(self.nodes)
        self.cnt = [0] * len(self.nodes)

    def payload(self) -> dict[str, np.ndarray]:
        out = {"thresholds": self.thr}
        for i, r in enumerate(self.rings):
            if r is not None:
                out[f"ring{i}"] = r
                out[f"state{i}"] = np.zeros(2, dtype=np.int32)  # (write position, count)
        return out

    def payload_bytes(self) -> int:
        return int(sum(a.nbytes for a in self.payload().values()))

    def step(self, zv: Sequence[float]) -> tuple[float, bool]:
        vals = [0.0] * len(self.nodes)
        for i, nd in enumerate(self.nodes):
            op = nd[0]
            if op == "stage":
                vals[i] = float(zv[nd[1]])
            elif op == "and":
                vals[i] = min(vals[j] for j in nd[1])
            elif op == "or":
                vals[i] = max(vals[j] for j in nd[1])
            else:
                r = self.rings[i]
                w = nd[2]
                p = self.pos[i]
                r[p] = vals[nd[1]]
                self.pos[i] = (p + 1) % w
                c = min(self.cnt[i] + 1, w)
                self.cnt[i] = c
                vals[i] = float(r[:c].min() if op == "hist" else r[:c].max())
        m = max(vals[r] - float(t) for r, t in zip(self.roots, self.thr))
        return m, m >= 0.0

    def run(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Stream a (n, 6) z matrix (state reset first)."""
        self.reset()
        m = np.empty(len(z))
        for t in range(len(z)):
            m[t], _ = self.step(z[t])
        return m, m >= 0.0


class LayeredSystem(StreamSystem):
    """Deployed system: shared preprocessing + the stage components the policy references + the alarm layer."""

    def __init__(self, comps, mean, std, layer: StreamLayer, stages: Sequence[str] = STAGES):
        super().__init__(comps, mean, std, 0.0)
        self.layer = layer
        self.stage_pos = {c.scope: stages.index(c.scope) for c in comps}
        self.nst = len(stages)

    def reset(self) -> None:
        super().reset()
        self.layer.reset()

    def shared_payload(self) -> dict[str, np.ndarray]:
        return {"mean": self.mean, "std": self.std, "last_valid": self.last}

    def payload_bytes(self) -> int:
        return int(sum(a.nbytes for a in self.shared_payload().values())) + sum(c.payload_bytes() for c in self.comps) + self.layer.payload_bytes()

    def stage_scores(self, raw: np.ndarray) -> np.ndarray:
        bad = np.isnan(raw)
        if bad.any():
            raw = np.where(bad, self.last, raw)
        self.last[:] = raw
        z = np.nan_to_num((raw - self.mean) / self.std, nan=0.0, posinf=5.0, neginf=-5.0).astype(np.float32)
        zv = np.zeros(self.nst)
        for c in self.comps:
            zv[self.stage_pos[c.scope]] = c.step(z)
        return zv

    def step(self, raw: np.ndarray) -> tuple[float, bool]:
        return self.layer.step(self.stage_scores(raw))

    def run_window(self, raw: np.ndarray, layer_start: int, out_start: int) -> tuple[np.ndarray, np.ndarray]:
        """Stream ``raw`` rows; the layer is reset at ``layer_start``; outputs from ``out_start`` on."""
        self.reset()
        m = np.empty(len(raw) - out_start)
        for t in range(len(raw)):
            zv = self.stage_scores(raw[t])
            if t == layer_start:
                self.layer.reset()
            if t >= layer_start:
                mm, _ = self.layer.step(zv)
                if t >= out_start:
                    m[t - out_start] = mm
        return m, m >= 0.0


def jsonable(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def dumps(o: Any) -> str:
    return json.dumps(o, indent=1, default=jsonable)
