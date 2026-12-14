"""Causal past-time STL-style monitors over normalized stage score streams.

The base detector (AR / USAD / TranAD, P101 excluded) is frozen and only emits one score
stream per process stage. A *policy* is a small set of formal clauses over those streams:

    stage(P)            z_P(t)                         (stage score / clean-cal 99th pct)
    and(a, b, ...)      min of robustness
    or(a, b, ...)       max of robustness
    hist(w, a)  Hk / H[0,w]  min over the last w samples including now
    once(w, a)  Ok / O[0,w]  max over the last w samples including now

Paper eq. (1): H_k(Pi ∨ Pj) is min over 0≤u<k of max{z_i, z_j} at t-u.
H[0,3] is the implementation label for three samples (H3).

Code (not the LLM) owns the alarm threshold: every clause is thresholded on *clean calibration*
data at budget beta/k (k = number of clauses; union bound => composite clean FAR <= beta) and the
composite alarm is an OR over normalized clause verdicts (AgenticRV-style normalized verdict +
deployment policy). The LLM never emits a threshold.
"""

from __future__ import annotations

import itertools 
import json
import threading
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from spec2detect.sensorroute_actr.aggregation import threshold_for_far

TEMPORAL_WINDOWS: tuple[int, ...] = (3, 5, 10, 15, 30, 60)
MAX_WINDOW = 90
MAX_DEPTH = 4
MAX_NODES = 14
MAX_CANON_NODES = 26
MAX_ARGS = 6
MAX_CLAUSES = 3

# Frozen operating references from the stage-mask freeze (full_eval_v1 / multidetector_v1).
BASE_SEL_FAR = 0.011209973593242122  # stage_max_means__all selection labelled-normal FAR
OBJECTIVES: dict[str, dict[str, Any]] = {
    "keep_far": {
        "far_cap": 1.05 * BASE_SEL_FAR,
        "order": ("event_recall", "ap", "neg_far"),
        "text": (
            "LOW-FALSE-ALARM operating mode: labelled-normal selection FAR must stay <= "
            f"{1.05 * BASE_SEL_FAR:.4f}; among feasible policies maximize event recall, then AP."
        ),
    },
    "maximize_recall": {
        "far_cap": 2.5 * BASE_SEL_FAR,
        "order": ("event_recall", "neg_far", "ap"),
        "text": (
            "RECALL-FIRST operating mode: labelled-normal selection FAR must stay <= "
            f"{2.5 * BASE_SEL_FAR:.4f}; among feasible policies maximize event recall, then "
            "minimize FAR, then AP."
        ),
    },
}


# ---------------------------------------------------------------------------
# Formula construction / canonicalization
# ---------------------------------------------------------------------------
def st(name: str) -> dict[str, Any]:
    return {"op": "stage", "name": name}


def AND(*a: dict[str, Any]) -> dict[str, Any]:
    return {"op": "and", "args": list(a)}


def OR(*a: dict[str, Any]) -> dict[str, Any]:
    return {"op": "or", "args": list(a)}


def H(w: int, a: dict[str, Any]) -> dict[str, Any]:
    return {"op": "hist", "w": int(w), "arg": a}


def O(w: int, a: dict[str, Any]) -> dict[str, Any]:
    return {"op": "once", "w": int(w), "arg": a}


def fkey(f: dict[str, Any]) -> str:
    return json.dumps(f, sort_keys=True, separators=(",", ":"))


def canon(f: Any) -> dict[str, Any]:
    """Exact-equivalence canonical form (flatten, dedupe, sort, push hist/and & once/or)."""
    if not isinstance(f, dict):
        raise ValueError("formula node must be an object")
    op = f.get("op")
    if op == "stage":
        return {"op": "stage", "name": str(f.get("name"))}
    if op in ("and", "or"):
        raw = f.get("args")
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"{op} needs a non-empty args list")
        flat: list[dict[str, Any]] = []
        for a in raw:
            c = canon(a)
            if c["op"] == op:
                flat.extend(c["args"])
            else:
                flat.append(c)
        uniq = {fkey(a): a for a in flat}
        items = [uniq[k] for k in sorted(uniq)]
        if len(items) == 1:
            return items[0]
        return {"op": op, "args": items}
    if op in ("hist", "once"):
        try:
            w = int(f.get("w"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{op} needs integer w") from exc
        arg = canon(f.get("arg"))
        if w <= 1:
            return arg
        if op == "hist" and arg["op"] == "and":
            return canon(AND(*[H(w, a) for a in arg["args"]]))
        if op == "once" and arg["op"] == "or":
            return canon(OR(*[O(w, a) for a in arg["args"]]))
        if arg["op"] == op:
            return {"op": op, "w": w + int(arg["w"]) - 1, "arg": arg["arg"]}
        return {"op": op, "w": w, "arg": arg}
    raise ValueError(f"unknown op {op!r}")


def _raw_check(
    f: Any,
    stages: Sequence[str],
    windows: Sequence[int],
    temporal: bool,
    depth: int,
    counter: list[int],
) -> None:
    if not isinstance(f, dict):
        raise ValueError("formula node must be an object")
    if depth > MAX_DEPTH:
        raise ValueError(f"depth > {MAX_DEPTH}")
    counter[0] += 1
    if counter[0] > MAX_NODES:
        raise ValueError(f"more than {MAX_NODES} nodes")
    op = f.get("op")
    if op == "stage":
        if f.get("name") not in stages:
            raise ValueError(f"unknown stage {f.get('name')!r}; valid: {list(stages)}")
        return
    if op in ("and", "or"):
        args = f.get("args")
        if not isinstance(args, list) or not (1 <= len(args) <= MAX_ARGS):
            raise ValueError(f"{op} needs 1..{MAX_ARGS} args")
        for a in args:
            _raw_check(a, stages, windows, temporal, depth + 1, counter)
        return
    if op in ("hist", "once"):
        if not temporal:
            raise ValueError("temporal operators are disabled in this grammar")
        if f.get("w") not in windows:
            raise ValueError(f"window {f.get('w')!r} not in {list(windows)}")
        _raw_check(f.get("arg"), stages, windows, temporal, depth + 1, counter)
        return
    raise ValueError(f"unknown op {op!r}")


def validate(
    f: Any,
    stages: Sequence[str],
    windows: Sequence[int] = TEMPORAL_WINDOWS,
    temporal: bool = True,
) -> dict[str, Any]:
    """Validate against the bounded grammar and return the canonical formula."""
    _raw_check(f, stages, windows, temporal, 1, [0])
    c = canon(f)
    if size(c) > MAX_CANON_NODES:
        raise ValueError("formula too large after canonicalization")
    if _max_window(c) > MAX_WINDOW:
        raise ValueError(f"merged window exceeds {MAX_WINDOW}")
    return c


def _max_window(f: dict[str, Any]) -> int:
    op = f["op"]
    if op == "stage":
        return 0
    if op in ("and", "or"):
        return max(_max_window(a) for a in f["args"])
    return max(int(f["w"]), _max_window(f["arg"]))


def size(f: dict[str, Any]) -> int:
    op = f["op"]
    if op == "stage":
        return 1
    if op in ("and", "or"):
        return 1 + sum(size(a) for a in f["args"])
    return 1 + size(f["arg"])


def to_text(f: dict[str, Any]) -> str:
    op = f["op"]
    if op == "stage":
        return str(f["name"])
    if op == "and":
        return "(" + " ∧ ".join(to_text(a) for a in f["args"]) + ")"
    if op == "or":
        return "(" + " ∨ ".join(to_text(a) for a in f["args"]) + ")"
    tag = "H" if op == "hist" else "O"
    inner = to_text(f["arg"])
    if f["arg"]["op"] in ("stage",):
        inner = f"({inner})"
    return f"{tag}[0,{f['w']}]{inner}"


def policy_key(clauses: Sequence[dict[str, Any]]) -> str:
    return "||".join(sorted(fkey(c) for c in clauses))


def policy_text(clauses: Sequence[dict[str, Any]]) -> str:
    return "  ⊔  ".join(to_text(c) for c in clauses)


# ---------------------------------------------------------------------------
# Grammar enumeration / sampling / neighbours (deterministic + stochastic baselines)
# ---------------------------------------------------------------------------
def stage_subsets(stages: Sequence[str]) -> list[tuple[str, ...]]:
    out: list[tuple[str, ...]] = []
    for r in range(1, len(stages) + 1):
        out.extend(itertools.combinations(stages, r))
    return out


def template_grid(
    stages: Sequence[str],
    windows: Sequence[int] = TEMPORAL_WINDOWS,
    temporal: bool = True,
) -> list[dict[str, Any]]:
    """Fixed single-clause template grid, ordered by complexity (the deterministic enumerator)."""
    forms: dict[str, dict[str, Any]] = {}

    def add(f: dict[str, Any]) -> None:
        try:
            c = validate(f, stages, windows if temporal else (), temporal)
        except ValueError:
            return
        forms.setdefault(fkey(c), c)

    for S in stage_subsets(stages):
        add(OR(*[st(s) for s in S]))  # stage-mask (normalized stage_max)
        if len(S) >= 2:
            add(AND(*[st(s) for s in S]))
    if temporal:
        for S in stage_subsets(stages):
            for w in windows:
                add(H(w, OR(*[st(s) for s in S])))  # persistence after the stage-mask
                if len(S) >= 2:
                    add(OR(*[H(w, st(s)) for s in S]))  # any stage persistent
                    add(AND(*[H(w, st(s)) for s in S]))  # all stages persistent
        for a, b in itertools.permutations(stages, 2):
            for w in windows:
                add(AND(O(w, st(a)), st(b)))  # propagation: a earlier, b now
    return sorted(forms.values(), key=lambda f: (size(f), fkey(f)))


def random_formula(
    rng: np.random.Generator,
    stages: Sequence[str],
    windows: Sequence[int] = TEMPORAL_WINDOWS,
    temporal: bool = True,
    depth: int = 0,
) -> dict[str, Any]:
    r = float(rng.random())
    if depth >= 2 or r < 0.30:
        return st(str(rng.choice(list(stages))))
    if r < 0.60 or not temporal:
        k = int(rng.integers(2, 4))
        op = "and" if rng.random() < 0.5 else "or"
        return {"op": op, "args": [random_formula(rng, stages, windows, temporal, depth + 1) for _ in range(k)]}
    op = "hist" if rng.random() < 0.6 else "once"
    return {"op": op, "w": int(rng.choice(list(windows))), "arg": random_formula(rng, stages, windows, temporal, depth + 1)}


def sample_valid(
    rng: np.random.Generator,
    stages: Sequence[str],
    windows: Sequence[int] = TEMPORAL_WINDOWS,
    temporal: bool = True,
) -> dict[str, Any]:
    for _ in range(50):
        try:
            return validate(random_formula(rng, stages, windows, temporal), stages, windows if temporal else (), temporal)
        except ValueError:
            continue
    return st(str(rng.choice(list(stages))))


def _variants(node: dict[str, Any], stages: Sequence[str], windows: Sequence[int], temporal: bool) -> list[dict[str, Any]]:
    op = node["op"]
    res: list[dict[str, Any]] = []
    if op == "stage":
        others = [s for s in stages if s != node["name"]]
        res += [st(s) for s in others]
        res += [OR(node, st(s)) for s in others]
        res += [AND(node, st(s)) for s in others]
        if temporal:
            res += [H(w, node) for w in windows] + [O(w, node) for w in windows]
    elif op in ("and", "or"):
        args = node["args"]
        for i, a in enumerate(args):
            for v in _variants(a, stages, windows, temporal):
                res.append({"op": op, "args": args[:i] + [v] + args[i + 1 :]})
            if len(args) > 2:
                res.append({"op": op, "args": args[:i] + args[i + 1 :]})
        present = {fkey(a) for a in args}
        res += [{"op": op, "args": args + [st(s)]} for s in stages if fkey(st(s)) not in present]
        res.append({"op": "or" if op == "and" else "and", "args": args})
        if temporal:
            res += [H(w, node) for w in windows]
    else:
        arg = node["arg"]
        for v in _variants(arg, stages, windows, temporal):
            res.append({**node, "arg": v})
        if node["w"] in windows:
            i = list(windows).index(node["w"])
            for j in (i - 1, i + 1):
                if 0 <= j < len(windows):
                    res.append({**node, "w": windows[j]})
        res.append(arg)
        res.append({**node, "op": "once" if op == "hist" else "hist"})
    return res


def neighbors(
    f: dict[str, Any],
    stages: Sequence[str],
    windows: Sequence[int] = TEMPORAL_WINDOWS,
    temporal: bool = True,
) -> list[dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for v in _variants(f, stages, windows, temporal):
        try:
            c = validate(v, stages, windows if temporal else (), temporal)
        except ValueError:
            continue
        if fkey(c) != fkey(f):
            out[fkey(c)] = c
    return list(out.values())


# ---------------------------------------------------------------------------
# Signals + evaluator
# ---------------------------------------------------------------------------
def episodes(y: np.ndarray) -> list[dict[str, Any]]:
    p = np.pad(np.asarray(y, dtype=np.int64), (1, 1))
    d = np.diff(p)
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return [{"id": f"E{i+1:02d}", "s": int(a), "e": int(b)} for i, (a, b) in enumerate(zip(s, e))]


def _roll(x: np.ndarray, w: int, how: str) -> np.ndarray:
    r = pd.Series(x).rolling(window=int(w), min_periods=1)
    return (r.min() if how == "min" else r.max()).to_numpy()


class StageSignals:
    """Normalized stage streams z = s / q_cal(0.99) with memoized causal robustness."""

    def __init__(
        self,
        stages: Sequence[str],
        streams: dict[str, np.ndarray],
        *,
        normalize: bool = True,
        q: float = 0.99,
        cache_cap: int = 2500,
    ) -> None:
        self.stages = [str(s) for s in stages]
        self.idx = {s: i for i, s in enumerate(self.stages)}
        cal = np.asarray(streams["cal"], dtype=np.float64)
        self.q = np.percentile(cal, 100 * q, axis=0) if normalize else np.ones(cal.shape[1])
        self.q = np.maximum(self.q, 1e-12)
        self.z = {k: np.asarray(v, dtype=np.float64) / self.q for k, v in streams.items()}
        self._cache: dict[tuple[str, str], np.ndarray] = {}
        self._cap = cache_cap
        self._lock = threading.Lock()

    def rho(self, f: dict[str, Any], split: str) -> np.ndarray:
        k = (split, fkey(f))
        hit = self._cache.get(k)
        if hit is not None:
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
        with self._lock:
            if len(self._cache) >= self._cap:
                for kk in list(itertools.islice(self._cache, self._cap // 4)):
                    self._cache.pop(kk, None)
            self._cache[k] = arr
        return arr


def detect(pred: np.ndarray, eps: list[dict[str, Any]]) -> tuple[list[str], float]:
    hit = [ep["id"] for ep in eps if np.any(pred[ep["s"] : ep["e"]] == 1)]
    return hit, len(hit) / len(eps) if eps else 0.0


class PolicyEvaluator:
    """Calibrate clauses on clean cal (beta/k each), score splits, memoize metrics."""

    def __init__(
        self,
        signals: StageSignals,
        labels: dict[str, np.ndarray],
        *,
        beta: float = 0.01,
    ) -> None:
        self.sig = signals
        self.labels = {k: np.asarray(v, dtype=np.int64) for k, v in labels.items()}
        self.eps = {k: episodes(v) for k, v in self.labels.items()}
        self.beta = float(beta)
        self._thr: dict[str, list[float]] = {}
        self._met: dict[tuple[str, str], dict[str, Any]] = {}

    def thresholds(self, clauses: Sequence[dict[str, Any]]) -> list[float]:
        pk = policy_key(clauses)
        t = self._thr.get(pk)
        if t is None:
            bi = self.beta / max(1, len(clauses))
            t = [float(threshold_for_far(self.sig.rho(c, "cal"), bi)["threshold"]) for c in clauses]
            self._thr[pk] = t
        return t

    def margin(self, clauses: Sequence[dict[str, Any]], split: str) -> np.ndarray:
        thr = self.thresholds(clauses)
        return np.maximum.reduce([self.sig.rho(c, split) - t for c, t in zip(clauses, thr)])

    def metrics(self, clauses: Sequence[dict[str, Any]], split: str = "sel") -> dict[str, Any]:
        ck = (policy_key(clauses), split)
        got = self._met.get(ck)
        if got is not None:
            return got
        m = self.margin(clauses, split)
        pred = (m >= 0).astype(np.int64)
        y, eps = self.labels[split], self.eps[split]
        hit, rec = detect(pred, eps)
        normal = y == 0
        cal_m = self.margin(clauses, "cal")
        out = {
            "event_recall": rec,
            "n_events": len(eps),
            "hit": hit,
            "missed": [e["id"] for e in eps if e["id"] not in hit],
            "labelled_normal_far": float(np.mean(pred[normal])) if normal.any() else 0.0,
            "clean_cal_far": float(np.mean(cal_m >= 0)),
            "ap": float(average_precision_score(y, m)) if int(y.sum()) else 0.0,
            "n_clauses": len(clauses),
        }
        self._met[ck] = out
        return out


def score_key(objective: str, m: dict[str, Any]) -> tuple:
    cfg = OBJECTIVES[objective]
    far = float(m["labelled_normal_far"])
    if far > cfg["far_cap"] + 1e-12:
        return (0, -(far - cfg["far_cap"]))
    vals: list[float] = []
    for name in cfg["order"]:
        if name == "neg_far":
            vals.append(-far)
        else:
            vals.append(float(m[name]))
    return (1, *vals)


def feasible(objective: str, m: dict[str, Any]) -> bool:
    return float(m["labelled_normal_far"]) <= OBJECTIVES[objective]["far_cap"] + 1e-12
