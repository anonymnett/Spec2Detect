"""Contract checks for retaining vs cold, and inclusive-tail calibration.

Does not rewrite paper Tables 1–3. Licensed recordings are not read.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "exec"))
sys.path.insert(0, str(ROOT / "src"))

import policies as POL  # noqa: E402
import runtime as GAP  # noqa: E402
from spec2detect.sensorroute_actr import protocol_v2 as P  # noqa: E402
from spec2detect.sensorroute_actr import stl_monitor as M  # noqa: E402
from spec2detect.sensorroute_actr import structural_albi_pool_v1 as ALBI  # noqa: E402
from spec2detect.sensorroute_actr import temporal_layer_exp2 as T  # noqa: E402


@dataclass
class Comp:
    key: tuple
    payload_bytes: int
    depth: int


@dataclass
class Det:
    comps: tuple
    temporal: int
    eligible: bool
    payload_alone: int
    loss: float = 0.0


def memory_fn(alone, union):
    def _mem(names):
        key = frozenset(names)
        if not key:
            return 0
        if len(key) == 1:
            return int(alone[next(iter(key))])
        return int(union)
    return _mem


def hai_linear_fixture():
    """Primary (linear,P1)+(linear,P4); spare H10(P4)/linear. Shared P4 at depth 10."""
    p4 = Comp(("linear", "P4"), 1000, 10)
    p1 = Comp(("linear", "P1"), 1000, 10)
    primary = Det((p1, p4), 1, True, 2000, 0.1)
    spare = Det((p4,), 10, True, 1000, 0.2)
    dets = {"primary": primary, "fallback": spare}
    mem = memory_fn({"primary": 2000, "fallback": 1000}, 2000)
    ep = SimpleNamespace(detectors=dets, memory=10000, memory_of=mem, dataset="HAI")
    run = {("linear", "P1"): 10, ("linear", "P4"): 10}
    age = {"primary": 1}
    state = GAP.pack({"primary"}, "primary", run, age, 30)
    return ep, state


def unknown_after_drop(mode: str, horizon: int = 40) -> int:
    ep, state = hai_linear_fixture()
    dwell = 30
    if mode == "prepared":
        # Spare already aged beside the primary (paper prepared).
        loaded, active, run, age, dwell_age = GAP.unpack(state)
        loaded.add("fallback")
        age["fallback"] = 10
        state = GAP.pack(loaded, active, run, age, dwell_age)
        choose, retain = POL.choose_prepared, False
    elif mode == "retain":
        choose, retain = POL.choose_gated, True
    else:
        choose, retain = POL.choose_gated, False
    unk = 0
    for t in range(horizon):
        mask = frozenset({"fallback"})
        state, _sw, _peak = POL.step(state, ep, mask, dwell, choose, retain=retain)
        if POL.emission(state, ep, mask) != "eligible":
            unk += 1
    return unk


def main() -> None:
    T.Evaluator  # import path must not need construction_exp1
    cold = unknown_after_drop("cold")
    retain = unknown_after_drop("retain")
    prep = unknown_after_drop("prepared")
    print(f"synthetic HAI linear P1-down UNKNOWN: cold={cold} retain={retain} prepared={prep}")
    if retain != 10:
        raise SystemExit(f"retaining must keep P4 depth and report 10, got {retain}")
    if cold != 19:
        raise SystemExit(f"cold must re-init d+k-1=19, got {cold}")
    if prep != 0:
        raise SystemExit(f"prepared must be 0 after healthy warmup, got {prep}")

    distinct = np.arange(1000, dtype=np.float64)
    thr = P.thr_sorted(distinct, 0.01)
    far = float(np.mean(distinct >= thr))
    print(f"distinct 0..999: thr={thr:.4f} FAR={far:.4f}")
    if abs(far - 0.01) > 1e-9:
        raise SystemExit("distinct tail FAR should be 0.01")

    tied = np.ones(1000, dtype=np.float64)
    thr_t = P.thr_sorted(tied, 0.01)
    far_t = float(np.mean(tied >= thr_t))
    print(f"all-ones: thr={thr_t} FAR={far_t:.4f}")
    if far_t > 0.01 + 1e-12:
        raise SystemExit("all-tie inclusive FAR must not be 1.0")

    # History requirement parity: d + k - 1 (paper Section 3 / Supplement Section 4).
    swat_rule = [M.H(3, M.OR(M.st("P1"), M.st("P5")))]
    hai_rule = [M.H(10, M.st("P4"))]
    swat_need = P.policy_need(swat_rule, {"P1": 6, "P5": 6})
    hai_need = P.policy_need(hai_rule, {"P4": 10})
    if swat_need != 8 or hai_need != 19:
        raise SystemExit(f"unexpected cold history need: swat={swat_need}, hai={hai_need}")

    # Primary restoration obeys 30-sample dwell on the spare (Algorithm 1).
    ep, state = hai_linear_fixture()
    loaded, active, run, age, dwell_age = GAP.unpack(state)
    loaded.add("fallback")
    age["fallback"] = 10
    state = GAP.pack(loaded, active, run, age, dwell_age)
    # Drop P1: primary unloaded immediately, spare activates without dwell delay.
    state, _sw, _pk = POL.step(state, ep, frozenset({"fallback"}), 30, POL.choose_prepared, retain=False)
    if GAP.unpack(state)[1] != "fallback":
        raise SystemExit("prepared spare should activate immediately on primary loss")
    # Restore both: primary reloads and warms, but spare stays active until dwell_age >= 30.
    both = frozenset({"primary", "fallback"})
    for _ in range(31):
        state, _sw, _pk = POL.step(state, ep, both, 30, POL.choose_prepared, retain=False)
    if GAP.unpack(state)[1] != "primary":
        raise SystemExit("primary should be restored once ready and dwell >= 30")

    # Frozen system prompt hash (Supplement Section 10).
    ALBI.assert_prompt_sealed()
    if not ALBI.prompt_hash().startswith("fe197c4f"):
        raise SystemExit(f"unexpected prompt hash: {ALBI.prompt_hash()}")
    print("ok")


if __name__ == "__main__":
    main()
