"""Table 2 executives.

Cold reactive and retaining reactive share choose_gated. Prepared uses choose_prepared.
Retaining is a distinct state update: component run[key] stays while that group's
sensors remain in the mask, even after the owner monitor is released. Formula age
of a newly loaded spare starts at 0. Payload counts retained component bytes once.
"""

from __future__ import annotations

import runtime as GAP


def reconcile(state, episode, mask, retain: bool = False):
    loaded, active, run, age, dwell_age = GAP.unpack(state)
    for name in list(loaded):
        if name not in mask:
            loaded.discard(name)
            if active == name:
                active = None
                dwell_age = 0
    run = GAP.keep_run(run, loaded, episode.detectors, mask, retain)
    age = {name: value for name, value in age.items() if name in loaded}
    return GAP.pack(loaded, active, run, age, dwell_age)


def choose_gated(state, episode, mask, dwell: int) -> tuple:
    """Cold and retaining reactive: release a failed emitter, then greedy activate."""
    _loaded, active, _run, _age, _dwell_age = GAP.unpack(state)
    if active is not None and active in episode.detectors and not episode.detectors[active].eligible:
        release = ("release", active)
        if release in GAP.legal(state, episode, mask, dwell):
            return release
    action = GAP.greedy_action(state, episode, mask, dwell)
    if action not in GAP.legal(state, episode, mask, dwell):
        return ("stay",)
    return action


def deepest_spare(state, episode, mask) -> str | None:
    loaded, _active, run, age, _dwell = GAP.unpack(state)
    ready = GAP.ready_names(loaded, run, age, episode.detectors, mask)
    best = None
    best_key = None
    for name in sorted(mask):
        det = episode.detectors[name]
        if not det.eligible or name in ready or name in loaded:
            continue
        trial = set(loaded) | {name}
        if episode.memory_of(tuple(sorted(trial))) > episode.memory:
            continue
        depth = max(int(comp.depth) for comp in det.comps)
        key = (depth, -float(det.loss), name)
        if best_key is None or key > best_key:
            best, best_key = name, key
    return best


def choose_prepared(state, episode, mask, dwell: int) -> tuple:
    """Prepared (ours): gated reactive, then load a fitting spare while staying."""
    action = choose_gated(state, episode, mask, dwell)
    if action[0] != "stay":
        return action
    spare = deepest_spare(state, episode, mask)
    if spare is None:
        return action
    prepare = ("prepare", spare)
    if prepare not in GAP.legal(state, episode, mask, dwell):
        return action
    return prepare


def emission(state, episode, mask) -> str:
    loaded, active, run, age, _dwell_age = GAP.unpack(state)
    ready = GAP.ready_names(loaded, run, age, episode.detectors, mask)
    if active is None or active not in ready:
        return "unknown"
    if not episode.detectors[active].eligible:
        return "degraded"
    return "eligible"


def step(state, episode, mask, dwell: int, choose, retain: bool):
    """One sample: reconcile, choose, apply. Retaining reseeds available component run."""
    state = reconcile(state, episode, mask, retain=retain)
    action = choose(state, episode, mask, dwell)
    moved = GAP.apply(state, action, episode, mask, dwell, retain=retain)
    if moved is None:
        moved = GAP.apply(state, ("stay",), episode, mask, dwell, retain=retain)
    state, switches = moved
    loaded, active, run, age, dwell_age = GAP.unpack(state)
    if retain:
        run = GAP.keep_run(run, loaded, episode.detectors, mask, True)
        state = GAP.pack(loaded, active, run, age, dwell_age)
    peak = GAP.accounted_payload(episode, loaded, run, episode.detectors, mask, retain)
    return state, switches, peak
