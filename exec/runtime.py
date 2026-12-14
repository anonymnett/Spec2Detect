"""Runtime state for paper Tables 1–2.

Readiness is all component depths and formula age (paper eq. 4).
Dwell is 30 samples on SWaT and HAI. No future outage times.
"""

from __future__ import annotations

DWELL = {"SWaT": 30, "HAI": 30}


def dwell_of(dataset: str) -> int:
    return int(DWELL[dataset])


def pack(loaded, active, run, age, dwell_age) -> tuple:
    return (
        frozenset(loaded),
        active,
        tuple(sorted((key, int(run[key])) for key in run)),
        tuple(sorted((name, int(age[name])) for name in age)),
        int(dwell_age),
    )


def unpack(state: tuple):
    loaded, active, run_t, age_t, dwell_age = state
    return set(loaded), active, dict(run_t), dict(age_t), int(dwell_age)


def stage_of(key) -> str:
    if isinstance(key, tuple) and len(key) >= 2:
        return str(key[1])
    return str(key)


def stages_in_mask(detectors, mask) -> set[str]:
    """Sensor-available groups: any monitor still compatible under the current mask."""
    stages = set()
    for name in mask:
        det = detectors.get(name)
        if det is None:
            continue
        for comp in det.comps:
            stages.add(stage_of(comp.key))
    return stages


def covered(loaded, detectors) -> set:
    keys = set()
    for name in loaded:
        for comp in detectors[name].comps:
            keys.add(comp.key)
    return keys


def available_keys(run, detectors, mask) -> set:
    """Keys whose group sensors remain up, even if no loaded monitor owns them."""
    stages = stages_in_mask(detectors, mask)
    return {key for key in run if stage_of(key) in stages}


def keep_run(run, loaded, detectors, mask, retain: bool) -> dict:
    """Cold drops unowned keys. Retaining keeps counters while the group is available."""
    if retain:
        keep = available_keys(run, detectors, mask) | covered(loaded, detectors)
        keep = {key for key in keep if stage_of(key) in stages_in_mask(detectors, mask)}
    else:
        keep = covered(loaded, detectors)
    return {key: int(run[key]) for key in run if key in keep}


def accounted_payload(episode, loaded, run, detectors, mask, retain: bool) -> int:
    """Loaded-monitor union, plus retained component bytes counted once (paper eq. 2)."""
    comps = {}
    for name in loaded:
        for comp in detectors[name].comps:
            comps[comp.key] = int(getattr(comp, "payload_bytes", 0) or 0)
    if retain:
        owned = covered(loaded, detectors)
        stages = stages_in_mask(detectors, mask)
        for name, det in detectors.items():
            for comp in det.comps:
                if comp.key in run and stage_of(comp.key) in stages and comp.key not in owned:
                    comps[comp.key] = int(getattr(comp, "payload_bytes", 0) or 0)
    if comps:
        return int(sum(comps.values()))
    return int(episode.memory_of(tuple(sorted(loaded))))


def ready_names(loaded, run, age, detectors, mask) -> set[str]:
    out = set()
    for name in loaded:
        if name not in mask:
            continue
        det = detectors[name]
        depths_ok = all(int(run.get(comp.key, 0)) >= int(comp.depth) for comp in det.comps)
        age_ok = int(age.get(name, 0)) >= int(det.temporal)
        if depths_ok and age_ok:
            out.add(name)
    return out


def advance(loaded, run, age, detectors, mask, active, dwell_age, dwell: int, retain: bool = False):
    run = keep_run(run, loaded, detectors, mask, retain)
    seen: set = set()
    for name in loaded:
        if name not in mask:
            continue
        for comp in detectors[name].comps:
            if comp.key in seen:
                continue
            seen.add(comp.key)
            depth = int(comp.depth)
            run[comp.key] = min(depth, int(run.get(comp.key, 0)) + 1)
    age_out = {}
    for name in loaded:
        det = detectors[name]
        warm = name in mask and all(int(run.get(comp.key, 0)) >= int(comp.depth) for comp in det.comps)
        # Newly loaded formula age starts at 0; do not copy another monitor's age.
        prev = int(age.get(name, 0))
        age_out[name] = min(int(det.temporal), prev + 1) if warm else 0
    if active is None:
        dwell_age = 0
    else:
        dwell_age = min(dwell, int(dwell_age) + 1)
    return run, age_out, dwell_age


def legal(state, episode, mask, dwell: int) -> list[tuple]:
    loaded, active, run, age, dwell_age = unpack(state)
    detectors = episode.detectors
    ready = ready_names(loaded, run, age, detectors, mask)
    actions = [("stay",)]
    for name in sorted(mask):
        trial = set(loaded) | {name}
        if episode.memory_of(tuple(sorted(trial))) <= episode.memory:
            actions.append(("prepare", name))
        det = detectors[name]
        dwell_ok = active is None or active == name or dwell_age >= dwell
        if name in loaded and name in ready and bool(det.eligible) and int(det.payload_alone) <= episode.memory and dwell_ok:
            actions.append(("activate", name))
        if name in loaded:
            actions.append(("release", name))
    return actions


def apply(state, action, episode, mask, dwell: int, retain: bool = False):
    if action not in legal(state, episode, mask, dwell):
        return None
    loaded, active, run, age, dwell_age = unpack(state)
    kind = action[0]
    switches = 0
    if kind == "prepare":
        loaded.add(action[1])
        age[action[1]] = 0
    elif kind == "activate":
        if action[1] != active:
            switches = 1
        active = action[1]
        dwell_age = 0
    elif kind == "release":
        loaded.discard(action[1])
        if active == action[1]:
            active = None
            dwell_age = 0
        run = keep_run(run, loaded, episode.detectors, mask, retain)
        age = {name: value for name, value in age.items() if name in loaded}
    run, age, dwell_age = advance(loaded, run, age, episode.detectors, mask, active, dwell_age, dwell, retain)
    return pack(loaded, active, run, age, dwell_age), switches


def best_name(episode, mask) -> str | None:
    names = [name for name in mask if episode.detectors[name].eligible]
    if not names:
        return None
    return min(names, key=lambda name: (float(episode.detectors[name].loss), int(episode.detectors[name].temporal), name))


def remaining(name, episode, state, mask) -> int:
    _loaded, _active, run, age, _dwell_age = unpack(state)
    det = episode.detectors[name]
    if name not in mask:
        return 10**9
    left = 0
    for comp in det.comps:
        left = max(left, max(0, int(comp.depth) - int(run.get(comp.key, 0))))
    if left > 0:
        return int(left)
    if int(age.get(name, 0)) >= int(det.temporal):
        return 0
    return int(det.temporal) - int(age.get(name, 0))


def greedy_action(state, episode, mask, dwell: int) -> tuple:
    loaded, active, _run, _age, dwell_age = unpack(state)
    target = best_name(episode, mask)
    if target is None:
        return ("stay",)
    ready = ready_names(loaded, unpack(state)[2], unpack(state)[3], episode.detectors, mask)
    bridge = None
    bridge_key = None
    rem_target = remaining(target, episode, state, mask)
    for name in sorted(mask):
        if name == target or not episode.detectors[name].eligible:
            continue
        rem = remaining(name, episode, state, mask)
        trial = set(loaded) | {name, target}
        if rem < rem_target and episode.memory_of(tuple(sorted(trial))) <= episode.memory:
            key = (rem, float(episode.detectors[name].loss), name)
            if bridge_key is None or key < bridge_key:
                bridge, bridge_key = name, key
    desired = {target} | ({bridge} if bridge else set())
    if episode.memory_of(tuple(sorted(set(loaded) | desired))) > episode.memory:
        extras = [name for name in loaded if name not in desired]
        if extras:
            victim = min(extras, key=lambda name: (bool(episode.detectors[name].eligible), -int(episode.detectors[name].payload_alone), name))
            return ("release", victim)
    for name in ((bridge, target) if bridge else (target,)):
        if name not in loaded:
            return ("prepare", name)
    if target in ready and (active == target or active is None or dwell_age >= dwell):
        if active == target:
            return ("stay",)
        return ("activate", target)
    if bridge and bridge in ready and (active == bridge or active is None or dwell_age >= dwell):
        if active == bridge:
            return ("stay",)
        return ("activate", bridge)
    return ("stay",)
