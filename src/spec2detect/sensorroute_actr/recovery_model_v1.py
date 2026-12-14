"""Finite recovery model for a stable detector mask.

The state is the loaded set, the active detector, and the history counters of loaded
components. One action is applied, then every loaded component advances one step.
A goal state is a ready detector that already carries the frozen development-quality
bit. The search is exhaustive only inside the horizon and the state cap recorded
on the result. It is not a proof about masks that were not encoded.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Callable, Sequence


HOLD = ("stay",)


@dataclass(frozen=True)
class RecoveryResult:
    reachable: bool
    steps: int | None
    switches: int | None
    actions: tuple[tuple, ...]
    visited: int
    truncated: bool
    horizon: int


@dataclass
class Rollout:
    reached: bool
    steps: int
    switches: int
    degraded_steps: int
    attempted_illegal: int
    loop: bool
    actions: list[tuple]
    states: list[tuple]
    truncated: bool


@dataclass
class Episode:
    """One recovery episode. ``compatible_at`` is the mask assumption, not a trace label."""

    id: str
    dataset: str
    memory: int
    detectors: dict
    compatible_at: Callable[[int], frozenset[str]]
    initial_loaded: frozenset[str]
    initial_active: str | None
    initial_run: dict
    initial_age: dict
    horizon: int
    stable: bool
    memory_of: Callable[[Sequence[str]], int]
    note: str = ""
    qualified_names: frozenset[str] = field(default_factory=frozenset)

    def state0(self) -> tuple:
        return pack(self.initial_loaded, self.initial_active, self.initial_run, self.initial_age)


def pack(loaded, active, run: dict, age: dict) -> tuple:
    return (
        frozenset(loaded),
        active,
        tuple(sorted((key, int(run[key])) for key in run)),
        tuple(sorted((name, int(age[name])) for name in age)),
    )


def unpack(state: tuple) -> tuple[set[str], str | None, dict, dict]:
    loaded, active, run_t, age_t = state
    return set(loaded), active, dict(run_t), dict(age_t)


def covered(loaded: set[str], detectors: dict) -> set:
    keys = set()
    for name in loaded:
        for comp in detectors[name].comps:
            keys.add(comp.key)
    return keys


def normalize(state: tuple, episode: Episode, t: int):
    """Drop detectors the mask no longer supports before the action is chosen."""
    loaded, active, run, age = unpack(state)
    compatible = episode.compatible_at(t)
    for name in list(loaded):
        if name not in compatible:
            loaded.discard(name)
            if active == name:
                active = None
    keep = covered(loaded, episode.detectors)
    run = {key: value for key, value in run.items() if key in keep}
    age = {name: value for name, value in age.items() if name in loaded}
    return loaded, active, run, age, compatible


def ready_names(loaded: set[str], run: dict, age: dict, detectors: dict, compatible: frozenset[str]) -> set[str]:
    out = set()
    for name in loaded:
        if name not in compatible:
            continue
        det = detectors[name]
        if all(int(run.get(comp.key, 0)) >= int(comp.depth) for comp in det.comps) and int(age.get(name, 0)) >= int(det.temporal):
            out.add(name)
    return out


def is_goal(state: tuple, episode: Episode, t: int) -> bool:
    loaded, active, run, age, compatible = normalize(state, episode, t)
    if active is None or active not in loaded or active not in compatible:
        return False
    if not episode.detectors[active].eligible:
        return False
    return active in ready_names(loaded, run, age, episode.detectors, compatible)


def _advance_history(loaded: set[str], run: dict, age: dict, detectors: dict, compatible: frozenset[str]) -> tuple[dict, dict]:
    keep = covered(loaded, detectors)
    run = {key: value for key, value in run.items() if key in keep}
    for name in loaded:
        if name not in compatible:
            continue
        for comp in detectors[name].comps:
            depth = int(comp.depth)
            run[comp.key] = min(depth, int(run.get(comp.key, 0)) + 1)
    age_out = {}
    for name in loaded:
        det = detectors[name]
        warm = name in compatible and all(int(run.get(comp.key, 0)) >= int(comp.depth) for comp in det.comps)
        age_out[name] = min(int(det.temporal), int(age.get(name, 0)) + 1) if warm else 0
    return run, age_out


def legal_actions(state: tuple, episode: Episode, t: int) -> list[tuple]:
    loaded, active, run, age, compatible = normalize(state, episode, t)
    ready = ready_names(loaded, run, age, episode.detectors, compatible)
    actions = [HOLD]
    for name in sorted(compatible):
        trial = set(loaded) | {name}
        if episode.memory_of(tuple(sorted(trial))) <= episode.memory:
            actions.append(("prepare", name))
        if name in loaded and name in ready and int(episode.detectors[name].payload_alone) <= episode.memory:
            actions.append(("activate", name))
        if name in loaded:
            actions.append(("release", name))
    return actions


def apply_action(state: tuple, action: tuple, episode: Episode, t: int) -> tuple[tuple, int, bool] | None:
    """Return (next_state, switch_increment, degraded_emission) or None if the action is illegal.

    Emission is read after the history step, matching the online executor: the action
    sees pre-step readiness, and the step's monitoring bit uses post-step readiness.
    """
    allowed = legal_actions(state, episode, t)
    kind = action[0]
    if kind in ("stay", "wait"):
        action = HOLD
    if action not in allowed:
        return None
    loaded, active, run, age, compatible = normalize(state, episode, t)
    switched = 0
    if kind in ("stay", "wait"):
        pass
    elif kind == "prepare":
        loaded.add(action[1])
    elif kind == "activate":
        if action[1] != active:
            switched = 1
        active = action[1]
    elif kind == "release":
        loaded.discard(action[1])
        if active == action[1]:
            active = None
        run = {key: value for key, value in run.items() if key in covered(loaded, episode.detectors)}
        age = {name: value for name, value in age.items() if name in loaded}
    else:
        return None
    run, age = _advance_history(loaded, run, age, episode.detectors, compatible)
    nxt = pack(loaded, active, run, age)
    ready = ready_names(set(loaded), run, age, episode.detectors, compatible)
    degraded = active in ready and active is not None and not episode.detectors[active].eligible
    return nxt, switched, degraded


def search(episode: Episode, state: tuple | None = None, t0: int = 0, state_cap: int = 100_000) -> RecoveryResult:
    start = episode.state0() if state is None else state
    if is_goal(start, episode, t0):
        return RecoveryResult(True, 0, 0, (), 1, False, episode.horizon)
    best: dict[tuple, tuple[int, int]] = {start: (0, 0)}
    parent: dict[tuple, tuple[tuple, tuple]] = {}
    heap: list[tuple[int, int, int, tuple]] = [(0, 0, 0, start)]
    order = 0
    visited = 0
    truncated = False
    while heap:
        steps, switches, _, state = heapq.heappop(heap)
        if best.get(state) != (steps, switches):
            continue
        visited += 1
        if visited > state_cap:
            truncated = True
            break
        if is_goal(state, episode, t0 if steps == 0 else t0 + steps - 1):
            actions: list[tuple] = []
            cursor = state
            while cursor != start:
                prev, act = parent[cursor]
                actions.append(act)
                cursor = prev
            actions.reverse()
            return RecoveryResult(True, steps, switches, tuple(actions), visited, False, episode.horizon)
        if steps >= episode.horizon:
            continue
        for action in legal_actions(state, episode, t0 + steps):
            moved = apply_action(state, action, episode, t0 + steps)
            if moved is None:
                continue
            nxt, d_sw, _deg = moved
            n_steps, n_sw = steps + 1, switches + d_sw
            old = best.get(nxt)
            if old is not None and old <= (n_steps, n_sw):
                continue
            best[nxt] = (n_steps, n_sw)
            parent[nxt] = (state, action)
            order += 1
            heapq.heappush(heap, (n_steps, n_sw, order, nxt))
    return RecoveryResult(False, None, None, (), visited, truncated, episode.horizon)


def rollout(episode: Episode, choose: Callable[[dict], tuple], state_cap_steps: int | None = None) -> Rollout:
    limit = episode.horizon if state_cap_steps is None else state_cap_steps
    state = episode.state0()
    if is_goal(state, episode, 0):
        return Rollout(True, 0, 0, 0, 0, False, [], [state], False)
    seen: dict[tuple, int] = {}
    actions: list[tuple] = []
    states = [state]
    switches = 0
    degraded = 0
    illegal = 0
    for t in range(limit):
        # Time can reveal a detector that was not visible yet. The same loaded set is not a loop
        # until the mask itself has also stopped changing.
        signature = (state, episode.compatible_at(t))
        if signature in seen:
            return Rollout(False, t, switches, degraded, illegal, True, actions, states, False)
        seen[signature] = t
        view = make_view(state, episode, t)
        action, rejected = choose(view)
        illegal += rejected
        moved = apply_action(state, action, episode, t)
        if moved is None:
            illegal += 1
            moved = apply_action(state, ("wait",), episode, t)
            if moved is None:
                raise RuntimeError("wait is not a legal transition")
            action = ("wait",)
        nxt, d_sw, deg = moved
        switches += d_sw
        degraded += int(deg)
        actions.append(action)
        states.append(nxt)
        state = nxt
        if is_goal(state, episode, t):
            return Rollout(True, t + 1, switches, degraded, illegal, False, actions, states, False)
    return Rollout(False, limit, switches, degraded, illegal, False, actions, states, True)


def make_view(state: tuple, episode: Episode, t: int) -> dict:
    loaded, active, run, age, compatible = normalize(state, episode, t)
    ready = ready_names(loaded, run, age, episode.detectors, compatible)
    eligible = {name for name in compatible if episode.detectors[name].eligible}
    rem = {}
    for name in compatible:
        det = episode.detectors[name]
        left = 0
        for comp in det.comps:
            left = max(left, max(0, int(comp.depth) - int(run.get(comp.key, 0))))
        if left == 0 and int(age.get(name, 0)) < int(det.temporal):
            left = int(det.temporal) - int(age.get(name, 0))
        rem[name] = left
    return {
        "t": t,
        "active": active,
        "active_valid": active in ready,
        "compat": set(compatible),
        "ready": ready,
        "loaded": set(loaded),
        "eligible": eligible,
        "rem": rem,
        "memory": episode.memory,
        "pols": {name: episode.detectors[name] for name in compatible},
        "payload": {name: int(episode.detectors[name].payload_alone) for name in compatible},
        "loss": {name: float(episode.detectors[name].loss) for name in compatible},
        "recent_flaps": 0,
        "legal": legal_actions(state, episode, t) + [("wait",)],
    }


def holds_equivalent(action: tuple, other: tuple) -> bool:
    return action == other or (action[0] in ("stay", "wait") and other[0] in ("stay", "wait"))


def counterexample(episode: Episode, path: Rollout, solved: RecoveryResult) -> dict | None:
    """A missed recovery, or an unqualified emission when nothing qualified is reachable.

    Passing this check on one episode is not a general proof.
    """
    if path.reached and solved.reachable and path.steps == solved.steps and path.switches == solved.switches:
        return None
    if path.reached and solved.reachable and (path.steps, path.switches) <= ((solved.steps or 0), (solved.switches or 0)):
        return None
    if not solved.reachable and not path.reached and path.degraded_steps == 0 and not any(act[0] == "activate" for act in path.actions):
        return None
    blame_t = 0
    blame_action: tuple = ("wait",)
    optimal: tuple = ()
    for t, action in enumerate(path.actions):
        here = search(episode, path.states[t], t)
        if not here.reachable:
            if action[0] in ("prepare", "activate", "release"):
                blame_t, blame_action = t, action
                optimal = ()
                break
            continue
        optimal = here.actions
        if optimal and not holds_equivalent(action, optimal[0]):
            after = search(episode, path.states[t + 1], t + 1)
            opt_cost = (here.steps or 0, here.switches or 0)
            alt = (None if not after.reachable else (1 + (after.steps or 0), path.switches))
            if alt is None or alt[0] > opt_cost[0]:
                blame_t, blame_action = t, action
                break
    else:
        if path.reached and solved.reachable:
            return None
        blame_action = path.actions[-1] if path.actions else ("wait",)
        blame_t = max(0, len(path.actions) - 1)
        optimal = solved.actions
    qualified = sorted(
        name for name, det in episode.detectors.items()
        if det.eligible and name in episode.compatible_at(blame_t)
    )
    if not solved.reachable:
        text = (
            f"No development-qualified detector is reachable within {episode.horizon} steps "
            f"under this mask. The policy chooses {_fmt(blame_action)} instead of waiting to report insufficient evidence."
        )
    else:
        head = ", ".join(_fmt(action) for action in optimal[:3]) or "a short action"
        more = f", then {len(optimal) - 3} further steps" if len(optimal) > 3 else ""
        text = (
            f"At step {blame_t}, a development-qualified detector ({', '.join(qualified) or 'none listed'}) "
            f"is reachable inside the memory limit, starting with {head}{more}. "
            f"The policy instead chooses {_fmt(blame_action)} and does not complete that recovery."
        )
    return {
        "episode": episode.id,
        "step": blame_t,
        "policy_action": _fmt(blame_action),
        "optimal_actions": [_fmt(a) for a in optimal],
        "text": text,
        "reachable": bool(solved.reachable),
        "truncated": bool(solved.truncated or path.truncated),
    }


def _fmt(action: tuple) -> str:
    if len(action) == 1:
        return action[0]
    return f"{action[0]}({action[1]})"


def self_check() -> None:
    """Release-then-warm is required when the qualified detector does not fit beside the unqualified one."""

    class Comp:
        def __init__(self, key, payload, depth):
            self.key, self.payload, self.depth = key, payload, depth

    class Det:
        def __init__(self, comps, temporal, eligible):
            self.comps = tuple(comps)
            self.temporal = temporal
            self.eligible = eligible
            self.loss = 0.1 if eligible else 0.9
            self.payload_alone = sum(c.payload for c in comps)

    primary = Det([Comp(("p",), 10, 2)], 1, True)
    target = Det([Comp(("t",), 10, 2)], 1, False)
    dets = {"primary": primary, "target": target}

    def mem(names: Sequence[str]) -> int:
        return sum(dets[name].payload_alone for name in names)

    episode = Episode(
        id="toy_tight_release",
        dataset="toy",
        memory=10,
        detectors=dets,
        compatible_at=lambda _t: frozenset({"primary", "target"}),
        initial_loaded=frozenset({"target"}),
        initial_active="target",
        initial_run={("t",): 2},
        initial_age={"target": 1},
        horizon=8,
        stable=True,
        memory_of=mem,
    )
    found = search(episode)
    if not found.reachable or found.actions[:2] != (("release", "target"), ("prepare", "primary")):
        raise RuntimeError(f"toy search missed the release: {found}")
    if found.truncated:
        raise RuntimeError("toy search truncated")
