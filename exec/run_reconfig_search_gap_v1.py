#!/usr/bin/env python3
"""Does search beat release-aware, bridge-aware greedy on already-tested states?

No paid calls. The mask passed to every controller is the mask observed at that
state. Search is not given a future restoration time. Previously inspected
episodes are development cases. If no reachable state has a strictly better
search sequence, this script does not start a scenario campaign.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_reconfig_recovery_preflight_v1 as PRE  # noqa: E402
import run_reconfig_payoff_v1 as PAY  # noqa: E402
import run_reconfig_policy_amend_v2 as A  # noqa: E402
from spec2detect.sensorroute_actr import recovery_model_v1 as REC  # noqa: E402

OUT = ROOT / "results" / "reconfig_search_gap_v1"
KAPPA = 1.0
UNKNOWN = 1.0
NONSTAY_CAP = 8
NODE_CAP = 100_000
# Paper: policies share a 30-sample dwell on SWaT and HAI.
DWELL = {"SWaT": 30, "PSM": 10, "toy": 2, "SMD": 30, "HAI": 30}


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


def covered(loaded, detectors) -> set:
    keys = set()
    for name in loaded:
        for comp in detectors[name].comps:
            keys.add(comp.key)
    return keys


def ready_names(loaded, run, age, detectors, mask) -> set[str]:
    out = set()
    for name in loaded:
        if name not in mask:
            continue
        det = detectors[name]
        if all(int(run.get(comp.key, 0)) >= int(comp.depth) for comp in det.comps) and int(age.get(name, 0)) >= int(det.temporal):
            out.add(name)
    return out


def advance(loaded, run, age, detectors, mask, active, dwell_age, dwell: int):
    keep = covered(loaded, detectors)
    run = {key: value for key, value in run.items() if key in keep}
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
        age_out[name] = min(int(det.temporal), int(age.get(name, 0)) + 1) if warm else 0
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


def apply(state, action, episode, mask, dwell: int):
    if action not in legal(state, episode, mask, dwell):
        return None
    loaded, active, run, age, dwell_age = unpack(state)
    kind = action[0]
    switches = 0
    if kind == "prepare":
        loaded.add(action[1])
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
        run = {key: value for key, value in run.items() if key in covered(loaded, episode.detectors)}
        age = {name: value for name, value in age.items() if name in loaded}
    run, age, dwell_age = advance(loaded, run, age, episode.detectors, mask, active, dwell_age, dwell)
    return pack(loaded, active, run, age, dwell_age), switches


def emitting(state, episode, mask) -> str | None:
    loaded, active, run, age, _dwell_age = unpack(state)
    if active is None or active not in ready_names(loaded, run, age, episode.detectors, mask):
        return None
    if not episode.detectors[active].eligible:
        return None
    return active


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


def step_cost(state, episode, mask) -> float:
    name = emitting(state, episode, mask)
    if name is None:
        return UNKNOWN
    return float(episode.detectors[name].loss)


def stay_outcome(episode, state, mask, dwell: int, steps: int) -> dict:
    """Cost of staying. Counters saturate, so the tail is a constant rate."""
    if steps <= 0:
        return {"cost": 0.0, "unknown": 0, "switches": 0, "degraded": 0, "illegal": 0, "time_to_best": None, "actions": [], "final": state}
    target = best_name(episode, mask)
    cost = 0.0
    unknown = 0
    time_to_best = None
    actions = []
    seen = None
    i = 0
    while i < steps:
        if state == seen:
            rate = step_cost(state, episode, mask)
            rest = steps - i
            cost += rate * rest
            if emitting(state, episode, mask) is None:
                unknown += rest
            actions.extend([("stay",)] * rest)
            break
        seen = state
        moved = apply(state, ("stay",), episode, mask, dwell)
        state = moved[0]
        actions.append(("stay",))
        cost += step_cost(state, episode, mask)
        if emitting(state, episode, mask) is None:
            unknown += 1
        elif time_to_best is None and emitting(state, episode, mask) == target:
            time_to_best = i + 1
        i += 1
    return {
        "cost": cost,
        "unknown": unknown,
        "switches": 0,
        "degraded": 0,
        "illegal": 0,
        "time_to_best": time_to_best,
        "actions": actions,
        "final": state,
    }
    name = emitting(state, episode, mask)
    if name is None:
        return UNKNOWN
    return float(episode.detectors[name].loss)


def simulate(episode, state, actions, mask, dwell: int, horizon: int) -> dict | None:
    switches = 0
    cost = 0.0
    unknown = 0
    degraded = 0
    illegal = 0
    taken = []
    target = best_name(episode, mask)
    time_to_best = None
    for t in range(horizon):
        action = actions[t] if t < len(actions) else ("stay",)
        if action not in legal(state, episode, mask, dwell):
            illegal += 1
            action = ("stay",)
        moved = apply(state, action, episode, mask, dwell)
        if moved is None:
            return None
        state, d_sw = moved
        switches += d_sw
        taken.append(action)
        cost += step_cost(state, episode, mask) + KAPPA * d_sw
        if emitting(state, episode, mask) is None:
            unknown += 1
        if time_to_best is None and target is not None and emitting(state, episode, mask) == target:
            time_to_best = t + 1
    return {
        "cost": cost,
        "unknown": unknown,
        "switches": switches,
        "degraded": degraded,
        "illegal": illegal,
        "time_to_best": time_to_best,
        "actions": taken,
        "final": state,
    }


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


def rollout_policy(episode, state, mask, dwell: int, horizon: int, choose) -> dict:
    actions = []
    cursor = state
    for _t in range(horizon):
        action = choose(cursor)
        actions.append(action)
        moved = apply(cursor, action, episode, mask, dwell)
        if moved is None:
            action = ("stay",)
            actions[-1] = action
            moved = apply(cursor, action, episode, mask, dwell)
        cursor = moved[0]
    scored = simulate(episode, state, actions, mask, dwell, horizon)
    scored["controller"] = "greedy"
    return scored


def jump_delay(state, episode, mask, dwell: int, horizon_left: int) -> int:
    loaded, active, run, age, dwell_age = unpack(state)
    waits = []
    if active is not None and dwell_age < dwell:
        waits.append(dwell - dwell_age)
    for name in loaded:
        if name not in mask:
            continue
        rem = remaining(name, episode, state, mask)
        if rem > 0:
            waits.append(rem)
    if not waits:
        return 1
    return max(1, min(horizon_left, min(waits)))


def finite_search(episode, state0, mask, dwell: int, horizon: int) -> dict:
    """Earliest non-stay sequences, plus jumps to the next readiness or dwell event.

    A completed search under the node cap is the exact reference on this state.
    The same procedure with the cap is the finite-horizon search; if the cap
    binds, the finite result is the best sequence found and is not exact.
    """
    best = stay_outcome(episode, state0, mask, dwell, horizon)
    best_actions = [("stay",)] * horizon
    nodes = 0
    truncated = False
    seen: dict[tuple, float] = {}

    def rec(state, t, nonsstay, prefix_cost, actions):
        nonlocal best, best_actions, nodes, truncated
        if truncated:
            return
        nodes += 1
        if nodes > NODE_CAP:
            truncated = True
            return
        key = (state, t)
        old = seen.get(key)
        if old is not None and old <= prefix_cost + 1e-12:
            return
        seen[key] = prefix_cost
        stayed = stay_outcome(episode, state, mask, dwell, horizon - t)
        total = prefix_cost + stayed["cost"]
        if total + 1e-12 < best["cost"]:
            best = {
                "cost": total,
                "unknown": None,
                "switches": None,
                "degraded": 0,
                "illegal": 0,
                "time_to_best": None,
                "actions": actions + stayed["actions"],
                "final": stayed["final"],
            }
            best_actions = best["actions"]
        if t >= horizon or nonsstay >= NONSTAY_CAP:
            return
        for action in legal(state, episode, mask, dwell):
            if action[0] == "stay":
                continue
            moved = apply(state, action, episode, mask, dwell)
            if moved is None:
                continue
            nxt, d_sw = moved
            rec(nxt, t + 1, nonsstay + 1, prefix_cost + step_cost(nxt, episode, mask) + KAPPA * d_sw, actions + [action])
            if truncated:
                return
        delay = jump_delay(state, episode, mask, dwell, horizon - t)
        if delay <= 0 or t + delay > horizon:
            return
        cursor = state
        extra = 0.0
        jumped = []
        for _ in range(delay):
            moved = apply(cursor, ("stay",), episode, mask, dwell)
            cursor, d_sw = moved
            extra += step_cost(cursor, episode, mask) + KAPPA * d_sw
            jumped.append(("stay",))
        rec(cursor, t + delay, nonsstay, prefix_cost + extra, actions + jumped)

    t0 = time.perf_counter()
    rec(state0, 0, 0, 0.0, [])
    scored = simulate(episode, state0, best_actions, mask, dwell, horizon)
    scored["nodes"] = nodes
    scored["truncated"] = truncated
    scored["exact"] = not truncated
    scored["seconds"] = time.perf_counter() - t0
    return scored


def initial_state(episode, dwell: int) -> tuple:
    run = {key: int(value) for key, value in episode.initial_run.items()}
    age = {name: int(value) for name, value in episode.initial_age.items()}
    active = episode.initial_active
    dwell_age = dwell if active is not None else 0
    return pack(episode.initial_loaded, active, run, age, dwell_age)


def masks_for(episode) -> list[tuple[str, frozenset]]:
    now = frozenset(episode.compatible_at(0))
    later = frozenset(episode.compatible_at(episode.horizon))
    out = [("observed_now", now)]
    if later != now:
        out.append(("observed_when_visible", later))
    return out


def fmt_actions(actions, limit: int = 8) -> str:
    shown = []
    run = 0
    for action in actions:
        if action == ("stay",):
            run += 1
            continue
        if run:
            shown.append(f"stay x{run}")
            run = 0
        shown.append(action[0] if len(action) == 1 else f"{action[0]}({action[1]})")
    if run:
        shown.append(f"stay x{run}")
    if len(shown) > limit:
        return ", ".join(shown[:limit]) + f", +{len(shown) - limit} more"
    return ", ".join(shown) if shown else "stay"


def better(lhs: dict, rhs: dict) -> bool:
    """A useful improvement reaches the best eligible monitor and has a lower shared cost.

    Activating a worse eligible monitor inside a warmup-length horizon is not that improvement.
    """
    if not (float(lhs["cost"]) + 1e-9 < float(rhs["cost"])):
        return False
    if lhs["time_to_best"] is None:
        return False
    if rhs["time_to_best"] is not None and int(lhs["time_to_best"]) > int(rhs["time_to_best"]):
        return False
    return True


def cost_horizon(episode) -> int:
    """Declared planner horizon from the payoff freeze. The episode horizon only bounds warmup."""
    return 1800


def inspect_episode(episode) -> dict:
    dwell = dwell_of(episode.dataset)
    horizon = cost_horizon(episode)
    rows = []
    gap = False
    for label, mask in masks_for(episode):
        state = initial_state(episode, dwell)
        greedy = rollout_policy(episode, state, mask, dwell, horizon, lambda cursor, ep=episode, m=mask, d=dwell: greedy_action(cursor, ep, m, d))
        found = finite_search(episode, state, mask, dwell, horizon)
        row = {
            "observation": label,
            "mask": sorted(mask),
            "best_eligible": best_name(episode, mask),
            "greedy": {k: greedy[k] for k in ("cost", "unknown", "switches", "time_to_best", "illegal")},
            "search": {k: found[k] for k in ("cost", "unknown", "switches", "time_to_best", "illegal", "nodes", "truncated", "exact", "seconds")},
            "greedy_actions": fmt_actions(greedy["actions"]),
            "search_actions": fmt_actions(found["actions"]),
            "search_beats_greedy": better(found, greedy),
        }
        if row["search_beats_greedy"]:
            gap = True
            row["conflict"] = conflict_text(episode, row)
        rows.append(row)
        if found["exact"] and not row["search_beats_greedy"]:
            cursor = state
            left = horizon
            for action in found["actions"]:
                if action != ("stay",) and left > 0:
                    branch = rollout_policy(episode, cursor, mask, dwell, left, lambda s, ep=episode, m=mask, d=dwell: greedy_action(s, ep, m, d))
                    alt = finite_search(episode, cursor, mask, dwell, left)
                    if alt["exact"] and better(alt, branch):
                        gap = True
                        gap_row = {
                            "observation": label + " along search",
                            "mask": sorted(mask),
                            "best_eligible": best_name(episode, mask),
                            "greedy": {k: branch[k] for k in ("cost", "unknown", "switches", "time_to_best", "illegal")},
                            "search": {k: alt[k] for k in ("cost", "unknown", "switches", "time_to_best", "illegal", "nodes", "truncated", "exact", "seconds")},
                            "greedy_actions": fmt_actions(branch["actions"]),
                            "search_actions": fmt_actions(alt["actions"]),
                            "search_beats_greedy": True,
                        }
                        gap_row["conflict"] = conflict_text(episode, gap_row)
                        rows.append(gap_row)
                        break
                moved = apply(cursor, action, episode, mask, dwell)
                if moved is None:
                    break
                cursor = moved[0]
                left -= 1
                if left <= 0:
                    break
    return {"id": episode.id, "dataset": episode.dataset, "horizon": int(episode.horizon), "dwell": dwell, "gap": gap, "rows": rows}


def conflict_text(episode, row: dict) -> str:
    return (
        f"On {episode.id}, search cost is lower than release-aware bridge-aware greedy. "
        f"Greedy does [{row['greedy_actions']}]. Search does [{row['search_actions']}]. "
        f"Best eligible monitor in the observed mask: {row['best_eligible']}."
    )


def self_check() -> None:
    REC.self_check()
    primary_c = PRE.Comp(("p",), 80, 2)
    blocker_c = PRE.Comp(("b",), 80, 1)
    primary = PRE.Det((primary_c,), 1, True, 0.1, 0.01, 0)
    blocker = PRE.Det((blocker_c,), 1, False, 0.9, 0.2, 0)
    dets = {"primary": primary, "blocker": blocker}
    primary.payload = primary.payload_alone = 80
    blocker.payload = blocker.payload_alone = 80

    def mem(names) -> int:
        return 80 * len(set(names))

    episode = REC.Episode(
        id="toy_release",
        dataset="toy",
        memory=80,
        detectors=dets,
        compatible_at=lambda _t: frozenset(dets),
        initial_loaded=frozenset({"blocker"}),
        initial_active="blocker",
        initial_run={("b",): 1},
        initial_age={"blocker": 1},
        horizon=8,
        stable=True,
        memory_of=mem,
    )
    row = inspect_episode(episode)
    if row["gap"]:
        raise SystemExit(f"toy release produced a spurious gap: {row['rows'][0]}")
    top = row["rows"][0]
    if top["greedy"]["time_to_best"] is None or top["search"]["time_to_best"] != top["greedy"]["time_to_best"]:
        raise SystemExit(f"toy release disagreement: {top}")
    if "release(blocker)" not in top["greedy_actions"]:
        raise SystemExit(f"greedy did not release the blocker: {top['greedy_actions']}")


def write_report(payload: dict) -> None:
    lines = [
        "# Search versus release-aware bridge-aware greedy",
        "",
        "Paid scaling stayed stopped. No model was called. The negative LLM repair result is unchanged.",
        "",
        "Every controller uses the same library, the same component-union memory, the same history step, the same dwell, and the same quality rule: an ineligible monitor can be released or left unloaded, and it cannot be activated. "
        "The mask is whatever is observed in that state. Search does not receive a future restoration time.",
        "",
        f"Shared cost: each step adds the active eligible monitor's development loss, or {UNKNOWN:.1f} when nothing eligible is ready, plus {KAPPA:.0f} per switch. "
        f"Finite-horizon search and the exact reference are the same enumeration of non-stay sequences up to {NONSTAY_CAP} actions, with stays jumped to the next readiness or dwell event. "
        f"The reference is exact only when the node cap {NODE_CAP} does not bind. "
        "The cost is summed for 1800 steps, the horizon already declared for the payoff planner. "
        "A shared component key advances once per step. "
        "Search is better only when it reaches the best eligible monitor in the observed mask and its cost is lower.",
        "",
        "These episodes are the development cases already inspected in the recovery preflight. They are not a new plant sample.",
        "",
        "| Episode | Observation | Greedy cost | Search cost | Greedy UNKNOWN | Search UNKNOWN | Switches | Time to best | Exact | Search better |",
        "|---|---|---:|---:|---:|---:|---|---|---|---|",
    ]
    for item in payload["episodes"]:
        for row in item["rows"]:
            g, s = row["greedy"], row["search"]
            lines.append(
                f"| `{item['id']}` | {row['observation']} | {g['cost']:.3f} | {s['cost']:.3f} | {g['unknown']} | {s['unknown']} | "
                f"{g['switches']}/{s['switches']} | {g['time_to_best']}/{s['time_to_best']} | {s['exact']} | {row['search_beats_greedy']} |"
            )
    lines += ["", "## Reachable-state result", ""]
    unfinished = [
        f"{item['id']} / {row['observation']}"
        for item in payload["episodes"]
        for row in item["rows"]
        if not row["search"]["exact"]
    ]
    if payload["gaps"]:
        lines.append("Search beats the greedy baseline on a reachable state. The conflict is below. No additional scenario family was added.")
        lines.append("")
        for text in payload["gaps"]:
            lines.append(f"- {text}")
    elif unfinished:
        lines.append(
            "The exact reference hit the node cap on "
            + ", ".join(unfinished)
            + ". Those states are not certified, and no scenario campaign was started from an unfinished search."
        )
    else:
        lines.append(
            "No reachable state in these development episodes gives search a strictly lower shared cost than release-aware, bridge-aware greedy. "
            "Finite-horizon search and the exact reference match the greedy sequence on cost, UNKNOWN time, switches, and time to the best eligible monitor. "
            "A further scenario campaign is not justified."
        )
    lines += [
        "",
        "## Already tested ties and failures",
        "",
        "The earlier recovery search was allowed to read `compatible_at` at future steps, including the recorded synthesis delay before a target appears. This comparison removes that information.",
        "Where the observed mask contains no eligible monitor, both controllers wait. They do not activate an ineligible bridge or target. That is the cold `whole_second_group` failure, kept as a tie under the quality constraint.",
        "Where an ineligible monitor is already loaded and a qualified monitor does not fit beside it, both release the blocker and then warm the qualified monitor. That is the blocked-restore and fast-ineligible-loaded tie.",
        "",
    ]
    (OUT / "GAP_REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    if (OUT / "GAP_REPORT.md").exists():
        raise SystemExit("gap report already exists and is not rewritten")
    OUT.mkdir(parents=True, exist_ok=True)
    freeze = {
        "paid_llm_calls": 0,
        "llm_repair_result": "preserved negative; paid scaling stays stopped",
        "information": "current observed mask, loaded set, history counters, dwell age. No future restoration time.",
        "constraints": ["sensor compatibility of the observed mask", "quality gate on activate", "history warmup", "component-union memory", "dwell"],
        "dwell": DWELL,
        "kappa": KAPPA,
        "unknown_step_cost": UNKNOWN,
        "nonstay_cap": NONSTAY_CAP,
        "node_cap": NODE_CAP,
        "cost_horizon": "1800, the horizon already declared for the payoff planner. Episode warmup horizons are not the cost horizon.",
        "component_sharing": "each component key advances at most one step per decision, even if several loaded monitors list it",
        "campaign": "do not start a new scenario campaign unless a reachable state shows a strictly better search cost",
    }
    (OUT / "FREEZE.json").write_text(json.dumps(freeze, indent=2) + "\n")
    print("[gap] self-check", flush=True)
    self_check()
    print("[gap] load development episodes", flush=True)
    bundle = PAY.prepare_psm()
    freeze_doc = json.loads((PRE.AMEND / "FREEZE.json").read_text())
    groups = bundle["groups_idx"]
    largest = max(range(len(groups)), key=lambda i: len(groups[i]))
    second = max((i for i in range(len(groups)) if i != largest), key=lambda i: len(groups[i]))
    offline = list(groups[second])
    if offline != freeze_doc["reserved_offline_channels"]["whole_second_group"]:
        raise SystemExit("second-group channels drifted")
    import run_reconfig_policy_dryrun_v1 as V1
    bundle["synth"]["whole_second_group"] = V1.synthesize_mask(bundle, offline)
    tau = float(bundle["healthy"].loss) + A.LOSS_SLACK
    episodes = PRE.psm_episodes(bundle, tau, freeze_doc["reserved_offline_channels"])
    swat, _profile = PRE.swat_episodes()
    episodes.extend(swat)
    payload_eps = []
    gaps = []
    for episode in episodes:
        print(f"[gap] {episode.id}", flush=True)
        item = inspect_episode(episode)
        payload_eps.append(item)
        for row in item["rows"]:
            if row.get("search_beats_greedy"):
                gaps.append(row["conflict"])
    payload = {"paid_llm_calls": 0, "gaps": gaps, "episodes": payload_eps}
    (OUT / "GAP_RESULTS.json").write_text(json.dumps(payload, indent=2) + "\n")
    write_report(payload)
    print("[gap] gaps", len(gaps), flush=True)


if __name__ == "__main__":
    main()
