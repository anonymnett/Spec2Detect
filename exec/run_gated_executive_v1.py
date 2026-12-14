#!/usr/bin/env python3
"""Quality-gated handoff on the monitors from the meeting pipeline.

The construction boxes stay as they are. This run adds one component on top of
the qualified library: activate is legal only for a monitor that passed the
development quality gate, and a loaded monitor that fails the gate is released
when it blocks a qualified one. A faster qualified monitor may be prepared as a
bridge when it fits beside the target.

Baselines use the same library, memory, dwell, shared-component history, and
current mask. Their activate precondition is the one in the existing executor:
loaded, compatible, inside memory, and warm. A warm monitor that fails the gate
can still be committed, and that minute is degraded.

No paid calls. Episodes are the development cases already built for the recovery
preflight. The sealed SWaT block is not read. The cost horizon is the 1800-step
horizon already declared for the payoff planner. No controller is given a future
restoration time.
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

import run_reconfig_policy_amend_v2 as A  # noqa: E402
import run_reconfig_policy_dryrun_v1 as V1  # noqa: E402
import run_reconfig_recovery_preflight_v1 as PRE  # noqa: E402
import run_reconfig_search_gap_v1 as GAP  # noqa: E402
from spec2detect.sensorroute_actr import recovery_model_v1 as REC  # noqa: E402

OUT = ROOT / "results" / "gated_executive_v1"
HORIZON = 1800
UNKNOWN_COST = 1.0
SWITCH_COST = 1.0
FROZEN = {
    ROOT / "results" / "stl_repair_pilot_v1",
    ROOT / "results" / "stl_repair_preflight_v1",
    ROOT / "results" / "stl_repair_exhaust_v1",
    ROOT / "results" / "reconfig_policy_reserve_v2",
    ROOT / "results" / "reconfig_policy_amend_v2",
    ROOT / "results" / "reconfig_search_gap_v1",
    ROOT / "results" / "reconfig_recovery_preflight_v1",
    ROOT / "results" / "prof_review_icaps_v1",
}

STAY_PRIMARY = """
when and(named_ready(primary), active_is(primary)) do stay
when and(named_ready(primary), prepare_fits(primary)) do activate(primary)
when and(named_visible(primary), prepare_fits(primary)) do prepare(primary)
when true do wait
"""


def actions(state, episode, mask, dwell: int, require_quality: bool) -> list[tuple]:
    """Legal actions. Quality binds only when require_quality is set."""
    loaded, active, run, age, dwell_age = GAP.unpack(state)
    ready = GAP.ready_names(loaded, run, age, episode.detectors, mask)
    out = [("stay",)]
    for name in sorted(mask):
        trial = set(loaded) | {name}
        if episode.memory_of(tuple(sorted(trial))) <= episode.memory:
            out.append(("prepare", name))
        det = episode.detectors[name]
        dwell_ok = active is None or active == name or dwell_age >= dwell
        quality_ok = bool(det.eligible) or not require_quality
        if (
            name in loaded
            and name in ready
            and quality_ok
            and int(det.payload_alone) <= episode.memory
            and dwell_ok
        ):
            out.append(("activate", name))
        if name in loaded:
            out.append(("release", name))
    return out


def transition(state, action, episode, mask, dwell: int, require_quality: bool):
    if action[0] == "wait":
        action = ("stay",)
    if action not in actions(state, episode, mask, dwell, require_quality):
        return None
    loaded, active, run, age, dwell_age = GAP.unpack(state)
    switches = 0
    kind = action[0]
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
        keep = GAP.covered(loaded, episode.detectors)
        run = {key: value for key, value in run.items() if key in keep}
        age = {name: value for name, value in age.items() if name in loaded}
    run, age, dwell_age = GAP.advance(loaded, run, age, episode.detectors, mask, active, dwell_age, dwell)
    return GAP.pack(loaded, active, run, age, dwell_age), switches


def view_of(state, episode, mask) -> dict:
    loaded, active, run, age, _dwell_age = GAP.unpack(state)
    ready = GAP.ready_names(loaded, run, age, episode.detectors, mask)
    return {
        "active": active,
        "active_valid": active in ready,
        "compat": set(mask),
        "ready": ready,
        "loaded": set(loaded),
        "rem": {name: GAP.remaining(name, episode, state, mask) for name in mask},
        "memory": episode.memory,
        "pols": episode.detectors,
        "payload": {name: int(det.payload_alone) for name, det in episode.detectors.items()},
        "eligible": {name for name in mask if episode.detectors[name].eligible},
        "loss": {name: float(det.loss) for name, det in episode.detectors.items()},
        "recent_flaps": 0,
    }


def choose_rules(rules, state, episode, mask, dwell: int) -> tuple:
    """First matching rule whose action the baseline executor accepts."""
    st = view_of(state, episode, mask)
    allowed = set(actions(state, episode, mask, dwell, require_quality=False))
    for cond, act in rules:
        if not A.holds(cond, st):
            continue
        action = ("stay",) if act[0] in ("stay", "wait") else act
        if action in allowed:
            return action
    return ("stay",)


def choose_gated(state, episode, mask, dwell: int) -> tuple:
    """Drop a failed emitter, then bridge and activate the best eligible monitor.

    Dwell separates two qualified monitors. It does not keep a monitor that
    failed the quality gate in the emitter slot. Releasing it is legal on the
    next step, including when the original primary is outside the mask.
    """
    _loaded, active, _run, _age, _dwell_age = GAP.unpack(state)
    if active is not None and active in episode.detectors and not episode.detectors[active].eligible:
        release = ("release", active)
        if release in GAP.legal(state, episode, mask, dwell):
            return release
    action = GAP.greedy_action(state, episode, mask, dwell)
    if action not in GAP.legal(state, episode, mask, dwell):
        return ("stay",)
    return action


def emission(state, episode, mask) -> str:
    loaded, active, run, age, _dwell_age = GAP.unpack(state)
    ready = GAP.ready_names(loaded, run, age, episode.detectors, mask)
    if active is None or active not in ready:
        return "unknown"
    if not episode.detectors[active].eligible:
        return "degraded"
    return "eligible"


def rollout(episode, choose, require_quality: bool, horizon: int = HORIZON) -> dict:
    state = GAP.pack(
        episode.initial_loaded,
        episode.initial_active,
        episode.initial_run,
        episode.initial_age,
        0,
    )
    dwell = GAP.dwell_of(episode.dataset)
    cost = 0.0
    unknown = degraded = switches = eligible_steps = 0
    actions_taken: list[str] = []
    final_mask = episode.compatible_at(horizon - 1)
    target = GAP.best_name(episode, final_mask)
    time_to_best = None
    t0 = time.perf_counter()
    for t in range(horizon):
        mask = episode.compatible_at(t)
        action = choose(state, episode, mask, dwell)
        if require_quality:
            moved = GAP.apply(state, action, episode, mask, dwell)
        else:
            moved = transition(state, action, episode, mask, dwell, False)
        if moved is None:
            action = ("stay",)
            if require_quality:
                moved = GAP.apply(state, action, episode, mask, dwell)
            else:
                moved = transition(state, action, episode, mask, dwell, False)
        state, d_sw = moved
        switches += int(d_sw)
        kind = emission(state, episode, mask)
        if kind == "eligible":
            eligible_steps += 1
            cost += float(episode.detectors[state[1]].loss)
        else:
            cost += UNKNOWN_COST
            if kind == "degraded":
                degraded += 1
            else:
                unknown += 1
        cost += SWITCH_COST * int(d_sw)
        if time_to_best is None and target is not None and kind == "eligible" and state[1] == target:
            time_to_best = t + 1
        if len(actions_taken) < 8:
            actions_taken.append(action[0] if action[0] == "stay" else f"{action[0]}({action[1]})")
    return {
        "cost": round(cost, 3),
        "unknown": unknown,
        "degraded": degraded,
        "eligible_steps": eligible_steps,
        "switches": switches,
        "time_to_best": time_to_best,
        "final_active": state[1],
        "best": target,
        "prefix": actions_taken,
        "seconds": round(time.perf_counter() - t0, 3),
    }


def compile_baselines() -> dict:
    texts = {"stay_primary": STAY_PRIMARY}
    texts.update(V1.POLICIES)
    return {name: A.parse_checked(text) for name, text in texts.items()}


def self_check(rules: dict) -> None:
    """A warm ineligible monitor fills memory. The gate must release it; latch must not."""
    primary_c = PRE.Comp(("p",), 80, 2)
    bridge_c = PRE.Comp(("b",), 80, 1)
    primary = PRE.Det((primary_c,), 1, True, 0.1, 0.01, 80)
    bridge = PRE.Det((bridge_c,), 1, False, 0.9, 0.2, 80)
    dets = {"primary": primary, "bridge": bridge}

    def mem(names) -> int:
        return 80 * len(set(names))

    episode = REC.Episode(
        id="toy_gate",
        dataset="toy",
        memory=80,
        detectors=dets,
        compatible_at=lambda _t: frozenset(dets),
        initial_loaded=frozenset({"bridge"}),
        initial_active="bridge",
        initial_run={bridge_c.key: 1},
        initial_age={"bridge": 1},
        horizon=40,
        stable=True,
        memory_of=mem,
    )
    latched = rollout(
        episode,
        lambda state, ep, mask, dwell: choose_rules(rules["latch"], state, ep, mask, dwell),
        False,
        horizon=40,
    )
    gated = rollout(episode, choose_gated, True, horizon=40)
    if latched["degraded"] < 30:
        raise SystemExit(f"latch did not keep the ineligible monitor: {latched}")
    if gated["degraded"] != 0 or gated["time_to_best"] is None:
        raise SystemExit(f"gated executive did not reach the qualified monitor: {gated}")
    if gated["cost"] >= latched["cost"]:
        raise SystemExit(f"gated cost did not improve on the toy: {gated} vs {latched}")
    if not any(step.startswith("release") for step in gated["prefix"]):
        raise SystemExit(f"gated executive did not release the blocker: {gated['prefix']}")


def load_episodes() -> list:
    import run_reconfig_payoff_v1 as PAY

    bundle = PAY.prepare_psm()
    freeze_doc = json.loads((PRE.AMEND / "FREEZE.json").read_text())
    groups = bundle["groups_idx"]
    largest = max(range(len(groups)), key=lambda i: len(groups[i]))
    second = max((i for i in range(len(groups)) if i != largest), key=lambda i: len(groups[i]))
    offline = list(groups[second])
    if offline != freeze_doc["reserved_offline_channels"]["whole_second_group"]:
        raise SystemExit("second-group channels drifted")
    bundle["synth"]["whole_second_group"] = V1.synthesize_mask(bundle, offline)
    tau = float(bundle["healthy"].loss) + A.LOSS_SLACK
    episodes = PRE.psm_episodes(bundle, tau, freeze_doc["reserved_offline_channels"])
    swat, _profile = PRE.swat_episodes()
    episodes.extend(swat)
    return episodes


def summarize(rows: list[dict]) -> dict:
    by_dataset: dict[str, dict] = {}
    for row in rows:
        bucket = by_dataset.setdefault(row["dataset"], {})
        cell = bucket.setdefault(row["controller"], {"cost": 0.0, "unknown": 0, "degraded": 0, "eligible_steps": 0, "n": 0})
        cell["cost"] += row["cost"]
        cell["unknown"] += row["unknown"]
        cell["degraded"] += row["degraded"]
        cell["eligible_steps"] += row["eligible_steps"]
        cell["n"] += 1
    return by_dataset


def write_report(rows: list[dict], totals: dict) -> None:
    lines = [
        "# Quality-gated handoff on the meeting library",
        "",
        "The construction pipeline is unchanged. Qualified monitors are the action set. "
        "The added component makes the development quality gate a precondition of activate. "
        "An active monitor that fails the gate is released on the next step. "
        "Dwell still separates two qualified monitors, and it does not keep a failed monitor in the emitter slot. "
        "A loaded ineligible monitor that blocks a qualified one is released, "
        "and a faster qualified bridge may be prepared when it fits beside the target.",
        "",
        "The meeting baseline, `stay_primary`, emits only the primary monitor. "
        "`latch`, `bridge_cover`, `wait_for_best`, and `primary_first` are the existing hand policies. "
        "They may commit to a warm monitor that fails the quality gate. That minute is degraded and costs 1, "
        "because the alarm is intercepted and is not available monitoring. "
        "`gated` cannot make that commitment.",
        "",
        "Every controller sees the mask at the current step, the loaded set, the history counters, and the dwell age. "
        "None of them is given a future restoration time. Shared component keys advance once per step. "
        f"The cost is the development loss of the active eligible monitor, or {UNKNOWN_COST:.0f} on an UNKNOWN or degraded step, "
        f"plus {SWITCH_COST:.0f} per switch, summed for {HORIZON} steps. "
        "These episodes are the development cases from the recovery preflight. They are not a sealed test.",
        "",
        "## Per episode",
        "",
        "| Episode | Controller | Cost | UNKNOWN | Degraded | Eligible steps | Switches | Time to best | Final |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['episode']}` | `{row['controller']}` | {row['cost']:.3f} | {row['unknown']} | "
            f"{row['degraded']} | {row['eligible_steps']} | {row['switches']} | {row['time_to_best']} | {row['final_active']} |"
        )
    lines += ["", "## Dataset totals", ""]
    lines.append("| Dataset | Controller | Episodes | Cost | UNKNOWN | Degraded | Eligible steps |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for dataset in ("SWaT", "PSM"):
        cells = totals.get(dataset, {})
        for name in ("stay_primary", "latch", "bridge_cover", "wait_for_best", "primary_first", "gated"):
            cell = cells.get(name)
            if cell is None:
                continue
            lines.append(
                f"| {dataset} | `{name}` | {cell['n']} | {cell['cost']:.3f} | {cell['unknown']} | "
                f"{cell['degraded']} | {cell['eligible_steps']} |"
            )
    lines += ["", "## Reading", ""]
    for dataset in ("SWaT", "PSM"):
        cells = totals.get(dataset, {})
        gated = cells.get("gated")
        if gated is None:
            continue
        others = {name: cell for name, cell in cells.items() if name != "gated"}
        best_other = min(others, key=lambda name: (others[name]["cost"], others[name]["degraded"]))
        if gated["cost"] + 1e-9 < others[best_other]["cost"]:
            lines.append(
                f"On {dataset}, `gated` has the lowest total cost ({gated['cost']:.3f}), "
                f"ahead of `{best_other}` at {others[best_other]['cost']:.3f}. "
                f"Degraded minutes are {gated['degraded']} for `gated` and {others[best_other]['degraded']} for `{best_other}`."
            )
        elif abs(gated["cost"] - others[best_other]["cost"]) <= 1e-6:
            lines.append(
                f"On {dataset}, `gated` ties `{best_other}` at cost {gated['cost']:.3f}."
            )
        else:
            lines.append(
                f"On {dataset}, `{best_other}` has a lower total cost ({others[best_other]['cost']:.3f}) than `gated` ({gated['cost']:.3f})."
            )
    lines.append("")
    lines.append(
        "A tie on an episode whose mask contains no eligible monitor is the gate working: "
        "every controller waits, and none of them emits the ineligible program."
    )
    lines.append("")
    (OUT / "EXECUTIVE_REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    if OUT.resolve() in {path.resolve() for path in FROZEN}:
        raise SystemExit("refusing to write over a frozen result directory")
    OUT.mkdir(parents=True, exist_ok=True)
    rules = compile_baselines()
    self_check(rules)
    freeze = {
        "paid_llm_calls": 0,
        "component": "quality gate is a precondition of activate; an active monitor that fails the gate is released on the next step, dwell notwithstanding; release also frees a loaded ineligible monitor that blocks a qualified one; optional faster eligible bridge",
        "baselines": ["stay_primary", "latch", "bridge_cover", "wait_for_best", "primary_first"],
        "baseline_activate": "loaded, compatible, payload fits, warm, dwell satisfied. Quality is not required.",
        "gated_activate": "the baseline preconditions plus the development quality gate",
        "cost": "eligible development loss, else 1.0 for UNKNOWN or degraded, plus 1 per switch",
        "horizon": HORIZON,
        "information": "current mask, loaded set, history, dwell age. No future restoration time.",
        "episodes": "recovery preflight development episodes for SWaT and PSM",
        "sealed_swat": "not read",
    }
    (OUT / "FREEZE.json").write_text(json.dumps(freeze, indent=2) + "\n")
    print("[gated] self-check passed, loading libraries", flush=True)
    episodes = load_episodes()
    def bind_rules(compiled):
        def choose(state, episode, mask, dwell):
            return choose_rules(compiled, state, episode, mask, dwell)

        return choose

    rows = []
    controllers = [(name, bind_rules(compiled)) for name, compiled in rules.items()]
    controllers.append(("gated", choose_gated))
    for episode in episodes:
        for name, choose in controllers:
            require_quality = name == "gated"
            print(f"[gated] {episode.id} {name}", flush=True)
            scored = rollout(episode, choose, require_quality)
            scored["episode"] = episode.id
            scored["dataset"] = episode.dataset
            scored["controller"] = name
            rows.append(scored)
    totals = summarize(rows)
    payload = {"paid_llm_calls": 0, "rows": rows, "totals": totals}
    (OUT / "EXECUTIVE_RESULTS.json").write_text(json.dumps(payload, indent=2) + "\n")
    write_report(rows, totals)
    print("[gated] report written", flush=True)


if __name__ == "__main__":
    main()
