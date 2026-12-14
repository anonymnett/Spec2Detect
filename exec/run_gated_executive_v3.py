#!/usr/bin/env python3
"""Contingency preparation of a qualified STL monitor while the primary is healthy.

Both controllers use the same hard quality gate, the same release of a failed
emitter, the same library, and the same memory. Neither is told when a sensor
will drop. The reactive executive only acts on the current mask. The prepared
executive, once the current best monitor is already emitting, loads another
qualified monitor from that same library when residual memory holds it.

The contingency set is the library, not the upcoming outage. Bounded search on
the current mask is recorded at the healthy state: a fallback does not reduce
that cost, so search does not pre-stage it.

No paid calls. Development episodes only. The sealed SWaT block is not read.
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

import run_gated_executive_v1 as GE  # noqa: E402
import run_reconfig_policy_amend_v2 as A  # noqa: E402
import run_reconfig_policy_dryrun_v1 as V1  # noqa: E402
import run_reconfig_recovery_preflight_v1 as PRE  # noqa: E402
import run_reconfig_search_gap_v1 as GAP  # noqa: E402
from spec2detect.sensorroute_actr import recovery_model_v1 as REC  # noqa: E402

OUT = ROOT / "results" / "gated_executive_v3"
HORIZON = 1800
DROP = 120
SWAT_LOOSE = 17878
FROZEN = set(GE.FROZEN) | {
    GE.OUT,
    ROOT / "results" / "gated_executive_v2",
}


def reconcile(state, episode, mask):
    """Drop monitors the current mask no longer supports. Shared keys stay."""
    loaded, active, run, age, dwell_age = GAP.unpack(state)
    for name in list(loaded):
        if name not in mask:
            loaded.discard(name)
            if active == name:
                active = None
                dwell_age = 0
    keep = GAP.covered(loaded, episode.detectors)
    run = {key: value for key, value in run.items() if key in keep}
    age = {name: value for name, value in age.items() if name in loaded}
    return GAP.pack(loaded, active, run, age, dwell_age)


def deepest_spare(state, episode, mask) -> str | None:
    """Longest-warmup qualified monitor that fits beside what is already loaded."""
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
    """Reactive gated action, then a residual-memory prepare while it stays."""
    action = GE.choose_gated(state, episode, mask, dwell)
    if action[0] != "stay":
        return action
    spare = deepest_spare(state, episode, mask)
    if spare is None:
        return action
    prepare = ("prepare", spare)
    if prepare not in GAP.legal(state, episode, mask, dwell):
        return action
    return prepare


def rollout(episode, choose, drop: int) -> dict:
    dwell = GAP.dwell_of(episode.dataset)
    state = GAP.initial_state(episode, dwell)
    cost = 0.0
    unknown = unknown_after = degraded = switches = eligible_steps = 0
    prefix: list[str] = []
    final_mask = episode.compatible_at(HORIZON - 1)
    target = GAP.best_name(episode, final_mask)
    time_to_best = None
    for t in range(HORIZON):
        mask = episode.compatible_at(t)
        state = reconcile(state, episode, mask)
        action = choose(state, episode, mask, dwell)
        moved = GAP.apply(state, action, episode, mask, dwell)
        if moved is None:
            action = ("stay",)
            moved = GAP.apply(state, action, episode, mask, dwell)
        state, d_sw = moved
        switches += int(d_sw)
        kind = GE.emission(state, episode, mask)
        if kind == "eligible":
            eligible_steps += 1
            cost += float(episode.detectors[state[1]].loss)
        else:
            cost += GE.UNKNOWN_COST
            if kind == "degraded":
                degraded += 1
            else:
                unknown += 1
                if t >= drop:
                    unknown_after += 1
        cost += GE.SWITCH_COST * int(d_sw)
        if time_to_best is None and target is not None and kind == "eligible" and state[1] == target:
            time_to_best = t + 1
        if len(prefix) < 12:
            prefix.append(action[0] if action[0] == "stay" else f"{action[0]}({action[1]})")
    return {
        "cost": round(cost, 3),
        "unknown": unknown,
        "unknown_after_drop": unknown_after,
        "degraded": degraded,
        "eligible_steps": eligible_steps,
        "switches": switches,
        "time_to_best": time_to_best,
        "final_active": state[1],
        "prefix": prefix,
    }


def phase_episode(base, drop: int, memory: int | None = None, tag: str = "healthy_then_loss") -> REC.Episode:
    healthy = frozenset(base.detectors)
    outage = frozenset(base.compatible_at(10**6))
    run, age = PRE.warm(base.detectors, ["primary"])
    return REC.Episode(
        id=f"{base.id}:{tag}",
        dataset=base.dataset,
        memory=int(base.memory if memory is None else memory),
        detectors=base.detectors,
        compatible_at=lambda t, healthy=healthy, outage=outage, drop=drop: healthy if t < drop else outage,
        initial_loaded=frozenset({"primary"}),
        initial_active="primary",
        initial_run=run,
        initial_age=age,
        horizon=base.horizon,
        stable=True,
        memory_of=base.memory_of,
        note=f"all library monitors are up for {drop} steps, then the outage mask",
    )


def self_check() -> None:
    primary_c = PRE.Comp(("p",), 80, 2)
    spare_c = PRE.Comp(("s",), 80, 5)
    primary = PRE.Det((primary_c,), 1, True, 0.1, 0.01, 80)
    spare = PRE.Det((spare_c,), 1, True, 0.4, 0.01, 80)
    dets = {"primary": primary, "target": spare}

    def mem(names) -> int:
        return 80 * len(set(names))

    base = REC.Episode(
        id="toy",
        dataset="toy",
        memory=160,
        detectors=dets,
        compatible_at=lambda _t: frozenset({"target"}),
        initial_loaded=frozenset(),
        initial_active=None,
        initial_run={},
        initial_age={},
        horizon=40,
        stable=True,
        memory_of=mem,
    )
    episode = phase_episode(base, drop=15)
    reactive = rollout(episode, GE.choose_gated, 15)
    prepared = rollout(episode, choose_prepared, 15)
    if "prepare(target)" not in prepared["prefix"]:
        raise SystemExit(f"prepared did not stage the spare: {prepared['prefix']}")
    if prepared["unknown_after_drop"] >= reactive["unknown_after_drop"]:
        raise SystemExit(f"preparation did not cut outage UNKNOWN: {prepared} vs {reactive}")
    if prepared["degraded"] != 0 or reactive["degraded"] != 0:
        raise SystemExit("toy emitted a failed monitor")
    if prepared["cost"] >= reactive["cost"]:
        raise SystemExit(f"prepared cost did not improve: {prepared['cost']} vs {reactive['cost']}")


def search_on_healthy(episode) -> dict:
    """Bounded search sees only the healthy mask. It is not given the drop time."""
    dwell = GAP.dwell_of(episode.dataset)
    state = GAP.initial_state(episode, dwell)
    mask = episode.compatible_at(0)
    t0 = time.perf_counter()
    found = GAP.finite_search(episode, state, mask, dwell, HORIZON)
    actions = [step[0] if step[0] == "stay" else f"{step[0]}({step[1]})" for step in found["actions"][:8]]
    return {
        "episode": episode.id,
        "mask": sorted(mask),
        "prepares": [step for step in actions if step.startswith("prepare")],
        "prefix": actions,
        "cost": found["cost"],
        "exact": found.get("exact"),
        "nodes": found.get("nodes"),
        "seconds": round(time.perf_counter() - t0, 3),
    }


def build_episodes(bundle) -> list[REC.Episode]:
    freeze = json.loads((PRE.AMEND / "FREEZE.json").read_text())
    groups = bundle["groups_idx"]
    largest = max(range(len(groups)), key=lambda i: len(groups[i]))
    second = max((i for i in range(len(groups)) if i != largest), key=lambda i: len(groups[i]))
    offline = list(groups[second])
    if offline != freeze["reserved_offline_channels"]["whole_second_group"]:
        raise SystemExit("second-group channels drifted")
    bundle["synth"]["whole_second_group"] = V1.synthesize_mask(bundle, offline)
    tau = float(bundle["healthy"].loss) + A.LOSS_SLACK
    cold = [ep for ep in PRE.psm_episodes(bundle, tau, freeze["reserved_offline_channels"]) if ep.id.endswith(":cold")]
    episodes = [phase_episode(ep, DROP) for ep in cold]
    swat, _profile = PRE.swat_episodes()
    p4 = next(ep for ep in swat if ep.id.endswith(":cold"))
    episodes.append(phase_episode(p4, DROP))
    episodes.append(phase_episode(p4, DROP, memory=SWAT_LOOSE, tag="healthy_then_loss_loose"))
    return episodes


def write_report(rows: list[dict], searches: list[dict]) -> None:
    lines = [
        "# Contingency preparation while the primary is healthy",
        "",
        "Both controllers release a monitor that fails the quality gate and refuse to activate one. "
        "They see the mask at the current step only. "
        f"For the first {DROP} steps every library monitor is up. Then the outage mask replaces it. "
        "The drop time is not an input.",
        "",
        "Reactive is the gated executive: it serves the best qualified monitor in the current mask. "
        "Prepared does that, and when that action is stay it loads the longest-warmup other qualified monitor that still fits. "
        "The spare comes from the library. It is not chosen from the outage that has not happened yet.",
        "",
        "Bounded search is run once on the healthy mask. Its cost does not improve if a spare is loaded, "
        "because the spare is not the best monitor while every sensor is up. The search therefore does not pre-stage it.",
        "",
        "| Episode | Controller | Cost | UNKNOWN after drop | UNKNOWN | Degraded | Eligible steps | Time to best |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['episode']}` | `{row['controller']}` | {row['cost']:.3f} | {row['unknown_after_drop']} | "
            f"{row['unknown']} | {row['degraded']} | {row['eligible_steps']} | {row['time_to_best']} |"
        )
    lines += ["", "## Where preparation changes the outage", ""]
    by_episode: dict[str, dict] = {}
    for row in rows:
        by_episode.setdefault(row["episode"], {})[row["controller"]] = row
    wins = ties = 0
    for episode, pair in by_episode.items():
        prepared, reactive = pair["prepared"], pair["reactive"]
        gap = reactive["unknown_after_drop"] - prepared["unknown_after_drop"]
        if gap > 0 and prepared["cost"] < reactive["cost"] and prepared["degraded"] <= reactive["degraded"]:
            wins += 1
            lines.append(
                f"- `{episode}`: outage UNKNOWN {reactive['unknown_after_drop']} to {prepared['unknown_after_drop']}, "
                f"cost {reactive['cost']:.3f} to {prepared['cost']:.3f}."
            )
        elif gap == 0 and abs(prepared["cost"] - reactive["cost"]) < 1e-6:
            ties += 1
            lines.append(f"- `{episode}`: tie. Residual memory does not hold another qualified monitor, or none is eligible.")
        else:
            lines.append(
                f"- `{episode}`: prepared cost {prepared['cost']:.3f}, reactive cost {reactive['cost']:.3f}, "
                f"outage UNKNOWN {prepared['unknown_after_drop']} vs {reactive['unknown_after_drop']}."
            )
    lines += ["", "## Search on the healthy mask", ""]
    for row in searches:
        lines.append(
            f"- `{row['episode']}`: prefix `{row['prefix']}`, prepares `{row['prepares']}`, "
            f"nodes {row['nodes']}, exact {row['exact']}, {row['seconds']} s."
        )
    lines += [
        "",
        f"Preparation strictly cuts outage UNKNOWN and cost on {wins} episodes. It ties on {ties}. "
        "These are development schedules. They are not a sealed test.",
        "",
    ]
    (OUT / "PREP_REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    if OUT.resolve() in {path.resolve() for path in FROZEN}:
        raise SystemExit("refusing to write over a frozen result directory")
    OUT.mkdir(parents=True, exist_ok=True)
    self_check()
    (OUT / "FREEZE.json").write_text(json.dumps({
        "paid_llm_calls": 0,
        "drop_step": DROP,
        "horizon": HORIZON,
        "rule": "after the gated action returns stay, prepare the longest-warmup other eligible monitor that fits",
        "information": "current mask only. The drop time is not given to either controller or to search.",
        "sealed_swat": "not read",
    }, indent=2) + "\n")
    print("[v3] self-check passed, loading libraries", flush=True)
    import run_reconfig_payoff_v1 as PAY
    episodes = build_episodes(PAY.prepare_psm())
    rows = []
    for episode in episodes:
        for name, choose in (("reactive", GE.choose_gated), ("prepared", choose_prepared)):
            print(f"[v3] {episode.id} {name}", flush=True)
            scored = rollout(episode, choose, DROP)
            scored.update({"episode": episode.id, "dataset": episode.dataset, "controller": name})
            rows.append(scored)
    searches = []
    for episode in episodes:
        if episode.dataset == "SWaT" and episode.memory == SWAT_LOOSE:
            print(f"[v3] search {episode.id}", flush=True)
            searches.append(search_on_healthy(episode))
        if episode.dataset == "PSM" and "loose" in episode.id and "partial_cross" in episode.id:
            print(f"[v3] search {episode.id}", flush=True)
            searches.append(search_on_healthy(episode))
    (OUT / "PREP_RESULTS.json").write_text(json.dumps({"rows": rows, "search": searches}) + "\n")
    write_report(rows, searches)
    print("[v3] report written", flush=True)


if __name__ == "__main__":
    main()
