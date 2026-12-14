"""Structural edit loop v2.

Changes from v1, frozen before any paid call:
  * An expanded-edit key includes the base formula, assignment, target, edit, and window.
    The same edit on a different formula is not a duplicate.
  * Unknown JSON fields are refused. Thresholds, concrete windows, and byte counts are refused.
  * LLM output is not repaired.
  * If fewer calibrations remain than legal windows, windows are taken in ascending order
    until the budget is exhausted. Untried windows stay available.
  * Feedback names the failure class: grammar, deployment, quality, history, or duplicate.
    Witness and threshold changes are observations, not causal claims.

Design notes, with attribution:
  * AutoToS (IBM; https://github.com/IBM/AutoToS) tests a candidate outside the generator and
    returns the failure for another attempt. This loop keeps that split. It does not use their
    PDDL domains or prompts.
  * Property-Guided LLM Program Synthesis (arXiv:2605.16142) returns a concrete failed check
    rather than only an aggregate score. The checks here are empirical grammar, deployment,
    quality, and history checks, not that paper's formal properties.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Sequence

from spec2detect.sensorroute_actr import stl_monitor as M
from spec2detect.sensorroute_actr import structural_edit_proposer_v1 as V1
from spec2detect.sensorroute_actr import temporal_layer_exp2 as T

ALLOWED_FIELDS = {"edit", "target_node", "window_set", "assignment", "stage", "replacement"}
BUDGET = 72
MAX_API_CALLS = 60
MAX_NO_PROGRESS = 8
# Frozen: leftover windows stay pending; they are not dropped and not marked duplicate.
WINDOW_EXPANSION = "ascending_prefix_remainder_pending"

SYSTEM_PROMPT = "\n".join([
    "You select one structural edit of the current STL alarm policy. You do not write the full formula.",
    "A numerical tool enumerates legal windows, calibrates thresholds, and checks grammar, quality, co-resident memory, and valid history.",
    "Do not output a threshold, a byte count, a concrete window, or a rank.",
    "Ranking among qualified candidates, lower is better: false-alarm episodes per normal hour, then labelled-normal false-alarm rate, then median detection delay, then complexity, then the formula key.",
    "A candidate is qualified only if its labelled-normal false-alarm rate is at most 0.05, its development loss is within the stated ceiling, and its component union with the primary fits the stated byte cap.",
    "Each legal window costs one calibration. If the remaining budget is smaller than the number of legal windows, only a prefix of that list is evaluated and the rest stay available.",
    "Available stages and the cap are in the user message. Do not use any other stage.",
    "Assignments are \"ar\" or \"mixed\".",
    "Edits: wrap_hist, wrap_once, add_branch, drop_branch, replace_stage, set_assignment.",
    "wrap_hist and wrap_once must set \"window_set\" to \"allowed_windows\".",
    "Answer with one JSON object and no extra fields. Generic example, not a preferred formula: "
    '{"edit":"wrap_hist","target_node":"clause_0","window_set":"allowed_windows","assignment":"ar"}.',
    "add_branch uses \"stage\". replace_stage uses \"stage\" and \"replacement\". drop_branch uses \"stage\".",
    "A missed event, a memory excess, or a long history is evidence about that instantiation. It does not ban an edit family.",
    "Do not repeat an expanded edit of the same base formula.",
])


def prompt_hash() -> str:
    return hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()


def parse_edit(obj: Any, available: Sequence[str]) -> V1.Edit | str:
    if not isinstance(obj, dict):
        return "grammar: edit must be a JSON object"
    unknown = sorted(set(obj) - ALLOWED_FIELDS)
    if unknown:
        return f"grammar: unknown fields {unknown}"
    return V1.parse_edit(obj, available)


def expansion_key(base_clauses: Sequence[dict], edit: V1.Edit, window: int | None) -> str:
    window_s = "na" if window is None else str(int(window))
    return M.policy_key(list(base_clauses)) + "||" + edit.key() + "||" + window_s


def classify_outcome(outcome: V1.Outcome) -> str:
    if outcome.union > outcome.cap or outcome.excess_components:
        return "deployment"
    if not outcome.qualified:
        return "quality"
    if outcome.warmup > 1:
        return "history"
    return "quality"


def feedback_text(mode: str, rows: Sequence[dict[str, Any]], note: str | None = None) -> str:
    if note:
        return note
    if not rows:
        return "No new calibration."
    if mode != "structured":
        best = min(rows, key=lambda r: r["rank"])
        return (
            f"Summary: {len(rows)} calibration(s). Best in this batch: {best['text']} / {best['assignment']}; "
            f"class={best['failure_class']}; qualified={best['qualified']}; FA/h={best['fa_per_h']:.3f}; "
            f"FAR={best['far']:.4f}; recall={best['recall']:.3f}; union={best['union']}; warmup={best['warmup']}."
        )
    lines = ["Structured outcomes. These are observations, not a cause and not a family ban."]
    for r in rows:
        lines.append(
            f"- class={r['failure_class']} {r['text']} / {r['assignment']} window={r['window']} "
            f"qualified={r['qualified']} FA/h={r['fa_per_h']:.3f} FAR={r['far']:.4f} recall={r['recall']:.3f} "
            f"union={r['union']}/{r['cap']} excess={','.join(r['excess_components']) or 'none'} "
            f"history={r['history_note']} "
            f"events_gained_vs_start={','.join(r['events_gained']) or 'none'} "
            f"events_lost_vs_start={','.join(r['events_lost']) or 'none'} "
            f"threshold={r['threshold']:.6f}"
        )
    return "\n".join(lines)


@dataclass
class SearchState:
    incumbent_clauses: list[dict]
    incumbent_assignment: str
    explored: set[str] = field(default_factory=set)
    formulas: dict[str, dict] = field(default_factory=dict)
    calibrations: int = 0
    duplicates: int = 0
    failures: int = 0
    api_calls: int = 0
    no_progress: int = 0
    usd: float = 0.0
    best_key: str | None = None
    curve: list[dict] = field(default_factory=list)
    log: list[dict] = field(default_factory=list)


def _pending(base: Sequence[dict], edit: V1.Edit, windows: Sequence[int], explored: set[str]) -> list[tuple[list[dict], int | None, str]]:
    inst = V1.instantiate(base, edit, windows)
    if isinstance(inst, str):
        return []
    out = []
    for clauses, window in inst:
        key = expansion_key(base, edit, window)
        if key in explored:
            continue
        out.append((clauses, window, key))
    return out


def run_search(
    *,
    arm: str,
    tool,
    start_clauses: Sequence[dict],
    start_assignment: str,
    available: Sequence[str],
    budget: int = BUDGET,
    windows: Sequence[int] = T.WINDOWS,
    backend=None,
    seed: int = 0,
    state: SearchState | None = None,
) -> dict[str, Any]:
    """One arm. `tool(clauses, assignment, window) -> Outcome` and sets `tool.last_threshold`."""
    if arm not in ("numerical", "llm_summary", "llm_structured"):
        raise ValueError(arm)
    mode = "structured" if arm == "llm_structured" else "summary"
    st = state or SearchState(
        incumbent_clauses=[json.loads(json.dumps(c)) for c in start_clauses],
        incumbent_assignment=start_assignment,
    )
    last = "This is the first round." if not st.log else "Resumed."
    while st.calibrations < budget and st.api_calls < MAX_API_CALLS and st.no_progress < MAX_NO_PROGRESS:
        menu = []
        for edit in V1.legal_menu(st.incumbent_clauses, st.incumbent_assignment, available):
            if _pending(st.incumbent_clauses, edit, windows, st.explored):
                menu.append(edit)
        if not menu:
            st.log.append({"kind": "menu_exhausted"})
            break
        if arm == "numerical":
            edit = menu[0]
            call_usd = 0.0
            err = None
        else:
            st.api_calls += 1
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _user(st, menu, last, budget - st.calibrations, available)},
            ]
            edit, err, call_usd = _call_backend(backend, messages, available, seed)
            st.usd += call_usd
            if err is not None or edit is None:
                st.failures += 1
                st.no_progress += 1
                last = err or "empty edit"
                st.log.append({"kind": "failure", "error": last, "usd": call_usd})
                continue
            pending = _pending(st.incumbent_clauses, edit, windows, st.explored)
            if not pending:
                st.duplicates += 1
                st.no_progress += 1
                last = (
                    f"duplicate: {expansion_key(st.incumbent_clauses, edit, None)} is already expanded "
                    "for this base formula. The same edit on a different formula is still allowed. This is not a family ban."
                )
                st.log.append({"kind": "duplicate", "edit": edit.key(), "usd": call_usd})
                continue
            if edit.key() not in {e.key() for e in menu}:
                st.no_progress += 1
                last = f"grammar: {edit.key()} is not legal on this base formula."
                st.log.append({"kind": "refused", "error": last, "usd": call_usd})
                continue
        pending = _pending(st.incumbent_clauses, edit, windows, st.explored)
        if not pending:
            st.log.append({"kind": "menu_exhausted"})
            break
        take = pending[: budget - st.calibrations]
        fresh = []
        grammar_notes = []
        for clauses, window, key in take:
            try:
                built = [M.validate(c, available, windows, True) for c in clauses]
                canon = [M.validate(c, available, T.WINDOWS, True) for c in built]
            except (ValueError, TypeError, KeyError) as exc:
                grammar_notes.append(f"grammar: {exc}")
                st.explored.add(key)
                continue
            text_key = M.policy_key(canon) + "|" + edit.assignment
            if text_key in st.formulas:
                st.duplicates += 1
                st.explored.add(key)
                continue
            outcome = tool(canon, edit.assignment, window)
            if abs(float(outcome.threshold) - float(tool.last_threshold)) > 1e-9:
                raise RuntimeError("threshold pairing failed")
            st.calibrations += 1
            st.explored.add(key)
            row = _row(outcome, classify_outcome(outcome))
            row["expansion_key"] = key
            st.formulas[text_key] = row
            fresh.append(row)
            if outcome.qualified and (st.best_key is None or outcome.rank() < _rank_of(st.formulas[st.best_key]) ):
                st.best_key = text_key
                st.incumbent_clauses = canon
                st.incumbent_assignment = edit.assignment
            best = None if st.best_key is None else st.formulas[st.best_key]
            st.curve.append({
                "evaluations": st.calibrations,
                "best_fa_per_h": None if best is None else best["fa_per_h"],
                "best_text": None if best is None else best["text"],
            })
        if grammar_notes and not fresh:
            last = grammar_notes[0]
            st.no_progress += 1
            st.log.append({"kind": "grammar", "error": last})
            continue
        st.no_progress = 0 if fresh else st.no_progress + 1
        last = feedback_text(mode, fresh, None if fresh else "duplicate: those instantiations were already calibrated.")
        st.log.append({
            "kind": "expanded",
            "edit": edit.key(),
            "n_new": len(fresh),
            "truncated": len(take) < len(pending),
            "usd": call_usd,
        })
    best = None if st.best_key is None else st.formulas[st.best_key]
    return {
        "arm": arm,
        "seed": seed,
        "feedback": mode,
        "budget": budget,
        "calibrations": st.calibrations,
        "budget_completed": st.calibrations >= budget,
        "duplicates": st.duplicates,
        "failures": st.failures,
        "api_calls": st.api_calls,
        "usd": st.usd,
        "discovered": best is not None,
        "evaluations_to_first_qualified": next((c["evaluations"] for c in st.curve if c["best_text"]), None),
        "best_text": None if best is None else best["text"],
        "best_assignment": None if best is None else best["assignment"],
        "best_fa_per_h": None if best is None else best["fa_per_h"],
        "best_far": None if best is None else best["far"],
        "best_recall": None if best is None else best["recall"],
        "best_warmup": None if best is None else best["warmup"],
        "best_union": None if best is None else best["union"],
        "best_threshold": None if best is None else best["threshold"],
        "best_rank": None if best is None else best["rank"],
        "curve": st.curve,
        "prompt_hash": prompt_hash(),
        "window_expansion": WINDOW_EXPANSION,
        "hard_family_bans": [],
        "state": st,
    }


def _rank_of(row: dict) -> tuple:
    return tuple(row["rank"])


def _row(outcome: V1.Outcome, failure_class: str) -> dict[str, Any]:
    return {
        "text": outcome.text,
        "assignment": outcome.assignment,
        "window": outcome.window,
        "qualified": outcome.qualified,
        "failure_class": failure_class,
        "fa_per_h": outcome.fa_per_h,
        "far": outcome.far,
        "recall": outcome.recall,
        "union": outcome.union,
        "cap": outcome.cap,
        "warmup": outcome.warmup,
        "excess_components": list(outcome.excess_components),
        "history_note": outcome.history_note,
        "events_gained": list(outcome.events_gained),
        "events_lost": list(outcome.events_lost),
        "threshold": float(outcome.threshold),
        "rank": list(outcome.rank()),
    }


def _user(st: SearchState, menu: Sequence[V1.Edit], feedback: str, remaining: int, available: Sequence[str]) -> str:
    lines = [
        f"Available stages: {', '.join(available)}.",
        "Byte cap and loss ceiling are applied by the tool. You do not compute them.",
        f"Current policy: {M.policy_text(st.incumbent_clauses)} / {st.incumbent_assignment}",
        f"Remaining calibrations: {remaining}.",
        "Legal edits that still have an uncalibrated instantiation on this base formula:",
    ]
    lines.extend(f"- {e.key()}" for e in menu[:40])
    lines.append(feedback)
    lines.append("Choose one legal edit.")
    return "\n".join(lines)


def _call_backend(backend, messages, available: Sequence[str], seed: int):
    try:
        resp = backend.generate_proposal(messages, None, max_tokens=800, seed=seed)
    except Exception as exc:  # noqa: BLE001
        from spec2detect.sensorroute_actr.llm_runner_v2 import CapExceeded

        if isinstance(exc, CapExceeded):
            raise
        return None, f"request failed: {type(exc).__name__}: {exc}"[:200], 0.0
    usd = float(getattr(resp.usage, "cost_usd", 0.0) or 0.0)
    if getattr(resp, "generation_failure", False) or resp.proposal is None:
        return None, (getattr(resp, "failure_reason", None) or "no JSON object")[:200], usd
    parsed = parse_edit(resp.proposal, available)
    if isinstance(parsed, str):
        return None, parsed, usd
    return parsed, None, usd
