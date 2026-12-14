"""Corrected SWaT local-selection loop.

This keeps the frozen 0.90 local search: start formula, legal menu, ranking,
gates, window expansion, and the structured-feedback arm. It does not switch to
the later bootstrap search. The frozen v2 module is not rewritten.

Corrections applied on this copy:
  * A qualified monitor stays labelled qualified. Warm-up length is not a
    history failure.
  * The user message includes the byte cap, loss ceiling, and legal windows.
  * The backend is called with a JSON schema for the edit object.
  * The saved row keeps the per-edit log.
  * The advertised menu is the full legal menu for the current formula.
  * Summary ranking, when used, prefers a qualified row.
  * An unused window_set on a non-window edit is ignored. The schema used to
    invite that field, and the old parser then refused the whole edit.
  * Nested wraps are kept only when the canonical window is still a legal
    window. A wrap with no legal instantiation is left off the menu.
  * The user message also names the best qualified monitor, so the selector
    can keep editing toward a better rank.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from spec2detect.sensorroute_actr import stl_monitor as M
from spec2detect.sensorroute_actr import structural_edit_proposer_v1 as V1
from spec2detect.sensorroute_actr import structural_edit_proposer_v2 as V2
from spec2detect.sensorroute_actr import temporal_layer_exp2 as T

SYSTEM_PROMPT = V2.SYSTEM_PROMPT
BUDGET = V2.BUDGET
MAX_API_CALLS = V2.MAX_API_CALLS
MAX_NO_PROGRESS = V2.MAX_NO_PROGRESS
WINDOW_EXPANSION = V2.WINDOW_EXPANSION
EDIT_SCHEMA = {
    "name": "structural_edit",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["edit", "target_node", "assignment"],
        "properties": {
            "edit": {"type": "string", "enum": list(V1.EDIT_TYPES)},
            "target_node": {"type": "string"},
            "assignment": {"type": "string", "enum": list(V1.ASSIGNMENTS)},
            "window_set": {"type": "string", "enum": [V1.WINDOW_SET]},
            "stage": {"type": "string"},
            "replacement": {"type": "string"},
        },
    },
}


def prompt_hash() -> str:
    return V2.prompt_hash()


def classify_outcome(outcome: V1.Outcome) -> str:
    if outcome.union > outcome.cap or outcome.excess_components:
        return "deployment"
    if outcome.qualified:
        return "qualified"
    return "quality"


def feedback_text(mode: str, rows: Sequence[dict[str, Any]], note: str | None = None) -> str:
    if note:
        return note
    if not rows:
        return "No new calibration."
    if mode != "structured":
        qualified = [row for row in rows if row.get("qualified")]
        pool = qualified or list(rows)
        best = min(pool, key=lambda row: row["rank"])
        status = "qualified" if qualified else "all_unqualified"
        return (
            f"Summary: {len(rows)} calibration(s). Best in this batch ({status}): {best['text']} / {best['assignment']}; "
            f"class={best['failure_class']}; qualified={best['qualified']}; FA/h={best['fa_per_h']:.3f}; "
            f"FAR={best['far']:.4f}; recall={best['recall']:.3f}; union={best['union']}; warmup={best['warmup']}."
        )
    lines = ["Structured outcomes. These are observations, not a cause and not a family ban."]
    for row in rows:
        lines.append(
            f"- class={row['failure_class']} {row['text']} / {row['assignment']} window={row['window']} "
            f"qualified={row['qualified']} FA/h={row['fa_per_h']:.3f} FAR={row['far']:.4f} recall={row['recall']:.3f} "
            f"union={row['union']}/{row['cap']} excess={','.join(row['excess_components']) or 'none'} "
            f"history={row['history_note']} warmup={row['warmup']} "
            f"events_gained_vs_start={','.join(row['events_gained']) or 'none'} "
            f"events_lost_vs_start={','.join(row['events_lost']) or 'none'} "
            f"threshold={row['threshold']:.6f}"
        )
    return "\n".join(lines)


def _user(
    st: V2.SearchState,
    menu: Sequence[V1.Edit],
    feedback: str,
    remaining: int,
    available: Sequence[str],
    *,
    cap: int,
    loss_ceiling: float,
    windows: Sequence[int],
) -> str:
    current = None
    for row in st.formulas.values():
        if row.get("text") == M.policy_text(st.incumbent_clauses) and row.get("assignment") == st.incumbent_assignment:
            current = row
            break
    lines = [
        f"Available stages: {', '.join(available)}.",
        f"Byte cap: {int(cap)}.",
        f"Loss ceiling: {float(loss_ceiling):.6f}.",
        f"Legal windows: {', '.join(str(int(window)) for window in windows)}.",
        f"Current policy: {M.policy_text(st.incumbent_clauses)} / {st.incumbent_assignment}",
        f"Remaining calibrations: {remaining}.",
    ]
    if current is None:
        lines.append("Current measurements: none yet.")
    else:
        lines.append(
            "Current measurements: "
            f"class={current['failure_class']} qualified={current['qualified']} "
            f"FA/h={current['fa_per_h']:.3f} FAR={current['far']:.4f} recall={current['recall']:.3f} "
            f"union={current['union']}/{current['cap']} warmup={current['warmup']} "
            f"threshold={current['threshold']:.6f}"
        )
    best = None if st.best_key is None else st.formulas[st.best_key]
    if best is None:
        lines.append("Best qualified monitor: none yet.")
    else:
        lines.append(
            "Best qualified monitor: "
            f"{best['text']} / {best['assignment']} FA/h={best['fa_per_h']:.3f} "
            f"FAR={best['far']:.4f} recall={best['recall']:.3f} "
            f"union={best['union']}/{best['cap']} warmup={best['warmup']}"
        )
    lines.append("For wrap_hist and wrap_once, set window_set to allowed_windows. For every other edit, omit window_set.")
    lines.append("Legal edits that still have an uncalibrated instantiation on this base formula:")
    lines.extend(f"- {edit.key()}" for edit in menu)
    lines.append(feedback)
    lines.append("Choose one legal edit.")
    return "\n".join(lines)


def normalize_proposal(obj: Any) -> Any:
    """Drop fields the chosen edit does not use. Do not invent a missing edit."""
    if not isinstance(obj, dict):
        return obj
    cleaned = dict(obj)
    if cleaned.get("edit") not in ("wrap_hist", "wrap_once"):
        cleaned.pop("window_set", None)
    for key in ("stage", "replacement", "window_set"):
        if cleaned.get(key) in ("", None):
            cleaned.pop(key, None)
    return cleaned


def legal_canon(clauses: Sequence[dict], available: Sequence[str], windows: Sequence[int]) -> list[dict] | str:
    try:
        built = [M.validate(clause, available, windows, True) for clause in clauses]
        return [M.validate(clause, available, T.WINDOWS, True) for clause in built]
    except (ValueError, TypeError, KeyError) as exc:
        return f"grammar: {exc}"


def pending_legal(base: Sequence[dict], edit: V1.Edit, windows: Sequence[int], explored: set[str], formulas: dict, available: Sequence[str]) -> list[tuple[list[dict], int | None, str]]:
    kept = []
    for clauses, window, key in V2._pending(base, edit, windows, explored):
        canon = legal_canon(clauses, available, windows)
        if isinstance(canon, str):
            continue
        text_key = M.policy_key(canon) + "|" + edit.assignment
        if text_key in formulas:
            continue
        kept.append((canon, window, key))
    return kept


def _call_backend(backend, messages, available: Sequence[str], seed: int):
    try:
        resp = backend.generate_proposal(messages, EDIT_SCHEMA, max_tokens=getattr(backend, "max_tokens", 800), seed=seed)
    except Exception as exc:  # noqa: BLE001
        from spec2detect.sensorroute_actr.llm_runner_v2 import CapExceeded

        if isinstance(exc, CapExceeded):
            raise
        return None, f"request failed: {type(exc).__name__}: {exc}"[:200], 0.0, None
    cost = getattr(getattr(resp, "usage", None), "cost_usd", None)
    usd = None if cost is None else float(cost)
    meta = {
        "provider": getattr(resp, "provider", None),
        "returned_model": getattr(resp, "returned_model_id", None),
        "finish_reason": getattr(resp, "finish_reason", None),
        "reasoning_tokens": getattr(getattr(resp, "usage", None), "reasoning_tokens", None),
        "usd": usd,
    }
    if getattr(resp, "generation_failure", False) or resp.proposal is None:
        return None, (getattr(resp, "failure_reason", None) or "no JSON object")[:200], 0.0 if usd is None else usd, meta
    parsed = V2.parse_edit(normalize_proposal(resp.proposal), available)
    if isinstance(parsed, str):
        return None, parsed, 0.0 if usd is None else usd, meta
    return parsed, None, 0.0 if usd is None else usd, meta


def run_search(
    *,
    arm: str,
    tool,
    start_clauses: Sequence[dict],
    start_assignment: str,
    available: Sequence[str],
    cap: int,
    loss_ceiling: float,
    budget: int = BUDGET,
    windows: Sequence[int] = T.WINDOWS,
    backend=None,
    seed: int = 0,
    state: V2.SearchState | None = None,
) -> dict[str, Any]:
    if arm not in ("numerical", "llm_summary", "llm_structured"):
        raise ValueError(arm)
    mode = "structured" if arm == "llm_structured" else "summary"
    st = state or V2.SearchState(
        incumbent_clauses=[json.loads(json.dumps(clause)) for clause in start_clauses],
        incumbent_assignment=start_assignment,
    )
    last = "This is the first round." if not st.log else "Resumed."
    stop = "menu_exhausted"
    while st.calibrations < budget and st.api_calls < MAX_API_CALLS and st.no_progress < MAX_NO_PROGRESS:
        menu = []
        for edit in V1.legal_menu(st.incumbent_clauses, st.incumbent_assignment, available):
            if pending_legal(st.incumbent_clauses, edit, windows, st.explored, st.formulas, available):
                menu.append(edit)
        if not menu:
            st.log.append({"kind": "menu_exhausted"})
            stop = "menu_exhausted"
            break
        if arm == "numerical":
            edit = menu[0]
            call_usd = 0.0
            err = None
            meta = None
        else:
            st.api_calls += 1
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _user(
                    st, menu, last, budget - st.calibrations, available,
                    cap=cap, loss_ceiling=loss_ceiling, windows=windows,
                )},
            ]
            edit, err, call_usd, meta = _call_backend(backend, messages, available, seed)
            st.usd += call_usd
            if err is not None or edit is None:
                st.failures += 1
                st.no_progress += 1
                last = err or "empty edit"
                st.log.append({"kind": "failure", "error": last, "usd": call_usd, "meta": meta})
                stop = "no_progress"
                continue
            pending = pending_legal(st.incumbent_clauses, edit, windows, st.explored, st.formulas, available)
            if not pending:
                st.duplicates += 1
                st.no_progress += 1
                last = (
                    f"duplicate: {V2.expansion_key(st.incumbent_clauses, edit, None)} is already expanded "
                    "for this base formula. The same edit on a different formula is still allowed. This is not a family ban."
                )
                st.log.append({"kind": "duplicate", "edit": edit.key(), "usd": call_usd, "meta": meta})
                stop = "no_progress"
                continue
            if edit.key() not in {item.key() for item in menu}:
                st.no_progress += 1
                last = f"grammar: {edit.key()} is not legal on this base formula."
                st.log.append({"kind": "refused", "error": last, "usd": call_usd, "meta": meta})
                stop = "no_progress"
                continue
        pending = pending_legal(st.incumbent_clauses, edit, windows, st.explored, st.formulas, available)
        if not pending:
            st.log.append({"kind": "menu_exhausted"})
            stop = "menu_exhausted"
            break
        take = pending[: budget - st.calibrations]
        fresh = []
        for canon, window, key in take:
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
            row = V2._row(outcome, classify_outcome(outcome))
            row["expansion_key"] = key
            st.formulas[text_key] = row
            fresh.append(row)
            if outcome.qualified and (st.best_key is None or outcome.rank() < V2._rank_of(st.formulas[st.best_key])):
                st.best_key = text_key
                st.incumbent_clauses = canon
                st.incumbent_assignment = edit.assignment
            best = None if st.best_key is None else st.formulas[st.best_key]
            st.curve.append({
                "evaluations": st.calibrations,
                "best_fa_per_h": None if best is None else best["fa_per_h"],
                "best_text": None if best is None else best["text"],
            })
        st.no_progress = 0 if fresh else st.no_progress + 1
        last = feedback_text(mode, fresh, None if fresh else "duplicate: those instantiations were already calibrated.")
        st.log.append({
            "kind": "expanded",
            "edit": edit.key(),
            "n_new": len(fresh),
            "truncated": len(take) < len(pending),
            "usd": call_usd,
            "classes": [row["failure_class"] for row in fresh],
            "meta": meta if arm != "numerical" else None,
        })
        stop = "budget" if st.calibrations >= budget else "menu_exhausted"
    else:
        if st.calibrations >= budget:
            stop = "budget"
        elif st.api_calls >= MAX_API_CALLS:
            stop = "api_call_cap"
        elif st.no_progress >= MAX_NO_PROGRESS:
            stop = "no_progress"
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
        "evaluations_to_first_qualified": next((item["evaluations"] for item in st.curve if item["best_text"]), None),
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
        "stop_reason": "completed" if st.calibrations >= budget else stop,
        "log": st.log,
        "state": st,
    }
