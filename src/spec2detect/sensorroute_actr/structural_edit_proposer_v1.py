"""ALBI-inspired structural edit loop for deployment-aware STL construction.

The LLM (or a numerical selector) chooses a typed edit. A numerical tool instantiates
legal windows, calibrates thresholds, and checks quality, memory, and history.
The LLM never emits a threshold, a byte count, or a concrete window.

Constraints that are enforced:
  * schema-illegal edits are refused before calibration;
  * an edit that was already expanded is not calibrated again;
  * a poor witness score is feedback only and does not ban an edit family.

No network calls live in this module.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from spec2detect.sensorroute_actr import protocol_v2 as P
from spec2detect.sensorroute_actr import stl_monitor as M
from spec2detect.sensorroute_actr import temporal_layer_exp2 as T

EDIT_TYPES = ("wrap_hist", "wrap_once", "add_branch", "drop_branch", "replace_stage", "set_assignment")
ASSIGNMENTS = ("ar", "mixed")
FORBIDDEN_FIELDS = ("threshold", "thresholds", "bytes", "union", "window", "w", "fa_per_h", "far", "recall")
WINDOW_SET = "allowed_windows"
BUDGET = 72
MAX_API_CALLS = 60
MAX_NO_PROGRESS = 8

SYSTEM_PROMPT = "\n".join([
    "You choose one structural edit of an STL alarm policy. You do not write the full formula.",
    "A numerical tool fills legal windows, calibrates the threshold, and checks quality, co-resident memory, and valid history.",
    "Do not output a threshold, a byte count, a concrete window, or a ranking.",
    "Available stages are the ones named in the user message. P4 is unavailable.",
    "Assignments are \"ar\" or \"mixed\".",
    "Edits: wrap_hist, wrap_once, add_branch, drop_branch, replace_stage, set_assignment.",
    "wrap_hist and wrap_once must set \"window_set\" to \"allowed_windows\". The tool enumerates the frozen window list.",
    "Answer with one JSON object: "
    '{"edit":"<edit>","target_node":"clause_0","window_set":"allowed_windows","assignment":"ar"|"mixed",'
    '"stage":"<STAGE>","replacement":"<STAGE>"}.',
    "Omit stage/replacement/window_set when the edit does not use them.",
    "A missed event or a high false-alarm rate is evidence about that instantiation, not a ban on an edit family.",
    "Do not repeat an edit listed as already explored.",
])


def prompt_hash() -> str:
    return hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()


@dataclass(frozen=True)
class Edit:
    edit: str
    target_node: str = "clause_0"
    assignment: str = "ar"
    stage: str = ""
    replacement: str = ""
    window_set: str = ""

    def key(self) -> str:
        return "|".join([self.edit, self.target_node, self.assignment, self.stage, self.replacement, self.window_set])


@dataclass
class Outcome:
    text: str
    key: str
    clauses: list[dict[str, Any]]
    assignment: str
    window: int | None
    threshold: float
    recall: float
    far: float
    fa_per_h: float
    median_delay: float
    detected: int
    qualified: bool
    union: int
    warmup: int
    cap: int
    excess_components: list[str]
    history_note: str
    events_gained: list[str]
    events_lost: list[str]
    false_alarm_episode_delta: int
    threshold_previous: float | None
    complexity: tuple[int, int, int]

    def rank(self) -> tuple:
        return P.rank_key({
            "fa_per_h": self.fa_per_h,
            "far": self.far,
            "median_delay": self.median_delay,
            "complexity": self.complexity,
            "key": self.key + "|" + self.assignment,
        })


@dataclass
class Round:
    kind: str
    edit: Edit | None = None
    error: str | None = None
    n_new: int = 0
    n_duplicate: int = 0
    outcomes: list[Outcome] = field(default_factory=list)
    usd: float = 0.0


def parse_edit(obj: Any, available: Sequence[str]) -> Edit | str:
    """Return an Edit, or a refusal string. Refusals are not family bans."""
    if not isinstance(obj, dict):
        return "edit must be a JSON object"
    extra = [k for k in FORBIDDEN_FIELDS if k in obj]
    if extra:
        return f"edit must not set {extra}; the tool owns thresholds, bytes, and concrete windows"
    edit = obj.get("edit")
    if edit not in EDIT_TYPES:
        return f"unknown edit {edit!r}; legal edits: {list(EDIT_TYPES)}"
    assignment = obj.get("assignment", "ar")
    if assignment not in ASSIGNMENTS:
        return f"assignment must be one of {list(ASSIGNMENTS)}"
    target = str(obj.get("target_node") or "clause_0")
    if not target.startswith("clause_"):
        return "target_node must be clause_<index>"
    stage = str(obj.get("stage") or "")
    replacement = str(obj.get("replacement") or "")
    for name in (stage, replacement):
        if name and name not in available:
            return f"stage {name!r} is not available; this edit is refused, not a ban on other stages"
    window_set = str(obj.get("window_set") or "")
    if edit in ("wrap_hist", "wrap_once"):
        if window_set != WINDOW_SET:
            return f'{edit} must set "window_set" to "{WINDOW_SET}"'
    elif window_set not in ("",):
        return "only wrap_hist and wrap_once take window_set"
    if edit == "add_branch" and not stage:
        return "add_branch needs stage"
    if edit == "drop_branch" and not stage:
        return "drop_branch needs stage"
    if edit == "replace_stage" and (not stage or not replacement):
        return "replace_stage needs stage and replacement"
    if edit == "replace_stage" and stage == replacement:
        return "replace_stage needs a different stage"
    return Edit(edit, target, assignment, stage, replacement, window_set)


def _clause(clauses: Sequence[dict], target: str) -> tuple[int, dict] | str:
    if not target.startswith("clause_"):
        return "bad target"
    try:
        idx = int(target.split("_", 1)[1])
    except ValueError:
        return "bad target"
    if idx < 0 or idx >= len(clauses):
        return f"target {target} is outside this policy"
    return idx, clauses[idx]


def _depth(f: dict) -> int:
    op = f["op"]
    if op == "stage":
        return 1
    if op in ("and", "or"):
        return 1 + max(_depth(a) for a in f["args"])
    return 1 + _depth(f["arg"])


def legal_menu(clauses: Sequence[dict], assignment: str, available: Sequence[str]) -> list[Edit]:
    """Structurally legal edits under the current grammar. Order is frozen, not score-based."""
    menu: list[Edit] = []
    stages = [s for s in available if s != "P4"]
    for idx, clause in enumerate(clauses):
        target = f"clause_{idx}"
        if _depth(clause) < M.MAX_DEPTH:
            for edit in ("wrap_hist", "wrap_once"):
                menu.append(Edit(edit, target, assignment, window_set=WINDOW_SET))
        if clause.get("op") == "or":
            present = [a.get("name") for a in clause.get("args", []) if a.get("op") == "stage"]
            for stage in stages:
                if stage not in present and len(clause["args"]) < M.MAX_ARGS:
                    menu.append(Edit("add_branch", target, assignment, stage=stage))
            if len(clause.get("args", [])) > 2:
                for stage in present:
                    menu.append(Edit("drop_branch", target, assignment, stage=stage))
        if clause.get("op") == "stage":
            for repl in stages:
                if repl != clause["name"]:
                    menu.append(Edit("replace_stage", target, assignment, stage=clause["name"], replacement=repl))
        # one-level stage replace inside an or
        if clause.get("op") == "or":
            for arg in clause.get("args", []):
                if arg.get("op") != "stage":
                    continue
                for repl in stages:
                    if repl != arg["name"] and repl not in [a.get("name") for a in clause["args"]]:
                        menu.append(Edit("replace_stage", target, assignment, stage=arg["name"], replacement=repl))
    other = "mixed" if assignment == "ar" else "ar"
    menu.append(Edit("set_assignment", "clause_0", other))
    # unique, frozen lexicographic order
    uniq = {e.key(): e for e in menu}
    return [uniq[k] for k in sorted(uniq)]


def instantiate(clauses: Sequence[dict], edit: Edit, windows: Sequence[int] = T.WINDOWS) -> list[tuple[list[dict], int | None]] | str:
    """Expand one edit into concrete clause lists. Windows come from the tool, not the edit."""
    got = _clause(clauses, edit.target_node)
    if isinstance(got, str):
        return got
    idx, node = got
    out: list[tuple[list[dict], int | None]] = []

    def replace(new_node: dict, window: int | None) -> None:
        nxt = [dict(c) for c in clauses]
        nxt[idx] = new_node
        out.append((nxt, window))

    if edit.edit == "set_assignment":
        out.append(([dict(c) for c in clauses], None))
        return out
    if edit.edit in ("wrap_hist", "wrap_once"):
        op = "hist" if edit.edit == "wrap_hist" else "once"
        for w in windows:
            if int(w) > M.MAX_WINDOW:
                continue
            replace({"op": op, "w": int(w), "arg": json.loads(json.dumps(node))}, int(w))
        return out or "no legal window"
    if edit.edit == "add_branch":
        if node.get("op") != "or":
            return "add_branch applies only to an or node"
        args = json.loads(json.dumps(node["args"]))
        args.append({"op": "stage", "name": edit.stage})
        replace({"op": "or", "args": args}, None)
        return out
    if edit.edit == "drop_branch":
        if node.get("op") != "or":
            return "drop_branch applies only to an or node"
        args = [a for a in node["args"] if not (a.get("op") == "stage" and a.get("name") == edit.stage)]
        if len(args) < 2 or len(args) == len(node["args"]):
            return "drop_branch would leave an illegal or"
        replace({"op": "or", "args": args}, None)
        return out
    if edit.edit == "replace_stage":
        blob = json.loads(json.dumps(node))

        def swap(f: dict) -> None:
            if f.get("op") == "stage" and f.get("name") == edit.stage:
                f["name"] = edit.replacement
            for a in f.get("args") or []:
                swap(a)
            if isinstance(f.get("arg"), dict):
                swap(f["arg"])

        swap(blob)
        replace(blob, None)
        return out
    return f"cannot instantiate {edit.edit}"


def summary_feedback(outcomes: Sequence[Outcome], note: str | None = None) -> str:
    if note:
        return note
    if not outcomes:
        return "No new instantiation was calibrated."
    best = min(outcomes, key=lambda o: o.rank())
    return (
        f"Calibrated {len(outcomes)} instantiation(s). Best so far in this edit: {best.text} / {best.assignment}; "
        f"qualified={best.qualified}; FA/h={best.fa_per_h:.3f}; FAR={best.far:.4f}; recall={best.recall:.3f}; "
        f"union={best.union}; warmup={best.warmup}."
    )


def structured_feedback(outcomes: Sequence[Outcome], note: str | None = None) -> str:
    """Deployment failures and witness deltas. A loss is evidence, not a family ban."""
    if note:
        return note
    if not outcomes:
        return "No new instantiation was calibrated."
    lines = ["Structured outcomes (empirical; do not ban the edit family):"]
    for o in outcomes:
        excess = ",".join(o.excess_components) or "none"
        gained = ",".join(o.events_gained) or "none"
        lost = ",".join(o.events_lost) or "none"
        prev = "n/a" if o.threshold_previous is None else f"{o.threshold_previous:.4f}"
        lines.append(
            f"- {o.text} / {o.assignment} window={o.window} qualified={o.qualified} "
            f"FA/h={o.fa_per_h:.3f} FAR={o.far:.4f} recall={o.recall:.3f} "
            f"union={o.union}/{o.cap} excess_components={excess} history={o.history_note} "
            f"events_gained={gained} events_lost={lost} "
            f"threshold {prev} -> {o.threshold:.4f} fa_episode_delta={o.false_alarm_episode_delta}"
        )
    return "\n".join(lines)


class Selector:
    """Numerical selector walks the legal menu in frozen order. LLM selectors call a backend."""

    def __init__(self, name: str, backend=None, feedback: str = "summary"):
        if name not in ("numerical", "llm_summary", "llm_structured"):
            raise ValueError(name)
        self.name = name
        self.backend = backend
        self.feedback = "structured" if name == "llm_structured" else "summary"
        if feedback and name != "numerical":
            self.feedback = feedback

    def choose(self, menu: Sequence[Edit], messages: list[dict[str, str]]) -> tuple[Edit | None, str | None, float]:
        if self.name == "numerical":
            return (menu[0] if menu else None), None, 0.0
        resp = self.backend.generate_proposal(messages, None, max_tokens=800, seed=0)
        usd = float(resp.usage.cost_usd)
        if getattr(resp, "generation_failure", False) or resp.proposal is None:
            return None, (resp.failure_reason or "no JSON object")[:200], usd
        return None, json.dumps(resp.proposal), usd  # caller parses; raw returned via the string sentinel


def _render_feedback(mode: str, outcomes: Sequence[Outcome], note: str | None) -> str:
    if mode == "structured":
        return structured_feedback(outcomes, note)
    return summary_feedback(outcomes, note)


def run_search(
    *,
    selector: Selector,
    tool: Callable[[list[dict], str, int | None], Outcome],
    start_clauses: Sequence[dict],
    start_assignment: str,
    available: Sequence[str],
    budget: int = BUDGET,
    windows: Sequence[int] = T.WINDOWS,
    feedback_mode: str | None = None,
) -> dict[str, Any]:
    """One arm. Every successful tool call consumes one calibration, including each window."""
    mode = feedback_mode or selector.feedback
    explored_edits: set[str] = set()
    explored_formulas: dict[str, Outcome] = {}
    best: Outcome | None = None
    curve: list[dict[str, Any]] = []
    rounds: list[Round] = []
    calibrations = 0
    duplicates = 0
    failures = 0
    api_calls = 0
    no_progress = 0
    usd = 0.0
    incumbent_clauses = [json.loads(json.dumps(c)) for c in start_clauses]
    incumbent_assignment = start_assignment
    last_feedback = "This is the first round."

    while calibrations < budget and api_calls < MAX_API_CALLS and no_progress < MAX_NO_PROGRESS:
        menu = [e for e in legal_menu(incumbent_clauses, incumbent_assignment, available) if e.key() not in explored_edits]
        if not menu:
            rounds.append(Round("menu_exhausted"))
            break
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _user_message(incumbent_clauses, incumbent_assignment, menu, explored_edits, last_feedback, budget - calibrations)},
        ]
        if selector.name == "numerical":
            edit = menu[0]
            call_usd = 0.0
        else:
            api_calls += 1
            edit, err, call_usd = choose_llm(selector, messages, available)
            usd += call_usd
            if err is not None or edit is None:
                failures += 1
                no_progress += 1
                last_feedback = err or "empty edit"
                kind = "api_failure" if err and err.startswith("request failed") else "refused"
                rounds.append(Round(kind, error=last_feedback, usd=call_usd))
                continue
            if edit.key() in explored_edits:
                duplicates += 1
                no_progress += 1
                last_feedback = (
                    f"Edit {edit.key()} was already explored. Choose a different edit. "
                    "This is not a ban on the edit type."
                )
                rounds.append(Round("duplicate_edit", edit=edit, n_duplicate=1, usd=call_usd))
                continue
            if edit.key() not in {e.key() for e in menu}:
                no_progress += 1
                last_feedback = f"Edit {edit.key()} is not on the legal menu."
                rounds.append(Round("refused", edit=edit, error=last_feedback, usd=call_usd))
                continue
        if edit.key() in explored_edits:
            duplicates += 1
            no_progress += 1
            last_feedback = f"Edit {edit.key()} was already explored. Choose a different edit. This is not a ban on the edit type."
            rounds.append(Round("duplicate_edit", edit=edit, n_duplicate=1, usd=call_usd if selector.name != "numerical" else 0.0))
            continue
        inst = instantiate(incumbent_clauses if selector.name != "numerical" else incumbent_clauses, edit, windows)
        # Numerical and LLM both edit the incumbent, so the menu stays shared.
        if isinstance(inst, str):
            # Structurally illegal given the incumbent: refuse this request only.
            no_progress += 1
            last_feedback = inst
            rounds.append(Round("refused", edit=edit, error=inst))
            explored_edits.add(edit.key())
            continue
        explored_edits.add(edit.key())
        fresh: list[Outcome] = []
        dup = 0
        for clauses, window in inst:
            if calibrations >= budget:
                break
            text = M.policy_text(clauses)
            key = M.policy_key(clauses) + "|" + edit.assignment
            if key in explored_formulas:
                dup += 1
                duplicates += 1
                continue
            try:
                for c in clauses:
                    M.validate(c, available, windows, True)
            except (ValueError, TypeError, KeyError) as exc:
                last_feedback = f"grammar refusal for one instantiation: {exc}"
                continue
            outcome = tool(clauses, edit.assignment, window)
            if abs(outcome.threshold - tool.last_threshold) > 1e-12:  # type: ignore[attr-defined]
                raise RuntimeError("threshold on the outcome is not the tool threshold")
            outcome.clauses = clauses
            calibrations += 1
            explored_formulas[key] = outcome
            fresh.append(outcome)
            if outcome.qualified and (best is None or outcome.rank() < best.rank()):
                best = outcome
                incumbent_clauses = clauses
                incumbent_assignment = edit.assignment
            curve.append({
                "evaluations": calibrations,
                "best_fa_per_h": None if best is None else best.fa_per_h,
                "best_text": None if best is None else best.text,
            })
        no_progress = 0 if fresh else no_progress + 1
        last_feedback = _render_feedback(mode, fresh, None if fresh else "Every instantiation of that edit was a duplicate or grammar refusal.")
        rounds.append(Round("expanded", edit=edit, n_new=len(fresh), n_duplicate=dup, outcomes=fresh))

    qualified = [o for o in explored_formulas.values() if o.qualified]
    first = next((c["evaluations"] for c in curve if c["best_text"]), None)
    return {
        "arm": selector.name,
        "feedback": mode,
        "budget": budget,
        "calibrations": calibrations,
        "duplicates": duplicates,
        "failures": failures,
        "api_calls": api_calls,
        "usd": usd,
        "discovered": best is not None,
        "evaluations_to_first_qualified": first,
        "best_text": None if best is None else best.text,
        "best_assignment": None if best is None else best.assignment,
        "best_fa_per_h": None if best is None else best.fa_per_h,
        "best_threshold": None if best is None else best.threshold,
        "best_rank": None if best is None else list(best.rank()),
        "curve": curve,
        "n_rounds": len(rounds),
        "explored_edits": sorted(explored_edits),
        "hard_family_bans": [],  # never populated; witness losses are not bans
        "prompt_hash": prompt_hash(),
    }


def _user_message(clauses, assignment: str, menu: Sequence[Edit], explored: set[str], feedback: str, remaining: int) -> str:
    menu_lines = "\n".join(f"- {e.key()}" for e in menu[:40])
    explored_lines = "\n".join(f"- {k}" for k in sorted(explored)[-20:]) or "- (none)"
    return "\n".join([
        f"Current policy: {M.policy_text(clauses)} / {assignment}",
        f"Remaining calibration budget: {remaining}.",
        "Legal edits not yet explored:",
        menu_lines,
        "Already explored edits:",
        explored_lines,
        feedback,
        "Choose one edit from the legal list.",
    ])


class RecordingTool:
    """Test double. Thresholds are owned here and must come back unchanged on the outcome."""

    def __init__(self, table: dict[str, dict[str, Any]], cap: int = 8967):
        self.table = table
        self.cap = cap
        self.calls: list[str] = []
        self.last_threshold = 0.0
        self.previous: float | None = None

    def __call__(self, clauses: list[dict], assignment: str, window: int | None) -> Outcome:
        text = M.policy_text(clauses)
        self.calls.append(text + "|" + assignment)
        spec = self.table.get(text + "|" + assignment) or self.table.get(text) or {}
        threshold = float(spec.get("threshold", 1.0))
        self.last_threshold = threshold
        union = int(spec.get("union", 7000))
        excess = list(spec.get("excess_components") or ([] if union <= self.cap else ["private_component"]))
        outcome = Outcome(
            text=text,
            key=M.policy_key(clauses),
            clauses=clauses,
            assignment=assignment,
            window=window,
            threshold=threshold,
            recall=float(spec.get("recall", 0.9)),
            far=float(spec.get("far", 0.02)),
            fa_per_h=float(spec.get("fa_per_h", 40.0)),
            median_delay=float(spec.get("median_delay", 10.0)),
            detected=int(spec.get("detected", 19)),
            qualified=bool(spec.get("qualified", False)),
            union=union,
            warmup=int(spec.get("warmup", 8 if window else 6)),
            cap=self.cap,
            excess_components=excess,
            history_note=str(spec.get("history_note", f"hist/once window {window}; protocol need includes component depth")),
            events_gained=list(spec.get("events_gained") or []),
            events_lost=list(spec.get("events_lost") or []),
            false_alarm_episode_delta=int(spec.get("false_alarm_episode_delta", 0)),
            threshold_previous=self.previous,
            complexity=T.complexity(clauses),
        )
        self.previous = threshold
        return outcome


class ScriptBackend:
    """Fake LLM. Script items are edit dicts, or 'malformed' / 'timeout' / 'http_error'."""

    def __init__(self, script: Sequence[Any]):
        self.script = list(script)
        self.calls = 0
        self.prompts: list[list[dict[str, str]]] = []

    def generate_proposal(self, messages, json_schema=None, max_tokens=800, seed=None, reasoning=None):
        self.calls += 1
        self.prompts.append(messages)
        item = self.script.pop(0) if self.script else "malformed"
        usd = 0.001
        if item == "timeout":
            raise TimeoutError("simulated timeout")
        if item == "http_error":
            raise RuntimeError("simulated http 502")
        if item == "malformed":
            return _Resp(None, "{", usd, True, "malformed JSON")
        if isinstance(item, str):
            return _Resp(None, item, usd, True, item)
        return _Resp(item, json.dumps(item), usd, False, None)


@dataclass
class _Resp:
    proposal: dict | None
    raw_content: str
    usage: Any
    generation_failure: bool
    failure_reason: str | None

    def __init__(self, proposal, raw, usd, failure, reason):
        self.proposal = proposal
        self.raw_content = raw
        self.usage = type("U", (), {"cost_usd": usd, "prompt_tokens": 10, "completion_tokens": 10})()
        self.generation_failure = failure
        self.failure_reason = reason


def choose_llm(selector: Selector, messages, available: Sequence[str]) -> tuple[Edit | None, str | None, float]:
    """Parse a backend response into an edit. Used by run_search via a small adapter."""
    try:
        resp = selector.backend.generate_proposal(messages, None, max_tokens=800, seed=0)
    except Exception as exc:  # noqa: BLE001
        return None, f"request failed: {type(exc).__name__}", 0.0
    usd = float(resp.usage.cost_usd)
    if resp.generation_failure or resp.proposal is None:
        return None, (resp.failure_reason or "no JSON")[:200], usd
    parsed = parse_edit(resp.proposal, available)
    if isinstance(parsed, str):
        return None, parsed, usd
    return parsed, None, usd
