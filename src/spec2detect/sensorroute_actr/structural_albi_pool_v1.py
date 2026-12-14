"""ALBI loop over a complete retained choice pool.

The earlier local loop offered only the current formula's legal edits. After a
better formula was chosen, unused edits of earlier parents left the menu.
This loop keeps those edits.

Generate: the selector returns one listed edit ID. It does not write a formula,
threshold, byte count, concrete window, or rank.
Test: the host expands legal canonical windows and calibrates.
Constrain: the outcome is recorded and returned. A weak profile does not remove
other edits.
Retain: unused edits of every reached parent stay in the pool.

Windows, thresholds, grammar, quality, memory, and history stay with the host.
A qualified monitor stays labelled qualified. Warm-up length is not a history
failure.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from spec2detect.sensorroute_actr import stl_monitor as M
from spec2detect.sensorroute_actr import structural_edit_corrected_v1 as C
from spec2detect.sensorroute_actr import structural_edit_proposer_v1 as V1
from spec2detect.sensorroute_actr import structural_edit_proposer_v2 as V2
from spec2detect.sensorroute_actr import temporal_layer_exp2 as T

BUDGET = V2.BUDGET
MAX_API_CALLS = V2.MAX_API_CALLS
MAX_NO_PROGRESS = V2.MAX_NO_PROGRESS
WINDOW_EXPANSION = V2.WINDOW_EXPANSION
QUEUE_RULE = "retain_all_parents_selector_picks_one"
ALLOWED_FIELDS = {"edit_id"}
BANNED_PROMPT = ("P1 ∨ P3 ∨ P5", "11.819", "11.820", "8706", "H[0,3](P1 ∨ P5)", "0.9048")

SYSTEM_PROMPT = "\n".join([
    "You choose one edit ID from the remaining pool. You do not write a formula.",
    "A numerical tool expands legal windows, calibrates thresholds, and checks grammar, quality, co-resident memory, and valid history.",
    "Do not output a threshold, a byte count, a concrete window, or a rank.",
    "Return one JSON object and no other fields. Example of the shape only: {\"edit_id\": \"E0\"}.",
    "That example is not a preferred edit.",
    "Operations: wrap_hist requires the parent to hold over a legal window. wrap_once requires the parent to occur within a legal window. add_branch adds a stage. drop_branch removes a stage. replace_stage swaps a stage. set_assignment changes the score family.",
    "Two qualified monitors are kept. The FA/h monitor uses this rank, lower better: false-alarm episodes per normal hour, then labelled-normal false-alarm rate, then median detection delay, then complexity, then the formula key.",
    "The recall monitor is the qualified candidate with the highest recall. Ties use the same FA/h rank.",
    "A recall gain does not drop the FA/h lock. An FA/h gain does not drop the recall lock.",
    "A quality failure is a measurement of that parent, not a ban on wrap_hist, wrap_once, or later parents.",
    "A quality-failed parent can still become qualified after an unused wrap. Wrapping an already-qualified parent can raise FA/h.",
    "The ALBI block is the last trial, the lock movement, and the named next tests. If it names next-test IDs, choose one of those IDs.",
    "Opportunity groups are host observations from the archive.",
    "When a quality-failed parent still has unused wrap_hist and no temporal operator, that wrap is a better next test than wrapping an already-qualified lock.",
    "If wrap_hist of a parent with no temporal operator failed every window, do not choose wrap_once of that parent and do not nest another wrap. Choose unused replace_stage or add_branch of a shallow quality-failed parent.",
    "If wrap_hist of a parent with no temporal operator already produced a qualified lock, do not wrap_once that parent. Choose unused set_assignment, replace_stage, or add_branch of a shallow parent.",
    "If a qualified recall lock still misses labelled events, unused replace_stage and unused set_assignment of shallow parents are better next tests than wrapping that lock again.",
    "If the recall lock already covers every labelled event, unused add_branch of a shallow parent and unused wrap_hist of a quality-failed parent are the next FA/h tests. Do not keep replacing stages of a complete recall lock.",
    "Unused wrap_hist of a quality-failed parent with no temporal operator remains an FA/h test after an assignment change.",
    "A candidate is qualified only if its labelled-normal false-alarm rate is at most 0.05, its development loss is within the stated ceiling, and its component union with the primary fits the stated byte cap.",
    "Each legal window costs one calibration. Untried windows of a chosen edit stay available.",
    "The pool keeps unused edits of earlier parents when the best qualified formula changes.",
    "Each detailed pool line gives the edit ID, parent formula, parent measurements if calibrated, operation, assignment, remaining calibrations, and a deployment profile computed without a quality calibration.",
    "Evaluated lines are observations, not causes, and not a family ban.",
    "Choose an ID from the list. An ID that is not listed is refused.",
])

CHOICE_SCHEMA = {
    "name": "pool_edit_id",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["edit_id"],
        "properties": {"edit_id": {"type": "string"}},
    },
}


def prompt_hash() -> str:
    return hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()


def assert_prompt_sealed() -> None:
    for banned in BANNED_PROMPT:
        if banned in SYSTEM_PROMPT:
            raise RuntimeError(f"prompt contains a measured result: {banned}")
        if banned in RICH_SYSTEM_EXTRA:
            raise RuntimeError(f"rich prompt contains a measured result: {banned}")
        if banned in DIAGNOSTIC_SYSTEM_EXTRA:
            raise RuntimeError(f"diagnostic prompt contains a measured result: {banned}")
        if banned in OPEN_SYSTEM_PROMPT or banned in OPEN_DIAGNOSTIC_EXTRA:
            raise RuntimeError(f"open prompt contains a measured result: {banned}")


def edit_identity(base: Sequence[dict], assignment: str, edit: V1.Edit) -> str:
    return M.policy_key(list(base)) + "||" + assignment + "||" + edit.key()


def stable_id(identity: str, used: set[str]) -> str:
    digest = hashlib.sha256(identity.encode()).hexdigest()
    for width in (8, 10, 12, 16, 24, 32, 64):
        edit_id = "E" + digest[:width]
        if edit_id not in used:
            return edit_id
    raise RuntimeError("edit ID collision")


def parse_choice(obj: Any, ids: Sequence[str]) -> str:
    if not isinstance(obj, dict):
        raise ValueError("grammar: choice must be a JSON object")
    unknown = sorted(set(obj) - ALLOWED_FIELDS)
    if unknown:
        raise ValueError(f"grammar: unknown fields {unknown}")
    edit_id = obj.get("edit_id")
    if not isinstance(edit_id, str) or edit_id not in ids:
        raise ValueError(f"grammar: edit_id {edit_id!r} is not in the pool")
    return edit_id


class Pending:
    def __init__(self, edit_id: str, identity: str, base: list, assignment: str, edit: V1.Edit):
        self.edit_id = edit_id
        self.identity = identity
        self.base = base
        self.assignment = assignment
        self.edit = edit


def parent_measurements(formulas: dict[str, dict], base: Sequence[dict], assignment: str) -> str:
    row = formulas.get(M.policy_key(list(base)) + "|" + assignment)
    if row is None:
        return "parent_measurements=none_yet"
    return (
        f"parent_class={row['failure_class']} parent_qualified={row['qualified']} "
        f"parent_FA/h={row['fa_per_h']:.3f} parent_FAR={row['far']:.4f} "
        f"parent_recall={row['recall']:.3f} parent_union={row['union']}/{row['cap']} "
        f"parent_warmup={row['warmup']}"
    )


def pool_line(
    item: Pending,
    available: Sequence[str],
    windows: Sequence[int],
    explored: set[str],
    formulas: dict[str, dict],
    remaining: int,
    deploy,
    cache: dict,
) -> str:
    pending = C.pending_legal(item.base, item.edit, windows, explored, formulas, available)
    attempted = pending[: max(int(remaining), 0)]
    unions: list[int] = []
    warmups: list[int] = []
    fits = 0
    excess: set[str] = set()
    for canon, _window, _key in attempted:
        if deploy is None:
            continue
        ident = M.policy_key(canon) + "|" + item.edit.assignment
        if ident not in cache:
            cache[ident] = deploy(canon, item.edit.assignment)
        prof = cache[ident]
        unions.append(int(prof["union"]))
        warmups.append(int(prof["warmup"]))
        fits += int(bool(prof["fits"]))
        excess.update(prof.get("excess") or [])
    if deploy is None:
        deployment = "deployment=unavailable"
    elif not unions:
        deployment = "deployment=grammar"
    else:
        deployment = (
            f"union={min(unions)}-{max(unions)} warmup={min(warmups)}-{max(warmups)} "
            f"fit={fits}/{len(unions)} excess={','.join(sorted(excess)) or 'none'}"
        )
    return (
        f"{item.edit_id} parent={M.policy_text(item.base)} / {item.assignment} "
        f"{parent_measurements(formulas, item.base, item.assignment)} "
        f"op={item.edit.edit} target={item.edit.target_node} "
        f"stage={item.edit.stage or '-'} replacement={item.edit.replacement or '-'} "
        f"result_assignment={item.edit.assignment} "
        f"max_calibrations={len(attempted)} {deployment}"
    )


def format_profile(row: dict) -> str:
    gained = ",".join(row.get("events_gained") or []) or "none"
    lost = ",".join(row.get("events_lost") or []) or "none"
    excess = ",".join(row.get("excess_components") or []) or "none"
    delay = row.get("median_delay")
    delay_s = "none" if delay is None else f"{float(delay):.3f}"
    extra = ""
    covered = row.get("covered_events")
    missed = row.get("missed_events")
    if covered is not None or missed is not None:
        extra += f" covered={','.join(covered or []) or 'none'} missed={','.join(missed or []) or 'none'}"
    if row.get("fa_duration_median") is not None:
        extra += (
            f" fa_duration_median={float(row['fa_duration_median']):.1f}"
            f" fa_alarm_samples={int(row.get('fa_alarm_samples') or 0)}"
        )
    if row.get("complementary_primary"):
        extra += f" complementary_vs_primary={','.join(row['complementary_primary'])}"
    if row.get("group_complement"):
        extra += f" group_complement={row['group_complement']}"
    return (
        f"- class={row.get('failure_class')} {row.get('text')} / {row.get('assignment')} "
        f"window={row.get('window')} qualified={row.get('qualified')} "
        f"FA/h={float(row.get('fa_per_h') or 0):.3f} FAR={float(row.get('far') or 0):.4f} "
        f"recall={float(row.get('recall') or 0):.3f} delay={delay_s} "
        f"union={row.get('union')}/{row.get('cap')} warmup={row.get('warmup')} excess={excess} "
        f"events_gained={gained} events_lost={lost} history={row.get('history_note') or 'none'} "
        f"threshold={float(row.get('threshold') or 0):.6f}{extra}"
    )


RICH_SYSTEM_EXTRA = "\n".join([
    "Construction-only event coverage, false-alarm duration, and group complementarity are host measurements on the selection split. They are not held-out assessment.",
    "When the recall lock still misses labelled events, prefer an unused listed edit that can cover a missed event an unused group already detects.",
    "When recall is complete, prefer unused FA/h tests with lower false-alarm duration among quality-failed wrap_hist parents.",
])

DIAGNOSTIC_SYSTEM_EXTRA = "\n".join([
    "DIAGNOSTICS are extra construction-split measurements. They are not held-out assessment and not a second HOST_ORDER.",
    "HOST_ORDER and NEXT_TEST stay host hints. You may leave them if diagnostics name a better listed edit_id.",
    "A remaining edit that names a stage whose unused-group measurements already hit a missed construction event is evidence for trying that listed ID. That is not a prediction of the untested formula.",
    "Untested edit quality, coverage, alarms, union after calibration, and history after calibration are unknown.",
    "Deployment union and warmup ranges on remaining edits are computed without a quality calibration.",
    "When the recall lock already covers every labelled construction event, use measured false-alarm duration and measured union of calibrated parents for FA/h tests.",
    "Still return one listed edit_id. Do not write a formula, threshold, window, or rank.",
])


def rich_system_prompt() -> str:
    return SYSTEM_PROMPT + "\n" + RICH_SYSTEM_EXTRA


def diagnostic_system_prompt() -> str:
    return SYSTEM_PROMPT + "\n" + DIAGNOSTIC_SYSTEM_EXTRA


def diagnostic_prompt_hash() -> str:
    return hashlib.sha256(diagnostic_system_prompt().encode()).hexdigest()


OPEN_SYSTEM_PROMPT = "\n".join([
    "You choose one edit ID from the remaining pool. You do not write a formula.",
    "A numerical tool expands legal windows, calibrates thresholds, and checks grammar, quality, co-resident memory, and valid history.",
    "Do not output a threshold, a byte count, a concrete window, or a rank.",
    "Return one JSON object and no other fields. Example of the shape only: {\"edit_id\": \"E0\"}.",
    "That example is not a preferred edit.",
    "Operations: wrap_hist requires the parent to hold over a legal window. wrap_once requires the parent to occur within a legal window. add_branch adds a stage. drop_branch removes a stage. replace_stage swaps a stage. set_assignment changes the score family.",
    "Two qualified monitors are kept. The FA/h monitor uses this rank, lower better: false-alarm episodes per normal hour, then labelled-normal false-alarm rate, then median detection delay, then complexity, then the formula key.",
    "The recall monitor is the qualified candidate with the highest recall. Ties use the same FA/h rank.",
    "A recall gain does not drop the FA/h lock. An FA/h gain does not drop the recall lock.",
    "A quality failure is a measurement of that parent, not a ban on unused wraps or later parents.",
    "There is no host next-test list and no HOST_ORDER. Do not imitate FIFO queue order.",
    "Use measured lock scores, the archive, and diagnostics if present. Untested edit quality is unknown.",
    "A candidate is qualified only if its labelled-normal false-alarm rate is at most 0.05, its development loss is within the stated ceiling, and its component union with the primary fits the stated byte cap.",
    "Each legal window costs one calibration. Untried windows of a chosen edit stay available.",
    "The pool keeps unused edits of earlier parents when the best qualified formula changes.",
    "Choose an ID from the list. An ID that is not listed is refused.",
])

OPEN_DIAGNOSTIC_EXTRA = "\n".join([
    "DIAGNOSTICS are construction-split measurements. They are not held-out assessment.",
    "A remaining edit that names a stage whose unused-group measurements already hit a missed construction event is evidence for trying that listed ID. That is not a prediction of the untested formula.",
    "Untested edit quality, coverage, alarms, and calibrated union/history are unknown.",
    "Deployment union and warmup ranges on remaining edits are computed without a quality calibration.",
    "When the recall lock already covers every labelled construction event, use measured false-alarm duration and measured union of calibrated parents for FA/h tests.",
    "Still return one listed edit_id.",
])


def open_system_prompt() -> str:
    return OPEN_SYSTEM_PROMPT


def open_diagnostic_system_prompt() -> str:
    return OPEN_SYSTEM_PROMPT + "\n" + OPEN_DIAGNOSTIC_EXTRA


def open_prompt_hash() -> str:
    return hashlib.sha256(OPEN_SYSTEM_PROMPT.encode()).hexdigest()


def open_diagnostic_prompt_hash() -> str:
    return hashlib.sha256(open_diagnostic_system_prompt().encode()).hexdigest()


def host_order_ids(text: str) -> list[str]:
    for line in text.splitlines():
        if line.startswith("HOST_ORDER:"):
            rest = line.split(":", 1)[1].strip()
            return [token.strip() for token in rest.split(",") if token.strip()]
    return []


def _edit_tag(item: Pending) -> str:
    extra = item.edit.replacement or item.edit.stage or item.edit.assignment or "-"
    return f"{item.edit_id}:{item.edit.edit}:{extra}"


def _deploy_span(
    item: Pending,
    available: Sequence[str],
    windows: Sequence[int],
    explored: set[str],
    formulas: dict[str, dict],
    remaining: int,
    deploy,
    cache: dict,
) -> str:
    pending = C.pending_legal(item.base, item.edit, windows, explored, formulas, available)
    attempted = pending[: max(int(remaining), 0)]
    if deploy is None or not attempted:
        return "deploy=unknown"
    unions: list[int] = []
    warmups: list[int] = []
    fits = 0
    for canon, _window, _key in attempted:
        ident = M.policy_key(canon) + "|" + item.edit.assignment
        if ident not in cache:
            cache[ident] = deploy(canon, item.edit.assignment)
        prof = cache[ident]
        unions.append(int(prof["union"]))
        warmups.append(int(prof["warmup"]))
        fits += int(bool(prof["fits"]))
    if not unions:
        return "deploy=unknown"
    return (
        f"deploy_union={min(unions)}-{max(unions)} deploy_warmup={min(warmups)}-{max(warmups)} "
        f"fit={fits}/{len(unions)}"
    )


def parent_diagnostics(
    *,
    view: Sequence[Pending],
    formulas: dict[str, dict],
    group_hits: dict | None,
    best_row: dict | None,
    recall_row: dict | None,
    remaining: int,
    available: Sequence[str],
    windows: Sequence[int],
    explored: set[str],
    deploy,
    cache: dict,
    target_misses: Sequence[str] | None = None,
) -> str:
    lines = [
        "DIAGNOSTICS (construction split only). Untested edit quality=unknown.",
        "Each PARENT line is a calibrated parent. Remaining IDs are listed; their outcomes are not.",
    ]
    parents: dict[tuple[str, str], dict] = {}
    for item in view:
        key = (M.policy_text(item.base), item.assignment)
        rec = parents.setdefault(key, {"base": item.base, "assignment": item.assignment, "remaining": []})
        rec["remaining"].append(_edit_tag(item))
    tested: dict[tuple[str, str], list[str]] = {}
    for row in formulas.values():
        key = (str(row.get("parent") or ""), str(row.get("parent_assignment") or ""))
        if not key[0]:
            continue
        tested.setdefault(key, []).append(f"{row.get('edit_id')}:{row.get('text')}/{row.get('assignment')}")
    best_union = None if best_row is None else int(best_row.get("union") or 0)
    best_warm = None if best_row is None else int(best_row.get("warmup") or 0)
    if target_misses is not None:
        recall_missed = set(target_misses)
    else:
        recall_missed = set(recall_row.get("missed_events") or []) if recall_row else set()
    for (text, assignment), rec in parents.items():
        row = parent_row(formulas, rec["base"], assignment)
        remain = rec["remaining"][:12]
        remain_s = ",".join(remain) if remain else "none"
        more = "" if len(rec["remaining"]) <= 12 else f"+{len(rec['remaining']) - 12}"
        tried = tested.get((text, assignment), [])[:8]
        tried_s = ",".join(tried) if tried else "none"
        if row is None:
            lines.append(
                f"PARENT {text}/{assignment} measured=no remaining={remain_s}{more} tested={tried_s}"
            )
            continue
        covered = ",".join(row.get("covered_events") or []) or "none"
        missed = ",".join(row.get("missed_events") or []) or "none"
        gained = ",".join(row.get("events_gained") or []) or "none"
        lost = ",".join(row.get("events_lost") or []) or "none"
        dur = row.get("fa_duration_median")
        dur_s = "unknown" if dur is None else f"{float(dur):.1f}"
        union = int(row.get("union") or 0)
        cap = int(row.get("cap") or 0)
        warm = int(row.get("warmup") or 0)
        extra_u = "unknown" if best_union is None else str(union - best_union)
        extra_w = "unknown" if best_warm is None else str(warm - best_warm)
        lines.append(
            f"PARENT {text}/{assignment} measured=yes qualified={row.get('qualified')} "
            f"covered={covered} missed={missed} gained={gained} lost={lost} "
            f"fa_duration_median={dur_s} fa_alarm_samples={int(row.get('fa_alarm_samples') or 0)} "
            f"union={union}/{cap} extra_union_vs_lock={extra_u} warmup={warm} "
            f"extra_warmup_vs_lock={extra_w} group_complement={row.get('group_complement') or 'none'} "
            f"remaining={remain_s}{more} tested={tried_s}"
        )
    if group_hits:
        bits = []
        for event in sorted(recall_missed)[:16]:
            stages = [stage for stage, hits in group_hits.items() if event in set(hits)]
            bits.append(f"{event}:{','.join(stages) or '-'}")
        lines.append("MISSED_EVENT_GROUPS (unused-group hits among recall-lock misses): " + ("; ".join(bits) or "none"))
    evidence: list[tuple[int, str]] = []
    for item in view:
        parent = parent_row(formulas, item.base, item.assignment)
        if parent is None:
            continue
        missed_set = set(parent.get("missed_events") or []) | recall_missed
        stage = item.edit.replacement or item.edit.stage or ""
        overlap = sorted(set((group_hits or {}).get(stage) or []) & missed_set) if stage else []
        if item.edit.edit not in {"add_branch", "replace_stage", "wrap_hist", "set_assignment"}:
            continue
        if not overlap and item.edit.edit not in {"wrap_hist", "set_assignment"}:
            continue
        span = _deploy_span(item, available, windows, explored, formulas, remaining, deploy, cache)
        overlap_s = ",".join(overlap) if overlap else "none"
        evidence.append((
            -len(overlap),
            f"EVIDENCE {_edit_tag(item)} parent={M.policy_text(item.base)}/{item.assignment} "
            f"miss_overlap={overlap_s} {span} quality=unknown",
        ))
    evidence.sort()
    if evidence:
        lines.append("EDIT_EVIDENCE (measured overlap and deploy span only; quality unknown):")
        lines.extend(text for _score, text in evidence[:24])
    else:
        lines.append("EDIT_EVIDENCE: none yet (parents unmeasured or no overlapping unused-group hits).")
    return "\n".join(lines)


WRAP_OPS = {"wrap_hist", "wrap_once"}


def recall_leader(formulas: dict[str, dict]) -> dict | None:
    qualified = [row for row in formulas.values() if row.get("qualified")]
    if not qualified:
        return None
    return max(qualified, key=lambda row: (float(row.get("recall") or 0.0), -float(row.get("fa_per_h") or 0.0)))


def parent_row(formulas: dict[str, dict], base: Sequence[dict], assignment: str) -> dict | None:
    return formulas.get(M.policy_key(list(base)) + "|" + assignment)


def compact_archive(formulas: dict[str, dict]) -> list[dict]:
    best: dict[tuple[str, str], dict] = {}
    for row in formulas.values():
        key = (str(row.get("text")), str(row.get("assignment")))
        prev = best.get(key)
        if prev is None:
            best[key] = row
            continue
        if row.get("qualified") and not prev.get("qualified"):
            best[key] = row
        elif row.get("qualified") and prev.get("qualified") and tuple(row.get("rank") or ()) < tuple(prev.get("rank") or ()):
            best[key] = row
        elif not row.get("qualified") and not prev.get("qualified"):
            if float(row.get("fa_per_h") or 1e18) < float(prev.get("fa_per_h") or 1e18):
                best[key] = row
    return list(best.values())


def compact_pool_line(item: Pending) -> str:
    return (
        f"{item.edit_id} parent={M.policy_text(item.base)} / {item.assignment} "
        f"op={item.edit.edit} stage={item.edit.stage or '-'} replacement={item.edit.replacement or '-'} "
        f"result_assignment={item.edit.assignment}"
    )


def is_shallow(base: Sequence[dict]) -> bool:
    def walk(node: object) -> bool:
        if not isinstance(node, dict):
            return True
        if node.get("op") in ("hist", "once"):
            return False
        arg = node.get("arg")
        if isinstance(arg, dict) and not walk(arg):
            return False
        return all(walk(child) for child in (node.get("args") or []))

    return all(walk(clause) for clause in base)


def unused_set_assignment(view: Sequence[Pending], formulas: dict[str, dict]) -> list[Pending]:
    reached = {(M.policy_text(item.base), item.assignment) for item in view}
    for row in formulas.values():
        reached.add((row.get("text"), row.get("assignment")))
    items = []
    for item in view:
        if item.edit.edit != "set_assignment" or not is_shallow(item.base):
            continue
        child = M.policy_key(list(item.base)) + "|" + item.edit.assignment
        if child in formulas:
            continue
        if (M.policy_text(item.base), item.edit.assignment) in reached:
            continue
        items.append(item)
    return items


def format_next_test(items: Sequence[Pending]) -> str:
    names = []
    for item in items[:8]:
        if item.edit.edit == "replace_stage":
            tag = item.edit.replacement or item.edit.stage
        else:
            tag = item.edit.stage or item.edit.replacement or item.edit.assignment
        names.append(f"{item.edit_id}:{item.edit.edit}:{tag}")
    return "NEXT_TEST: " + ", ".join(names) + "."


def unused_quality_hist(view: Sequence[Pending], formulas: dict[str, dict]) -> list[Pending]:
    items = [
        item for item in view
        if item.edit.edit == "wrap_hist"
        and is_shallow(item.base)
        and (parent := parent_row(formulas, item.base, item.assignment)) is not None
        and not parent.get("qualified")
    ]
    items.sort(key=lambda item: float((parent_row(formulas, item.base, item.assignment) or {}).get("fa_per_h") or 1e18))
    return items


def unused_stage_edits(view: Sequence[Pending], formulas: dict[str, dict]) -> list[Pending]:
    return [
        item for item in view
        if is_shallow(item.base)
        and item.edit.edit in {"replace_stage", "add_branch"}
        and (parent_row(formulas, item.base, item.assignment) is None or not (parent_row(formulas, item.base, item.assignment) or {}).get("qualified"))
    ]


def next_test_rank(recall_row: dict | None) -> dict[str, int]:
    complete = recall_row is not None and float(recall_row.get("recall") or 0) >= 1.0 - 1e-12
    if complete:
        return {"wrap_hist": 0, "add_branch": 1, "set_assignment": 2, "replace_stage": 3}
    return {"set_assignment": 0, "wrap_hist": 1, "replace_stage": 2, "add_branch": 3}


def next_test_items(view: Sequence[Pending], formulas: dict[str, dict], recall_row: dict | None = None) -> list[Pending]:
    rank = next_test_rank(recall_row)
    ordered: list[Pending] = []
    seen: set[str] = set()
    for item in unused_set_assignment(view, formulas) + unused_quality_hist(view, formulas) + unused_stage_edits(view, formulas):
        if item.edit_id in seen:
            continue
        seen.add(item.edit_id)
        ordered.append(item)
    ordered.sort(key=lambda item: (rank.get(item.edit.edit, 9), item.edit.replacement or item.edit.stage or item.edit.assignment or ""))
    return ordered


def group_opportunities(
    view: Sequence[Pending],
    formulas: dict[str, dict],
    best_row: dict | None,
    recall_row: dict | None,
) -> list[tuple[str, list[Pending]]]:
    fa_pair = None if best_row is None else (best_row.get("text"), best_row.get("assignment"))
    rec_pair = None if recall_row is None else (recall_row.get("text"), recall_row.get("assignment"))
    shallow_hist: list[Pending] = []
    nested_hist: list[Pending] = []
    quality_once_shallow: list[Pending] = []
    nested_once: list[Pending] = []
    quality_add: list[Pending] = []
    quality_replace: list[Pending] = []
    quality_assign: list[Pending] = []
    fa_wraps: list[Pending] = []
    rec_wraps: list[Pending] = []
    fa_assign: list[Pending] = []
    other: list[Pending] = []

    def fa_of(item: Pending) -> float:
        row = parent_row(formulas, item.base, item.assignment)
        return float(row["fa_per_h"]) if row is not None else 1e18

    for item in view:
        parent = parent_row(formulas, item.base, item.assignment)
        op = item.edit.edit
        pair = (M.policy_text(item.base), item.assignment)
        quality_or_new = parent is None or not parent.get("qualified")
        shallow = is_shallow(item.base)
        if quality_or_new and op == "wrap_hist" and shallow:
            shallow_hist.append(item)
        elif quality_or_new and op == "add_branch" and shallow:
            quality_add.append(item)
        elif quality_or_new and op == "replace_stage" and shallow:
            quality_replace.append(item)
        elif quality_or_new and op == "set_assignment" and shallow:
            quality_assign.append(item)
        elif quality_or_new and op == "wrap_once" and shallow:
            hist_open = any(
                other.edit.edit == "wrap_hist"
                and M.policy_text(other.base) == pair[0]
                and other.assignment == pair[1]
                for other in view
            )
            if hist_open:
                quality_once_shallow.append(item)
            else:
                other.append(item)
        elif quality_or_new and op == "wrap_hist":
            nested_hist.append(item)
        elif quality_or_new and op == "wrap_once":
            nested_once.append(item)
        elif fa_pair is not None and pair == fa_pair and op in WRAP_OPS:
            fa_wraps.append(item)
        elif rec_pair is not None and pair == rec_pair and op in WRAP_OPS:
            rec_wraps.append(item)
        elif fa_pair is not None and pair == fa_pair and op == "set_assignment":
            fa_assign.append(item)
        else:
            other.append(item)
    for group in (shallow_hist, nested_hist, quality_once_shallow, nested_once, quality_replace):
        group.sort(key=fa_of)
    return [
        ("Unused wrap_hist of quality-failed or unmeasured parents. A quality failure is not a ban.", shallow_hist),
        ("Unused add_branch of quality-failed or unmeasured parents.", quality_add),
        ("Unused replace_stage of quality-failed or unmeasured parents.", quality_replace),
        ("Unused set_assignment of quality-failed or unmeasured parents.", quality_assign),
        ("Unused wrap_once of quality-failed or unmeasured parents.", quality_once_shallow),
        ("Unused wrap_hist of quality-failed parents that already have a temporal operator.", nested_hist),
        ("Unused wrap_once of quality-failed parents that already have a temporal operator.", nested_once),
        ("Unused wraps of the FA/h lock.", fa_wraps),
        ("Unused wraps of the recall lock.", rec_wraps),
        ("Unused assignment change of the FA/h lock.", fa_assign),
        ("Remaining pool. Every unused legal edit of every reached parent is listed:", other),
    ]


def lock_move(name: str, prev: dict | None, cur: dict | None) -> str:
    if cur is None:
        return f"{name}: none qualified."
    text = f"{cur.get('text')} / {cur.get('assignment')} FA/h={float(cur.get('fa_per_h') or 0):.3f} recall={float(cur.get('recall') or 0):.3f}"
    if prev is None:
        return f"{name}: new {text}."
    if prev.get("text") == cur.get("text") and prev.get("assignment") == cur.get("assignment"):
        return f"{name}: unchanged {text}."
    return f"{name}: moved from {prev.get('text')} / {prev.get('assignment')} to {text}."


def albi_last_trial(
    *,
    last_trial: dict | None,
    best_row: dict | None,
    recall_row: dict | None,
) -> str:
    if last_trial is None:
        return "ALBI: this is the first round. No measurement yet. Remaining listed edits are legal."
    chosen: Pending | None = last_trial.get("chosen")
    fresh: list[dict] = list(last_trial.get("fresh") or [])
    lines = [
        "ALBI: last generate was tested. Unused edits of that parent stay.",
        lock_move("FA/h lock", last_trial.get("prev_best"), best_row),
        lock_move("Recall lock", last_trial.get("prev_recall"), recall_row),
    ]
    if chosen is None:
        lines.append("Last choice was refused or empty. The pool is unchanged.")
        return "\n".join(lines)
    n_q = sum(1 for row in fresh if row.get("qualified"))
    lines.append(
        f"Last choice {chosen.edit_id} op={chosen.edit.edit} parent={M.policy_text(chosen.base)} / {chosen.assignment}. "
        f"{len(fresh)} new calibration(s), {n_q} qualified."
    )
    if fresh:
        batch_best = min(fresh, key=lambda row: tuple(row.get("rank") or ()))
        lines.append("Best in this batch:")
        lines.append(format_profile(batch_best))
        quality_fail = [row for row in fresh if not row.get("qualified")]
        if quality_fail:
            fail = min(quality_fail, key=lambda row: float(row.get("fa_per_h") or 1e18))
            lines.append(
                f"Quality-failed in this batch include {fail.get('text')} / {fail.get('assignment')} "
                f"FA/h={float(fail.get('fa_per_h') or 0):.3f} recall={float(fail.get('recall') or 0):.3f}."
            )
    return "\n".join(lines)


def albi_constraint(
    *,
    last_trial: dict | None,
    view: Sequence[Pending],
    formulas: dict[str, dict],
    best_row: dict | None,
    recall_row: dict | None,
    host_hints: bool = True,
) -> str:
    if not host_hints:
        return albi_last_trial(last_trial=last_trial, best_row=best_row, recall_row=recall_row)
    if last_trial is None:
        return "ALBI: this is the first round. No measurement yet. wrap_hist of the start parent, add_branch of an unused stage, and replace_stage of a single-stage parent are legal first tests."
    chosen: Pending | None = last_trial.get("chosen")
    fresh: list[dict] = list(last_trial.get("fresh") or [])
    lines = [
        "ALBI: last generate was tested. Constraint from that outcome. Unused edits of that parent stay.",
        lock_move("FA/h lock", last_trial.get("prev_best"), best_row),
        lock_move("Recall lock", last_trial.get("prev_recall"), recall_row),
    ]
    if chosen is None:
        lines.append("Last choice was refused or empty. The pool is unchanged.")
        return "\n".join(lines)
    n_q = sum(1 for row in fresh if row.get("qualified"))
    lines.append(
        f"Last choice {chosen.edit_id} op={chosen.edit.edit} parent={M.policy_text(chosen.base)} / {chosen.assignment}. "
        f"{len(fresh)} new calibration(s), {n_q} qualified."
    )
    if fresh:
        batch_best = min(fresh, key=lambda row: tuple(row.get("rank") or ()))
        lines.append("Best in this batch:")
        lines.append(format_profile(batch_best))
        quality_fail = [row for row in fresh if not row.get("qualified")]
        if quality_fail:
            fail = min(quality_fail, key=lambda row: float(row.get("fa_per_h") or 1e18))
            lines.append(
                f"Quality-failed in this batch include {fail.get('text')} / {fail.get('assignment')} "
                f"FA/h={float(fail.get('fa_per_h') or 0):.3f} recall={float(fail.get('recall') or 0):.3f}."
            )
    parent_text = M.policy_text(chosen.base)
    wrap_failed = chosen.edit.edit == "wrap_hist" and n_q == 0 and is_shallow(chosen.base) and bool(fresh)
    wrap_qualified = chosen.edit.edit == "wrap_hist" and n_q > 0 and is_shallow(chosen.base) and bool(fresh)
    nxt = next_test_items(view, formulas, recall_row)
    if wrap_failed:
        lines.append("Constraint: wrap_hist of this parent failed every window. Do not wrap_once this parent and do not nest wraps.")
        if nxt:
            lines.append(format_next_test(nxt))
        return "\n".join(lines)
    if wrap_qualified:
        lines.append("Constraint: wrap_hist of this parent already produced a qualified lock. Do not wrap_once this parent. Do not nest wraps of this parent.")
        same = [
            item for item in view
            if M.policy_text(item.base) == parent_text
            and item.assignment == chosen.assignment
            and item.edit.edit in {"add_branch", "set_assignment", "replace_stage"}
        ]
        merged: list[Pending] = []
        seen: set[str] = set()
        for item in same + nxt:
            if item.edit_id in seen:
                continue
            seen.add(item.edit_id)
            merged.append(item)
        rank = next_test_rank(recall_row)
        merged.sort(key=lambda item: (rank.get(item.edit.edit, 9), item.edit.replacement or item.edit.stage or item.edit.assignment or ""))
        if merged:
            lines.append(format_next_test(merged))
        return "\n".join(lines)
    parent_wraps = [
        item for item in view
        if M.policy_text(item.base) == parent_text
        and item.assignment == chosen.assignment
        and item.edit.edit == "wrap_hist"
        and is_shallow(item.base)
    ]
    if parent_wraps:
        names = ", ".join(f"{item.edit_id}:{item.edit.edit}" for item in parent_wraps[:8])
        lines.append(f"Unused wrap_hist of the parent just tested: {names}.")
    quality_hist = unused_quality_hist(view, formulas)
    if quality_hist:
        names = ", ".join(
            f"{item.edit_id}:parent={M.policy_text(item.base)}/{item.assignment}"
            for item in quality_hist[:8]
        )
        lines.append(f"Unused wrap_hist of quality-failed parents, lower parent FA/h first: {names}.")
    if nxt:
        if unused_set_assignment(view, formulas):
            lines.append("Unused set_assignment of a shallow parent is still open until that assignment is calibrated.")
        if recall_row is not None and float(recall_row.get("recall") or 0) >= 1.0 - 1e-12:
            lines.append("Constraint: the recall lock already covers every labelled event. Prefer unused add_branch and unused wrap_hist of a quality-failed parent. Do not keep replace_stage of the recall lock.")
        elif recall_row is not None:
            lines.append("Constraint: the recall lock still misses labelled events. Prefer unused replace_stage or set_assignment of a shallow parent over wrapping the current locks.")
        lines.append(format_next_test(nxt))
    return "\n".join(lines)


def brief(
    *,
    available: Sequence[str],
    cap: int,
    loss_ceiling: float,
    windows: Sequence[int],
    remaining: int,
    start_text: str,
    start_assignment: str,
    best_row: dict | None,
    recall_row: dict | None,
    view: Sequence[Pending],
    profiles: Sequence[dict],
    explored_labels: Sequence[str],
    feedback: str,
    formulas: dict[str, dict],
    explored_keys: set[str],
    deploy,
    cache: dict,
    rich: bool = False,
    group_hits: dict | None = None,
    diagnostic: bool = False,
    host_hints: bool = True,
    target_misses: Sequence[str] | None = None,
) -> str:
    groups = group_opportunities(view, formulas, best_row, recall_row)
    ordered = [item for _title, items in groups for item in items]
    archive = compact_archive(formulas)
    lines = [
        f"Available stages: {', '.join(available)}.",
        f"Byte cap: {int(cap)}.",
        f"Loss ceiling: {float(loss_ceiling):.6f}.",
        f"Legal windows: {', '.join(str(int(window)) for window in windows)}.",
        f"Start policy: {start_text} / {start_assignment}.",
        f"Remaining calibrations: {remaining}.",
        f"Pool size: {len(view)}.",
        "Best FA/h qualified profile:",
        format_profile(best_row) if best_row else "- none yet",
        "Best recall qualified profile:",
        format_profile(recall_row) if recall_row else "- none yet",
        feedback,
    ]
    if diagnostic:
        lines.append(
            parent_diagnostics(
                view=view,
                formulas=formulas,
                group_hits=group_hits,
                best_row=best_row,
                recall_row=recall_row,
                remaining=remaining,
                available=available,
                windows=windows,
                explored=explored_keys,
                deploy=deploy,
                cache=cache,
                target_misses=target_misses,
            )
        )
    lines.append("Evaluated archive. One line per formula and assignment. Extra windows of the same formula are folded.")
    if rich:
        lines.append("Construction-only coverage (selection split, not assessment):")
        if recall_row is None:
            lines.append("- no qualified recall lock yet")
        else:
            missed = ",".join(recall_row.get("missed_events") or []) or "none"
            covered = ",".join(recall_row.get("covered_events") or []) or "none"
            lines.append(f"- recall_lock covered={covered} missed={missed}")
        if group_hits:
            bits = []
            missed_set = set(recall_row.get("missed_events") or []) if recall_row else set()
            for stage, hits in group_hits.items():
                extra = sorted(set(hits) & missed_set)
                bits.append(f"{stage}:{','.join(extra) or '-'}")
            lines.append("GROUP_COMPLEMENT (unused-group hits among missed events): " + "; ".join(bits))
        if best_row and best_row.get("fa_duration_median") is not None:
            lines.append(
                f"- FA/h lock fa_duration_median={float(best_row['fa_duration_median']):.1f} "
                f"fa_alarm_samples={int(best_row.get('fa_alarm_samples') or 0)}"
            )
    if not archive:
        lines.append("- none yet")
    else:
        lines.extend(format_profile(row) for row in archive)
    lines.append("Explored edits:")
    if not explored_labels:
        lines.append("- none")
    else:
        lines.extend(f"- {item}" for item in explored_labels[-24:])
    if rich and group_hits:
        missed_set = set(recall_row.get("missed_events") or []) if recall_row else set()

        def rich_key(item: Pending) -> tuple:
            stage = item.edit.replacement or item.edit.stage or ""
            covers = len(set(group_hits.get(stage) or []) & missed_set)
            parent = parent_row(formulas, item.base, item.assignment) or {}
            dur = float(parent.get("fa_duration_median") or 1e18)
            return (-covers, dur, item.edit_id)

        ordered = sorted(ordered, key=rich_key)
    if host_hints:
        if ordered:
            lines.append("HOST_ORDER: " + ", ".join(item.edit_id for item in ordered))
        else:
            lines.append("HOST_ORDER:")
        if rich and ordered:
            lines.append("COMPLEMENT_ORDER: " + ", ".join(item.edit_id for item in ordered))
        for title, items in groups:
            lines.append(title)
            if not items:
                lines.append("- none")
                continue
            detailed = (
                "Remaining pool." not in title
                and "already have a temporal operator" not in title
                and "wraps of the FA/h lock" not in title
                and "wraps of the recall lock" not in title
            )
            for item in items:
                if detailed:
                    lines.append(pool_line(item, available, windows, explored_keys, formulas, remaining, deploy, cache))
                else:
                    lines.append(compact_pool_line(item))
    else:
        lines.append("Remaining listed edits (queue order is not a ranking):")
        if not view:
            lines.append("- none")
        else:
            for item in view:
                lines.append(compact_pool_line(item))
    lines.append("Choose one listed edit_id.")
    return "\n".join(lines)


class NumericalOrder:
    """Always the front of the retained queue. Feedback is visible and unused."""

    name = "pool_numerical"

    def choose(self, view: Sequence[Pending], text: str) -> tuple[str | None, str | None, float, dict | None]:
        if not view:
            return None, "pool empty", 0.0, None
        return view[0].edit_id, None, 0.0, None


class GreedyOpportunityOrder:
    """Zero-API diagnostic. Takes the first HOST_ORDER ID. Not the paper numerical baseline."""

    name = "pool_greedy_opportunity"

    def choose(self, view: Sequence[Pending], text: str) -> tuple[str | None, str | None, float, dict | None]:
        if not view:
            return None, "pool empty", 0.0, None
        ids = {row.edit_id for row in view}
        for line in text.splitlines():
            if line.startswith("HOST_ORDER:"):
                token = line.split(":", 1)[1].split(",")[0].strip()
                if token in ids:
                    return token, None, 0.0, None
        return view[0].edit_id, None, 0.0, None


class ScriptedOrder:
    """Test double. Script items are edit IDs, identities, or objects that must be refused."""

    name = "pool_scripted"

    def __init__(self, script: Sequence[Any]):
        self.script = list(script)
        self.briefs: list[str] = []

    def choose(self, view: Sequence[Pending], text: str) -> tuple[str | None, str | None, float, dict | None]:
        self.briefs.append(text)
        if not self.script:
            return None, "script exhausted", 0.0, None
        item = self.script.pop(0)
        if isinstance(item, str) and item not in {row.edit_id for row in view}:
            match = next((row.edit_id for row in view if row.identity.endswith("||" + item) or row.identity == item), None)
            item = match or item
        try:
            return parse_choice(item if isinstance(item, dict) else {"edit_id": item}, [row.edit_id for row in view]), None, 0.0, None
        except ValueError as exc:
            return None, str(exc), 0.0, None


class LLMOrder:
    """Paid selector. Returns an edit ID. It cannot set a threshold or a window."""

    name = "pool_llm"

    def __init__(self, backend, seed: int, system: str | None = None):
        self.backend = backend
        self.seed = int(seed)
        self.system = SYSTEM_PROMPT if system is None else system

    def choose(self, view: Sequence[Pending], text: str) -> tuple[str | None, str | None, float, dict | None]:
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": text},
        ]
        max_tokens = int(getattr(self.backend, "max_tokens", 4096) or 4096)
        try:
            resp = self.backend.generate_proposal(messages, CHOICE_SCHEMA, max_tokens=max_tokens, seed=self.seed)
        except Exception as exc:  # noqa: BLE001
            from spec2detect.llm_backends import BudgetExceededError
            from spec2detect.sensorroute_actr.llm_runner_v2 import CapExceeded

            if isinstance(exc, (CapExceeded, BudgetExceededError)):
                raise
            return None, f"request failed: {type(exc).__name__}: {exc}"[:200], 0.0, None
        cost = getattr(getattr(resp, "usage", None), "cost_usd", None)
        usd = 0.0 if cost is None else float(cost)
        meta = {
            "provider": getattr(resp, "provider", None),
            "returned_model": getattr(resp, "returned_model_id", None),
            "finish_reason": getattr(resp, "finish_reason", None),
            "reasoning_tokens": getattr(getattr(resp, "usage", None), "reasoning_tokens", None),
            "usd": None if cost is None else float(cost),
        }
        if getattr(resp, "generation_failure", False) or resp.proposal is None:
            return None, (getattr(resp, "failure_reason", None) or "no JSON object")[:200], usd, meta
        try:
            return parse_choice(resp.proposal, [row.edit_id for row in view]), None, usd, meta
        except ValueError as exc:
            return None, str(exc), usd, meta


def _copy(clauses: Sequence[dict]) -> list[dict]:
    return json.loads(json.dumps(list(clauses)))


def live_view(
    queue: list[tuple[list, str, V1.Edit]],
    windows: Sequence[int],
    explored: set[str],
    formulas: dict[str, dict],
    available: Sequence[str],
    ids: dict[str, str],
) -> list[Pending]:
    view: list[Pending] = []
    used = set(ids.values())
    for base, assignment, edit in queue:
        if not C.pending_legal(base, edit, windows, explored, formulas, available):
            continue
        identity = edit_identity(base, assignment, edit)
        if identity not in ids:
            ids[identity] = stable_id(identity, used)
            used.add(ids[identity])
        view.append(Pending(ids[identity], identity, base, assignment, edit))
    return view


def run_albi(
    *,
    selector,
    tool,
    start_clauses: Sequence[dict],
    start_assignment: str,
    available: Sequence[str],
    cap: int,
    loss_ceiling: float,
    budget: int = BUDGET,
    windows: Sequence[int] = T.WINDOWS,
    seed: int = 0,
    deploy=None,
    rich: bool = False,
    group_hits: dict | None = None,
    diagnostic: bool = False,
    host_hints: bool = True,
    target_misses: Sequence[str] | None = None,
    retain_pool: bool = True,
) -> dict[str, Any]:
    assert_prompt_sealed()
    st = V2.SearchState(
        incumbent_clauses=_copy(start_clauses),
        incumbent_assignment=start_assignment,
    )
    start_text = M.policy_text(st.incumbent_clauses)
    queue: list[tuple[list, str, V1.Edit]] = []
    queued: set[str] = set()
    ids: dict[str, str] = {}
    trace: list[dict[str, Any]] = []
    profiles: list[dict] = []
    explored_labels: list[str] = []
    deploy_cache: dict = {}
    pool_sizes: list[int] = []
    failures = 0
    usd = 0.0
    no_progress = 0
    stop = "budget"
    last_trial: dict | None = None

    def enqueue(clauses: Sequence[dict], assignment: str) -> None:
        frozen = _copy(clauses)
        base_id = M.policy_key(frozen) + "|" + assignment
        if base_id in queued:
            return
        queued.add(base_id)
        for edit in V1.legal_menu(frozen, assignment, available):
            if C.pending_legal(frozen, edit, windows, st.explored, st.formulas, available):
                queue.append((frozen, assignment, edit))

    enqueue(st.incumbent_clauses, st.incumbent_assignment)
    while st.calibrations < budget and st.api_calls < MAX_API_CALLS and no_progress < MAX_NO_PROGRESS:
        view = live_view(queue, windows, st.explored, st.formulas, available, ids)
        pool_sizes.append(len(view))
        if not view:
            stop = "pool_exhausted"
            break
        best_row = None if st.best_key is None else st.formulas[st.best_key]
        recall_row = recall_leader(st.formulas)
        last = albi_constraint(
            last_trial=last_trial,
            view=view,
            formulas=st.formulas,
            best_row=best_row,
            recall_row=recall_row,
            host_hints=host_hints,
        )
        text = brief(
            available=available,
            cap=cap,
            loss_ceiling=loss_ceiling,
            windows=windows,
            remaining=budget - st.calibrations,
            start_text=start_text,
            start_assignment=start_assignment,
            best_row=best_row,
            recall_row=recall_row,
            view=view,
            profiles=profiles,
            explored_labels=explored_labels,
            feedback=last,
            formulas=st.formulas,
            explored_keys=st.explored,
            deploy=deploy,
            cache=deploy_cache,
            rich=rich,
            group_hits=group_hits,
            diagnostic=diagnostic,
            host_hints=host_hints,
            target_misses=target_misses,
        )
        if selector.name == "pool_llm":
            st.api_calls += 1
        try:
            edit_id, err, call_usd, meta = selector.choose(view, text)
        except Exception as exc:
            from spec2detect.llm_backends import BudgetExceededError
            from spec2detect.sensorroute_actr.llm_runner_v2 import CapExceeded

            if isinstance(exc, BudgetExceededError):
                st.api_calls -= 1
                stop = "run_cost_cap"
                break
            if not isinstance(exc, CapExceeded):
                raise
            st.api_calls -= 1
            stop = exc.kind
            break
        usd += call_usd
        st.usd = usd
        if err is not None or edit_id is None:
            failures += 1
            no_progress += 1
            last_trial = {
                "chosen": None,
                "fresh": [],
                "prev_best": best_row,
                "prev_recall": recall_row,
                "error": err or "empty choice",
            }
            st.log.append({"kind": "failure", "error": err or "empty choice", "usd": call_usd, "meta": meta, "pool_size": len(view)})
            continue
        chosen = next((item for item in view if item.edit_id == edit_id), None)
        if chosen is None:
            failures += 1
            no_progress += 1
            last = f"grammar: edit_id {edit_id!r} is not in the pool"
            st.log.append({"kind": "refused", "error": last, "usd": call_usd, "meta": meta})
            continue
        queue[:] = [item for item in queue if edit_identity(item[0], item[1], item[2]) != chosen.identity]
        prev_best = best_row
        prev_recall = recall_row
        pending = C.pending_legal(chosen.base, chosen.edit, windows, st.explored, st.formulas, available)
        take = pending[: budget - st.calibrations]
        fresh: list[dict] = []
        for canon, window, key in take:
            text_key = M.policy_key(canon) + "|" + chosen.edit.assignment
            if text_key in st.formulas:
                st.duplicates += 1
                st.explored.add(key)
                continue
            outcome = tool(canon, chosen.edit.assignment, window)
            if abs(float(outcome.threshold) - float(tool.last_threshold)) > 1e-9:
                raise RuntimeError("threshold pairing failed")
            st.calibrations += 1
            st.explored.add(key)
            row = V2._row(outcome, C.classify_outcome(outcome))
            row["median_delay"] = float(outcome.median_delay)
            row["clauses"] = canon
            row["expansion_key"] = key
            row["parent"] = M.policy_text(chosen.base)
            row["parent_assignment"] = chosen.assignment
            row["edit_id"] = chosen.edit_id
            for field in (
                "covered_events",
                "missed_events",
                "fa_duration_median",
                "fa_alarm_samples",
                "complementary_primary",
                "group_complement",
                "n_complement",
            ):
                if hasattr(outcome, field):
                    row[field] = getattr(outcome, field)
            st.formulas[text_key] = row
            fresh.append(row)
            profiles.append(row)
            if outcome.qualified and (st.best_key is None or outcome.rank() < V2._rank_of(st.formulas[st.best_key])):
                st.best_key = text_key
                st.incumbent_clauses = canon
                st.incumbent_assignment = chosen.edit.assignment
            best = None if st.best_key is None else st.formulas[st.best_key]
            rec = recall_leader(st.formulas)
            st.curve.append({
                "evaluations": st.calibrations,
                "best_fa_per_h": None if best is None else best["fa_per_h"],
                "best_text": None if best is None else best["text"],
                "best_assignment": None if best is None else best["assignment"],
                "best_recall": None if best is None else best["recall"],
                "best_far": None if best is None else best["far"],
                "best_delay": None if best is None else best.get("median_delay"),
                "best_union": None if best is None else best["union"],
                "best_warmup": None if best is None else best["warmup"],
                "recall_text": None if rec is None else rec["text"],
                "recall_assignment": None if rec is None else rec["assignment"],
                "recall_value": None if rec is None else rec["recall"],
                "recall_fa_per_h": None if rec is None else rec["fa_per_h"],
                "best_n_complement": None if best is None else best.get("n_complement"),
            })
        leftover = C.pending_legal(chosen.base, chosen.edit, windows, st.explored, st.formulas, available)
        if leftover and st.calibrations < budget:
            queue.append((chosen.base, chosen.assignment, chosen.edit))
        if retain_pool:
            for row in fresh:
                enqueue(row["clauses"], row["assignment"])
        else:
            inc_id = M.policy_key(st.incumbent_clauses) + "|" + st.incumbent_assignment
            queue[:] = [
                item for item in queue
                if M.policy_key(item[0]) + "|" + item[1] == inc_id
            ]
            enqueue(st.incumbent_clauses, st.incumbent_assignment)
        explored_labels.append(f"{M.policy_text(chosen.base)} / {chosen.assignment} / {chosen.edit.key()}")
        last_trial = {
            "chosen": chosen,
            "fresh": fresh,
            "prev_best": prev_best,
            "prev_recall": prev_recall,
        }
        no_progress = 0 if fresh else no_progress + 1
        trace.append({
            "edit_id": chosen.edit_id,
            "edit": chosen.edit.key(),
            "base": M.policy_text(chosen.base),
            "assignment": chosen.assignment,
            "n_new": len(fresh),
            "pool_size_before": len(view),
            "texts": [row["text"] for row in fresh],
            "classes": [row["failure_class"] for row in fresh],
            "usd": call_usd,
            "meta": meta,
        })
        st.log.append(trace[-1])
    else:
        if st.calibrations >= budget:
            stop = "budget"
        elif no_progress >= MAX_NO_PROGRESS:
            stop = "no_progress"
        elif st.api_calls >= MAX_API_CALLS:
            stop = "api_call_cap"
    best = None if st.best_key is None else st.formulas[st.best_key]
    recall_best = recall_leader(st.formulas)
    fingerprint = hashlib.sha256(
        json.dumps([step["edit"] + "@" + step["base"] for step in trace], separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "arm": selector.name,
        "seed": int(seed),
        "queue_rule": QUEUE_RULE if retain_pool else "current_parent_only",
        "budget": budget,
        "calibrations": st.calibrations,
        "budget_completed": st.calibrations >= budget,
        "stop_reason": stop,
        "duplicates": st.duplicates,
        "failures": failures,
        "api_calls": st.api_calls,
        "usd": usd,
        "discovered": best is not None,
        "evaluations_to_first_qualified": next((c["evaluations"] for c in st.curve if c["best_text"]), None),
        "best_at": next((c["evaluations"] for c in st.curve if c["best_text"] == (None if best is None else best["text"])), None) if best else None,
        "best_text": None if best is None else best["text"],
        "best_assignment": None if best is None else best["assignment"],
        "best_fa_per_h": None if best is None else best["fa_per_h"],
        "best_far": None if best is None else best["far"],
        "best_recall": None if best is None else best["recall"],
        "best_delay": None if best is None else best.get("median_delay"),
        "best_warmup": None if best is None else best["warmup"],
        "best_union": None if best is None else best["union"],
        "best_rank": None if best is None else best["rank"],
        "best_n_complement": None if best is None else best.get("n_complement"),
        "recall_text": None if recall_best is None else recall_best["text"],
        "recall_assignment": None if recall_best is None else recall_best["assignment"],
        "recall_value": None if recall_best is None else recall_best["recall"],
        "recall_fa_per_h": None if recall_best is None else recall_best["fa_per_h"],
        "recall_far": None if recall_best is None else recall_best["far"],
        "curve": st.curve,
        "edit_trace": trace,
        "trace_sha256": fingerprint,
        "prompt_hash": prompt_hash(),
        "rich": bool(rich),
        "rich_prompt_hash": hashlib.sha256(rich_system_prompt().encode()).hexdigest() if rich else None,
        "diagnostic": bool(diagnostic),
        "diagnostic_prompt_hash": diagnostic_prompt_hash() if diagnostic else None,
        "host_hints": bool(host_hints),
        "open_prompt_hash": open_prompt_hash() if not host_hints else None,
        "window_expansion": WINDOW_EXPANSION,
        "hard_family_bans": [],
        "paid_llm_calls": st.api_calls if selector.name == "pool_llm" else 0,
        "pool_retained": bool(retain_pool),
        "pool_sizes": pool_sizes,
        "max_pool_size": max(pool_sizes) if pool_sizes else 0,
        "first_pool_size": pool_sizes[0] if pool_sizes else 0,
        "evaluated": [format_profile(row) for row in profiles],
        "log": st.log,
        "state": st,
    }
