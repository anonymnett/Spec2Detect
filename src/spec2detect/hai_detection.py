"""HAI experiment 1: detection quality against deployment cost.

Selection reads development-selection average precision. Development-check
scores are not an input to this module.
"""

from __future__ import annotations

from spec2detect.hai import LAG, MLP_BATCH, MLP_EPOCHS, MLP_HIDDEN, MLP_LEARNING_RATE, mlp_active

BUDGETS = (15205, 16957, 20397, 27127, 43505)
BUDGET_ROLE = {
    15205: "process_linear_cover",
    16957: "first_mlp_cover",
    20397: "all_process_models",
    27127: "all_channels_mlp_architecture",
    43505: "all_channels_linear_architecture",
}
BASELINES = (
    ("all_channel_linear", "all:linear"),
    ("all_channel_mlp", "all:mlp"),
    ("four_process_linear", "process:P1=linear,P2=linear,P3=linear,P4=linear"),
    ("four_process_mlp", "process:P1=mlp,P2=mlp,P3=mlp,P4=mlp"),
)
MIXED_METHOD = "mixed_process_family"


def frozen_constraints() -> dict:
    """Constraints that already exist. Nothing here is taken from a check score."""

    return {
        "applied": [
            "Every construction exports the same 55 continuous targets.",
            "The construction space is the 16 process-family assignments and the two all-channels models.",
            "Lag 10, ridge 0.001, MLP hidden 32, learning rate 0.01, 40 epochs, batch 512, seed 0.",
            "The system score is the maximum fit-standardized absolute residual.",
            "Each construction has its own smallest normal-calibration threshold at a 1% strict exceedance rate.",
            "The mixed construction maximizes development-selection average precision inside the budget.",
            "Ties break by fewer active coefficients, then construction id.",
        ],
        "not_applied": [
            "The CAV development false-alarm limits, 2% overall and 5% in the worst segment, are not part of this protocol.",
            "No construction is rejected for its development-selection false-alarm rate.",
            "Development-check scores do not select or reject a construction.",
            "eTaPR is not the selection metric.",
            "A model is not refit with a new lag, ridge, width, or learning rate after a failure.",
        ],
    }


FAMILY_DTYPE = {"linear": "float64", "mlp": "float32"}
DTYPE_BYTES = {"float64": 8, "float32": 4}
TIE_BREAK = "fewer active coefficients, then construction id"
ALL_CHANNEL_COUNT = 79
ALL_CHANNEL_LAGGED_INPUTS = ALL_CHANNEL_COUNT * 10
ALL_CHANNEL_OUTPUTS = 55
SMALL_BUDGETS = (15205, 16957, 20397)


def all_channel_mlp_coefficients(hidden: int) -> int:
    """Coefficients of one all-channel MLP, including both bias vectors.

    The lagged input width is 79 channels times lag 10, which is 790.
    With 55 outputs the count is ``790*h + h + 55*h + 55 = 846*h + 55``.
    """

    if hidden < 1:
        raise ValueError("hidden width must be positive")
    counted = mlp_active(ALL_CHANNEL_COUNT, ALL_CHANNEL_OUTPUTS, lag=10, hidden=hidden)
    formula = 846 * hidden + 55
    if counted != formula:
        raise RuntimeError(f"all-channel MLP count {counted} does not match 846*h+55")
    return formula


def budget_matched_hidden_widths(budgets: tuple[int, ...] = SMALL_BUDGETS) -> list[dict]:
    """Largest hidden width whose all-channel MLP fits each coefficient cap.

    The width is derived from the cap and the parameter formula. Detection
    scores are not an input.
    """

    rows = []
    for budget in budgets:
        hidden = 0
        while all_channel_mlp_coefficients(hidden + 1) <= budget:
            hidden += 1
        if hidden < 1:
            raise ValueError(f"budget {budget} cannot hold an all-channel MLP")
        cost = all_channel_mlp_coefficients(hidden)
        rows.append(
            {
                "budget": budget,
                "hidden": hidden,
                "lagged_inputs": ALL_CHANNEL_LAGGED_INPUTS,
                "outputs": ALL_CHANNEL_OUTPUTS,
                "active_coefficients": cost,
                "formula": "846*h+55",
                "next_hidden": hidden + 1,
                "next_hidden_coefficients": all_channel_mlp_coefficients(hidden + 1),
                "derived_from": "largest hidden width with 846*h+55 within the coefficient cap",
            }
        )
    return rows


def select_mixed_process_construction(candidates: list[dict], budget: int) -> dict:
    """Highest development-selection AP among process constructions inside the budget."""

    pool = [
        item
        for item in _fitted_within_budget(candidates, budget)
        if item["kind"] == "process_partition"
    ]
    chosen = _select_highest_selection_ap(pool, budget)
    chosen["n_feasible_process_constructions"] = len(pool)
    if chosen["status"] != "feasible":
        chosen["status"] = "no feasible process construction"
    return chosen


def select_full_catalog(candidates: list[dict], budget: int) -> dict:
    """Highest development-selection AP among all 18 constructions inside the budget.

    Development-check scores are not read. The process-only selector remains a
    separate ablation and is not called from here.
    """

    pool = _fitted_within_budget(candidates, budget)
    chosen = _select_highest_selection_ap(pool, budget)
    chosen["selector"] = "full_catalog"
    chosen["n_feasible_constructions"] = len(pool)
    if chosen["status"] != "feasible":
        chosen["status"] = "no feasible construction"
    return chosen


def coefficient_memory(members: list[dict]) -> dict:
    """Coefficient count and coefficient bytes, with the numeric dtype of each family.

    ``members`` each have ``family``, ``active_coefficients``, and the measured
    ``coefficient_bytes``. Linear values are float64. MLP values are float32.
    A smaller parameter count is not reported as the same saving in bytes.
    """

    if not members:
        raise ValueError("a construction needs at least one model")
    rows = []
    for member in members:
        family = member["family"]
        dtype = FAMILY_DTYPE[family]
        count = int(member["active_coefficients"])
        measured = int(member["coefficient_bytes"])
        expected = count * DTYPE_BYTES[dtype]
        if measured != expected:
            raise ValueError(f"{family} coefficient bytes {measured} do not match {dtype}")
        rows.append(
            {
                "family": family,
                "dtype": dtype,
                "bytes_per_coefficient": DTYPE_BYTES[dtype],
                "active_coefficients": count,
                "coefficient_bytes": measured,
            }
        )
    dtypes = sorted({row["dtype"] for row in rows})
    return {
        "active_coefficients": sum(row["active_coefficients"] for row in rows),
        "coefficient_bytes": sum(row["coefficient_bytes"] for row in rows),
        "members": rows,
        "numeric_dtypes": dtypes,
        "parameter_count_savings_equal_memory_savings": len(dtypes) == 1,
        "note": (
            "Linear coefficients are float64, 8 bytes each. "
            "MLP coefficients are float32, 4 bytes each. "
            "A change in parameter count is not the same change in coefficient bytes "
            "when those dtypes differ."
        ),
    }


def _fitted_within_budget(candidates: list[dict], budget: int) -> list[dict]:
    if budget < 0:
        raise ValueError("budget must be non-negative")
    return [
        item
        for item in candidates
        if item["active_coefficients"] <= budget and item["status"] == "fitted"
    ]


def _select_highest_selection_ap(pool: list[dict], budget: int) -> dict:
    if not pool:
        return {
            "status": "no feasible construction",
            "budget": budget,
            "construction_id": None,
            "tied_construction_ids": [],
            "tie_break": TIE_BREAK,
            "tie": False,
        }
    for item in pool:
        if "development_check_average_precision" in item:
            raise ValueError("development-check scores are not an input to selection")
    best = max(item["development_selection_average_precision"] for item in pool)
    tied = [item for item in pool if item["development_selection_average_precision"] == best]
    tied.sort(key=lambda item: (item["active_coefficients"], item["construction_id"]))
    winner = tied[0]
    processes = winner.get("processes") or None
    return {
        "status": "feasible",
        "budget": budget,
        "construction_id": winner["construction_id"],
        "active_coefficients": winner["active_coefficients"],
        "development_selection_average_precision": best,
        "processes": None if not processes else dict(processes),
        "tied_construction_ids": [item["construction_id"] for item in tied],
        "tie_break": TIE_BREAK,
        "tie": len(tied) > 1,
    }


def method_status(cost: int, budget: int, fit_status: str) -> str:
    """Over budget is infeasible even when every member model can participate somewhere."""

    if cost > budget:
        return "infeasible"
    if fit_status != "fitted":
        return "failed"
    return "feasible"


def assignments_at_budgets(candidates: list[dict], budgets: tuple[int, ...] = BUDGETS) -> list[dict]:
    """Selected process assignment, and whether each fixed baseline fits that budget."""

    by_id = {item["construction_id"]: item for item in candidates}
    rows = []
    for budget in budgets:
        mixed = select_mixed_process_construction(candidates, budget)
        baselines = {}
        for name, construction_id in BASELINES:
            item = by_id[construction_id]
            baselines[name] = {
                "construction_id": construction_id,
                "active_coefficients": item["active_coefficients"],
                "fit_status": item["status"],
                "status": method_status(item["active_coefficients"], budget, item["status"]),
            }
        rows.append(
            {
                "budget": budget,
                "budget_role": BUDGET_ROLE[budget],
                "mixed_process_family": mixed,
                "baselines": baselines,
                "participation_is_not_joint_feasibility": (
                    "A budget that lets every process model appear in some cover "
                    "can still exclude the construction that uses all four process MLPs."
                ),
            }
        )
    return rows


def detection_cost_svg(points: list[dict], budgets: tuple[int, ...] = BUDGETS) -> str:
    """Scatter of development-check average precision against active coefficients."""

    if not points:
        raise ValueError("the detection-cost plot needs at least one feasible point")
    width, height = 760, 440
    left, right, top, bottom = 64, 24, 28, 64
    plot_width = width - left - right
    plot_height = height - top - bottom
    xs = [int(point["active_coefficients"]) for point in points]
    ys = [float(point["development_check_average_precision"]) for point in points]
    x_min = min([0, *xs, *budgets])
    x_max = max([*xs, *budgets])
    y_min = min(ys)
    y_max = max(ys)
    if y_min == y_max:
        y_min -= 0.05
        y_max += 0.05
    pad = 0.08 * (y_max - y_min)
    y_min -= pad
    y_max += pad

    def x_of(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_width

    def y_of(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_height

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="64" y="18" font-family="sans-serif" font-size="14">Development-check average precision against active coefficients</text>',
    ]
    for budget in budgets:
        x = x_of(budget)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_height}" stroke="#d0d0d0" stroke-dasharray="3 3"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height - 8}" font-family="sans-serif" font-size="10" text-anchor="middle" fill="#666666">{budget}</text>'
        )
    axis_y = top + plot_height
    parts.append(f'<line x1="{left}" y1="{axis_y}" x2="{left + plot_width}" y2="{axis_y}" stroke="#222222"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{axis_y}" stroke="#222222"/>')
    parts.append(
        f'<text x="{left + plot_width / 2}" y="{height - 28}" font-family="sans-serif" font-size="12" text-anchor="middle">Active coefficients</text>'
    )
    parts.append(
        f'<text x="16" y="{top + plot_height / 2}" font-family="sans-serif" font-size="12" transform="rotate(-90 16 {top + plot_height / 2})" text-anchor="middle">System average precision</text>'
    )
    for point in points:
        x = x_of(point["active_coefficients"])
        y = y_of(point["development_check_average_precision"])
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#1f4b99"/>')
        parts.append(
            f'<text x="{x + 6:.1f}" y="{y - 6:.1f}" font-family="sans-serif" font-size="11">{_xml(point["label"])}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


STABILITY_SEEDS = (0, 1, 2, 3, 4)
STABILITY_WIDTHS = (17, 19, 24, 32)
STABILITY_PROCESS_LINEAR = "process:P1=linear,P2=linear,P3=linear,P4=linear"
STABILITY_PROCESS_MIXTURES = (
    "process:P1=mlp,P2=linear,P3=linear,P4=linear",
    "process:P1=mlp,P2=linear,P3=linear,P4=mlp",
    "process:P1=mlp,P2=linear,P3=mlp,P4=mlp",
)


def stability_catalog(constructions: list[dict]) -> list[dict]:
    """All-channel widths and the process constructions already selected.

    Widths 17, 19, 24, and 32 are the existing networks. The three MLP
    mixtures are the process selections at 16,957, 20,397, and 27,127. The
    all-linear process construction is the selection at 15,205. It is reused
    because a linear fit does not depend on the MLP seed.
    """

    by_id = {item["construction_id"]: item for item in constructions}
    required = ("all:mlp", STABILITY_PROCESS_LINEAR, *STABILITY_PROCESS_MIXTURES)
    missing = [item for item in required if item not in by_id]
    if missing:
        raise ValueError(f"missing constructions: {missing}")
    source = by_id["all:mlp"]
    base = source["models"][0]
    if len(source["models"]) != 1 or base["family"] != "mlp" or base["n_kept"] != ALL_CHANNEL_OUTPUTS:
        raise ValueError("all:mlp is not the 55-output all-channel MLP")
    catalog = []
    for hidden in STABILITY_WIDTHS:
        cost = all_channel_mlp_coefficients(hidden)
        catalog.append(
            {
                "construction_id": f"all:mlp:hidden{hidden}",
                "kind": "all_channels",
                "models": [
                    {
                        "candidate_id": f"all:mlp:hidden{hidden}",
                        "family": "mlp",
                        "group": "all",
                        "n_inputs": base["n_inputs"],
                        "n_kept": base["n_kept"],
                        "outputs": list(base["outputs"]),
                        "active_coefficients": cost,
                        "hidden": hidden,
                        "hidden_layer_counted_once": True,
                    }
                ],
                "targets": list(source["targets"]),
                "n_targets": source["n_targets"],
                "active_coefficients": cost,
                "aggregation": source["aggregation"],
                "hidden": hidden,
                "original_construction_id": "all:mlp" if hidden == MLP_HIDDEN else None,
            }
        )
    for construction_id in (STABILITY_PROCESS_LINEAR, *STABILITY_PROCESS_MIXTURES):
        item = by_id[construction_id]
        catalog.append(
            {
                "construction_id": item["construction_id"],
                "kind": item["kind"],
                "models": [dict(model) for model in item["models"]],
                "targets": list(item["targets"]),
                "n_targets": item["n_targets"],
                "active_coefficients": item["active_coefficients"],
                "aggregation": item["aggregation"],
                "hidden": None,
                "original_construction_id": item["construction_id"],
            }
        )
    return catalog


def stability_model_plan(catalog: list[dict]) -> dict:
    """Each MLP is fit once per seed. Linear models are reused across seeds."""

    order: list[str] = []
    counts: dict[str, int] = {}
    specs: dict[str, dict] = {}
    for construction in catalog:
        for model in construction["models"]:
            candidate_id = model["candidate_id"]
            counts[candidate_id] = counts.get(candidate_id, 0) + 1
            if candidate_id not in specs:
                specs[candidate_id] = model
                order.append(candidate_id)
    mlp = [candidate_id for candidate_id in order if specs[candidate_id]["family"] == "mlp"]
    linear = [candidate_id for candidate_id in order if specs[candidate_id]["family"] == "linear"]
    unexpected = [candidate_id for candidate_id in order if candidate_id in {"mlp:P2", "linear:all", "mlp:all"}]
    if unexpected:
        raise ValueError(f"stability catalog includes {unexpected}")
    if counts.get("mlp:P1") != 3:
        raise ValueError("the P1 MLP must be shared by the three process mixtures")
    return {
        "mlp_fit_once_per_seed": mlp,
        "linear_reused_across_seeds": linear,
        "uses": counts,
        "specs": specs,
    }


def checkpoint_settings_match(payload: dict, *, hidden: int, seed: int) -> bool:
    """A saved MLP can be reused only when the frozen training settings match."""

    return (
        payload.get("hidden") == hidden
        and payload.get("lag") == LAG
        and payload.get("learning_rate") == MLP_LEARNING_RATE
        and payload.get("epochs") == MLP_EPOCHS
        and payload.get("batch_size") == MLP_BATCH
        and payload.get("seed") == seed
    )


def sample_mean_std(values: list[float]) -> dict:
    """Mean and sample standard deviation. The divisor is n - 1."""

    count = len(values)
    if count < 2:
        raise ValueError("sample standard deviation needs at least two observations")
    mean = sum(values) / count
    variance = sum((value - mean) ** 2 for value in values) / (count - 1)
    return {
        "n": count,
        "mean": mean,
        "sample_standard_deviation": variance ** 0.5,
        "ddof": 1,
        "values": [float(value) for value in values],
    }


def selection_counts(assignments_by_seed: list[list[dict]]) -> list[dict]:
    """How many seeds select each construction at each budget."""

    if len(assignments_by_seed) < 2:
        raise ValueError("selection frequency needs more than one seed")
    budgets = [row["budget"] for row in assignments_by_seed[0]]
    rows = []
    for index, budget in enumerate(budgets):
        counts: dict[str, int] = {}
        for seed_rows in assignments_by_seed:
            if seed_rows[index]["budget"] != budget:
                raise ValueError("seeds do not share the budget order")
            chosen = seed_rows[index]["construction_id"]
            if chosen is None:
                raise ValueError("a budget has no selected construction")
            counts[chosen] = counts.get(chosen, 0) + 1
        rows.append({"budget": budget, "n_seeds": len(assignments_by_seed), "counts": counts})
    return rows


def paired_comparison(left: list[float], right: list[float]) -> dict:
    """Count seeds on which the left value is higher, lower, or equal."""

    if len(left) != len(right) or len(left) < 2:
        raise ValueError("a paired comparison needs two equal series")
    return {
        "higher": sum(item > other for item, other in zip(left, right)),
        "lower": sum(item < other for item, other in zip(left, right)),
        "equal": sum(item == other for item, other in zip(left, right)),
        "n": len(left),
    }


def _xml(value: str) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
