from __future__ import annotations

import math
from typing import Any, Callable


MAX_DEPLOYMENT_NODES = 8
COMPUTE_BUDGETS = {"fast", "balanced", "quality"}
GENERIC_OPTIMIZERS = {
    "optimizer.greedy_multi_node",
    "optimizer.greedy_swap",
    "optimizer.auto_agent",
}
SINGLE_OPTIMIZERS = {
    "optimizer.exhaustive_single_bs",
    "optimizer.exhaustive_single_irs",
}


class OptimizationModuleError(Exception):
    pass


def normalize_optimizer_config(
    raw: Any,
    *,
    default_objective: str,
    allowed_objectives: set[str],
) -> dict[str, Any]:
    source = raw if isinstance(raw, dict) else {}
    objective = str(source.get("objective", default_objective))
    if objective not in allowed_objectives:
        objective = default_objective
    budget = str(source.get("compute_budget", "balanced")).lower()
    if budget not in COMPUTE_BUDGETS:
        budget = "balanced"
    return {
        "objective": objective,
        "node_count": _clamp_int(source.get("node_count"), 1, 1, MAX_DEPLOYMENT_NODES),
        "compute_budget": budget,
        "max_swap_rounds": _clamp_int(source.get("max_swap_rounds"), 2, 0, 10),
    }


def select_candidate_set(
    *,
    candidate_count: int,
    requested_module: str,
    config: dict[str, Any],
    task_type: str,
    evaluate: Callable[[tuple[int, ...]], dict[str, Any]],
) -> dict[str, Any]:
    if candidate_count < 1:
        raise OptimizationModuleError("At least one candidate is required")
    if requested_module not in GENERIC_OPTIMIZERS | SINGLE_OPTIMIZERS:
        raise OptimizationModuleError(f"Unsupported optimizer module: {requested_module}")

    node_count = min(int(config["node_count"]), candidate_count)
    effective, rationale = _choose_effective_algorithm(
        requested_module, node_count, candidate_count, config["compute_budget"], task_type
    )
    if effective == "exhaustive_single":
        node_count = 1

    cache: dict[tuple[int, ...], dict[str, Any]] = {}

    def cached_evaluate(indices: tuple[int, ...]) -> dict[str, Any]:
        key = tuple(sorted(indices))
        if key not in cache:
            cache[key] = evaluate(key)
        return cache[key]

    trace: list[dict[str, Any]] = []
    if effective == "exhaustive_single":
        selected = _best_single(candidate_count, cached_evaluate, config["objective"], task_type)
        trace.append({"phase": "exhaustive", "selected": list(selected)})
    else:
        selected = _greedy_select(
            candidate_count, node_count, cached_evaluate, config["objective"], task_type, trace
        )
        if effective == "greedy_swap" and config["max_swap_rounds"] > 0:
            selected = _swap_improve(
                selected,
                candidate_count,
                cached_evaluate,
                config["objective"],
                task_type,
                config["max_swap_rounds"],
                trace,
            )

    metrics = cached_evaluate(selected)
    return {
        "requested_module": requested_module,
        "effective_algorithm": effective,
        "rationale": rationale,
        "node_count": len(selected),
        "selected_indices": list(selected),
        "metrics": metrics,
        "evaluated_sets": len(cache),
        "trace": trace,
    }


def score_metrics(metrics: dict[str, Any], objective: str, task_type: str) -> tuple[float, ...]:
    coverage = _finite(metrics.get("coverage_ratio"))
    coverage_gain = _finite(metrics.get("coverage_gain"))
    newly_covered = _finite(metrics.get("newly_covered_cells"))
    mean_power = _finite(metrics.get("mean_rx_power_dbm"))
    worst_power = _finite(metrics.get("worst_rx_power_dbm"))
    p10_power = _finite(metrics.get("p10_rx_power_dbm"))
    if objective == "maximize_mean_power":
        return mean_power, coverage, p10_power
    if objective == "maximize_worst_power":
        return worst_power, p10_power, coverage
    if task_type == "irs":
        return (
            coverage,
            coverage_gain,
            newly_covered,
            _finite(metrics.get("wall_side_diversity")),
            _finite(metrics.get("wall_id_diversity")),
            p10_power,
        )
    return coverage, p10_power, mean_power


def _choose_effective_algorithm(
    requested: str,
    node_count: int,
    candidate_count: int,
    budget: str,
    task_type: str,
) -> tuple[str, str]:
    if requested in SINGLE_OPTIMIZERS:
        return "exhaustive_single", "The selected module explicitly requests single-node exhaustive search."
    if requested == "optimizer.greedy_multi_node":
        return "greedy", "Greedy marginal-gain selection was explicitly requested."
    if requested == "optimizer.greedy_swap":
        return "greedy_swap", "Greedy initialization followed by local replacement was explicitly requested."
    if node_count <= 1:
        return "exhaustive_single", "A single node was requested, so every candidate can be evaluated directly."
    if budget == "fast":
        return "greedy", "The fast compute budget favors marginal-gain greedy selection."
    scale = candidate_count * node_count
    if budget == "quality" or scale <= 256:
        return "greedy_swap", "The candidate scale and compute budget allow local replacement refinement."
    return "greedy", f"The {task_type.upper()} candidate scale favors greedy selection under the balanced budget."


def _best_single(
    candidate_count: int,
    evaluate: Callable[[tuple[int, ...]], dict[str, Any]],
    objective: str,
    task_type: str,
) -> tuple[int, ...]:
    best = (0,)
    best_score = score_metrics(evaluate(best), objective, task_type)
    for index in range(1, candidate_count):
        proposal = (index,)
        proposal_score = score_metrics(evaluate(proposal), objective, task_type)
        if proposal_score > best_score:
            best, best_score = proposal, proposal_score
    return best


def _greedy_select(
    candidate_count: int,
    node_count: int,
    evaluate: Callable[[tuple[int, ...]], dict[str, Any]],
    objective: str,
    task_type: str,
    trace: list[dict[str, Any]],
) -> tuple[int, ...]:
    selected: tuple[int, ...] = ()
    for step in range(node_count):
        best_proposal: tuple[int, ...] | None = None
        best_score: tuple[float, ...] | None = None
        for candidate_index in range(candidate_count):
            if candidate_index in selected:
                continue
            proposal = tuple(sorted((*selected, candidate_index)))
            proposal_score = score_metrics(evaluate(proposal), objective, task_type)
            if best_score is None or proposal_score > best_score:
                best_proposal, best_score = proposal, proposal_score
        if best_proposal is None:
            break
        selected = best_proposal
        trace.append({"phase": "greedy", "step": step + 1, "selected": list(selected)})
    return selected


def _swap_improve(
    selected: tuple[int, ...],
    candidate_count: int,
    evaluate: Callable[[tuple[int, ...]], dict[str, Any]],
    objective: str,
    task_type: str,
    max_rounds: int,
    trace: list[dict[str, Any]],
) -> tuple[int, ...]:
    current = tuple(sorted(selected))
    for round_index in range(max_rounds):
        current_score = score_metrics(evaluate(current), objective, task_type)
        best = current
        best_score = current_score
        selected_set = set(current)
        for removed in current:
            for added in range(candidate_count):
                if added in selected_set:
                    continue
                proposal = tuple(sorted((selected_set - {removed}) | {added}))
                proposal_score = score_metrics(evaluate(proposal), objective, task_type)
                if proposal_score > best_score:
                    best, best_score = proposal, proposal_score
        if best == current:
            trace.append({"phase": "swap", "round": round_index + 1, "selected": list(current), "improved": False})
            break
        current = best
        trace.append({"phase": "swap", "round": round_index + 1, "selected": list(current), "improved": True})
    return current


def _clamp_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        number = int(float(value))
    except (TypeError, ValueError, OverflowError):
        number = default
    return min(max(number, minimum), maximum)


def _finite(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return -math.inf
    return number if math.isfinite(number) else -math.inf
