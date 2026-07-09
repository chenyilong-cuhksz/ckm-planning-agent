from __future__ import annotations

import re
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Callable

import deployment_workflow


class PlanningAgentError(Exception):
    def __init__(self, message: str, details: Any | None = None):
        super().__init__(message)
        self.details = details


SolveWorkflowFn = Callable[[dict[str, Any]], dict[str, Any]]

FINAL_STATUSES = {"complete", "needs_review", "failed"}
AGENT_SESSIONS: dict[str, dict[str, Any]] = {}
AUTOMATIC_CANDIDATE_COUNT_LIMIT = 256
MIN_AUTOMATIC_CANDIDATE_SPACING_M = 2.0
UAV_OPTIONAL_IMPROVEMENT_ISSUES = {"uav_path_smoothing_requested", "uav_grid_refinement_requested"}


def create_agent_session(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise PlanningAgentError("Agent session payload must be a JSON object")
    scene_id = str(payload.get("scene", "")).strip()
    if not scene_id:
        raise PlanningAgentError("scene is required")
    goal = str(payload.get("goal") or payload.get("requirement") or "").strip()
    if not goal:
        raise PlanningAgentError("goal is required")

    requested_task = payload.get("task_type")
    task_type = infer_task_type(goal, requested_task)
    constraints = parse_goal_constraints(goal)
    if isinstance(payload.get("constraints"), dict):
        constraints.update(_clean_constraints(payload["constraints"]))
    max_iterations = _clamp_int(payload.get("max_iterations"), 3, 1, 8)

    starting_workflow = payload.get("current_workflow")
    if not isinstance(starting_workflow, dict):
        starting_workflow = payload.get("workflow")
    if not isinstance(starting_workflow, dict):
        starting_workflow = None
    if "max_nodes" not in constraints and isinstance(starting_workflow, dict) and task_type in {"bs", "irs"}:
        workflow_limit = _workflow_node_count(starting_workflow)
        if workflow_limit and workflow_limit > 1:
            constraints["max_nodes"] = workflow_limit

    session_id = uuid.uuid4().hex
    now = _now()
    prior_incumbent = _clean_prior_incumbent(payload.get("prior_incumbent"), task_type, constraints)
    session = {
        "id": session_id,
        "status": "ready",
        "scene": scene_id,
        "goal": goal,
        "task_type": task_type,
        "constraints": constraints,
        "max_iterations": max_iterations,
        "iteration": 0,
        "current_workflow": None,
        "starting_workflow": deepcopy(starting_workflow),
        "pending_solve": False,
        "latest_result": None,
        "uav_incumbent": prior_incumbent if task_type == "uav" else None,
        "metric_incumbent": prior_incumbent if task_type in {"bs", "irs"} else None,
        "evaluation": None,
        "final_report": "",
        "events": [],
        "created_at": now,
        "updated_at": now,
    }
    _add_event(
        session,
        "goal",
        "Goal received",
        f"Agent will plan a {task_type.upper()} task from the user goal.",
        {"task_type": task_type, "constraints": constraints},
    )
    if prior_incumbent is not None:
        _add_event(
            session,
            "selection",
            "Previous best result carried forward",
            (
                "Agent will treat the approved continuation as a trial and keep the previous best result "
                "unless the trial improves the self-check score."
            ),
            {
                "metrics": prior_incumbent.get("metrics"),
                "result_task_id": prior_incumbent.get("result", {}).get("task_id"),
            },
        )
    AGENT_SESSIONS[session_id] = session
    return session


def get_agent_session(session_id: str) -> dict[str, Any]:
    session = AGENT_SESSIONS.get(str(session_id))
    if session is None:
        raise PlanningAgentError("Unknown agent session", {"session_id": session_id})
    return session


def step_agent_session(session_id: str, solve_fn: SolveWorkflowFn | None = None) -> dict[str, Any]:
    session = get_agent_session(session_id)
    if session["status"] in FINAL_STATUSES:
        return session

    if session["current_workflow"] is None:
        session["current_workflow"] = _build_initial_workflow(session)
        session["pending_solve"] = True
        session["status"] = "planned"
        _add_event(
            session,
            "plan",
            "Workflow drafted",
            _workflow_summary(session["current_workflow"]),
            {"workflow": session["current_workflow"]},
        )
        _touch(session)
        return session

    if session["pending_solve"]:
        _solve_observe_and_revise(session, solve_fn or deployment_workflow.solve_workflow)
        _touch(session)
        return session

    session["status"] = "complete"
    _touch(session)
    return session


def run_agent_session(session_id: str, solve_fn: SolveWorkflowFn | None = None) -> dict[str, Any]:
    session = get_agent_session(session_id)
    while session["status"] not in FINAL_STATUSES:
        before_iteration = int(session.get("iteration", 0))
        before_pending = bool(session.get("pending_solve"))
        step_agent_session(session_id, solve_fn=solve_fn)
        session = get_agent_session(session_id)
        if (
            session["status"] not in FINAL_STATUSES
            and before_iteration == int(session.get("iteration", 0))
            and before_pending == bool(session.get("pending_solve"))
            and session.get("current_workflow") is not None
        ):
            raise PlanningAgentError("Agent made no progress", {"session_id": session_id})
    return session


def run_agent(payload: dict[str, Any], solve_fn: SolveWorkflowFn | None = None) -> dict[str, Any]:
    session = create_agent_session(payload)
    return run_agent_session(session["id"], solve_fn=solve_fn)


def infer_task_type(goal: str, requested: Any | None = None) -> str:
    if requested not in (None, ""):
        return deployment_workflow.normalize_task_type(requested)
    text = goal.lower()
    if any(token in text for token in ("uav", "drone", "trajectory", "route", "path", "fly", "flight")):
        return "uav"
    if any(token in text for token in ("无人机", "航迹", "航线", "飞行", "路径")):
        return "uav"
    if any(token in text for token in ("irs", "ris", "reflecting surface", "reflector", "panel")):
        return "irs"
    if any(token in text for token in ("智能反射", "反射面", "反射板", "无源", "中继", "盲区增强")):
        return "irs"
    return "bs"


def parse_goal_constraints(goal: str) -> dict[str, Any]:
    text = goal.lower()
    constraints: dict[str, Any] = {}

    percent_match = re.search(r"(?<![\d.])(\d{1,3}(?:\.\d+)?)\s*%", text)
    if percent_match:
        value = float(percent_match.group(1))
        if 0.0 < value <= 100.0:
            constraints["target_coverage_ratio"] = value / 100.0

    dbm_match = re.search(r"(-?\d+(?:\.\d+)?)\s*d\s*b\s*m", text)
    if dbm_match:
        constraints["threshold_dbm"] = float(dbm_match.group(1))
    mean_match = re.search(r"(?:mean|average|avg)[^\d-]{0,30}(-?\d+(?:\.\d+)?)\s*d\s*b\s*m?", text)
    if mean_match:
        constraints["target_mean_quality"] = float(mean_match.group(1))
    worst_match = re.search(r"(?:worst|minimum|min|cell-edge|edge)[^\d-]{0,30}(-?\d+(?:\.\d+)?)\s*d\s*b\s*m?", text)
    if worst_match:
        constraints["target_worst_quality"] = float(worst_match.group(1))

    metric = None
    if "sinr" in text or "信干噪" in text:
        metric = "sinr"
    elif "snr" in text or "信噪" in text:
        metric = "snr"
    if metric:
        constraints["quality_metric"] = metric
        db_match = re.search(r"(-?\d+(?:\.\d+)?)\s*d\s*b(?!\s*m)", text)
        if db_match:
            constraints["threshold_db"] = float(db_match.group(1))

    node_limit = _extract_node_limit(text)
    if node_limit is not None:
        constraints["max_nodes"] = node_limit
    device_match = re.search(r"(\d+)\s*(?:bs|base stations?|irs|nodes?|基站|反射面|面板)", text)
    if "max_nodes" not in constraints and device_match:
        constraints["max_nodes"] = _clamp_int(device_match.group(1), 1, 1, 8)
    elif any(token in text for token in ("few", "minimum", "minimal", "少部署", "尽量少", "最少")):
        constraints["prefer_fewer_nodes"] = True

    if any(token in text for token in ("fast", "quick", "rough", "快速", "低时延")):
        constraints["compute_budget"] = "fast"
    elif any(token in text for token in ("quality", "accurate", "precise", "高精度", "高质量")):
        constraints["compute_budget"] = "quality"
    if any(
        token in text
        for token in (
            "relax constraints",
            "allow relaxation",
            "loosen constraints",
            "constraint relaxation",
            "\u5141\u8bb8\u653e\u5bbd",
            "\u653e\u5bbd",
            "\u653e\u677e\u7ea6\u675f",
            "\u964d\u4f4e\u7ea6\u675f",
        )
    ):
        constraints["allow_constraint_relaxation"] = True
    return constraints


def evaluate_result(result: dict[str, Any], workflow: dict[str, Any], constraints: dict[str, Any]) -> dict[str, Any]:
    task_type = workflow["task_type"]
    metrics = _extract_metrics(result, task_type)
    target_coverage = constraints.get("target_coverage_ratio")
    target_mean_quality = constraints.get("target_mean_quality")
    target_worst_quality = constraints.get("target_worst_quality")
    issues: list[dict[str, Any]] = []

    if target_coverage is not None and metrics.get("coverage_ratio") is not None:
        if float(metrics["coverage_ratio"]) + 1e-9 < float(target_coverage):
            issues.append(
                {
                    "code": "coverage_below_target",
                    "message": "Coverage is below the requested target.",
                    "observed": metrics["coverage_ratio"],
                    "target": target_coverage,
                }
            )

    mean_quality = _quality_metric_value(metrics, task_type, "mean")
    if target_mean_quality is not None and mean_quality is not None:
        if float(mean_quality) + 1e-9 < float(target_mean_quality):
            issues.append(
                {
                    "code": "mean_quality_below_target",
                    "message": "Mean quality is below the requested target.",
                    "observed": mean_quality,
                    "target": target_mean_quality,
                }
            )

    worst_quality = _quality_metric_value(metrics, task_type, "worst")
    if target_worst_quality is not None and worst_quality is not None:
        if float(worst_quality) + 1e-9 < float(target_worst_quality):
            issues.append(
                {
                    "code": "worst_quality_below_target",
                    "message": "Worst quality is below the requested target.",
                    "observed": worst_quality,
                    "target": target_worst_quality,
                }
            )

    if task_type == "irs" and result.get("diagnostics", {}).get("beneficial_deployment_found") is False:
        issues.append(
            {
                "code": "no_irs_lift",
                "message": "IRS deployment did not improve coverage or mean received power.",
                "observed": result.get("diagnostics", {}).get("mean_power_improvement_db"),
            }
        )

    if task_type == "uav":
        if metrics.get("min_quality_db") is not None and metrics.get("threshold_db") is not None:
            if float(metrics["min_quality_db"]) + 1e-9 < float(metrics["threshold_db"]):
                issues.append(
                    {
                        "code": "uav_quality_below_threshold",
                        "message": "The UAV path has a point below the wireless threshold.",
                        "observed": metrics["min_quality_db"],
                        "target": metrics["threshold_db"],
                    }
                )
        if int(metrics.get("feasible_cells") or 0) <= 0:
            issues.append({"code": "no_uav_feasible_cells", "message": "No feasible UAV grid cells were found."})
        optimizer_cfg = workflow["modules"]["optimizer"]["config"]
        if constraints.get("uav_path_smoothing") and not bool(optimizer_cfg.get("path_smoothing", False)):
            issues.append(
                {
                    "code": "uav_path_smoothing_requested",
                    "message": "Path smoothing is requested for UAV self-check.",
                }
            )
        if constraints.get("uav_refine_grid") and _uav_grid_refinement_candidate(workflow, constraints) is not None:
            issues.append(
                {
                    "code": "uav_grid_refinement_requested",
                    "message": "A finer UAV planning grid is available within the self-check compute guard.",
                }
            )

    satisfied = not issues
    return {
        "satisfied": satisfied,
        "metrics": metrics,
        "issues": issues,
        "summary": _evaluation_summary(task_type, metrics, issues),
        "revisable": bool(issues),
    }


def revise_workflow(
    workflow: dict[str, Any],
    result: dict[str, Any] | None,
    evaluation: dict[str, Any],
    constraints: dict[str, Any],
    iteration: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    revised = deepcopy(workflow)
    task_type = revised["task_type"]
    issues = {str(issue.get("code")) for issue in evaluation.get("issues", [])}
    actions: list[dict[str, Any]] = []

    if task_type in {"bs", "irs"} and (
        "coverage_below_target" in issues
        or "mean_quality_below_target" in issues
        or "worst_quality_below_target" in issues
        or "no_irs_lift" in issues
    ):
        optimizer = revised["modules"]["optimizer"]
        config = optimizer["config"]
        current_nodes = int(config.get("node_count", 1) or 1)
        max_nodes = int(constraints.get("max_nodes") or 3)
        if current_nodes < max_nodes:
            previous_budget = config.get("compute_budget")
            previous_optimizer = optimizer["id"]
            config["node_count"] = current_nodes + 1
            config["compute_budget"] = constraints.get("compute_budget") or "quality"
            optimizer["id"] = "optimizer.greedy_swap" if config["compute_budget"] == "quality" else "optimizer.greedy_multi_node"
            actions.append(
                _action(
                    "optimizer_strategy",
                    "optimizer.config.node_count",
                    f"Increased {task_type.upper()} node count from {current_nodes} to {config['node_count']}.",
                    "Adds an actual transmitting/reflecting node, so the optimization has more physical degrees of freedom.",
                    current_nodes,
                    config["node_count"],
                )
            )
            if previous_budget != config["compute_budget"]:
                actions.append(
                    _action(
                        "optimizer_strategy",
                        "optimizer.config.compute_budget",
                        f"Set compute budget to {config['compute_budget']}.",
                        "Uses a more suitable optimizer setting for a retry after unmet metrics.",
                        previous_budget,
                        config["compute_budget"],
                    )
                )
            if previous_optimizer != optimizer["id"]:
                actions.append(
                    _action(
                        "optimizer_strategy",
                        "optimizer.id",
                        f"Switched optimizer from {previous_optimizer} to {optimizer['id']}.",
                        "Selects a multi-node optimizer after node_count becomes greater than one.",
                        previous_optimizer,
                        optimizer["id"],
                    )
                )
        else:
            previous_budget = config.get("compute_budget")
            if constraints.get("compute_budget") != "fast" and previous_budget != "quality":
                config["compute_budget"] = "quality"
                actions.append(
                    _action(
                        "optimizer_strategy",
                        "optimizer.config.compute_budget",
                        "Set compute budget to quality.",
                        "Keeps the evaluation grid fixed while spending more effort on the configured search.",
                        previous_budget,
                        "quality",
                    )
                )
            if current_nodes > 1 and optimizer["id"] != "optimizer.greedy_swap":
                previous_optimizer = optimizer["id"]
                optimizer["id"] = "optimizer.greedy_swap"
                actions.append(
                    _action(
                        "optimizer_strategy",
                        "optimizer.id",
                        f"Switched optimizer from {previous_optimizer} to optimizer.greedy_swap.",
                        "Uses local candidate replacement for a quality-focused retry with the same node budget.",
                        previous_optimizer,
                        optimizer["id"],
                    )
                )
            candidate = revised["modules"]["candidate"]
            if candidate["id"] == "candidate.region_grid":
                constraints_cfg = candidate["config"].setdefault("region_constraints", {})
                spacing = _positive_float(constraints_cfg.get("candidate_spacing_m"))
                if spacing is not None and spacing > 0.1:
                    proposed_spacing = max(MIN_AUTOMATIC_CANDIDATE_SPACING_M, spacing * 0.75)
                    estimated_candidates = _estimate_candidate_count(candidate["config"].get("region", {}), proposed_spacing)
                    if proposed_spacing >= spacing - 1e-9:
                        actions.append(_candidate_spacing_floor_action("candidate.config.region_constraints.candidate_spacing_m", spacing))
                    elif estimated_candidates is not None and estimated_candidates > AUTOMATIC_CANDIDATE_COUNT_LIMIT:
                        actions.append(
                            _candidate_sampling_risk_action(
                                "candidate.config.region_constraints.candidate_spacing_m",
                                spacing,
                                proposed_spacing,
                                estimated_candidates,
                            )
                        )
                    else:
                        constraints_cfg["candidate_spacing_m"] = proposed_spacing
                        actions.append(
                            _action(
                                "candidate_sampling",
                                "candidate.config.region_constraints.candidate_spacing_m",
                                f"Densified candidate spacing from {spacing:.3g} m to {proposed_spacing:.3g} m.",
                                "Samples more possible deployment positions without changing the target receiver grid or metric definition.",
                                spacing,
                                proposed_spacing,
                            )
                        )
            elif candidate["id"] == "candidate.wall_grid":
                wall = candidate["config"].setdefault("wall", {})
                spacing = _positive_float(wall.get("candidate_spacing_m"))
                if spacing is not None and spacing > 0.1:
                    proposed_spacing = max(MIN_AUTOMATIC_CANDIDATE_SPACING_M, spacing * 0.75)
                    estimated_candidates = _estimate_wall_candidate_count(wall, proposed_spacing)
                    if proposed_spacing >= spacing - 1e-9:
                        actions.append(_candidate_spacing_floor_action("candidate.config.wall.candidate_spacing_m", spacing))
                    elif estimated_candidates is not None and estimated_candidates > AUTOMATIC_CANDIDATE_COUNT_LIMIT:
                        actions.append(
                            _candidate_sampling_risk_action(
                                "candidate.config.wall.candidate_spacing_m",
                                spacing,
                                proposed_spacing,
                                estimated_candidates,
                            )
                        )
                    else:
                        wall["candidate_spacing_m"] = proposed_spacing
                        actions.append(
                            _action(
                                "candidate_sampling",
                                "candidate.config.wall.candidate_spacing_m",
                                f"Densified wall candidate spacing from {spacing:.3g} m to {proposed_spacing:.3g} m.",
                                "Samples more legal wall-mounted positions while preserving target and propagation settings.",
                                spacing,
                                proposed_spacing,
                            )
                        )
            if any(action.get("requires_user") for action in actions):
                review_actions = [action for action in actions if action.get("requires_user")]
                if max_nodes < 8 and not any(action.get("parameter") == "optimizer.config.node_count" for action in review_actions):
                    review_actions.append(_node_budget_review_action(task_type, current_nodes, max_nodes))
                return workflow, review_actions
            if optimizer["id"] == "optimizer.greedy_swap":
                rounds = _clamp_int(config.get("max_swap_rounds"), 2, 0, 10)
                if rounds < 4:
                    config["max_swap_rounds"] = rounds + 1
                    actions.append(
                        _action(
                            "optimizer_strategy",
                            "optimizer.config.max_swap_rounds",
                            f"Increased greedy-swap rounds from {rounds} to {config['max_swap_rounds']}.",
                            "Searches the same candidate set more thoroughly without changing constraints or evaluation resolution.",
                            rounds,
                            config["max_swap_rounds"],
                        )
                    )
            if not actions:
                actions.append(_node_budget_review_action(task_type, current_nodes, max_nodes))

    if task_type == "uav" and (
        "uav_quality_below_threshold" in issues
        or "mean_quality_below_target" in issues
        or "worst_quality_below_target" in issues
        or "no_uav_feasible_cells" in issues
        or "uav_path_smoothing_requested" in issues
        or "uav_grid_refinement_requested" in issues
    ):
        optimizer_cfg = revised["modules"]["optimizer"]["config"]
        if "uav_path_smoothing_requested" in issues:
            optimizer_cfg["path_smoothing"] = True
            actions.append(
                _action(
                    "uav_path_refinement",
                    "optimizer.config.path_smoothing",
                    "Enabled UAV path shortcut smoothing.",
                    "Removes unnecessary grid-polyline turns when a straight segment remains inside feasible cells.",
                    False,
                    True,
                )
            )
        elif "uav_grid_refinement_requested" in issues:
            action = _apply_uav_grid_refinement(revised, constraints)
            if action is not None:
                actions.append(action)
        if constraints.get("allow_constraint_relaxation") and "no_uav_feasible_cells" in issues:
            constraints_cfg = revised["modules"]["candidate"]["config"].setdefault("constraints", {})
            clearance = _positive_float(constraints_cfg.get("min_structure_clearance_m"))
            if clearance is not None and clearance > 0:
                constraints_cfg["min_structure_clearance_m"] = max(0.0, clearance * 0.5)
                actions.append(
                    _action(
                        "constraint_relaxation",
                        "candidate.config.constraints.min_structure_clearance_m",
                        (
                            "Relaxed UAV structure clearance from "
                            f"{clearance:.3g} m to {constraints_cfg['min_structure_clearance_m']:.3g} m."
                        ),
                        "This changes feasibility constraints, so it is only allowed when the user explicitly permits relaxation.",
                        clearance,
                        constraints_cfg["min_structure_clearance_m"],
                    )
                )

    if actions:
        revised["explanation"] = "Agent revision after observing run metrics: " + _format_action_summary(actions)
        return deployment_workflow.normalize_workflow(revised), actions
    return workflow, []


def _build_initial_workflow(session: dict[str, Any]) -> dict[str, Any]:
    starting_workflow = session.get("starting_workflow")
    if isinstance(starting_workflow, dict):
        raw = deepcopy(starting_workflow)
        raw["task_type"] = session["task_type"]
        raw["scene"] = session["scene"]
        raw["requirement"] = session["goal"]
        workflow = deployment_workflow.normalize_workflow(raw, infer_spatial_hints=True)
    else:
        workflow = deployment_workflow.default_workflow(session["task_type"], session["scene"])
        workflow["requirement"] = session["goal"]
        workflow = deployment_workflow.normalize_workflow(workflow, infer_spatial_hints=True)
    return _apply_goal_constraints(workflow, session["constraints"])


def _apply_goal_constraints(workflow: dict[str, Any], constraints: dict[str, Any]) -> dict[str, Any]:
    revised = deepcopy(workflow)
    task_type = revised["task_type"]
    optimizer = revised["modules"]["optimizer"]["config"]
    if constraints.get("compute_budget"):
        optimizer["compute_budget"] = constraints["compute_budget"]
    if constraints.get("max_nodes"):
        optimizer["node_count"] = min(int(optimizer.get("node_count", 1) or 1), int(constraints["max_nodes"]))

    if task_type == "uav":
        candidate = revised["modules"]["candidate"]["config"].setdefault("constraints", {})
        if constraints.get("quality_metric") in {"snr", "sinr"}:
            candidate["quality_metric"] = constraints["quality_metric"]
        if constraints.get("threshold_db") is not None:
            candidate["threshold_db"] = constraints["threshold_db"]
    else:
        target_region = revised["modules"]["target"]["config"].setdefault("target_region", {})
        if constraints.get("threshold_dbm") is not None:
            target_region["threshold_dbm"] = constraints["threshold_dbm"]
    return deployment_workflow.normalize_workflow(revised)


def _solve_observe_and_revise(session: dict[str, Any], solve_fn: SolveWorkflowFn) -> None:
    workflow = session["current_workflow"]
    session["status"] = "running"
    _add_event(
        session,
        "action",
        f"Run attempt {session['iteration'] + 1}",
        _workflow_summary(workflow),
        {"workflow": workflow},
    )
    try:
        result = solve_fn(workflow)
    except Exception as exc:  # pragma: no cover - exact solver failures are backend-specific
        session["iteration"] += 1
        _add_event(
            session,
            "error",
            "Solver failed",
            str(exc),
            {"details": getattr(exc, "details", None), "attempt": session["iteration"]},
        )
        if session["iteration"] < session["max_iterations"]:
            revised, actions = _revise_after_error(workflow, exc, session["constraints"])
            if actions:
                if not _has_mutating_actions(actions):
                    session["pending_solve"] = False
                    session["status"] = "needs_review"
                    session["final_report"] = f"Agent stopped after solver error: {_format_action_summary(actions)}"
                    _add_event(
                        session,
                        "final",
                        "User approval required after solver error",
                        session["final_report"],
                        {"actions": actions, "attempt": session["iteration"]},
                    )
                    return
                session["current_workflow"] = revised
                session["pending_solve"] = True
                session["status"] = "planned"
                _add_event(
                    session,
                    "revision",
                    "Workflow revised after solver error",
                    _format_action_summary(actions),
                    {"actions": actions, "workflow": revised},
                )
                return
        session["pending_solve"] = False
        session["status"] = "failed"
        session["final_report"] = f"Agent stopped because the solver failed: {exc}"
        return

    result.setdefault("workflow", workflow)
    session["latest_result"] = result
    session["iteration"] += 1
    metrics = _extract_metrics(result, workflow["task_type"])
    _add_event(session, "observation", "Solver result observed", _metrics_summary(workflow["task_type"], metrics), {"metrics": metrics})
    evaluation = evaluate_result(result, workflow, session["constraints"])
    session["evaluation"] = evaluation
    if workflow["task_type"] == "uav":
        _update_uav_incumbent(session, workflow, result, evaluation)
    elif workflow["task_type"] in {"bs", "irs"}:
        _update_metric_incumbent(session, workflow, result, evaluation)
    _add_event(session, "evaluation", "Result evaluated", evaluation["summary"], {"evaluation": evaluation})

    if workflow["task_type"] == "uav" and _uav_grid_refinement_regressed(session, evaluation):
        _restore_uav_incumbent(session)
        session["evaluation"] = _accepted_uav_evaluation(session["evaluation"])
        session["pending_solve"] = False
        session["status"] = "complete"
        session["final_report"] = (
            f"{_final_report(session)} Latest grid refinement did not improve the feasible UAV route, "
            "so the agent retained the best route found."
        ).strip()
        _add_event(
            session,
            "final",
            "UAV grid refinement stopped",
            session["final_report"],
            {"result_task_id": (session.get("latest_result") or result).get("task_id")},
        )
        return

    if evaluation["satisfied"]:
        _restore_uav_incumbent(session)
        _restore_metric_incumbent(session)
        session["pending_solve"] = False
        session["status"] = "complete"
        session["final_report"] = _final_report(session)
        _add_event(
            session,
            "final",
            "Agent completed",
            session["final_report"],
            {"result_task_id": (session.get("latest_result") or result).get("task_id")},
        )
        return

    if session["iteration"] >= session["max_iterations"]:
        if workflow["task_type"] == "uav" and _uav_has_only_optional_issues(evaluation):
            _restore_uav_incumbent(session)
            session["evaluation"] = _accepted_uav_evaluation(session["evaluation"])
            session["pending_solve"] = False
            session["status"] = "complete"
            session["final_report"] = (
                f"{_final_report(session)} Self-check budget reached; retained the best feasible UAV route found."
            ).strip()
            _add_event(
                session,
                "final",
                "Best UAV route retained",
                session["final_report"],
                {"result_task_id": (session.get("latest_result") or result).get("task_id")},
            )
            return
        _restore_metric_incumbent(session)
        session["pending_solve"] = False
        session["status"] = "needs_review"
        session["final_report"] = _final_report(session)
        actions = _continuation_review_actions(workflow, evaluation, session["constraints"])
        if actions:
            session["final_report"] = f"{session['final_report']} {_format_action_summary(actions)}".strip()
        _add_event(
            session,
            "final",
            "Agent stopped for review",
            session["final_report"],
            {"actions": actions, "result_task_id": result.get("task_id")},
        )
        return

    revised, actions = revise_workflow(workflow, result, evaluation, session["constraints"], session["iteration"])
    if not actions:
        _restore_metric_incumbent(session)
        session["pending_solve"] = False
        session["status"] = "needs_review"
        session["final_report"] = _final_report(session)
        _add_event(session, "final", "No safe automatic revision found", session["final_report"], {"result_task_id": result.get("task_id")})
        return
    if not _has_mutating_actions(actions):
        _restore_metric_incumbent(session)
        session["pending_solve"] = False
        session["status"] = "needs_review"
        session["final_report"] = f"{_final_report(session)} {_format_action_summary(actions)}".strip()
        _add_event(
            session,
            "final",
            "User approval required",
            session["final_report"],
            {"actions": actions, "result_task_id": result.get("task_id")},
        )
        return

    session["current_workflow"] = revised
    session["pending_solve"] = True
    session["status"] = "planned"
    _add_event(session, "revision", "Workflow revised", _format_action_summary(actions), {"actions": actions, "workflow": revised})


def _revise_after_error(workflow: dict[str, Any], exc: Exception, constraints: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    message = str(exc).lower()
    revised = deepcopy(workflow)
    actions: list[dict[str, Any]] = []
    if "too large" in message or "increase receiver cell size" in message:
        ckm_plan = revised["modules"]["ckm"]["config"].setdefault("ckm_plan", {})
        cell_size = _positive_float(ckm_plan.get("cell_size_m")) or 0.5
        ckm_plan["cell_size_m"] = cell_size * 1.5
        actions.append(
            _action(
                "compute_budget_fallback",
                "ckm.config.ckm_plan.cell_size_m",
                f"Increased grid cell size from {cell_size:.3g} m to {ckm_plan['cell_size_m']:.3g} m to fit the compute budget.",
                "This is only used after the solver reports an over-large grid; it is not used to claim better coverage.",
                cell_size,
                ckm_plan["cell_size_m"],
            )
        )
    elif revised.get("task_type") == "uav" and constraints.get("uav_refine_grid") and (
        "snap_radius_m" in message
        or "no uav path satisfies" in message
        or "no feasible uav cells" in message
    ):
        action = _apply_uav_grid_refinement(revised, constraints)
        if action is not None:
            actions.append(action)
    elif constraints.get("allow_constraint_relaxation") and "snap_radius_m" in message:
        optimizer = revised["modules"]["optimizer"]["config"]
        snap = _positive_float(optimizer.get("snap_radius_m"))
        if snap is not None:
            optimizer["snap_radius_m"] = snap * 1.5
            actions.append(
                _action(
                    "constraint_relaxation",
                    "optimizer.config.snap_radius_m",
                    f"Expanded UAV snap radius from {snap:.3g} m to {optimizer['snap_radius_m']:.3g} m.",
                    "This permits a control point to move farther to a feasible grid cell, so it requires explicit relaxation permission.",
                    snap,
                    optimizer["snap_radius_m"],
                )
            )
    elif constraints.get("allow_constraint_relaxation") and (
        ("no " in message and "candidate" in message)
        or "no feasible uav cells" in message
        or "no uav path satisfies" in message
    ):
        candidate = revised["modules"]["candidate"]["config"]
        clearance_key = "min_structure_clearance_m"
        configs: list[tuple[str, dict[str, Any]]] = []
        if revised["task_type"] == "uav":
            configs.append(("candidate.config.constraints.min_structure_clearance_m", candidate.setdefault("constraints", {})))
        else:
            configs.extend(
                [
                    ("candidate.config.region_constraints.min_structure_clearance_m", candidate.setdefault("region_constraints", {})),
                    ("candidate.config.wall.min_structure_clearance_m", candidate.setdefault("wall", {})),
                ]
            )
        for parameter, cfg in configs:
            clearance = _positive_float(cfg.get(clearance_key))
            if clearance is not None and clearance > 0:
                cfg[clearance_key] = max(0.0, clearance * 0.5)
                actions.append(
                    _action(
                        "constraint_relaxation",
                        parameter,
                        f"Relaxed structure clearance from {clearance:.3g} m to {cfg[clearance_key]:.3g} m.",
                        "This changes candidate/flight feasibility constraints, so it is only allowed when the user explicitly permits relaxation.",
                        clearance,
                        cfg[clearance_key],
                    )
                )
                break
    if actions:
        revised["explanation"] = "Agent revision after solver error: " + _format_action_summary(actions)
        return deployment_workflow.normalize_workflow(revised), actions
    return workflow, []


def _continuation_review_actions(
    workflow: dict[str, Any],
    evaluation: dict[str, Any],
    constraints: dict[str, Any],
) -> list[dict[str, Any]]:
    task_type = workflow["task_type"]
    issues = {str(issue.get("code")) for issue in evaluation.get("issues", [])}
    if task_type not in {"bs", "irs"} or not (
        "coverage_below_target" in issues
        or "mean_quality_below_target" in issues
        or "worst_quality_below_target" in issues
        or "no_irs_lift" in issues
    ):
        return []
    config = workflow["modules"]["optimizer"]["config"]
    current_nodes = int(config.get("node_count", 1) or 1)
    max_nodes = int(constraints.get("max_nodes") or current_nodes or 1)
    if max_nodes < 8:
        return [_node_budget_review_action(task_type, current_nodes, max_nodes)]
    return [
        _action(
            "user_review_required",
            "agent.max_iterations",
            "Maximum self-check attempts were reached; continuing requires user approval.",
            "The automatic attempt budget has been exhausted, so the agent should not keep searching without confirmation.",
            None,
            None,
            mutates=False,
            requires_user=True,
            approval_label="Continue one more self-check attempt",
        )
    ]


def _uav_grid_refinement_candidate(workflow: dict[str, Any], constraints: dict[str, Any]) -> tuple[float, int] | None:
    if workflow.get("task_type") != "uav":
        return None
    ckm_plan = workflow["modules"]["ckm"]["config"].get("ckm_plan", {})
    current = _positive_float(ckm_plan.get("cell_size_m"))
    if current is None or current <= 0.05:
        return None
    proposed = max(0.05, current * 0.75)
    if proposed >= current - 1e-9:
        return None
    candidate_cfg = workflow["modules"]["candidate"]["config"]
    estimated = _estimate_candidate_count(candidate_cfg.get("planning_region", {}), proposed)
    limit = int(constraints.get("uav_max_grid_cells") or 240_000)
    if estimated is not None and estimated > limit:
        return None
    return proposed, int(estimated or 0)


def _apply_uav_grid_refinement(workflow: dict[str, Any], constraints: dict[str, Any]) -> dict[str, Any] | None:
    candidate = _uav_grid_refinement_candidate(workflow, constraints)
    if candidate is None:
        return _action(
            "user_review_required",
            "ckm.config.ckm_plan.cell_size_m",
            "A finer UAV planning grid would exceed the configured compute guard.",
            "Grid refinement can improve path resolution but increases radio-map cells and runtime.",
            None,
            None,
            mutates=False,
            requires_user=True,
            approval_label="Review UAV grid refinement manually",
        )
    proposed, estimated = candidate
    ckm_plan = workflow["modules"]["ckm"]["config"].setdefault("ckm_plan", {})
    before = _positive_float(ckm_plan.get("cell_size_m")) or proposed
    ckm_plan["cell_size_m"] = proposed
    return _action(
        "uav_grid_refinement",
        "ckm.config.ckm_plan.cell_size_m",
        f"Refined UAV planning grid from {before:.3g} m to {proposed:.3g} m.",
        f"Uses a finer feasible grid to search for a shorter or smoother route; estimated cells {estimated}.",
        before,
        proposed,
    )


def _node_budget_review_action(task_type: str, current_nodes: int, max_nodes: int) -> dict[str, Any]:
    approved_nodes = min(max(max_nodes + 1, current_nodes + 1), 8)
    return _action(
        "user_review_required",
        "optimizer.config.node_count",
        (
            f"Node limit is {max_nodes}; adding more {task_type.upper()} nodes may be needed "
            "but requires user approval."
        ),
        "The agent treats the configured node count as a hard deployment budget.",
        current_nodes,
        approved_nodes,
        mutates=False,
        requires_user=True,
        approval_label=(
            f"Approve {approved_nodes} {task_type.upper()} nodes and continue"
            if approved_nodes > current_nodes
            else "Review node budget manually"
        ),
    )


def _action(
    category: str,
    parameter: str,
    summary: str,
    rationale: str,
    before: Any = None,
    after: Any = None,
    *,
    mutates: bool = True,
    requires_user: bool = False,
    approval_label: str | None = None,
) -> dict[str, Any]:
    action = {
        "category": category,
        "parameter": parameter,
        "summary": summary,
        "rationale": rationale,
        "before": before,
        "after": after,
        "mutates": mutates,
        "requires_user": requires_user,
    }
    if approval_label:
        action["approval_label"] = approval_label
    return action


def _candidate_spacing_floor_action(parameter: str, spacing: float) -> dict[str, Any]:
    return _action(
        "user_review_required",
        parameter,
        f"Candidate spacing is already at the automatic lower bound ({spacing:.3g} m).",
        "Further densification can make candidate generation expensive and should be approved explicitly.",
        spacing,
        spacing,
        mutates=False,
        requires_user=True,
        approval_label="Review candidate spacing manually",
    )


def _candidate_sampling_risk_action(parameter: str, before: float, after: float, estimated_candidates: int) -> dict[str, Any]:
    return _action(
        "candidate_sampling_risk",
        parameter,
        (
            f"Densifying candidate spacing from {before:.3g} m to {after:.3g} m would estimate "
            f"about {estimated_candidates} generated candidates; user approval is required."
        ),
        "Large candidate sets can greatly increase CKM construction and optimizer runtime.",
        before,
        after,
        mutates=False,
        requires_user=True,
        approval_label=f"Approve {after:.3g} m spacing and continue",
    )


def _has_mutating_actions(actions: list[dict[str, Any]]) -> bool:
    return any(bool(action.get("mutates", True)) for action in actions)


def _format_action_summary(actions: list[dict[str, Any]]) -> str:
    return " ".join(f"[{action.get('category', 'action')}] {action.get('summary', '')}" for action in actions).strip()


def _extract_metrics(result: dict[str, Any], task_type: str) -> dict[str, Any]:
    if task_type == "uav":
        return deepcopy(result.get("metrics", {}))
    metrics = deepcopy(result.get("best", {}).get("validation_metrics", {}))
    if task_type == "irs":
        metrics["baseline_coverage_ratio"] = result.get("baseline_metrics", {}).get("coverage_ratio")
        metrics["coverage_gain"] = metrics.get("coverage_gain", 0.0)
        metrics["mean_power_improvement_db"] = result.get("diagnostics", {}).get("mean_power_improvement_db")
        metrics["beneficial_deployment_found"] = result.get("diagnostics", {}).get("beneficial_deployment_found")
    return metrics


def _update_metric_incumbent(
    session: dict[str, Any],
    workflow: dict[str, Any],
    result: dict[str, Any],
    evaluation: dict[str, Any],
) -> None:
    task_type = workflow.get("task_type")
    if task_type not in {"bs", "irs"}:
        return
    metrics = _extract_metrics(result, str(task_type))
    if not metrics:
        return
    incumbent = session.get("metric_incumbent")
    if isinstance(incumbent, dict) and not _planning_metrics_better(
        metrics,
        incumbent.get("metrics", {}),
        str(task_type),
        session.get("constraints", {}),
        workflow,
    ):
        return
    session["metric_incumbent"] = {
        "result": deepcopy(result),
        "workflow": deepcopy(workflow),
        "evaluation": deepcopy(evaluation),
        "metrics": deepcopy(metrics),
        "attempt": int(session.get("iteration", 0)),
    }


def _restore_metric_incumbent(session: dict[str, Any]) -> bool:
    task_type = str(session.get("task_type", ""))
    if task_type not in {"bs", "irs"}:
        return False
    incumbent = session.get("metric_incumbent")
    latest = session.get("latest_result")
    if not isinstance(incumbent, dict) or not isinstance(latest, dict):
        return False
    latest_metrics = _extract_metrics(latest, task_type)
    if not _planning_metrics_better(
        incumbent.get("metrics", {}),
        latest_metrics,
        task_type,
        session.get("constraints", {}),
        incumbent.get("workflow", {}),
    ):
        return False
    session["latest_result"] = deepcopy(incumbent["result"])
    session["current_workflow"] = deepcopy(incumbent["workflow"])
    session["evaluation"] = deepcopy(incumbent["evaluation"])
    metrics = incumbent.get("metrics", {})
    _add_event(
        session,
        "selection",
        f"Earlier {task_type.upper()} result kept",
        (
            f"Retained attempt {int(incumbent.get('attempt') or 0)} because it has the best "
            f"self-check metrics so far: {_metrics_summary(task_type, metrics)}."
        ),
        {"metrics": metrics, "result_task_id": incumbent.get("result", {}).get("task_id")},
    )
    return True


def _planning_metrics_better(
    candidate: dict[str, Any],
    incumbent: dict[str, Any],
    task_type: str,
    constraints: dict[str, Any],
    workflow: dict[str, Any],
) -> bool:
    return _planning_metric_score(candidate, task_type, constraints, workflow) > _planning_metric_score(
        incumbent, task_type, constraints, workflow
    )


def _planning_metric_score(
    metrics: dict[str, Any],
    task_type: str,
    constraints: dict[str, Any],
    workflow: dict[str, Any],
) -> tuple[float, ...]:
    margins: list[float] = []
    coverage = _float_or_none(metrics.get("coverage_ratio"))
    target_coverage = _float_or_none(constraints.get("target_coverage_ratio"))
    if coverage is not None and target_coverage is not None:
        margins.append((coverage - target_coverage) * 100.0)
    mean_quality = _quality_metric_value(metrics, task_type, "mean")
    target_mean = _float_or_none(constraints.get("target_mean_quality"))
    if mean_quality is not None and target_mean is not None:
        margins.append(mean_quality - target_mean)
    worst_quality = _quality_metric_value(metrics, task_type, "worst")
    target_worst = _float_or_none(constraints.get("target_worst_quality"))
    if worst_quality is not None and target_worst is not None:
        margins.append(worst_quality - target_worst)

    objective = ""
    try:
        objective = str(workflow["modules"]["optimizer"]["config"].get("objective", ""))
    except (KeyError, TypeError, AttributeError):
        objective = ""
    fallback = _objective_metric_score(metrics, objective, task_type)
    satisfied_count = float(sum(1 for margin in margins if margin >= -1e-9))
    all_satisfied = not margins or satisfied_count == float(len(margins))
    min_margin = min(margins) if margins else 0.0
    total_margin = sum(margins) if margins else 0.0
    if all_satisfied:
        return (1.0, *fallback, min_margin, total_margin)
    return (0.0, satisfied_count, min_margin, total_margin, *fallback)


def _objective_metric_score(metrics: dict[str, Any], objective: str, task_type: str) -> tuple[float, ...]:
    coverage = _score_float(metrics.get("coverage_ratio"))
    coverage_gain = _score_float(metrics.get("coverage_gain"))
    newly_covered = _score_float(metrics.get("newly_covered_cells"))
    mean_power = _score_float(metrics.get("mean_rx_power_dbm"))
    worst_power = _score_float(metrics.get("worst_rx_power_dbm"))
    p10_power = _score_float(metrics.get("p10_rx_power_dbm"))
    if objective == "maximize_mean_power":
        return (mean_power, coverage, p10_power, worst_power)
    if objective == "maximize_worst_power":
        return (worst_power, p10_power, coverage, mean_power)
    if task_type == "irs":
        return (coverage, coverage_gain, newly_covered, p10_power, mean_power, worst_power)
    return (coverage, p10_power, mean_power, worst_power)


def _score_float(value: Any) -> float:
    parsed = _float_or_none(value)
    return -1e18 if parsed is None else parsed


def _update_uav_incumbent(
    session: dict[str, Any],
    workflow: dict[str, Any],
    result: dict[str, Any],
    evaluation: dict[str, Any],
) -> None:
    metrics = _extract_metrics(result, "uav")
    if not _uav_result_is_feasible(metrics):
        return
    incumbent = session.get("uav_incumbent")
    if incumbent is not None and not _uav_metrics_better(metrics, incumbent.get("metrics", {})):
        return
    session["uav_incumbent"] = {
        "result": deepcopy(result),
        "workflow": deepcopy(workflow),
        "evaluation": deepcopy(evaluation),
        "metrics": deepcopy(metrics),
        "attempt": int(session.get("iteration", 0)),
    }


def _restore_uav_incumbent(session: dict[str, Any]) -> bool:
    incumbent = session.get("uav_incumbent")
    latest = session.get("latest_result")
    if not isinstance(incumbent, dict) or not isinstance(latest, dict):
        return False
    latest_metrics = _extract_metrics(latest, "uav")
    if not _uav_metrics_better(incumbent.get("metrics", {}), latest_metrics):
        return False
    session["latest_result"] = deepcopy(incumbent["result"])
    session["current_workflow"] = deepcopy(incumbent["workflow"])
    session["evaluation"] = deepcopy(incumbent["evaluation"])
    metrics = incumbent.get("metrics", {})
    _add_event(
        session,
        "selection",
        "Earlier UAV route kept",
        (
            f"Retained attempt {int(incumbent.get('attempt') or 0)} because it has the best feasible "
            f"route so far: {_metrics_summary('uav', metrics)}."
        ),
        {"metrics": metrics, "result_task_id": incumbent.get("result", {}).get("task_id")},
    )
    return True


def _uav_result_is_feasible(metrics: dict[str, Any]) -> bool:
    distance = _positive_float(metrics.get("path_distance_m"))
    if distance is None:
        return False
    if int(metrics.get("feasible_cells") or 0) <= 0:
        return False
    minimum = _float_or_none(metrics.get("min_quality_db"))
    threshold = _float_or_none(metrics.get("threshold_db"))
    return minimum is None or threshold is None or minimum + 1e-9 >= threshold


def _uav_metrics_better(candidate: dict[str, Any], incumbent: dict[str, Any]) -> bool:
    candidate_distance = _positive_float(candidate.get("path_distance_m"))
    incumbent_distance = _positive_float(incumbent.get("path_distance_m"))
    if candidate_distance is None:
        return False
    if incumbent_distance is None:
        return True
    if candidate_distance < incumbent_distance - 1e-6:
        return True
    if candidate_distance > incumbent_distance + 1e-6:
        return False

    candidate_turns = int(candidate.get("turn_count") or 0)
    incumbent_turns = int(incumbent.get("turn_count") or 0)
    if candidate_turns != incumbent_turns:
        return candidate_turns < incumbent_turns

    candidate_angle = _positive_float(candidate.get("total_turn_angle_deg")) or 0.0
    incumbent_angle = _positive_float(incumbent.get("total_turn_angle_deg")) or 0.0
    if abs(candidate_angle - incumbent_angle) > 1e-6:
        return candidate_angle < incumbent_angle

    return int(candidate.get("waypoint_count") or 0) < int(incumbent.get("waypoint_count") or 0)


def _uav_has_only_optional_issues(evaluation: dict[str, Any]) -> bool:
    issues = {str(issue.get("code")) for issue in evaluation.get("issues", [])}
    return bool(issues) and issues.issubset(UAV_OPTIONAL_IMPROVEMENT_ISSUES)


def _uav_grid_refinement_regressed(session: dict[str, Any], evaluation: dict[str, Any]) -> bool:
    if not _uav_has_only_optional_issues(evaluation):
        return False
    incumbent = session.get("uav_incumbent")
    latest = session.get("latest_result")
    current_workflow = session.get("current_workflow")
    if not isinstance(incumbent, dict) or not isinstance(latest, dict) or not isinstance(current_workflow, dict):
        return False
    incumbent_workflow = incumbent.get("workflow")
    if not isinstance(incumbent_workflow, dict):
        return False
    current_cell = _workflow_uav_cell_size(current_workflow)
    incumbent_cell = _workflow_uav_cell_size(incumbent_workflow)
    if current_cell is None or incumbent_cell is None or current_cell >= incumbent_cell - 1e-9:
        return False
    latest_metrics = _extract_metrics(latest, "uav")
    return not _uav_metrics_better(latest_metrics, incumbent.get("metrics", {}))


def _workflow_uav_cell_size(workflow: dict[str, Any]) -> float | None:
    try:
        return _positive_float(workflow["modules"]["ckm"]["config"]["ckm_plan"]["cell_size_m"])
    except (KeyError, TypeError):
        return None


def _accepted_uav_evaluation(evaluation: dict[str, Any]) -> dict[str, Any]:
    accepted = deepcopy(evaluation)
    metrics = accepted.get("metrics", {})
    accepted["satisfied"] = True
    accepted["revisable"] = False
    accepted["issues"] = []
    accepted["summary"] = _evaluation_summary("uav", metrics, [])
    return accepted


def _quality_metric_value(metrics: dict[str, Any], task_type: str, kind: str) -> float | None:
    key = None
    if task_type == "uav":
        key = "mean_quality_db" if kind == "mean" else "min_quality_db"
    elif kind == "mean":
        key = "mean_rx_power_dbm"
    elif kind == "worst":
        key = "worst_rx_power_dbm"
    value = metrics.get(key) if key else None
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _evaluation_summary(task_type: str, metrics: dict[str, Any], issues: list[dict[str, Any]]) -> str:
    prefix = _metrics_summary(task_type, metrics)
    if not issues:
        return f"{prefix}. Requirements satisfied."
    return f"{prefix}. Issues: " + "; ".join(str(issue.get("message")) for issue in issues)


def _metrics_summary(task_type: str, metrics: dict[str, Any]) -> str:
    if task_type == "uav":
        return (
            f"path {float(metrics.get('path_distance_m') or 0.0):.2f} m, "
            f"min {str(metrics.get('quality_metric') or 'quality').upper()} "
            f"{float(metrics.get('min_quality_db') or 0.0):.2f} dB, "
            f"feasible cells {int(metrics.get('feasible_cells') or 0)}"
        )
    coverage = metrics.get("coverage_ratio")
    worst = metrics.get("worst_rx_power_dbm")
    mean = metrics.get("mean_rx_power_dbm")
    coverage_text = "coverage unknown" if coverage is None else f"coverage {float(coverage) * 100:.1f}%"
    worst_text = "worst unknown" if worst is None else f"worst {float(worst):.2f}"
    mean_text = "mean unknown" if mean is None else f"mean {float(mean):.2f}"
    metric = str(metrics.get("quality_metric") or "rx_power")
    unit = "dBm" if metric == "rx_power" else "dB"
    return f"{coverage_text}, {mean_text} {unit}, {worst_text} {unit}"


def _workflow_summary(workflow: dict[str, Any]) -> str:
    modules = workflow.get("modules", {})
    chain = " -> ".join(
        str(modules.get(stage, {}).get("id", stage))
        for stage in ("target", "candidate", "ckm", "optimizer")
    )
    return f"{workflow.get('task_type', '').upper()} workflow on scene {workflow.get('scene')}: {chain}"


def _final_report(session: dict[str, Any]) -> str:
    evaluation = session.get("evaluation") or {}
    status = "satisfied" if evaluation.get("satisfied") else "needs review"
    return (
        f"Agent finished after {session.get('iteration', 0)} solve attempt(s); "
        f"status: {status}. {evaluation.get('summary', '')}"
    ).strip()


def _add_event(session: dict[str, Any], event_type: str, title: str, summary: str, details: Any | None = None) -> None:
    session["events"].append(
        {
            "index": len(session["events"]) + 1,
            "type": event_type,
            "title": title,
            "summary": summary,
            "details": details,
            "created_at": _now(),
        }
    )
    _touch(session)


def _clean_constraints(raw: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "target_coverage_ratio",
        "threshold_dbm",
        "threshold_db",
        "target_mean_quality",
        "target_worst_quality",
        "quality_metric",
        "max_nodes",
        "prefer_fewer_nodes",
        "compute_budget",
        "allow_constraint_relaxation",
        "uav_refine_grid",
        "uav_path_smoothing",
        "uav_max_grid_cells",
    }
    return {key: value for key, value in raw.items() if key in allowed}


def _clean_prior_incumbent(raw: Any, task_type: str, constraints: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    result = raw.get("result")
    workflow = raw.get("workflow")
    if not isinstance(result, dict) or not isinstance(workflow, dict):
        return None
    if str(workflow.get("task_type") or task_type) != task_type:
        return None
    metrics = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else _extract_metrics(result, task_type)
    if task_type == "uav" and not _uav_result_is_feasible(metrics):
        return None
    if task_type in {"bs", "irs"} and not metrics:
        return None
    evaluation = raw.get("evaluation") if isinstance(raw.get("evaluation"), dict) else evaluate_result(result, workflow, constraints)
    try:
        attempt = int(raw.get("attempt") or 0)
    except (TypeError, ValueError):
        attempt = 0
    return {
        "result": deepcopy(result),
        "workflow": deepcopy(workflow),
        "evaluation": deepcopy(evaluation),
        "metrics": deepcopy(metrics),
        "attempt": attempt,
    }


def _extract_node_limit(text: str) -> int | None:
    node_words = r"(?:bs|base stations?|irs|nodes?|\u57fa\u7ad9|\u53cd\u5c04\u9762|\u9762\u677f|\u8282\u70b9)"
    quantifier = r"(?P<count>\d+|one|two|three|four|five|six|seven|eight|\u4e00|\u4e8c|\u4e24|\u4e09|\u56db|\u4e94|\u516d|\u4e03|\u516b)"
    limit_prefix = r"(?:at\s+most|up\s+to|no\s+more\s+than|max(?:imum)?|\u6700\u591a|\u81f3\u591a|\u4e0d\u8d85\u8fc7|\u4e0a\u9650)"
    patterns = [
        rf"{limit_prefix}\s*{quantifier}\s*(?:\u4e2a|\u53f0|\u5ea7|\u9762)?\s*{node_words}",
        rf"{quantifier}\s*(?:\u4e2a|\u53f0|\u5ea7|\u9762)?\s*{node_words}",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return _clamp_int(_numeric_word(match.group("count")), 1, 1, 8)
    return None


def _numeric_word(value: Any) -> int | str:
    text = str(value).strip().lower()
    return {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "\u4e00": 1,
        "\u4e8c": 2,
        "\u4e24": 2,
        "\u4e09": 3,
        "\u56db": 4,
        "\u4e94": 5,
        "\u516d": 6,
        "\u4e03": 7,
        "\u516b": 8,
    }.get(text, text)


def _workflow_node_count(workflow: dict[str, Any]) -> int | None:
    try:
        return int(float(workflow["modules"]["optimizer"]["config"]["node_count"]))
    except (KeyError, TypeError, ValueError):
        return None


def _estimate_candidate_count(region: dict[str, Any], spacing: float) -> int | None:
    try:
        width = max(float(region["x_max"]) - float(region["x_min"]), 0.0)
        height = max(float(region["y_max"]) - float(region["y_min"]), 0.0)
    except (KeyError, TypeError, ValueError):
        return None
    step = max(float(spacing), 1e-6)
    return max(1, int((width // step) + 1)) * max(1, int((height // step) + 1))


def _estimate_wall_candidate_count(wall: dict[str, Any], spacing: float) -> int | None:
    try:
        width = max(float(wall["x_max"]) - float(wall["x_min"]), 0.0)
        height = max(float(wall["y_max"]) - float(wall["y_min"]), 0.0)
    except (KeyError, TypeError, ValueError):
        return None
    step = max(float(spacing), 1e-6)
    perimeter = 2.0 * (width + height)
    return max(1, int(perimeter // step) + 1)


def _positive_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number > 0:
        return number
    return None


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clamp_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        number = default
    return min(max(number, minimum), maximum)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _touch(session: dict[str, Any]) -> None:
    session["updated_at"] = _now()
