from __future__ import annotations

import deployment_workflow
import planning_agent
import numpy as np
import pytest
import uav_deployment
from app import app


def setup_function() -> None:
    planning_agent.AGENT_SESSIONS.clear()


def test_agent_infers_task_and_drafts_workflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CKM_ALLOW_MOCK", "1")
    session = planning_agent.create_agent_session(
        {
            "scene": "box",
            "goal": "Use an IRS panel to improve blind spots above -85 dBm.",
            "max_iterations": 2,
        }
    )

    assert session["task_type"] == "irs"
    assert session["constraints"]["threshold_dbm"] == -85.0

    stepped = planning_agent.step_agent_session(session["id"], solve_fn=lambda workflow: {})

    assert stepped["status"] == "planned"
    assert stepped["pending_solve"] is True
    assert stepped["current_workflow"]["task_type"] == "irs"
    assert stepped["current_workflow"]["modules"]["ckm"]["id"] == "ckm.sionna_cascade"


def test_agent_revises_and_retries_after_low_bs_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CKM_ALLOW_MOCK", "1")
    observed_node_counts: list[int] = []

    def fake_solve(workflow: dict) -> dict:
        node_count = int(workflow["modules"]["optimizer"]["config"].get("node_count", 1))
        observed_node_counts.append(node_count)
        coverage = 0.50 if len(observed_node_counts) == 1 else 0.95
        worst = -95.0 if len(observed_node_counts) == 1 else -84.0
        return {
            "task_id": f"fake-{len(observed_node_counts)}",
            "mode": "fake-bs-solve",
            "workflow": workflow,
            "best": {
                "validation_metrics": {
                    "coverage_ratio": coverage,
                    "mean_rx_power_dbm": -80.0,
                    "worst_rx_power_dbm": worst,
                    "quality_metric": "rx_power",
                    "threshold_dbm": -85.0,
                    "valid_cells": 100,
                    "covered_cells": int(coverage * 100),
                },
                "positions": [[0.0, 0.0, 2.0]],
            },
            "candidate_generation": {"candidate_count": 4},
            "ckm": {"artifact": "deployment_tasks/fake/x2x_ckm.npz"},
            "optimization": {"effective_algorithm": "fake"},
            "image": "",
        }

    session = planning_agent.run_agent(
        {
            "scene": "box",
            "task_type": "bs",
            "goal": "Cover at least 90% of the area above -85 dBm.",
            "max_iterations": 3,
        },
        solve_fn=fake_solve,
    )

    assert session["status"] == "complete"
    assert session["iteration"] == 2
    assert observed_node_counts == [1, 2]
    assert session["evaluation"]["satisfied"] is True
    assert any(event["type"] == "revision" for event in session["events"])
    assert session["current_workflow"]["modules"]["optimizer"]["id"] == "optimizer.greedy_swap"


def test_agent_revises_when_mean_quality_target_is_missed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CKM_ALLOW_MOCK", "1")
    observed_node_counts: list[int] = []

    def fake_solve(workflow: dict) -> dict:
        node_count = int(workflow["modules"]["optimizer"]["config"].get("node_count", 1))
        observed_node_counts.append(node_count)
        mean_power = -82.0 if len(observed_node_counts) == 1 else -68.0
        return {
            "task_id": f"fake-mean-{len(observed_node_counts)}",
            "mode": "fake-bs-solve",
            "workflow": workflow,
            "best": {
                "validation_metrics": {
                    "coverage_ratio": 1.0,
                    "mean_rx_power_dbm": mean_power,
                    "worst_rx_power_dbm": -90.0,
                    "quality_metric": "rx_power",
                    "threshold_dbm": -95.0,
                    "valid_cells": 100,
                    "covered_cells": 100,
                },
                "positions": [[0.0, 0.0, 2.0]],
            },
            "candidate_generation": {"candidate_count": 4},
            "ckm": {"artifact": "deployment_tasks/fake/x2x_ckm.npz"},
            "optimization": {"effective_algorithm": "fake"},
            "image": "",
        }

    session = planning_agent.run_agent(
        {
            "scene": "box",
            "task_type": "bs",
            "goal": "Keep average power high with self-check optimization.",
            "max_iterations": 3,
            "constraints": {"target_mean_quality": -70.0},
        },
        solve_fn=fake_solve,
    )

    assert session["status"] == "complete"
    assert observed_node_counts == [1, 2]
    assert any(
        issue["code"] == "mean_quality_below_target"
        for event in session["events"]
        if event["type"] == "evaluation"
        for issue in event["details"]["evaluation"]["issues"]
    )


def test_agent_does_not_treat_coverage_threshold_as_worst_quality_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CKM_ALLOW_MOCK", "1")
    observed_attempts = 0

    def fake_solve(workflow: dict) -> dict:
        nonlocal observed_attempts
        observed_attempts += 1
        return {
            "task_id": "fake-threshold-semantics",
            "mode": "fake-bs-solve",
            "workflow": workflow,
            "best": {
                "validation_metrics": {
                    "coverage_ratio": 0.91,
                    "mean_rx_power_dbm": -70.0,
                    "worst_rx_power_dbm": -140.0,
                    "quality_metric": "rx_power",
                    "threshold_dbm": -85.0,
                    "valid_cells": 100,
                    "covered_cells": 91,
                },
                "positions": [[0.0, 0.0, 2.0]],
            },
            "candidate_generation": {"candidate_count": 4},
            "ckm": {"artifact": "deployment_tasks/fake/x2x_ckm.npz"},
            "optimization": {"effective_algorithm": "fake"},
            "image": "",
        }

    session = planning_agent.run_agent(
        {
            "scene": "box",
            "task_type": "bs",
            "goal": "Coverage above -85 dBm should reach at least 90%.",
            "max_iterations": 3,
            "constraints": {"target_coverage_ratio": 0.90, "threshold_dbm": -85.0, "max_nodes": 3},
        },
        solve_fn=fake_solve,
    )

    assert observed_attempts == 1
    assert session["status"] == "complete"
    assert session["evaluation"]["satisfied"] is True
    assert not any(
        issue["code"] == "worst_power_below_threshold"
        for event in session["events"]
        if event["type"] == "evaluation"
        for issue in event["details"]["evaluation"]["issues"]
    )


def test_approved_bs_trial_keeps_prior_better_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CKM_ALLOW_MOCK", "1")
    prior_workflow = deployment_workflow.default_workflow("bs", "box")
    prior_workflow["modules"]["optimizer"]["config"]["objective"] = "maximize_coverage"
    prior_result = {
        "task_id": "prior-bs",
        "mode": "fake-bs-solve",
        "workflow": prior_workflow,
        "best": {
            "validation_metrics": {
                "coverage_ratio": 0.95,
                "mean_rx_power_dbm": -70.0,
                "worst_rx_power_dbm": -88.0,
                "quality_metric": "rx_power",
                "threshold_dbm": -90.0,
                "valid_cells": 100,
                "covered_cells": 95,
            },
            "positions": [[0.0, 0.0, 2.0], [20.0, 20.0, 2.0]],
        },
        "candidate_generation": {"candidate_count": 4},
        "ckm": {"artifact": "deployment_tasks/fake/x2x_ckm.npz"},
        "optimization": {"effective_algorithm": "fake"},
        "image": "",
    }
    trial_workflow = deployment_workflow.default_workflow("bs", "box")
    trial_workflow["modules"]["optimizer"]["config"].update({"node_count": 3, "objective": "maximize_coverage"})

    def fake_solve(workflow: dict) -> dict:
        return {
            "task_id": "approved-trial-bs",
            "mode": "fake-bs-solve",
            "workflow": workflow,
            "best": {
                "validation_metrics": {
                    "coverage_ratio": 0.91,
                    "mean_rx_power_dbm": -71.0,
                    "worst_rx_power_dbm": -89.0,
                    "quality_metric": "rx_power",
                    "threshold_dbm": -90.0,
                    "valid_cells": 100,
                    "covered_cells": 91,
                },
                "positions": [[0.0, 0.0, 2.0], [20.0, 20.0, 2.0], [40.0, 40.0, 2.0]],
            },
            "candidate_generation": {"candidate_count": 6},
            "ckm": {"artifact": "deployment_tasks/fake/x2x_ckm.npz"},
            "optimization": {"effective_algorithm": "fake"},
            "image": "",
        }

    session = planning_agent.run_agent(
        {
            "scene": "box",
            "task_type": "bs",
            "goal": "Continue with approved 3 BS nodes while keeping coverage above 90%.",
            "max_iterations": 1,
            "constraints": {"target_coverage_ratio": 0.90, "max_nodes": 3},
            "current_workflow": trial_workflow,
            "prior_incumbent": {"result": prior_result, "workflow": prior_workflow},
        },
        solve_fn=fake_solve,
    )

    assert session["status"] == "complete"
    assert session["latest_result"]["task_id"] == "prior-bs"
    assert session["evaluation"]["metrics"]["coverage_ratio"] == pytest.approx(0.95)
    assert any(event["type"] == "selection" and "Earlier BS result kept" in event["title"] for event in session["events"])


def test_satisfied_trials_compare_objective_after_hard_constraints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CKM_ALLOW_MOCK", "1")
    prior_workflow = deployment_workflow.default_workflow("bs", "box")
    prior_workflow["modules"]["optimizer"]["config"]["objective"] = "maximize_mean_power"
    prior_result = {
        "task_id": "prior-coverage-heavy",
        "mode": "fake-bs-solve",
        "workflow": prior_workflow,
        "best": {
            "validation_metrics": {
                "coverage_ratio": 0.96,
                "mean_rx_power_dbm": -80.0,
                "worst_rx_power_dbm": -95.0,
                "quality_metric": "rx_power",
                "threshold_dbm": -90.0,
                "valid_cells": 100,
                "covered_cells": 96,
            },
            "positions": [[0.0, 0.0, 2.0]],
        },
        "candidate_generation": {"candidate_count": 4},
        "ckm": {"artifact": "deployment_tasks/fake/x2x_ckm.npz"},
        "optimization": {"effective_algorithm": "fake"},
        "image": "",
    }
    trial_workflow = deployment_workflow.default_workflow("bs", "box")
    trial_workflow["modules"]["optimizer"]["config"]["objective"] = "maximize_mean_power"

    def fake_solve(workflow: dict) -> dict:
        return {
            "task_id": "trial-better-mean",
            "mode": "fake-bs-solve",
            "workflow": workflow,
            "best": {
                "validation_metrics": {
                    "coverage_ratio": 0.91,
                    "mean_rx_power_dbm": -60.0,
                    "worst_rx_power_dbm": -92.0,
                    "quality_metric": "rx_power",
                    "threshold_dbm": -90.0,
                    "valid_cells": 100,
                    "covered_cells": 91,
                },
                "positions": [[0.0, 0.0, 2.0]],
            },
            "candidate_generation": {"candidate_count": 4},
            "ckm": {"artifact": "deployment_tasks/fake/x2x_ckm.npz"},
            "optimization": {"effective_algorithm": "fake"},
            "image": "",
        }

    session = planning_agent.run_agent(
        {
            "scene": "box",
            "task_type": "bs",
            "goal": "Keep coverage above 90%, then maximize mean power.",
            "max_iterations": 1,
            "constraints": {"target_coverage_ratio": 0.90},
            "current_workflow": trial_workflow,
            "prior_incumbent": {"result": prior_result, "workflow": prior_workflow},
        },
        solve_fn=fake_solve,
    )

    assert session["status"] == "complete"
    assert session["latest_result"]["task_id"] == "trial-better-mean"
    assert session["evaluation"]["metrics"]["mean_rx_power_dbm"] == pytest.approx(-60.0)


def test_irs_agent_retains_best_worst_quality_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CKM_ALLOW_MOCK", "1")
    workflow = deployment_workflow.default_workflow("irs", "box")
    workflow["modules"]["optimizer"]["id"] = "optimizer.greedy_swap"
    workflow["modules"]["optimizer"]["config"].update(
        {
            "node_count": 3,
            "compute_budget": "quality",
            "max_swap_rounds": 1,
            "objective": "maximize_worst_power",
        }
    )
    workflow["modules"]["candidate"]["id"] = "candidate.wall_grid"
    workflow["modules"]["candidate"]["config"]["wall"]["candidate_spacing_m"] = 4.0

    worst_values = [-92.56, -92.24, -93.28]
    observed_attempts = 0

    def fake_solve(candidate_workflow: dict) -> dict:
        nonlocal observed_attempts
        value = worst_values[observed_attempts]
        observed_attempts += 1
        return {
            "task_id": f"irs-{observed_attempts}",
            "mode": "fake-irs-solve",
            "workflow": candidate_workflow,
            "best": {
                "validation_metrics": {
                    "coverage_ratio": 0.96,
                    "mean_rx_power_dbm": -86.0,
                    "worst_rx_power_dbm": value,
                    "p10_rx_power_dbm": -89.0,
                    "quality_metric": "rx_power",
                    "threshold_dbm": -90.0,
                    "valid_cells": 100,
                    "covered_cells": 96,
                },
                "positions": [[0.0, 0.0, 2.0]],
            },
            "baseline_metrics": {"coverage_ratio": 0.0},
            "diagnostics": {"beneficial_deployment_found": True, "mean_power_improvement_db": 1.0},
            "candidate_generation": {"candidate_count": 10 + observed_attempts},
            "ckm": {"artifact": "deployment_tasks/fake/cascaded_ckm.npz"},
            "optimization": {"effective_algorithm": "fake"},
            "image": "",
        }

    session = planning_agent.run_agent(
        {
            "scene": "box",
            "task_type": "irs",
            "goal": "Keep the target region worst power above -90 dBm.",
            "max_iterations": 3,
            "constraints": {"target_worst_quality": -90.0, "max_nodes": 3, "compute_budget": "quality"},
            "current_workflow": workflow,
        },
        solve_fn=fake_solve,
    )

    assert observed_attempts == 3
    assert session["status"] == "needs_review"
    assert session["latest_result"]["task_id"] == "irs-2"
    assert session["evaluation"]["metrics"]["worst_rx_power_dbm"] == pytest.approx(-92.24)
    assert any(event["type"] == "selection" and "IRS" in event["title"] for event in session["events"])


def test_agent_parses_chinese_max_bs_limit() -> None:
    constraints = planning_agent.parse_goal_constraints(
        "\u90e8\u7f72\u6700\u591a\u4e24\u4e2a\u57fa\u7ad9\uff0c\u8986\u76d6\u7387\u8fbe\u523099%."
    )

    assert constraints["max_nodes"] == 2
    assert constraints["target_coverage_ratio"] == 0.99


def test_agent_respects_max_nodes_from_constraints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CKM_ALLOW_MOCK", "1")
    observed_node_counts: list[int] = []

    def fake_solve(workflow: dict) -> dict:
        observed_node_counts.append(int(workflow["modules"]["optimizer"]["config"].get("node_count", 1)))
        return {
            "task_id": f"fake-limit-{len(observed_node_counts)}",
            "mode": "fake-bs-solve",
            "workflow": workflow,
            "best": {
                "validation_metrics": {
                    "coverage_ratio": 0.50,
                    "mean_rx_power_dbm": -80.0,
                    "worst_rx_power_dbm": -95.0,
                    "quality_metric": "rx_power",
                    "threshold_dbm": -85.0,
                    "valid_cells": 100,
                    "covered_cells": 50,
                },
                "positions": [[0.0, 0.0, 2.0]],
            },
            "candidate_generation": {"candidate_count": 4},
            "ckm": {"artifact": "deployment_tasks/fake/x2x_ckm.npz"},
            "optimization": {"effective_algorithm": "fake"},
            "image": "",
        }

    session = planning_agent.run_agent(
        {
            "scene": "box",
            "task_type": "bs",
            "goal": "Cover at least 99% using at most two base stations.",
            "max_iterations": 3,
            "constraints": {"target_coverage_ratio": 0.99, "max_nodes": 2},
        },
        solve_fn=fake_solve,
    )

    assert max(observed_node_counts) <= 2
    assert session["status"] == "needs_review"
    assert any(
        action["category"] == "user_review_required" and action["parameter"] == "optimizer.config.node_count"
        for event in session["events"]
        if event["type"] in {"revision", "final"}
        for action in event["details"].get("actions", [])
    )


def test_agent_densifies_candidates_without_changing_receiver_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CKM_ALLOW_MOCK", "1")
    starting_workflow = deployment_workflow.default_workflow("bs", "box")
    starting_workflow["modules"]["optimizer"]["id"] = "optimizer.greedy_swap"
    starting_workflow["modules"]["optimizer"]["config"]["node_count"] = 3
    starting_workflow["modules"]["optimizer"]["config"]["max_swap_rounds"] = 2
    starting_workflow["modules"]["ckm"]["config"]["ckm_plan"]["cell_size_m"] = 2.0
    starting_workflow["modules"]["candidate"]["id"] = "candidate.region_grid"
    starting_workflow["modules"]["candidate"]["config"]["region_constraints"]["candidate_spacing_m"] = 10.0

    def fake_solve(workflow: dict) -> dict:
        return {
            "task_id": "fake-low-coverage",
            "mode": "fake-bs-solve",
            "workflow": workflow,
            "best": {
                "validation_metrics": {
                    "coverage_ratio": 0.50,
                    "mean_rx_power_dbm": -80.0,
                    "worst_rx_power_dbm": -95.0,
                    "quality_metric": "rx_power",
                    "threshold_dbm": -85.0,
                    "valid_cells": 100,
                    "covered_cells": 50,
                },
                "positions": [[0.0, 0.0, 2.0]],
            },
            "candidate_generation": {"candidate_count": 4},
            "ckm": {"artifact": "deployment_tasks/fake/x2x_ckm.npz"},
            "optimization": {"effective_algorithm": "fake"},
            "image": "",
        }

    session = planning_agent.run_agent(
        {
            "scene": "box",
            "task_type": "bs",
            "goal": "Cover at least 90% of the area above -85 dBm.",
            "max_iterations": 2,
            "constraints": {"max_nodes": 3},
            "current_workflow": starting_workflow,
        },
        solve_fn=fake_solve,
    )

    revised = session["current_workflow"]
    assert revised["modules"]["ckm"]["config"]["ckm_plan"]["cell_size_m"] == 2.0
    assert revised["modules"]["candidate"]["config"]["region_constraints"]["candidate_spacing_m"] == 7.5
    revision_event = next(event for event in session["events"] if event["type"] == "revision")
    actions = revision_event["details"]["actions"]
    assert any(action["category"] == "candidate_sampling" for action in actions)
    assert all(action["parameter"] != "ckm.config.ckm_plan.cell_size_m" for action in actions)


def test_agent_reports_candidate_sampling_risk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CKM_ALLOW_MOCK", "1")
    starting_workflow = deployment_workflow.default_workflow("bs", "box")
    starting_workflow["modules"]["optimizer"]["id"] = "optimizer.greedy_swap"
    starting_workflow["modules"]["optimizer"]["config"]["node_count"] = 2
    starting_workflow["modules"]["optimizer"]["config"]["compute_budget"] = "quality"
    starting_workflow["modules"]["optimizer"]["config"]["max_swap_rounds"] = 4
    starting_workflow["modules"]["candidate"]["id"] = "candidate.region_grid"
    starting_workflow["modules"]["candidate"]["config"]["region"] = {
        "x_min": 0.0,
        "x_max": 200.0,
        "y_min": 0.0,
        "y_max": 200.0,
    }
    starting_workflow["modules"]["candidate"]["config"]["region_constraints"]["candidate_spacing_m"] = 10.0

    def fake_solve(workflow: dict) -> dict:
        return {
            "task_id": "fake-risk",
            "mode": "fake-bs-solve",
            "workflow": workflow,
            "best": {
                "validation_metrics": {
                    "coverage_ratio": 0.50,
                    "mean_rx_power_dbm": -80.0,
                    "worst_rx_power_dbm": -95.0,
                    "quality_metric": "rx_power",
                    "threshold_dbm": -85.0,
                    "valid_cells": 100,
                    "covered_cells": 50,
                },
                "positions": [[0.0, 0.0, 2.0]],
            },
            "candidate_generation": {"candidate_count": 4},
            "ckm": {"artifact": "deployment_tasks/fake/x2x_ckm.npz"},
            "optimization": {"effective_algorithm": "fake"},
            "image": "",
        }

    session = planning_agent.run_agent(
        {
            "scene": "box",
            "task_type": "bs",
            "goal": "Cover at least 99% using at most two base stations.",
            "max_iterations": 3,
            "constraints": {"target_coverage_ratio": 0.99, "max_nodes": 2, "compute_budget": "quality"},
            "current_workflow": starting_workflow,
        },
        solve_fn=fake_solve,
    )

    assert session["status"] == "needs_review"
    assert session["current_workflow"]["modules"]["candidate"]["config"]["region_constraints"]["candidate_spacing_m"] == 10.0
    assert any(
        action["category"] == "candidate_sampling_risk"
        for event in session["events"]
        if event["type"] == "final"
        for action in event["details"].get("actions", [])
    )


def test_agent_does_not_relax_candidate_clearance_without_permission(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CKM_ALLOW_MOCK", "1")
    starting_workflow = deployment_workflow.default_workflow("bs", "box")
    starting_workflow["modules"]["candidate"]["config"]["region_constraints"]["min_structure_clearance_m"] = 2.0

    def fake_solve(workflow: dict) -> dict:
        raise RuntimeError("No candidate positions available")

    session = planning_agent.run_agent(
        {
            "scene": "box",
            "task_type": "bs",
            "goal": "Cover at least 90% of the area above -85 dBm.",
            "max_iterations": 2,
            "current_workflow": starting_workflow,
        },
        solve_fn=fake_solve,
    )

    assert session["status"] == "failed"
    assert not any(event["type"] == "revision" for event in session["events"])
    assert session["current_workflow"]["modules"]["candidate"]["config"]["region_constraints"]["min_structure_clearance_m"] == 2.0


def test_uav_shortcut_smoothing_reduces_unnecessary_turns() -> None:
    feasible = np.ones((5, 5), dtype=bool)
    path = [(0, 0), (1, 0), (2, 1), (3, 2), (4, 4)]

    smoothed = uav_deployment._shortcut_path_indices(path, feasible)

    assert smoothed == [(0, 0), (4, 4)]
    raw_points = uav_deployment._indices_to_points(path, np.arange(5), np.arange(5), 1.0)
    smoothed_points = uav_deployment._indices_to_points(smoothed, np.arange(5), np.arange(5), 1.0)
    assert uav_deployment._turn_metrics(smoothed_points)["turn_count"] < uav_deployment._turn_metrics(raw_points)["turn_count"]


def test_uav_corridor_width_can_be_smaller_than_grid() -> None:
    workflow = deployment_workflow.default_workflow("uav", "box")
    payload = deployment_workflow.workflow_to_solver_payload(workflow)
    payload["ckm_plan"]["cell_size_m"] = 5.0
    payload["constraints"]["corridor_width_m"] = 2.0

    plan = uav_deployment.normalize_uav_plan(payload, "box")

    assert plan["constraints"]["corridor_width_m"] == pytest.approx(2.0)


def test_uav_corridor_mask_uses_physical_width() -> None:
    feasible = np.ones((5, 5), dtype=bool)
    x_axis = np.arange(5, dtype=float) * 5.0
    y_axis = np.arange(5, dtype=float) * 5.0
    path_points = [[0.0, 10.0, 1.0], [20.0, 10.0, 1.0]]

    narrow = uav_deployment._corridor_mask(path_points, feasible, 2.0, x_axis, y_axis)
    wide = uav_deployment._corridor_mask(path_points, feasible, 12.0, x_axis, y_axis)

    assert int(np.count_nonzero(narrow)) == 5
    assert int(np.count_nonzero(wide)) == 15


def test_uav_centerline_feasibility_respects_corridor_width() -> None:
    feasible = np.ones((5, 5), dtype=bool)
    feasible[1, 2] = False
    x_axis = np.arange(5, dtype=float) * 5.0
    y_axis = np.arange(5, dtype=float) * 5.0

    narrow = uav_deployment._centerline_feasible_mask(feasible, 2.0, x_axis, y_axis)
    wide = uav_deployment._centerline_feasible_mask(feasible, 10.0, x_axis, y_axis)

    assert bool(narrow[2, 2]) is True
    assert bool(wide[2, 2]) is False


def test_uav_agent_enables_smoothing_before_grid_refinement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CKM_ALLOW_MOCK", "1")
    workflow = deployment_workflow.default_workflow("uav", "box")
    workflow["modules"]["ckm"]["config"]["ckm_plan"]["cell_size_m"] = 2.0
    result = {
        "metrics": {
            "path_distance_m": 10.0,
            "min_quality_db": 6.0,
            "mean_quality_db": 8.0,
            "threshold_db": 5.0,
            "quality_metric": "sinr",
            "feasible_cells": 100,
        }
    }
    constraints = {"uav_path_smoothing": True, "uav_refine_grid": True, "uav_max_grid_cells": 240_000}
    evaluation = planning_agent.evaluate_result(result, workflow, constraints)

    revised, actions = planning_agent.revise_workflow(workflow, result, evaluation, constraints, 1)

    assert actions[0]["parameter"] == "optimizer.config.path_smoothing"
    assert revised["modules"]["optimizer"]["config"]["path_smoothing"] is True
    assert revised["modules"]["ckm"]["config"]["ckm_plan"]["cell_size_m"] == 2.0


def test_uav_grid_refinement_keeps_shorter_incumbent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CKM_ALLOW_MOCK", "1")
    workflow = deployment_workflow.default_workflow("uav", "box")
    workflow["modules"]["ckm"]["config"]["ckm_plan"]["cell_size_m"] = 2.0
    observed_cell_sizes: list[float] = []

    def fake_solve(candidate_workflow: dict) -> dict:
        cell_size = float(candidate_workflow["modules"]["ckm"]["config"]["ckm_plan"]["cell_size_m"])
        observed_cell_sizes.append(cell_size)
        attempt = len(observed_cell_sizes)
        distance = 100.0 if attempt == 1 else 120.0
        return {
            "task_id": f"uav-{attempt}",
            "mode": "fake-uav-solve",
            "metrics": {
                "path_distance_m": distance,
                "turn_count": 2 if attempt == 1 else 5,
                "total_turn_angle_deg": 30.0 if attempt == 1 else 90.0,
                "waypoint_count": 4 if attempt == 1 else 8,
                "min_quality_db": 6.0,
                "mean_quality_db": 8.0,
                "threshold_db": 5.0,
                "quality_metric": "sinr",
                "feasible_cells": 100,
            },
            "trajectory": {"distance_m": distance, "waypoints": []},
            "image": "",
        }

    session = planning_agent.run_agent(
        {
            "scene": "box",
            "task_type": "uav",
            "goal": "Plan a UAV route with SINR above 5 dB.",
            "max_iterations": 3,
            "current_workflow": workflow,
            "constraints": {
                "uav_refine_grid": True,
                "uav_path_smoothing": False,
                "uav_max_grid_cells": 240_000,
            },
        },
        solve_fn=fake_solve,
    )

    assert observed_cell_sizes == [2.0, 1.5]
    assert session["status"] == "complete"
    assert session["latest_result"]["task_id"] == "uav-1"
    assert session["latest_result"]["metrics"]["path_distance_m"] == 100.0
    assert session["current_workflow"]["modules"]["ckm"]["config"]["ckm_plan"]["cell_size_m"] == 2.0
    assert session["evaluation"]["satisfied"] is True
    assert any(event["type"] == "selection" for event in session["events"])


def test_approved_uav_trial_keeps_prior_shorter_route(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CKM_ALLOW_MOCK", "1")
    prior_workflow = deployment_workflow.default_workflow("uav", "box")
    prior_result = {
        "task_id": "prior-uav",
        "mode": "fake-uav-solve",
        "workflow": prior_workflow,
        "metrics": {
            "path_distance_m": 100.0,
            "turn_count": 2,
            "total_turn_angle_deg": 30.0,
            "waypoint_count": 4,
            "min_quality_db": 8.0,
            "mean_quality_db": 10.0,
            "threshold_db": 5.0,
            "quality_metric": "snr",
            "feasible_cells": 100,
        },
        "trajectory": {"distance_m": 100.0, "waypoints": []},
        "image": "",
    }
    trial_workflow = deployment_workflow.default_workflow("uav", "box")
    trial_workflow["modules"]["ckm"]["config"]["ckm_plan"]["cell_size_m"] = 1.5

    def fake_solve(workflow: dict) -> dict:
        return {
            "task_id": "approved-uav-grid-trial",
            "mode": "fake-uav-solve",
            "workflow": workflow,
            "metrics": {
                "path_distance_m": 120.0,
                "turn_count": 4,
                "total_turn_angle_deg": 90.0,
                "waypoint_count": 7,
                "min_quality_db": 8.0,
                "mean_quality_db": 10.0,
                "threshold_db": 5.0,
                "quality_metric": "snr",
                "feasible_cells": 100,
            },
            "trajectory": {"distance_m": 120.0, "waypoints": []},
            "image": "",
        }

    session = planning_agent.run_agent(
        {
            "scene": "box",
            "task_type": "uav",
            "goal": "Continue UAV route optimization after approved grid refinement.",
            "max_iterations": 1,
            "current_workflow": trial_workflow,
            "prior_incumbent": {"result": prior_result, "workflow": prior_workflow},
        },
        solve_fn=fake_solve,
    )

    assert session["status"] == "complete"
    assert session["latest_result"]["task_id"] == "prior-uav"
    assert session["evaluation"]["metrics"]["path_distance_m"] == pytest.approx(100.0)
    assert any(event["type"] == "selection" and "Earlier UAV route kept" in event["title"] for event in session["events"])


def test_agent_session_api_creates_session() -> None:
    client = app.test_client()
    response = client.post(
        "/api/agent/sessions",
        json={"scene": "box", "goal": "Plan a UAV route with SINR above 8 dB."},
    )

    assert response.status_code == 201
    data = response.get_json()
    assert data["status"] == "ready"
    assert data["task_type"] == "uav"
    assert data["constraints"]["quality_metric"] == "sinr"
    assert data["constraints"]["threshold_db"] == 8.0
