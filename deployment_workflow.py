from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

from bs_deployment import scene_context_for_planner, solve_single_bs_deployment
from irs_deployment import scene_context_for_irs_planner, solve_single_irs_deployment
from module_contracts import TASK_TYPES, WORKFLOW_SCHEMA_VERSION, WORKFLOW_STAGES, ContractError, validate_workflow_modules
from run_summary import build_run_summary
from uav_deployment import scene_context_for_uav_planner, solve_uav_trajectory_deployment


class DeploymentWorkflowError(Exception):
    def __init__(self, message: str, details: Any | None = None):
        super().__init__(message)
        self.details = details


TASK_ALIASES = {
    "bs": "bs",
    "bs_deployment": "bs",
    "irs": "irs",
    "irs_deployment": "irs",
    "uav": "uav",
    "uav_trajectory": "uav",
    "uav_corridor": "uav",
}


MODULES = [
    {
        "id": "target.rectangular_region",
        "stage": "target",
        "task_types": ["bs", "irs"],
        "label": "Receiver target region",
        "description": "Defines the receiver area, height, threshold, and valid cells used to evaluate deployment quality.",
    },
    {
        "id": "target.explicit_receivers",
        "stage": "target",
        "task_types": ["bs", "irs"],
        "label": "Explicit receiver targets",
        "description": "Uses user-provided receiver positions and expands each receiver using the shared receiver grid.",
    },
    {
        "id": "target.uav_ordered_points",
        "stage": "target",
        "task_types": ["uav"],
        "label": "UAV route controls",
        "description": "Defines the start, goal, ordered waypoints, and fixed flight altitude for the route.",
    },
    {
        "id": "candidate.region_grid",
        "stage": "candidate",
        "task_types": ["bs", "irs"],
        "label": "Region-grid candidates",
        "description": "Samples candidates within a region and filters them by scene geometry and clearance.",
    },
    {
        "id": "candidate.wall_grid",
        "stage": "candidate",
        "task_types": ["bs", "irs"],
        "label": "Wall-mounted candidate grid",
        "description": "Samples legal wall-mounted BS/IRS candidates by structure, wall code, region, height, offset, and spacing.",
    },
    {
        "id": "candidate.explicit_points",
        "stage": "candidate",
        "task_types": ["bs", "irs"],
        "label": "Explicit candidates",
        "description": "Uses user-provided or external-module coordinates and validates geometry legality.",
    },
    {
        "id": "candidate.uav_feasible_grid",
        "stage": "candidate",
        "task_types": ["uav"],
        "label": "UAV feasible flight grid",
        "description": "Builds flyable grid cells from the planning region, wireless threshold, collision mask, and clearance.",
    },
    {
        "id": "ckm.sionna_x2x",
        "stage": "ckm",
        "task_types": ["bs"],
        "label": "Sionna X2X CKM",
        "description": "Computes the X2X CKM from each BS candidate to the target receiver grid.",
    },
    {
        "id": "ckm.sionna_cascade",
        "stage": "ckm",
        "task_types": ["irs"],
        "label": "Sionna cascaded IRS CKM",
        "description": "Computes the BS-IRS first hop, IRS-receiver second hop, and phase-controlled cascaded gain.",
    },
    {
        "id": "ckm.sionna_uav_multi_bs",
        "stage": "ckm",
        "task_types": ["uav"],
        "label": "Sionna UAV multi-BS radio map CKM",
        "description": "Builds multi-BS radio maps at fixed altitude and computes cooperative SNR or strongest-BS SINR.",
    },
    {
        "id": "optimizer.exhaustive_single_bs",
        "stage": "optimizer",
        "task_types": ["bs"],
        "label": "Single-BS exhaustive optimizer",
        "description": "Scores all candidates by coverage, mean power, or worst-cell power and validates the best point.",
    },
    {
        "id": "optimizer.exhaustive_single_irs",
        "stage": "optimizer",
        "task_types": ["irs"],
        "label": "Single-IRS exhaustive optimizer",
        "description": "Evaluates all cascaded candidates and validates the best location and phase configuration.",
    },
    {
        "id": "optimizer.greedy_multi_node",
        "stage": "optimizer",
        "task_types": ["bs", "irs"],
        "label": "Multi-node greedy optimizer",
        "description": "Adds the node with the largest marginal gain at each step for fast multi-BS or multi-IRS deployment.",
    },
    {
        "id": "optimizer.greedy_swap",
        "stage": "optimizer",
        "task_types": ["bs", "irs"],
        "label": "Greedy plus local swap",
        "description": "Builds a greedy solution and improves it with local candidate replacement.",
    },
    {
        "id": "optimizer.auto_agent",
        "stage": "optimizer",
        "task_types": ["bs", "irs"],
        "label": "Agent auto-select",
        "description": "Chooses exhaustive, greedy, or greedy-swap optimization from node count, candidate scale, and budget.",
    },
    {
        "id": "optimizer.uav_astar_corridor",
        "stage": "optimizer",
        "task_types": ["uav"],
        "label": "UAV segmented A* optimizer",
        "description": "Connects all controls in order and finds the shortest feasible-grid corridor.",
    },
]


DEFAULT_MODULE_IDS = {
    "bs": {
        "target": "target.rectangular_region",
        "candidate": "candidate.region_grid",
        "ckm": "ckm.sionna_x2x",
        "optimizer": "optimizer.exhaustive_single_bs",
    },
    "irs": {
        "target": "target.rectangular_region",
        "candidate": "candidate.wall_grid",
        "ckm": "ckm.sionna_cascade",
        "optimizer": "optimizer.exhaustive_single_irs",
    },
    "uav": {
        "target": "target.uav_ordered_points",
        "candidate": "candidate.uav_feasible_grid",
        "ckm": "ckm.sionna_uav_multi_bs",
        "optimizer": "optimizer.uav_astar_corridor",
    },
}


def normalize_task_type(value: Any) -> str:
    task_type = TASK_ALIASES.get(str(value or "").strip().lower())
    if task_type is None:
        raise DeploymentWorkflowError(f"task_type must be one of {', '.join(TASK_TYPES)}")
    return task_type


def module_catalog(task_type: Any, scene_id: str) -> dict[str, Any]:
    normalized_task = normalize_task_type(task_type)
    workflow = default_workflow(normalized_task, scene_id)
    context = (
        scene_context_for_planner(scene_id) if normalized_task == "bs"
        else scene_context_for_irs_planner(scene_id) if normalized_task == "irs"
        else scene_context_for_uav_planner(scene_id)
    )
    stages = []
    for stage in WORKFLOW_STAGES:
        stages.append(
            {
                "id": stage,
                "label": {
                    "target": "Target",
                    "candidate": "Candidates",
                    "ckm": "CKM",
                    "optimizer": "Optimizer",
                }[stage],
                "modules": [
                    _catalog_module(module, normalized_task)
                    for module in MODULES
                    if module["stage"] == stage and normalized_task in module["task_types"]
                    and module["id"] != "optimizer.auto_agent"
                ],
            }
        )
    return {
        "task_type": normalized_task,
        "task_label": "BS deployment" if normalized_task == "bs" else "IRS deployment" if normalized_task == "irs" else "UAV trajectory / corridor",
        "stages": stages,
        "default_workflow": workflow,
        "spatial_context": context.get("spatial_context", {}),
    }


def _catalog_module(module: dict[str, Any], task_type: str) -> dict[str, Any]:
    item = deepcopy(module)
    optimizer_overrides = {
        "bs": {
            "optimizer.exhaustive_single_bs": (
                "Single-BS exhaustive optimizer",
                "Evaluates all BS candidates; a precise baseline for one-BS deployment.",
            ),
            "optimizer.greedy_multi_node": (
                "Multi-BS greedy optimizer (fast)",
                "Adds the BS with the largest marginal coverage gain; useful for large candidate sets or quick estimates.",
            ),
            "optimizer.greedy_swap": (
                "Multi-BS greedy plus local swap (quality)",
                "Builds a multi-BS greedy solution and refines it with candidate replacement.",
            ),
        },
        "irs": {
            "optimizer.exhaustive_single_irs": (
                "Single-IRS exhaustive optimizer",
                "Evaluates all IRS candidates; compares single-point and regional representative foci before validation.",
            ),
            "optimizer.greedy_multi_node": (
                "Multi-IRS greedy optimizer (fast)",
                "Adds the IRS with the largest marginal coverage gain and jointly assigns regional phase foci.",
            ),
            "optimizer.greedy_swap": (
                "Multi-IRS greedy plus local swap (quality)",
                "Builds a multi-IRS greedy solution, swaps candidates, and jointly assigns diverse regional phase foci.",
            ),
        },
    }
    override = optimizer_overrides.get(task_type, {}).get(item["id"])
    if override:
        item["label"], item["description"] = override
    return item


def default_workflow(task_type: Any, scene_id: str) -> dict[str, Any]:
    normalized_task = normalize_task_type(task_type)
    if normalized_task == "bs":
        context = scene_context_for_planner(scene_id)
        defaults = context["defaults"]
        configs = {
            "target": {
                "target_mode": "specified_region",
                "target_region": deepcopy(defaults["target_region"]),
                "target_selector": deepcopy(defaults["target_selector"]),
                "receiver_points": [],
            },
            "candidate": {
                "region": deepcopy(defaults["power_region"]),
                "region_selector": {"zone": "all"},
                "region_constraints": deepcopy(defaults["constraints"]),
                "wall": deepcopy(defaults["wall_constraints"]),
                "points": [],
            },
            "ckm": {
                "ckm_plan": deepcopy(defaults["ckm_plan"]),
                "radio": _default_radio(),
            },
            "optimizer": {
                "objective": "maximize_coverage",
                "node_count": 1,
                "compute_budget": "balanced",
                "max_swap_rounds": 2,
            },
        }
    elif normalized_task == "irs":
        context = scene_context_for_irs_planner(scene_id)
        defaults = context["defaults"]
        configs = {
            "target": {
                "target_mode": "specified_region",
                "target_region": deepcopy(defaults["target_region"]),
                "target_selector": deepcopy(defaults["target_selector"]),
                "receiver_points": [],
            },
            "candidate": {
                "region": deepcopy(defaults["candidate_region"]),
                "region_selector": {"zone": "all"},
                "region_constraints": deepcopy(defaults["candidate_constraints"]),
                "wall": deepcopy(defaults["mount_constraints"]),
                "points": [],
            },
            "ckm": {
                "bs_position": deepcopy(defaults["bs_position"]),
                "irs": deepcopy(defaults["irs"]),
                "ckm_plan": deepcopy(defaults["ckm_plan"]),
                "radio": _default_radio(),
            },
            "optimizer": {
                "objective": "maximize_coverage",
                "node_count": 1,
                "compute_budget": "balanced",
                "max_swap_rounds": 2,
            },
        }
    else:
        context = scene_context_for_uav_planner(scene_id)
        defaults = context["defaults"]
        configs = {
            "target": {
                "start": deepcopy(defaults["start"]),
                "goal": deepcopy(defaults["goal"]),
                "waypoints": [],
                "flight_altitude_m": defaults["flight_altitude_m"],
            },
            "candidate": {
                "planning_region": deepcopy(defaults["planning_region"]),
                "constraints": deepcopy(defaults["constraints"]),
            },
            "ckm": {
                "base_stations": deepcopy(defaults["base_stations"]),
                "ckm_plan": deepcopy(defaults["ckm_plan"]),
                "radio": _default_radio(),
            },
            "optimizer": deepcopy(defaults["optimizer"]),
        }

    return {
        "version": WORKFLOW_SCHEMA_VERSION,
        "task_type": normalized_task,
        "scene": scene_id,
        "requirement": "",
        "modules": {
            stage: {"id": module_id, "config": configs[stage]}
            for stage, module_id in DEFAULT_MODULE_IDS[normalized_task].items()
        },
        "explanation": "Uses the default built-in workflow. A model API can reselect and configure modules from a natural-language requirement.",
    }


def normalize_workflow(raw: dict[str, Any], *, infer_spatial_hints: bool = False) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise DeploymentWorkflowError("workflow must be a JSON object")
    task_type = normalize_task_type(raw.get("task_type"))
    scene_id = str(raw.get("scene", "")).strip()
    if not scene_id:
        raise DeploymentWorkflowError("workflow.scene is required")
    normalized = default_workflow(task_type, scene_id)
    normalized["requirement"] = str(raw.get("requirement") or "")[:4000]
    normalized["explanation"] = str(raw.get("explanation") or "")[:2000]
    if isinstance(raw.get("execution"), dict):
        normalized["execution"] = deepcopy(raw["execution"])

    raw_modules = raw.get("modules")
    if isinstance(raw_modules, list):
        raw_modules = {str(item.get("stage")): item for item in raw_modules if isinstance(item, dict)}
    if not isinstance(raw_modules, dict):
        raw_modules = {}
    else:
        try:
            raw_modules = validate_workflow_modules(raw_modules)
        except ContractError as exc:
            raise DeploymentWorkflowError(str(exc)) from exc

    for stage in WORKFLOW_STAGES:
        source = raw_modules.get(stage)
        if not isinstance(source, dict):
            continue
        module_id = _canonical_module_id(str(source.get("id") or normalized["modules"][stage]["id"]))
        _validate_module(module_id, task_type, stage)
        config = source.get("config")
        if not isinstance(config, dict):
            config = {}
        if stage == "candidate" and task_type != "uav":
            config = _migrate_candidate_config(config)
        normalized["modules"][stage] = {
            "id": module_id,
            "config": _deep_merge(normalized["modules"][stage]["config"], config),
        }
    if infer_spatial_hints and task_type != "uav":
        _apply_requirement_spatial_hints(normalized)
        _apply_requirement_structure_hints(normalized)
        _apply_requirement_optimizer_hints(normalized)
        _resolve_semantic_regions(normalized)
    return normalized


def solve_workflow(raw: dict[str, Any]) -> dict[str, Any]:
    workflow = normalize_workflow(raw)
    payload = workflow_to_solver_payload(workflow)
    if workflow["task_type"] == "bs":
        result = solve_single_bs_deployment(payload)
    elif workflow["task_type"] == "irs":
        result = solve_single_irs_deployment(payload)
    else:
        result = solve_uav_trajectory_deployment(payload)
    result["workflow"] = workflow
    result["reproducibility"] = build_run_summary(workflow["task_type"], workflow["scene"], workflow)
    return result


def workflow_to_solver_payload(workflow: dict[str, Any]) -> dict[str, Any]:
    task_type = workflow["task_type"]
    modules = workflow["modules"]
    target = modules["target"]["config"]
    candidate = modules["candidate"]
    ckm_config = modules["ckm"]["config"]
    optimizer = modules["optimizer"]["config"]

    if task_type == "uav":
        candidate_config = candidate["config"]
        return {
            "scene": workflow["scene"],
            "start": target.get("start", []),
            "goal": target.get("goal", []),
            "waypoints": target.get("waypoints", []),
            "flight_altitude_m": target.get("flight_altitude_m"),
            "base_stations": ckm_config.get("base_stations", []),
            "planning_region": candidate_config.get("planning_region", {}),
            "constraints": {
                **candidate_config.get("constraints", {}),
                "corridor_width_m": optimizer.get("corridor_width_m"),
                "snap_radius_m": optimizer.get("snap_radius_m"),
                "path_smoothing": optimizer.get("path_smoothing"),
            },
            "ckm_plan": ckm_config.get("ckm_plan", {}),
            "radio": ckm_config.get("radio", {}),
        }

    target_mode = str(
        target.get("target_mode")
        or ("explicit_receivers" if modules["target"]["id"] == "target.explicit_receivers" else "specified_region")
    )
    if modules["target"]["id"] == "target.explicit_receivers":
        target_mode = "explicit_receivers"
    if target_mode not in {"specified_region", "blindspot_scan", "explicit_receivers"}:
        target_mode = "specified_region"

    if task_type == "bs":
        payload = {
            "scene": workflow["scene"],
            "target_mode": target_mode,
            "target_region": target.get("target_region", {}),
            "target_receivers": target.get("receiver_points", target.get("target_receivers", [])),
            "target_selector": target.get("target_selector", {}),
            "candidate_mode": _candidate_mode(candidate["id"]),
            "candidate_region": candidate["config"].get("region", {}),
            "candidate_selector": candidate["config"].get("region_selector", {}),
            "constraints": candidate["config"].get("region_constraints", {}),
            "wall_constraints": candidate["config"].get("wall", {}),
            "ckm_plan": ckm_config.get("ckm_plan", {}),
            "radio": ckm_config.get("radio", {}),
            "objective": optimizer.get("objective", "maximize_coverage"),
            "optimizer_id": modules["optimizer"]["id"],
            "optimizer_config": deepcopy(optimizer),
            "explanation": workflow.get("explanation", ""),
        }
        if candidate["id"] == "candidate.explicit_points":
            payload["candidate_points"] = candidate["config"].get("points", [])
        return payload

    payload = {
        "scene": workflow["scene"],
        "target_mode": target_mode,
        "target_region": target.get("target_region", {}),
        "target_receivers": target.get("receiver_points", target.get("target_receivers", [])),
        "target_selector": target.get("target_selector", {}),
        "bs_position": ckm_config.get("bs_position", {}),
        "candidate_mode": _candidate_mode(candidate["id"]),
        "candidate_region": candidate["config"].get("region", {}),
        "candidate_selector": candidate["config"].get("region_selector", {}),
        "candidate_constraints": candidate["config"].get("region_constraints", {}),
        "mount_constraints": candidate["config"].get("wall", {}),
        "irs": ckm_config.get("irs", {}),
        "ckm_plan": ckm_config.get("ckm_plan", {}),
        "radio": ckm_config.get("radio", {}),
        "objective": optimizer.get("objective", "maximize_coverage"),
        "optimizer_id": modules["optimizer"]["id"],
        "optimizer_config": deepcopy(optimizer),
        "explanation": workflow.get("explanation", ""),
    }
    if candidate["id"] == "candidate.explicit_points":
        payload["candidate_points"] = candidate["config"].get("points", [])
    return payload


def _validate_module(module_id: str, task_type: str, stage: str) -> None:
    module = next((item for item in MODULES if item["id"] == module_id), None)
    if module is None:
        raise DeploymentWorkflowError("Unknown deployment module", module_id)
    if module["stage"] != stage or task_type not in module["task_types"]:
        raise DeploymentWorkflowError(
            "Deployment module is not compatible with this workflow stage",
            {"module_id": module_id, "stage": stage, "task_type": task_type},
        )


def _canonical_module_id(module_id: str) -> str:
    return {
        "target.blindspot_scan": "target.rectangular_region",
        "target.explicit_users": "target.explicit_receivers",
        "target.user_receivers": "target.explicit_receivers",
        "candidate.bs_power_grid": "candidate.region_grid",
        "candidate.irs_wall_grid": "candidate.wall_grid",
        "candidate.bs_explicit_points": "candidate.explicit_points",
        "candidate.irs_explicit_points": "candidate.explicit_points",
    }.get(module_id, module_id)


def _candidate_mode(module_id: str) -> str:
    return {
        "candidate.region_grid": "region_grid",
        "candidate.wall_grid": "wall_grid",
        "candidate.explicit_points": "explicit_points",
    }[module_id]


def _migrate_candidate_config(config: dict[str, Any]) -> dict[str, Any]:
    migrated = deepcopy(config)
    if "region" not in migrated and isinstance(migrated.get("power_region"), dict):
        migrated["region"] = migrated["power_region"]
    if "region_constraints" not in migrated and isinstance(migrated.get("constraints"), dict):
        migrated["region_constraints"] = migrated["constraints"]
    if "wall" not in migrated and isinstance(migrated.get("mount_constraints"), dict):
        migrated["wall"] = migrated["mount_constraints"]
    return migrated


def _apply_requirement_spatial_hints(workflow: dict[str, Any]) -> None:
    requirement = workflow.get("requirement", "").lower()
    target = workflow["modules"]["target"]["config"]
    candidate = workflow["modules"]["candidate"]
    candidate_config = candidate["config"]
    target_selector = target.setdefault("target_selector", {"zone": "all"})
    wall = candidate_config.setdefault("wall", {})
    wall_selector = wall.setdefault("wall_selector", {"side": "all", "relation_to_target": "none"})

    zone_patterns = {
        "lower": r"(下方|下面|下部|南侧|lower|bottom).{0,4}(房间|区域|room|area)",
        "upper": r"(上方|上面|上部|北侧|upper|top).{0,4}(房间|区域|room|area)",
        "left": r"(左边|左侧|西侧|left|west).{0,4}(房间|区域|room|area)",
        "right": r"(右边|右侧|东侧|right|east).{0,4}(房间|区域|room|area)",
    }
    for zone, pattern in zone_patterns.items():
        if re.search(pattern, requirement):
            target_selector["zone"] = zone
            if workflow["task_type"] == "irs":
                target["target_mode"] = "specified_region"
                workflow["modules"]["target"]["id"] = "target.rectangular_region"
            break

    corner_side_patterns = {
        "upper_left": r"(左上|西北|upper[ -]?left|north[ -]?west).{0,6}(拐角|角落|corner)",
        "upper_right": r"(右上|东北|upper[ -]?right|north[ -]?east).{0,6}(拐角|角落|corner)",
        "lower_left": r"(左下|西南|lower[ -]?left|south[ -]?west).{0,6}(拐角|角落|corner)",
        "lower_right": r"(右下|东南|lower[ -]?right|south[ -]?east).{0,6}(拐角|角落|corner)",
    }
    for side, pattern in corner_side_patterns.items():
        if re.search(pattern, requirement):
            wall_selector["side"] = side
            candidate["id"] = "candidate.wall_grid"
            break

    if re.search(r"(靠近|邻近|接近|near).{0,8}(目标|增强|覆盖|target).{0,8}(拐角|角落|corner)", requirement) or re.search(
        r"(拐角|角落|corner).{0,8}(目标|增强|覆盖|target)", requirement
    ):
        wall_selector["relation_to_target"] = "corner"
        wall_selector["side"] = "all"
        candidate["id"] = "candidate.wall_grid"

    wall_patterns = {
        "right": r"(右边|右侧|东侧|right|east).{0,3}(的)?(墙|wall)",
        "left": r"(左边|左侧|西侧|left|west).{0,3}(的)?(墙|wall)",
        "top": r"(上边|上侧|北侧|top|north).{0,3}(的)?(墙|wall)",
        "bottom": r"(下边|下侧|南侧|bottom|south).{0,3}(的)?(墙|wall)",
    }
    for side, pattern in wall_patterns.items():
        if re.search(pattern, requirement):
            wall_selector["side"] = side
            candidate["id"] = "candidate.wall_grid"
            break

    if target_selector.get("zone") != "all":
        relative_patterns = {
            "top": r"(上面|上方|上边|顶部).{0,3}(的)?墙",
            "bottom": r"(下面|下方|下边|底部).{0,3}(的)?墙",
            "left": r"(左面|左方|左边).{0,3}(的)?墙",
            "right": r"(右面|右方|右边).{0,3}(的)?墙",
        }
        for relation, pattern in relative_patterns.items():
            if re.search(pattern, requirement):
                wall_selector["relation_to_target"] = relation
                wall_selector["side"] = "all"
                candidate["id"] = "candidate.wall_grid"
                break


def _resolve_semantic_regions(workflow: dict[str, Any]) -> None:
    context = (
        scene_context_for_planner(workflow["scene"])
        if workflow["task_type"] == "bs"
        else scene_context_for_irs_planner(workflow["scene"])
    )
    named = context.get("spatial_context", {}).get("named_regions", {})
    target_config = workflow["modules"]["target"]["config"]
    target_zone = str(target_config.get("target_selector", {}).get("zone", "all"))
    if target_zone in named:
        target_config["target_region"].update(deepcopy(named[target_zone]))
    candidate_config = workflow["modules"]["candidate"]["config"]
    candidate_zone = str(candidate_config.get("region_selector", {}).get("zone", "all"))
    if candidate_zone in named:
        candidate_config["region"].update(deepcopy(named[candidate_zone]))


def _apply_requirement_structure_hints(workflow: dict[str, Any]) -> None:
    requirement = workflow.get("requirement", "").lower()
    if not any(token in requirement for token in ("建筑", "楼", "building")):
        return
    context = (
        scene_context_for_planner(workflow["scene"])
        if workflow["task_type"] == "bs"
        else scene_context_for_irs_planner(workflow["scene"])
    )
    structures = context.get("spatial_context", {}).get("structures", [])
    patterns = {
        "upper_left": r"(左上|西北|upper[ -]?left|north[ -]?west).{0,6}(建筑|楼|building)",
        "upper_right": r"(右上|东北|upper[ -]?right|north[ -]?east).{0,6}(建筑|楼|building)",
        "lower_left": r"(左下|西南|lower[ -]?left|south[ -]?west).{0,6}(建筑|楼|building)",
        "lower_right": r"(右下|东南|lower[ -]?right|south[ -]?east).{0,6}(建筑|楼|building)",
        "left": r"(左侧|左边|西侧|left|west).{0,6}(建筑|楼|building)",
        "right": r"(右侧|右边|东侧|right|east).{0,6}(建筑|楼|building)",
        "upper": r"(上方|上面|北侧|upper|north).{0,6}(建筑|楼|building)",
        "lower": r"(下方|下面|南侧|lower|south).{0,6}(建筑|楼|building)",
    }
    requested_position = next(
        (position for position, pattern in patterns.items() if re.search(pattern, requirement)),
        None,
    )
    if requested_position is None:
        return
    matching = [item for item in structures if item.get("relative_position") == requested_position]
    if len(matching) != 1:
        return
    candidate = workflow["modules"]["candidate"]
    candidate["id"] = "candidate.wall_grid"
    wall = candidate["config"].setdefault("wall", {})
    wall["allowed_structures"] = [matching[0]["structure_id"]]
    z_min, z_max = matching[0].get("z_extent", [None, None])
    current_height = wall.get("height_m", wall.get("mount_height_m"))
    if z_min is not None and z_max is not None and (
        current_height is None or float(current_height) < float(z_min) or float(current_height) > float(z_max)
    ):
        suggested = float(matching[0].get("recommended_mount_height_m", (float(z_min) + float(z_max)) / 2.0))
        wall["height_m"] = suggested
        wall["mount_height_m"] = suggested


def _apply_requirement_optimizer_hints(workflow: dict[str, Any]) -> None:
    requirement = workflow.get("requirement", "").lower()
    optimizer = workflow["modules"]["optimizer"]
    config = optimizer["config"]
    objective = _infer_requirement_objective(requirement)
    if objective is not None:
        config["objective"] = objective
    node_match = re.search(
        r"(\d+)\s*(?:\u4e2a|\u53f0|\u9762)?\s*(?:bs|\u57fa\u7ad9|irs)",
        requirement,
        flags=re.IGNORECASE,
    )
    if node_match:
        config["node_count"] = min(max(int(node_match.group(1)), 1), 8)
    elif any(token in requirement for token in ("多个", "多台", "多面", "multi-node", "multiple")):
        config["node_count"] = max(int(config.get("node_count", 1)), 2)

    if any(token in requirement for token in ("快速", "低延迟", "少计算", "fast")):
        config["compute_budget"] = "fast"
    elif any(token in requirement for token in ("高精度", "尽量最优", "高质量", "quality")):
        config["compute_budget"] = "quality"

    if int(config.get("node_count", 1)) > 1 and optimizer["id"] in {
        "optimizer.exhaustive_single_bs",
        "optimizer.exhaustive_single_irs",
    }:
        optimizer["id"] = (
            "optimizer.greedy_multi_node"
            if config.get("compute_budget") == "fast"
            else "optimizer.greedy_swap"
        )


def _infer_requirement_objective(requirement: str) -> str | None:
    text = str(requirement or "").lower()
    objective_terms = (
        r"maximi[sz]e|optimi[sz]e|improve|increase|boost|enhance|raise|best|highest|"
        r"\u6700\u5927\u5316|\u4f18\u5316|\u63d0\u9ad8|\u63d0\u5347|\u589e\u5f3a|\u5c3d\u91cf|\u6700\u4f18|\u6700\u597d|\u66f4\u9ad8|\u6700\u9ad8"
    )
    objective_nouns = r"objective|primary\s+goal|as\s+the\s+goal|\u4f18\u5148|\u4f5c\u4e3a\u76ee\u6807|\u4e3a\u76ee\u6807"
    quality_terms = (
        r"power|quality|snr|sinr|rx|received|signal|dbm|db|"
        r"\u529f\u7387|\u8d28\u91cf|\u63a5\u6536|\u4fe1\u53f7|\u4fe1\u566a|\u4fe1\u5e72\u566a"
    )
    worst_terms = (
        r"worst(?:[-\s]?cell)?|minimum|min(?:imum)?|lowest|cell[-\s]?edge|edge|weakest|"
        r"\u6700\u5dee|\u6700\u4f4e|\u6700\u5c0f|\u8fb9\u7f18|\u6700\u5f31|\u5f31\u70b9"
    )
    mean_terms = r"mean|average|avg|\u5e73\u5747"
    coverage_terms = r"coverage|covered|cover(?:age)?[-\s]?rate|\u8986\u76d6\u7387|\u8986\u76d6"
    objective_context = fr"(?:{objective_terms}|{objective_nouns})"
    objective_spans = list(re.finditer(objective_context, text, flags=re.IGNORECASE))
    if not objective_spans:
        return None

    def score(metric_pattern: str, window: int = 42) -> int:
        best = -1
        for metric in re.finditer(metric_pattern, text, flags=re.IGNORECASE):
            for objective in objective_spans:
                gap = max(metric.start() - objective.end(), objective.start() - metric.end(), 0)
                if gap > window:
                    continue
                value = 100 - gap
                if objective.start() <= metric.start():
                    value += 5
                best = max(best, value)
        return best

    scores = {
        "maximize_coverage": score(coverage_terms),
        "maximize_mean_power": max(score(fr"(?:{mean_terms}).{{0,24}}(?:{quality_terms})"), score(mean_terms) - 15),
        "maximize_worst_power": max(score(fr"(?:{worst_terms}).{{0,24}}(?:{quality_terms})"), score(worst_terms) - 15),
    }
    objective, best_score = max(scores.items(), key=lambda item: item[1])
    return objective if best_score >= 0 else None


def _deep_merge(default: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(default)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _default_radio() -> dict[str, Any]:
    return {
        "frequency_ghz": 3.5,
        "tx_power_dbm": 10.0,
        "noise_floor_dbm": -80.0,
        "seed": 42,
        "display_min_dbm": -120.0,
        "display_min_db": -20.0,
        "los": True,
        "specular_reflection": False,
        "diffuse_reflection": True,
        "refraction": True,
        "diffraction": False,
        "tx_rows": 1,
        "tx_cols": 1,
        "antenna_pattern": "iso",
    }
