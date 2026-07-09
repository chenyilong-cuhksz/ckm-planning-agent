from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import candidate_modules as candidate_modules
import ckm_sionna as ckm
import optimization_modules as optimization


ROOT = Path(__file__).resolve().parent
DEPLOYMENT_ROOT = ROOT / "deployment_tasks"
MAX_BS_CANDIDATES = 64
MAX_X2X_CELLS = 2_000_000


class BsDeploymentError(Exception):
    def __init__(self, message: str, details: Any | None = None):
        super().__init__(message)
        self.details = details


def scene_context_for_planner(scene_id: str) -> dict[str, Any]:
    if not ckm.scene_exists(scene_id):
        raise BsDeploymentError("Unknown scene", scene_id)
    scene = ckm.get_scene_payload(scene_id)
    defaults = scene["defaults"]
    bounds = scene["bounds"]
    spatial_context = candidate_modules.scene_spatial_context(scene_id, defaults["map_center"][2])
    return {
        "scene_id": scene_id,
        "scene_label": scene["label"],
        "scene_description": scene["description"],
        "bounds_m": bounds,
        "spatial_context": spatial_context,
        "defaults": {
            "target_selector": {"zone": "all"},
            "target_region": {
                "x_min": defaults["map_center"][0] - defaults["map_size"][0] / 2,
                "x_max": defaults["map_center"][0] + defaults["map_size"][0] / 2,
                "y_min": defaults["map_center"][1] - defaults["map_size"][1] / 2,
                "y_max": defaults["map_center"][1] + defaults["map_size"][1] / 2,
                "receiver_height_m": defaults["map_center"][2],
                "threshold_dbm": -90.0,
                "exclude_dead_zones": True,
            },
            "power_region": {
                "x_min": bounds["x"][0],
                "x_max": bounds["x"][1],
                "y_min": bounds["y"][0],
                "y_max": bounds["y"][1],
            },
            "constraints": {
                "bs_height_m": defaults["tx"][2],
                "height_m": defaults["tx"][2],
                "candidate_spacing_m": max(min(defaults["map_size"]) / 8.0, 0.5),
                "min_structure_clearance_m": 0.25,
                "max_candidates": 24,
            },
            "wall_constraints": {
                "x_min": bounds["x"][0], "x_max": bounds["x"][1],
                "y_min": bounds["y"][0], "y_max": bounds["y"][1],
                "height_m": defaults["tx"][2], "wall_scope": "all",
                "allowed_structures": [], "allowed_labels": [], "wall_selector": {"side": "all", "relation_to_target": "none"},
                "candidate_spacing_m": max(min(defaults["map_size"]) / 10.0, 0.5),
                "wall_offset_m": 0.08, "min_reference_distance_m": 0.0,
                "max_candidates": 24,
            },
            "ckm_plan": {
                "cell_size_m": max(min(defaults["cell_size"]), 0.25),
                "samples_per_tx": 200_000,
                "validation_samples_per_tx": 200_000,
                "max_depth": 3,
            },
        },
    }


def normalize_bs_plan(raw: dict[str, Any], scene_id: str) -> dict[str, Any]:
    context = scene_context_for_planner(scene_id)
    defaults = context["defaults"]
    bounds = context["bounds_m"]
    optimizer_raw = dict(raw.get("optimizer_config")) if isinstance(raw.get("optimizer_config"), dict) else {}
    if raw.get("objective") is not None:
        optimizer_raw["objective"] = raw.get("objective")
    optimizer_config = optimization.normalize_optimizer_config(
        optimizer_raw,
        default_objective="maximize_coverage",
        allowed_objectives={"maximize_coverage", "maximize_mean_power", "maximize_worst_power"},
    )
    objective = optimizer_config["objective"]
    optimizer_id = str(raw.get("optimizer_id") or "optimizer.exhaustive_single_bs")
    ckm_raw = raw.get("ckm_plan") if isinstance(raw.get("ckm_plan"), dict) else {}
    raw_cell_size = _clamp_number(
        ckm_raw.get("cell_size_m"), defaults["ckm_plan"]["cell_size_m"], 0.05, 1000.0
    )
    target_mode = str(raw.get("target_mode", "specified_region"))
    if target_mode not in {"specified_region", "blindspot_scan", "explicit_receivers"}:
        target_mode = "specified_region"

    target_selector = raw.get("target_selector") if isinstance(raw.get("target_selector"), dict) else {}
    target_raw = raw.get("target_region") if isinstance(raw.get("target_region"), dict) else {}
    if target_mode == "explicit_receivers":
        target_receivers = _normalize_receiver_points(
            raw.get("target_receivers", target_raw.get("receiver_points", raw.get("receiver_points"))),
            bounds,
            defaults["target_region"]["receiver_height_m"],
        )
        target = _region_from_receiver_points(target_receivers, target_raw, defaults["target_region"], bounds, raw_cell_size)
    else:
        target_receivers = []
        target = _normalize_region(target_raw, defaults["target_region"], bounds)
        target.update(candidate_modules.resolve_region_selector(
            ckm.get_scene_payload(scene_id), target, target_selector, defaults["target_region"]["receiver_height_m"]
        ))
    target["receiver_height_m"] = _clamp_number(
        target_raw.get("receiver_height_m"),
        defaults["target_region"]["receiver_height_m"],
        bounds["z"][0],
        bounds["z"][1],
    )
    target["threshold_dbm"] = _clamp_number(
        target_raw.get("threshold_dbm"), -90.0, -200.0, 50.0
    )
    quality_metric = str(
        target_raw.get("quality_metric", raw.get("quality_metric", "rx_power"))
    ).strip().lower()
    if quality_metric not in {"rx_power", "snr", "sinr"}:
        quality_metric = "rx_power"
    target["quality_metric"] = quality_metric
    target["threshold_db"] = _clamp_number(
        target_raw.get(
            "threshold_db",
            target_raw.get("snr_threshold_db", target_raw.get("sinr_threshold_db")),
        ),
        10.0,
        -100.0,
        100.0,
    )
    target["exclude_dead_zones"] = _coerce_bool(target_raw.get("exclude_dead_zones"), True)
    candidate_selector = raw.get("candidate_selector") if isinstance(raw.get("candidate_selector"), dict) else {}
    power = _normalize_region(raw.get("candidate_region", raw.get("power_region")), defaults["power_region"], bounds)
    power.update(candidate_modules.resolve_region_selector(
        ckm.get_scene_payload(scene_id), power, candidate_selector, defaults["constraints"]["bs_height_m"]
    ))

    constraints_raw = raw.get("constraints") if isinstance(raw.get("constraints"), dict) else {}
    constraints = {
        "bs_height_m": _clamp_number(
            constraints_raw.get("height_m", constraints_raw.get("bs_height_m")), defaults["constraints"]["bs_height_m"], bounds["z"][0], bounds["z"][1]
        ),
        "candidate_spacing_m": _clamp_number(
            constraints_raw.get("candidate_spacing_m"), defaults["constraints"]["candidate_spacing_m"], 0.05, 10_000.0
        ),
        "min_structure_clearance_m": _clamp_number(
            constraints_raw.get("min_structure_clearance_m"), 0.25, 0.0, 100.0
        ),
        "max_candidates": int(_clamp_number(constraints_raw.get("max_candidates"), 24, 1, MAX_BS_CANDIDATES)),
    }
    constraints["height_m"] = constraints["bs_height_m"]
    wall_raw = raw.get("wall_constraints") if isinstance(raw.get("wall_constraints"), dict) else {}
    wall_region = _normalize_region(wall_raw, defaults["wall_constraints"], bounds)
    wall_selector = wall_raw.get("wall_selector") if isinstance(wall_raw.get("wall_selector"), dict) else {}
    wall_side = str(wall_selector.get("side", "all")).lower()
    wall_relation = str(wall_selector.get("relation_to_target", "none")).lower()
    labels = wall_raw.get("allowed_labels", [])
    if isinstance(labels, str):
        labels = [part.strip() for part in labels.split(",") if part.strip()]
    structures = wall_raw.get("allowed_structures", [])
    if isinstance(structures, str):
        structures = [part.strip() for part in structures.split(",") if part.strip()]
    wall_constraints = {
        **wall_region,
        "height_m": _clamp_number(wall_raw.get("height_m", wall_raw.get("mount_height_m")), defaults["wall_constraints"]["height_m"], bounds["z"][0], bounds["z"][1]),
        "wall_scope": str(wall_raw.get("wall_scope", "all")) if str(wall_raw.get("wall_scope", "all")) in {"all", "exterior", "interior"} else "all",
        "allowed_structures": [str(value).strip() for value in structures if str(value).strip()][:40] if isinstance(structures, list) else [],
        "allowed_labels": [str(value).strip() for value in labels if str(value).strip()][:40] if isinstance(labels, list) else [],
        "wall_selector": {
            "side": wall_side if wall_side in candidate_modules.WALL_SIDES else "all",
            "relation_to_target": wall_relation if wall_relation in candidate_modules.TARGET_RELATIONS else "none",
        },
        "candidate_spacing_m": _clamp_number(wall_raw.get("candidate_spacing_m"), defaults["wall_constraints"]["candidate_spacing_m"], 0.05, 10_000.0),
        "wall_offset_m": _clamp_number(wall_raw.get("wall_offset_m"), 0.08, 0.01, 2.0),
        "min_reference_distance_m": _clamp_number(wall_raw.get("min_reference_distance_m"), 0.0, 0.0, 100_000.0),
        "max_candidates": int(_clamp_number(wall_raw.get("max_candidates"), 24, 1, MAX_BS_CANDIDATES)),
    }
    candidate_mode = str(raw.get("candidate_mode", "region_grid"))
    if candidate_mode not in {"region_grid", "wall_grid", "explicit_points"}:
        candidate_mode = "region_grid"
    target["receiver_points"] = target_receivers
    samples_per_tx = int(_clamp_number(
        ckm_raw.get("samples_per_tx"), defaults["ckm_plan"]["samples_per_tx"], 100, 10_000_000
    ))
    ckm_plan = {
        "cell_size_m": raw_cell_size,
        "samples_per_tx": samples_per_tx,
        "validation_samples_per_tx": int(
            _clamp_number(ckm_raw.get("validation_samples_per_tx", ckm_raw.get("samples_per_tx")), samples_per_tx, 100, 20_000_000)
        ),
        "max_depth": int(_clamp_number(ckm_raw.get("max_depth"), 3, 0, 12)),
    }
    radio_raw = raw.get("radio") if isinstance(raw.get("radio"), dict) else raw
    radio = {
        "frequency_ghz": _clamp_number(radio_raw.get("frequency_ghz"), 3.5, 0.01, 1000.0),
        "tx_power_dbm": _clamp_number(radio_raw.get("tx_power_dbm"), 10.0, -100.0, 100.0),
        "noise_floor_dbm": _clamp_number(radio_raw.get("noise_floor_dbm"), -80.0, -300.0, 50.0),
        "seed": int(_clamp_number(radio_raw.get("seed"), 42, 0, 2_147_483_647)),
        "display_min_dbm": _clamp_number(radio_raw.get("display_min_dbm"), -120.0, -300.0, 100.0),
        "display_min_db": _clamp_number(radio_raw.get("display_min_db"), -20.0, -300.0, 100.0),
        "los": bool(radio_raw.get("los", True)),
        "specular_reflection": bool(radio_raw.get("specular_reflection", False)),
        "diffuse_reflection": bool(radio_raw.get("diffuse_reflection", True)),
        "refraction": bool(radio_raw.get("refraction", True)),
        "diffraction": bool(radio_raw.get("diffraction", False)),
        "tx_rows": int(_clamp_number(radio_raw.get("tx_rows"), 1, 1, 16)),
        "tx_cols": int(_clamp_number(radio_raw.get("tx_cols"), 1, 1, 16)),
        "antenna_pattern": str(radio_raw.get("antenna_pattern", "iso")),
    }
    if radio["antenna_pattern"] not in {"iso", "dipole", "tr38901"}:
        radio["antenna_pattern"] = "iso"
    solver = raw.get("solver") if isinstance(raw.get("solver"), dict) else {}
    return {
        "scene": scene_id,
        "objective": objective,
        "target_mode": target_mode,
        "target_selector": target_selector,
        "target_region": target,
        "target_receivers": target_receivers,
        "candidate_mode": candidate_mode,
        "candidate_selector": candidate_selector,
        "candidate_region": power,
        "power_region": power,
        "constraints": constraints,
        "wall_constraints": wall_constraints,
        "ckm_plan": ckm_plan,
        "radio": radio,
        "optimizer_id": optimizer_id,
        "optimizer": optimizer_config,
        "solver": {"name": optimizer_id, "rationale": str(solver.get("rationale") or raw.get("explanation") or "")[:800]},
        "explanation": str(raw.get("explanation") or "")[:1000],
    }


def solve_single_bs_deployment(payload: dict[str, Any]) -> dict[str, Any]:
    scene_id = str(payload.get("scene", ""))
    plan = normalize_bs_plan(payload, scene_id)
    scene_payload = ckm.get_scene_payload(scene_id)
    candidates, candidate_info = _generate_candidates(plan, scene_payload, payload.get("candidate_points"))
    target_params = _target_params(plan, candidates[0], scene_payload)
    cell_count = target_params["cells_x"] * target_params["cells_y"]
    if len(candidates) * cell_count > MAX_X2X_CELLS:
        raise BsDeploymentError(
            "X2X CKM is too large; increase receiver cell size or reduce candidate count",
            {"candidate_count": len(candidates), "receiver_cells": cell_count, "limit": MAX_X2X_CELLS},
        )

    if not ckm.sionna_available():
        raise BsDeploymentError("Sionna RT is required for BS deployment", ckm.SIONNA_IMPORT_ERROR)
    path_gain_db = _solve_candidate_ckm(scene_id, target_params, candidates, batch_size=8)
    rx_power_dbm = target_params["tx_power_dbm"] + path_gain_db
    dead_zone_mask = ckm._dead_zone_mask(target_params, scene_payload)
    exclude_dead_zones = bool(plan["target_region"].get("exclude_dead_zones", True))
    valid_mask = ~dead_zone_mask if exclude_dead_zones else np.ones_like(dead_zone_mask, dtype=bool)
    if not np.any(valid_mask):
        raise BsDeploymentError("Target region contains no valid receiver cells")

    candidate_results = _evaluate_candidates(rx_power_dbm, valid_mask, plan)
    def evaluate_set(indices: tuple[int, ...]) -> dict[str, Any]:
        quality = _link_quality_db(rx_power_dbm[list(indices)], plan)
        metrics = _coverage_metrics(quality, valid_mask, _quality_threshold(plan), plan)
        metrics["candidate_indices"] = list(indices)
        return metrics

    try:
        optimization_result = optimization.select_candidate_set(
            candidate_count=len(candidates),
            requested_module=plan["optimizer_id"],
            config=plan["optimizer"],
            task_type="bs",
            evaluate=evaluate_set,
        )
    except optimization.OptimizationModuleError as exc:
        raise BsDeploymentError(str(exc)) from exc
    selected_indices = optimization_result["selected_indices"]
    selected_candidates = [candidates[index] for index in selected_indices]

    validation_params = dict(target_params)
    validation_params["samples_per_tx"] = plan["ckm_plan"]["validation_samples_per_tx"]
    validation_gain_db = _solve_candidate_ckm(
        scene_id, validation_params, selected_candidates, batch_size=min(8, len(selected_candidates))
    )
    validation_per_candidate_rx_dbm = validation_params["tx_power_dbm"] + validation_gain_db
    validation_rx_dbm = _combine_rx_power_dbm(validation_per_candidate_rx_dbm)
    validation_quality_db = _link_quality_db(validation_per_candidate_rx_dbm, plan)
    validation_metrics = _coverage_metrics(validation_quality_db, valid_mask, _quality_threshold(plan), plan)
    validation_metrics["candidate_indices"] = selected_indices

    task_id = uuid.uuid4().hex
    task_dir = DEPLOYMENT_ROOT / task_id
    task_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        task_dir / "x2x_ckm.npz",
        path_gain_db=path_gain_db.astype(np.float32),
        rx_power_dbm=rx_power_dbm.astype(np.float32),
        candidates=np.asarray(candidates, dtype=np.float32),
        valid_mask=valid_mask,
        selected_indices=np.asarray(selected_indices, dtype=np.int32),
        validation_rx_power_dbm=validation_rx_dbm.astype(np.float32),
        validation_quality_db=validation_quality_db.astype(np.float32),
    )
    display_dead_zone_mask = dead_zone_mask if exclude_dead_zones else np.zeros_like(dead_zone_mask, dtype=bool)
    display_range = _quality_display_range(target_params, validation_quality_db, display_dead_zone_mask, plan)
    image = _plot_result(
        scene_payload,
        target_params,
        plan,
        candidates,
        candidate_results,
        selected_indices,
        validation_quality_db,
        display_dead_zone_mask,
        display_range,
    )
    devices = [
        {
            "position": [float(value) for value in candidate],
            "label": f"Selected BS {offset + 1}",
            "kind": "bs",
        }
        for offset, candidate in enumerate(selected_candidates)
    ]
    image_3d = None
    if bool(payload.get("include_static_3d", False)):
        image_3d = ckm._plot_coverage_3d(
            scene_payload,
            target_params,
            validation_quality_db,
            display_dead_zone_mask,
            title="BS deployment result 3D",
            colorbar_label=_quality_colorbar_label(plan),
            devices=[
                {**device, "marker": "^", "color": "#ef4444", "size": 92.0}
                for device in devices
            ],
            threshold_db=_quality_threshold(plan),
            value_range=display_range,
        )
    viewer_3d = {
        "scene_id": scene_id,
        "coverage": ckm._coverage_viewer_payload(
            target_params,
            validation_quality_db,
            valid_mask & ~display_dead_zone_mask & np.isfinite(validation_quality_db),
            label=_quality_colorbar_label(plan),
            threshold_db=_quality_threshold(plan),
            max_points=5500,
            value_range=display_range,
        ),
        "devices": devices,
        "path_points": [],
        "corridor_width_m": 0.0,
    }
    first_index = selected_indices[0]
    result = {
        "task_id": task_id,
        "mode": "sionna-rt-x2x-bs-multi-node-optimization" if len(selected_indices) > 1 else "sionna-rt-x2x-bs-optimization",
        "plan": plan,
        "candidate_generation": candidate_info,
        "ckm": {
            "type": "x2x",
            "shape": [int(value) for value in path_gain_db.shape],
            "artifact": f"deployment_tasks/{task_id}/x2x_ckm.npz",
        },
        "optimization": {
            **optimization_result,
            "combination_model": "noncoherent received-power sum",
        },
        "best": {
            "candidate_index": first_index,
            "candidate_indices": selected_indices,
            "position": [float(value) for value in selected_candidates[0]],
            "positions": [[float(value) for value in candidate] for candidate in selected_candidates],
            "node_count": len(selected_indices),
            "screening_metrics": optimization_result["metrics"],
            "validation_metrics": validation_metrics,
        },
        "candidates": candidate_results,
        "viewer_3d": viewer_3d,
        "image": image,
        "image_3d": image_3d,
    }
    (task_dir / "result.json").write_text(json.dumps({key: value for key, value in result.items() if key not in {"image", "image_3d"}}, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _normalize_region(raw: Any, default: dict[str, Any], bounds: dict[str, list[float]]) -> dict[str, float]:
    source = raw if isinstance(raw, dict) else {}
    x_min = _clamp_number(source.get("x_min"), default["x_min"], bounds["x"][0], bounds["x"][1])
    x_max = _clamp_number(source.get("x_max"), default["x_max"], bounds["x"][0], bounds["x"][1])
    y_min = _clamp_number(source.get("y_min"), default["y_min"], bounds["y"][0], bounds["y"][1])
    y_max = _clamp_number(source.get("y_max"), default["y_max"], bounds["y"][0], bounds["y"][1])
    if x_max <= x_min or y_max <= y_min:
        raise BsDeploymentError("Region bounds must have positive width and height", source)
    return {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max}


def _normalize_receiver_points(raw: Any, bounds: dict[str, list[float]], default_z: float) -> list[list[float]]:
    if not isinstance(raw, list):
        return []
    points: list[list[float]] = []
    for item in raw:
        try:
            values = [item.get("x"), item.get("y"), item.get("z")] if isinstance(item, dict) else list(item)
            x = float(values[0])
            y = float(values[1])
            z = float(values[2]) if len(values) > 2 and values[2] is not None else float(default_z)
        except (TypeError, ValueError, IndexError):
            continue
        if not all(math.isfinite(value) for value in (x, y, z)):
            continue
        if bounds["x"][0] <= x <= bounds["x"][1] and bounds["y"][0] <= y <= bounds["y"][1]:
            points.append([x, y, _clamp_number(z, default_z, bounds["z"][0], bounds["z"][1])])
    return points


def _region_from_receiver_points(
    points: list[list[float]],
    raw: dict[str, Any],
    default: dict[str, Any],
    bounds: dict[str, list[float]],
    cell_size: float,
) -> dict[str, float]:
    if not points:
        raise BsDeploymentError("Explicit receiver target requires at least one valid receiver point")
    xy = np.asarray([[point[0], point[1]] for point in points], dtype=float)
    x_min, x_max = _receiver_axis_bounds(float(np.min(xy[:, 0])), float(np.max(xy[:, 0])), bounds["x"], cell_size)
    y_min, y_max = _receiver_axis_bounds(float(np.min(xy[:, 1])), float(np.max(xy[:, 1])), bounds["y"], cell_size)
    region = {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max}
    if region["x_max"] <= region["x_min"] or region["y_max"] <= region["y_min"]:
        raise BsDeploymentError("Explicit receiver target is too close to scene bounds for the selected receiver grid", {
            "receiver_points": points,
            "cell_size_m": cell_size,
        })
    z_values = [point[2] for point in points]
    region["receiver_height_m"] = _clamp_number(
        raw.get("receiver_height_m"), float(np.median(z_values)), bounds["z"][0], bounds["z"][1]
    )
    return region


def _receiver_axis_bounds(minimum: float, maximum: float, bounds: list[float], cell_size: float) -> tuple[float, float]:
    grid = max(float(cell_size), 1e-6)
    span = max(maximum - minimum + grid, grid)
    cells = max(1, int(math.ceil(span / grid - 1e-9)))
    span = cells * grid
    center = (minimum + maximum) / 2.0
    lower_bound, upper_bound = float(bounds[0]), float(bounds[1])
    if span >= upper_bound - lower_bound:
        return lower_bound, upper_bound
    lower = center - span / 2.0
    upper = center + span / 2.0
    if lower < lower_bound:
        upper += lower_bound - lower
        lower = lower_bound
    if upper > upper_bound:
        lower -= upper - upper_bound
        upper = upper_bound
    return float(lower), float(upper)


def _clamp_number(value: Any, default: float, minimum: float, maximum: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float(default)
    if not math.isfinite(number):
        number = float(default)
    return min(max(number, minimum), maximum)


def _coerce_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    if value is None:
        return default
    return bool(value)


def _generate_candidates(
    plan: dict[str, Any],
    scene_payload: dict[str, Any],
    explicit_points: Any = None,
) -> tuple[list[list[float]], dict[str, Any]]:
    constraints = plan["constraints"]
    mode = plan.get("candidate_mode", "region_grid")
    if mode == "explicit_points" or (isinstance(explicit_points, list) and explicit_points):
        parsed: list[list[float]] = []
        for point in explicit_points:
            try:
                coordinates = [point.get("x"), point.get("y")] if isinstance(point, dict) else list(point)
                x, y = float(coordinates[0]), float(coordinates[1])
            except (TypeError, ValueError, IndexError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                parsed.append([x, y])
        if not parsed:
            raise BsDeploymentError("No valid explicit BS candidate points were provided")
        raw = np.asarray(parsed, dtype=float)
        valid, validity_report = _candidate_validity(
            raw, scene_payload, constraints["bs_height_m"], constraints["min_structure_clearance_m"]
        )
        accepted = raw[valid]
        if len(accepted) == 0:
            raise BsDeploymentError("No legal explicit BS candidates remain after geometry constraints", validity_report)
        return [[float(x), float(y), float(constraints["bs_height_m"])] for x, y in accepted], {
            "source": "explicit-points", "provided_points": len(parsed), "candidate_count": int(len(accepted)),
            "geometry_filter": validity_report,
        }
    try:
        if mode == "wall_grid":
            generated, info = candidate_modules.generate_wall_candidates(
                scene_payload, plan["wall_constraints"], target_region=plan["target_region"]
            )
        else:
            generated, info = candidate_modules.generate_region_candidates(
                scene_payload, plan["candidate_region"], constraints
            )
    except candidate_modules.CandidateModuleError as exc:
        raise BsDeploymentError(str(exc), exc.details) from exc
    return [item["position"] for item in generated], info


def _axis_samples(minimum: float, maximum: float, spacing: float) -> np.ndarray:
    minimum = float(minimum)
    maximum = float(maximum)
    spacing = max(float(spacing), 1e-6)
    span = maximum - minimum
    if span <= spacing:
        return np.asarray([(minimum + maximum) / 2.0])
    count = max(1, int(math.floor(span / spacing)))
    start = minimum + (span - (count - 1) * spacing) / 2.0
    return start + np.arange(count, dtype=float) * spacing


def _candidate_valid_mask(
    points: np.ndarray,
    scene_payload: dict[str, Any],
    height: float,
    clearance: float,
) -> np.ndarray:
    valid, _ = _candidate_validity(points, scene_payload, height, clearance)
    return valid


def _candidate_validity(
    points: np.ndarray,
    scene_payload: dict[str, Any],
    height: float,
    clearance: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    return candidate_modules.candidate_validity(points, scene_payload, height, clearance)


def _target_params(plan: dict[str, Any], candidate: list[float], scene_payload: dict[str, Any]) -> dict[str, Any]:
    target = plan["target_region"]
    ckm_plan = plan["ckm_plan"]
    cell_size = ckm_plan["cell_size_m"]
    payload = {
        "scene": plan["scene"],
        "area": {
            "center_x": (target["x_min"] + target["x_max"]) / 2.0,
            "center_y": (target["y_min"] + target["y_max"]) / 2.0,
            "center_z": target["receiver_height_m"],
            "size_x": target["x_max"] - target["x_min"],
            "size_y": target["y_max"] - target["y_min"],
            "cell_size_x": cell_size,
            "cell_size_y": cell_size,
        },
        "tx": {"x": candidate[0], "y": candidate[1], "z": candidate[2]},
        "rt": {
            "frequency_ghz": plan["radio"]["frequency_ghz"],
            "tx_power_dbm": plan["radio"]["tx_power_dbm"],
            "samples_per_tx": ckm_plan["samples_per_tx"],
            "max_depth": ckm_plan["max_depth"],
            "seed": plan["radio"]["seed"],
            "display_min_dbm": plan["radio"]["display_min_dbm"],
            "display_min_db": plan["radio"].get("display_min_db", -20.0),
            "los": plan["radio"]["los"],
            "specular_reflection": plan["radio"]["specular_reflection"],
            "diffuse_reflection": plan["radio"]["diffuse_reflection"],
            "refraction": plan["radio"]["refraction"],
            "diffraction": plan["radio"]["diffraction"],
        },
        "array": {
            "tx_rows": plan["radio"]["tx_rows"],
            "tx_cols": plan["radio"]["tx_cols"],
            "antenna_pattern": plan["radio"]["antenna_pattern"],
        },
    }
    params = ckm._normalize_payload(payload, scene_payload["bounds"])
    ckm._validate_payload(params, scene_payload["bounds"])
    return params


def _solve_candidate_ckm(
    scene_id: str,
    params: dict[str, Any],
    candidates: list[list[float]],
    *,
    batch_size: int,
) -> np.ndarray:
    batches: list[np.ndarray] = []
    for batch_start in range(0, len(candidates), batch_size):
        batch = candidates[batch_start : batch_start + batch_size]
        scene = ckm._load_sionna_scene(scene_id)
        scene.frequency = params["frequency_ghz"] * 1e9
        scene.tx_array = ckm.PlanarArray(
            num_rows=params["tx_rows"], num_cols=params["tx_cols"], vertical_spacing=0.5,
            horizontal_spacing=0.5, pattern=params["antenna_pattern"], polarization="V",
        )
        scene.rx_array = ckm.PlanarArray(
            num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5, pattern="iso", polarization="V",
        )
        for offset, position in enumerate(batch):
            transmitter = ckm.Transmitter(
                name=f"bs-{batch_start + offset}", position=position, orientation=[0.0, 0.0, 0.0],
                power_dbm=params["tx_power_dbm"],
            )
            scene.add(transmitter)
            transmitter.look_at([params["center_x"], params["center_y"], params["center_z"]])
        solver = ckm.RadioMapSolver()
        with ckm._mitsuba_rectangle_null_bsdf_patch():
            radio_map = solver(
                scene=scene,
                center=[params["center_x"], params["center_y"], params["center_z"]],
                orientation=[0.0, 0.0, 0.0],
                size=[params["size_x"], params["size_y"]],
                cell_size=[params["cell_size_x"], params["cell_size_y"]],
                samples_per_tx=params["samples_per_tx"],
                max_depth=params["max_depth"],
                los=params["los"],
                specular_reflection=params["specular_reflection"],
                diffuse_reflection=params["diffuse_reflection"],
                refraction=params["refraction"],
                diffraction=params["diffraction"],
                seed=params["seed"],
            )
        values = radio_map.path_gain.numpy()
        if values.ndim == 2:
            values = values[np.newaxis, ...]
        ckm._sync_params_to_radio_map(params, values)
        batches.append(10.0 * np.log10(np.maximum(values, ckm.EPS)))
    return np.concatenate(batches, axis=0)


def _evaluate_candidates(rx_power_dbm: np.ndarray, valid_mask: np.ndarray, plan: dict[str, Any]) -> list[dict[str, Any]]:
    threshold = _quality_threshold(plan)
    results: list[dict[str, Any]] = []
    for index, values in enumerate(rx_power_dbm):
        metrics = _coverage_metrics(_link_quality_db(values[np.newaxis, ...], plan), valid_mask, threshold, plan)
        metrics["candidate_index"] = index
        results.append(metrics)
    return results


def _coverage_metrics(values: np.ndarray, valid_mask: np.ndarray, threshold: float, plan: dict[str, Any]) -> dict[str, Any]:
    selected = values[valid_mask & np.isfinite(values)]
    metric = _quality_metric(plan)
    threshold_key = "threshold_dbm" if metric == "rx_power" else "threshold_db"
    if selected.size == 0:
        return {
            "coverage_ratio": 0.0,
            "mean_rx_power_dbm": None,
            "worst_rx_power_dbm": None,
            "p10_rx_power_dbm": None,
            "quality_metric": metric,
            threshold_key: float(threshold),
        }
    metrics = {
        "coverage_ratio": float(np.mean(selected >= threshold)),
        "mean_rx_power_dbm": float(np.mean(selected)),
        "worst_rx_power_dbm": float(np.min(selected)),
        "p10_rx_power_dbm": float(np.percentile(selected, 10)),
        "valid_cells": int(selected.size),
        "covered_cells": int(np.count_nonzero(selected >= threshold)),
        "quality_metric": metric,
        threshold_key: float(threshold),
    }
    if metric != "rx_power":
        metrics.update(
            {
                f"mean_{metric}_db": metrics["mean_rx_power_dbm"],
                f"worst_{metric}_db": metrics["worst_rx_power_dbm"],
                f"p10_{metric}_db": metrics["p10_rx_power_dbm"],
                "noise_floor_dbm": float(plan["radio"]["noise_floor_dbm"]),
            }
        )
    return metrics


def _combine_rx_power_dbm(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim < 3:
        return array
    linear_mw = np.sum(np.power(10.0, array / 10.0), axis=0)
    return 10.0 * np.log10(np.maximum(linear_mw, ckm.EPS))


def _quality_metric(plan: dict[str, Any]) -> str:
    metric = str(plan.get("target_region", {}).get("quality_metric", "rx_power")).strip().lower()
    return metric if metric in {"rx_power", "snr", "sinr"} else "rx_power"


def _quality_threshold(plan: dict[str, Any]) -> float:
    target = plan["target_region"]
    return float(target["threshold_dbm"] if _quality_metric(plan) == "rx_power" else target["threshold_db"])


def _link_quality_db(rx_power_dbm: np.ndarray, plan: dict[str, Any]) -> np.ndarray:
    values = np.asarray(rx_power_dbm, dtype=float)
    if values.ndim == 2:
        values = values[np.newaxis, ...]
    metric = _quality_metric(plan)
    if metric == "rx_power":
        return _combine_rx_power_dbm(values)
    signal_mw = np.power(10.0, values / 10.0)
    signal_mw[~np.isfinite(values)] = 0.0
    noise_mw = float(np.power(10.0, float(plan["radio"]["noise_floor_dbm"]) / 10.0))
    if metric == "sinr":
        strongest = np.max(signal_mw, axis=0)
        interference = np.maximum(np.sum(signal_mw, axis=0) - strongest, 0.0)
        ratio = strongest / np.maximum(interference + noise_mw, ckm.EPS)
    else:
        ratio = np.sum(signal_mw, axis=0) / max(noise_mw, ckm.EPS)
    return 10.0 * np.log10(np.maximum(ratio, ckm.EPS))


def _quality_colorbar_label(plan: dict[str, Any]) -> str:
    metric = _quality_metric(plan)
    if metric == "snr":
        return "Validated SNR [dB]"
    if metric == "sinr":
        return "Validated SINR [dB]"
    return "Validated received power [dBm]"


def _select_best(results: list[dict[str, Any]], objective: str) -> int:
    if objective == "maximize_mean_power":
        key = lambda item: (item["mean_rx_power_dbm"], item["coverage_ratio"], item["p10_rx_power_dbm"])
    elif objective == "maximize_worst_power":
        key = lambda item: (item["worst_rx_power_dbm"], item["p10_rx_power_dbm"], item["coverage_ratio"])
    else:
        key = lambda item: (item["coverage_ratio"], item["p10_rx_power_dbm"], item["mean_rx_power_dbm"])
    return max(range(len(results)), key=lambda index: key(results[index]))


def _plot_result(
    scene_payload: dict[str, Any],
    params: dict[str, Any],
    plan: dict[str, Any],
    candidates: list[list[float]],
    results: list[dict[str, Any]],
    selected_indices: list[int],
    validation_quality_db: np.ndarray,
    dead_zone_mask: np.ndarray,
    value_range: tuple[float, float] | list[float] | None = None,
) -> str:
    fig, axis = plt.subplots(figsize=(9.2, 6.6), dpi=150)
    power = plan["wall_constraints"] if plan.get("candidate_mode") == "wall_grid" else plan["candidate_region"]
    extent = ckm._map_extent(params)
    display_params = ckm._structure_params(scene_payload, params["center_z"])
    display_extent = ckm._map_extent(display_params)
    ckm._draw_structure_base(axis, display_params, scene_payload, params["center_z"])
    vmin, vmax = _quality_display_range(params, validation_quality_db, dead_zone_mask, plan) if value_range is None else (float(value_range[0]), float(value_range[1]))
    image = axis.imshow(
        validation_quality_db, extent=extent, origin="lower", cmap="turbo", interpolation="nearest",
        vmin=vmin, vmax=vmax, aspect="equal", alpha=0.78,
    )
    ckm._draw_dead_zone_overlay(axis, dead_zone_mask, extent, label="Exclude blocked region", zorder=5.5)
    axis.add_patch(
        plt.Rectangle(
            (power["x_min"], power["y_min"]), power["x_max"] - power["x_min"], power["y_max"] - power["y_min"],
            fill=False, edgecolor="#7c3aed", linewidth=1.8, linestyle="--", label="Candidate region", zorder=8,
        )
    )
    scores = np.asarray([item["coverage_ratio"] for item in results], dtype=float)
    points = np.asarray(candidates, dtype=float)
    axis.scatter(points[:, 0], points[:, 1], c=scores, cmap="viridis", s=34, edgecolors="white", linewidths=0.5, zorder=9, label="BS candidates")
    selected = points[selected_indices]
    axis.scatter(
        selected[:, 0], selected[:, 1], marker="*", s=260, c="#ef4444", edgecolors="white",
        linewidths=1.2, zorder=11, label="Selected BS" if len(selected_indices) == 1 else "Selected BSs",
    )
    axis.set_title("BS deployment result", fontsize=12, pad=8)
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.set_xlim(display_extent[0], display_extent[1])
    axis.set_ylim(display_extent[2], display_extent[3])
    axis.set_aspect("equal", adjustable="box")
    axis.grid(color="#ffffff", alpha=0.22, linewidth=0.7)
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        framealpha=1.0,
    )
    colorbar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label(_quality_colorbar_label(plan))
    fig.tight_layout()
    return ckm._fig_to_data_uri(fig)


def _quality_display_range(
    params: dict[str, Any],
    values_db: np.ndarray,
    dead_zone_mask: np.ndarray,
    plan: dict[str, Any],
) -> tuple[float, float]:
    valid_values = values_db[~dead_zone_mask & np.isfinite(values_db)]
    threshold = _quality_threshold(plan)
    if _quality_metric(plan) == "rx_power":
        vmin = float(params["display_min_dbm"])
        if valid_values.size:
            vmax = max(float(np.percentile(valid_values, 98)), threshold + 5.0, vmin + 1.0)
        else:
            vmax = max(float(params["tx_power_dbm"]), threshold + 5.0, vmin + 1.0)
        return vmin, vmax
    vmin = float(plan.get("radio", {}).get("display_min_db", params.get("display_min_db", -20.0)))
    if valid_values.size:
        vmax = max(float(np.percentile(valid_values, 98)), threshold + 5.0)
    else:
        vmax = threshold + 20.0
    if vmax - vmin < 12.0:
        vmax = vmin + 12.0
    return float(vmin), float(vmax)
