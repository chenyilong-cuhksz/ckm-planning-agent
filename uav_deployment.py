from __future__ import annotations

import heapq
import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import bs_deployment as bs
import ckm_sionna as ckm
from run_summary import build_run_summary


ROOT = Path(__file__).resolve().parent
DEPLOYMENT_ROOT = ROOT / "deployment_tasks"
MAX_UAV_BS = 16
MAX_UAV_WAYPOINTS = 32
MAX_UAV_CELLS = 240_000


class UavDeploymentError(Exception):
    def __init__(self, message: str, details: Any | None = None):
        super().__init__(message)
        self.details = details


def scene_context_for_uav_planner(scene_id: str) -> dict[str, Any]:
    if not ckm.scene_exists(scene_id):
        raise UavDeploymentError("Unknown scene", scene_id)
    scene = ckm.get_scene_payload(scene_id)
    bounds = scene["bounds"]
    defaults = scene["defaults"]
    altitude = float(defaults["tx"][2] if len(defaults["tx"]) > 2 else defaults["map_center"][2])
    cell_size = max(min(float(value) for value in defaults["cell_size"]), 0.5)
    return {
        "scene": scene_id,
        "bounds_m": bounds,
        "defaults": {
            "start": [float(defaults["tx"][0]), float(defaults["tx"][1]), altitude],
            "goal": [float(defaults["rx"][0]), float(defaults["rx"][1]), altitude],
            "flight_altitude_m": altitude,
            "base_stations": [[float(value) for value in defaults["tx"]]],
            "planning_region": {
                "x_min": float(bounds["x"][0]), "x_max": float(bounds["x"][1]),
                "y_min": float(bounds["y"][0]), "y_max": float(bounds["y"][1]),
            },
            "constraints": {
                "quality_metric": "sinr", "threshold_db": 5.0,
                "exclude_dead_zones": True, "min_structure_clearance_m": 0.25,
            },
            "ckm_plan": {"cell_size_m": cell_size, "samples_per_tx": 200_000, "max_depth": 3},
            "optimizer": {
                "corridor_width_m": max(2.0 * cell_size, 1.0),
                "snap_radius_m": max(4.0 * cell_size, 5.0),
            },
        },
    }


def solve_uav_trajectory_deployment(payload: dict[str, Any]) -> dict[str, Any]:
    scene_id = str(payload.get("scene", ""))
    plan = normalize_uav_plan(payload, scene_id)
    if not ckm.sionna_available():
        raise UavDeploymentError("Sionna RT is required for UAV trajectory deployment", ckm.SIONNA_IMPORT_ERROR)

    scene_payload = ckm.get_scene_payload(scene_id)
    params = _target_params(plan, scene_payload)
    cell_count = params["cells_x"] * params["cells_y"]
    if cell_count > MAX_UAV_CELLS:
        raise UavDeploymentError(
            "UAV planning grid is too large; increase cell size or reduce planning region",
            {"receiver_cells": cell_count, "limit": MAX_UAV_CELLS},
        )

    path_gain_db = bs._solve_candidate_ckm(scene_id, params, plan["base_stations"], batch_size=8)
    rx_power_dbm = params["tx_power_dbm"] + path_gain_db
    quality_db = _link_quality_db(rx_power_dbm, plan)
    dead_zone = ckm._dead_zone_mask(params, scene_payload)
    clearance_cells = int(math.ceil(plan["constraints"]["min_structure_clearance_m"] / max(_grid_step(params), 1e-9)))
    collision_mask = _inflate_mask(dead_zone, clearance_cells)
    valid_mask = np.isfinite(quality_db)
    if plan["constraints"]["exclude_dead_zones"]:
        valid_mask &= ~collision_mask
    feasible_mask = valid_mask & (quality_db >= plan["constraints"]["threshold_db"])

    xx, yy = ckm._grid_xy(params)
    x_axis = xx[0, :]
    y_axis = yy[:, 0]
    path_feasible_mask = _centerline_feasible_mask(
        feasible_mask,
        plan["constraints"]["corridor_width_m"],
        x_axis,
        y_axis,
    )
    requested_controls = [plan["start"], *plan["required_waypoints"], plan["goal"]]
    control_indices: list[tuple[int, int]] = []
    control_snaps: list[dict[str, Any]] = []
    for control_index, point in enumerate(requested_controls):
        try:
            grid_index, snap = _snap_point_to_feasible(
                point, path_feasible_mask, x_axis, y_axis, plan["constraints"]["snap_radius_m"]
            )
        except UavDeploymentError as exc:
            details = dict(exc.details) if isinstance(exc.details, dict) else {"cause": exc.details}
            details.update({"control_index": control_index, "control_role": _control_role(control_index, len(requested_controls))})
            raise UavDeploymentError(str(exc), details) from exc
        snap["control_index"] = control_index
        snap["role"] = _control_role(control_index, len(requested_controls))
        control_indices.append(grid_index)
        control_snaps.append(snap)

    path_indices: list[tuple[int, int]] = []
    raw_path_indices: list[tuple[int, int]] = []
    leg_reports: list[dict[str, Any]] = []
    smoothing_enabled = bool(plan["constraints"].get("path_smoothing", False))
    for leg_index, (leg_start, leg_goal) in enumerate(zip(control_indices, control_indices[1:])):
        leg_path = _a_star_shortest_path(path_feasible_mask, leg_start, leg_goal, x_axis, y_axis)
        if not leg_path:
            raise UavDeploymentError(
                "No UAV path satisfies the wireless and collision constraints for one required leg",
                {
                    "leg_index": leg_index,
                    "from": control_snaps[leg_index],
                    "to": control_snaps[leg_index + 1],
                    "feasible_cells": int(np.count_nonzero(path_feasible_mask)),
                    "radio_feasible_cells": int(np.count_nonzero(feasible_mask)),
                    "threshold_db": plan["constraints"]["threshold_db"],
                    "quality_metric": plan["constraints"]["quality_metric"],
                },
            )
        raw_leg_path = list(leg_path)
        if smoothing_enabled:
            leg_path = _shortcut_path_indices(leg_path, path_feasible_mask)
        if path_indices and leg_path[0] == path_indices[-1]:
            leg_path = leg_path[1:]
        if raw_path_indices and raw_leg_path[0] == raw_path_indices[-1]:
            raw_leg_path = raw_leg_path[1:]
        path_indices.extend(leg_path)
        raw_path_indices.extend(raw_leg_path)
        leg_reports.append(
            {
                "leg_index": leg_index,
                "grid_point_count": len(leg_path),
                "raw_grid_point_count": len(raw_leg_path),
                "smoothing_applied": bool(smoothing_enabled and len(leg_path) < len(raw_leg_path)),
            }
        )

    path_points = _indices_to_points(path_indices, x_axis, y_axis, plan["flight_altitude_m"])
    raw_path_points = _indices_to_points(raw_path_indices, x_axis, y_axis, plan["flight_altitude_m"])
    path_sample_indices = _path_sample_indices(path_indices, feasible_mask.shape)
    path_quality = np.asarray([quality_db[row, col] for row, col in path_sample_indices], dtype=float)
    serving_indices = np.argmax(_dbm_to_mw(rx_power_dbm[:, [row for row, _ in path_sample_indices], [col for _, col in path_sample_indices]]), axis=0)
    distance_m = _path_distance(path_points)
    raw_distance_m = _path_distance(raw_path_points)
    turn_metrics = _turn_metrics(path_points)
    raw_turn_metrics = _turn_metrics(raw_path_points)
    corridor_mask = _corridor_mask(path_points, feasible_mask, plan["constraints"]["corridor_width_m"], x_axis, y_axis)
    corridor_effective_width_m = _corridor_effective_width(plan["constraints"]["corridor_width_m"], params)
    include_static_3d = bool(payload.get("include_static_3d", False))
    corridor_points = (
        _corridor_points(corridor_mask, x_axis, y_axis, plan["flight_altitude_m"], limit=4500)
        if include_static_3d
        else []
    )

    task_id = uuid.uuid4().hex
    task_dir = DEPLOYMENT_ROOT / task_id
    task_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        task_dir / "uav_trajectory_ckm.npz",
        path_gain_db=path_gain_db.astype(np.float32),
        rx_power_dbm=rx_power_dbm.astype(np.float32),
        quality_db=quality_db.astype(np.float32),
        feasible_mask=feasible_mask,
        path_feasible_mask=path_feasible_mask,
        collision_mask=collision_mask,
        corridor_mask=corridor_mask,
        path_indices=np.asarray(path_indices, dtype=np.int32),
        path_sample_indices=np.asarray(path_sample_indices, dtype=np.int32),
        raw_path_indices=np.asarray(raw_path_indices, dtype=np.int32),
        path_points=np.asarray(path_points, dtype=np.float32),
        raw_path_points=np.asarray(raw_path_points, dtype=np.float32),
        base_stations=np.asarray(plan["base_stations"], dtype=np.float32),
    )

    display_collision_mask = collision_mask if plan["constraints"]["exclude_dead_zones"] else np.zeros_like(collision_mask, dtype=bool)
    display_structure_mask = dead_zone if plan["constraints"]["exclude_dead_zones"] else np.zeros_like(dead_zone, dtype=bool)
    display_range = _quality_display_range(quality_db, display_collision_mask, plan)
    image = _plot_uav_result(
        scene_payload,
        params,
        plan,
        quality_db,
        display_collision_mask,
        display_structure_mask,
        feasible_mask,
        corridor_mask,
        path_points,
        [item["snapped"] for item in control_snaps],
        display_range,
    )
    devices = [
        {
            "position": [float(value) for value in station],
            "label": f"BS {index + 1}",
            "kind": "bs",
        }
        for index, station in enumerate(plan["base_stations"])
    ]
    devices.extend(
        {
            "position": [float(value) for value in snap["snapped"]],
            "label": f"Via {index + 1}",
            "kind": "waypoint",
        }
        for index, snap in enumerate(control_snaps[1:-1])
    )
    image_3d = None
    if include_static_3d:
        image_3d = ckm._plot_coverage_3d(
            scene_payload,
            params,
            quality_db,
            display_collision_mask,
            title="UAV trajectory coverage 3D",
            colorbar_label=_quality_label(plan),
            devices=[
                {
                    **device,
                    "marker": "o" if device["kind"] == "waypoint" else "^",
                    "color": "#f59e0b" if device["kind"] == "waypoint" else "#2563eb",
                    "size": 58.0 if device["kind"] == "waypoint" else 76.0,
                }
                for device in devices
            ],
            path_points=path_points,
            corridor_points=corridor_points,
            threshold_db=plan["constraints"]["threshold_db"],
            value_range=display_range,
        )
    viewer_3d = {
        "scene_id": scene_id,
        "coverage": ckm._coverage_viewer_payload(
            params,
            quality_db,
            ~display_collision_mask & np.isfinite(quality_db),
            label=_quality_label(plan),
            threshold_db=plan["constraints"]["threshold_db"],
            max_points=6000,
            value_range=display_range,
        ),
        "devices": devices,
        "path_points": path_points,
        "corridor_width_m": float(plan["constraints"]["corridor_width_m"]),
    }

    metrics = {
        "path_distance_m": float(distance_m),
        "raw_grid_path_distance_m": float(raw_distance_m),
        "waypoint_count": int(len(path_points)),
        "raw_grid_waypoint_count": int(len(raw_path_points)),
        "required_waypoint_count": int(len(plan["required_waypoints"])),
        "leg_count": int(len(leg_reports)),
        "turn_count": int(turn_metrics["turn_count"]),
        "raw_turn_count": int(raw_turn_metrics["turn_count"]),
        "total_turn_angle_deg": float(turn_metrics["total_turn_angle_deg"]),
        "raw_total_turn_angle_deg": float(raw_turn_metrics["total_turn_angle_deg"]),
        "path_smoothing": bool(smoothing_enabled),
        "min_quality_db": float(np.min(path_quality)),
        "mean_quality_db": float(np.mean(path_quality)),
        "p10_quality_db": float(np.percentile(path_quality, 10)),
        "threshold_db": float(plan["constraints"]["threshold_db"]),
        "quality_metric": plan["constraints"]["quality_metric"],
        "feasible_cells": int(np.count_nonzero(path_feasible_mask)),
        "radio_feasible_cells": int(np.count_nonzero(feasible_mask)),
        "corridor_cells": int(np.count_nonzero(corridor_mask)),
        "serving_bs_sequence": [int(value) for value in serving_indices.tolist()],
    }
    result = {
        "task_id": task_id,
        "mode": "sionna-rt-uav-radio-map-shortest-path",
        "plan": plan,
        "ckm": {
            "type": "bs-uav-radio-map",
            "shape": [int(value) for value in path_gain_db.shape],
            "artifact": f"deployment_tasks/{task_id}/uav_trajectory_ckm.npz",
        },
        "optimization": {
            "algorithm": "A* shortest path on feasible radio/collision grid",
            "trajectory_model": "constant-altitude 2.5D polyline",
            "corridor_model": "physical-width feasible grid tube around the shortest path",
            "path_smoothing": "line-of-sight shortcut smoothing" if smoothing_enabled else "disabled",
        },
        "trajectory": {
            "start": path_points[0],
            "goal": path_points[-1],
            "waypoints": path_points,
            "required_waypoints": [item["snapped"] for item in control_snaps[1:-1]],
            "control_points": control_snaps,
            "legs": leg_reports,
            "distance_m": float(distance_m),
            "start_snap": control_snaps[0],
            "goal_snap": control_snaps[-1],
        },
        "corridor": {
            "width_m": float(plan["constraints"]["corridor_width_m"]),
            "grid_footprint_width_m": float(corridor_effective_width_m),
            "cell_count": int(np.count_nonzero(corridor_mask)),
        },
        "metrics": metrics,
        "reproducibility": build_run_summary("uav", scene_id, _plan_reuse_workflow(plan)),
        "viewer_3d": viewer_3d,
        "image": image,
        "image_3d": image_3d,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (task_dir / "result.json").write_text(
        json.dumps({key: value for key, value in result.items() if key not in {"image", "image_3d"}}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def _plan_reuse_workflow(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": 1,
        "task_type": "uav",
        "scene": plan["scene"],
        "requirement": "",
        "modules": {
            "target": {
                "id": "target.uav_ordered_points",
                "config": {
                    "start": plan["start"], "goal": plan["goal"],
                    "waypoints": plan["required_waypoints"],
                    "flight_altitude_m": plan["flight_altitude_m"],
                },
            },
            "candidate": {
                "id": "candidate.uav_feasible_grid",
                "config": {
                    "planning_region": plan["planning_region"],
                    "constraints": {
                        key: plan["constraints"][key]
                        for key in ("quality_metric", "threshold_db", "exclude_dead_zones", "min_structure_clearance_m")
                    },
                },
            },
            "ckm": {
                "id": "ckm.sionna_uav_multi_bs",
                "config": {
                    "base_stations": plan["base_stations"],
                    "ckm_plan": plan["ckm_plan"],
                    "radio": plan["radio"],
                },
            },
            "optimizer": {
                "id": "optimizer.uav_astar_corridor",
                "config": {
                    "corridor_width_m": plan["constraints"]["corridor_width_m"],
                    "snap_radius_m": plan["constraints"]["snap_radius_m"],
                    "path_smoothing": plan["constraints"].get("path_smoothing", False),
                },
            },
        },
    }


def normalize_uav_plan(raw: dict[str, Any], scene_id: str) -> dict[str, Any]:
    if not ckm.scene_exists(scene_id):
        raise UavDeploymentError("Unknown scene", scene_id)
    scene = ckm.get_scene_payload(scene_id)
    bounds = scene["bounds"]
    defaults = scene["defaults"]
    start_value = raw.get("start")
    goal_value = raw.get("goal")
    start_raw = start_value if isinstance(start_value, (dict, list, tuple)) else {}
    goal_raw = goal_value if isinstance(goal_value, (dict, list, tuple)) else {}
    default_altitude = _clamp(
        raw.get("flight_altitude_m", _raw_point_z(start_raw, _raw_point_z(goal_raw, defaults["tx"][2]))),
        defaults["tx"][2],
        bounds["z"][0],
        bounds["z"][1],
    )
    start = _point_from_raw(start_raw, defaults["tx"], bounds, default_altitude)
    goal = _point_from_raw(goal_raw, defaults["rx"], bounds, default_altitude)
    altitude = _clamp(raw.get("flight_altitude_m"), start[2], bounds["z"][0], bounds["z"][1])
    start[2] = altitude
    goal[2] = altitude

    raw_waypoints = raw.get("waypoints", raw.get("required_waypoints", []))
    if not isinstance(raw_waypoints, list):
        raise UavDeploymentError("waypoints must be a list of x/y coordinates")
    if len(raw_waypoints) > MAX_UAV_WAYPOINTS:
        raise UavDeploymentError("Too many required UAV waypoints", {"limit": MAX_UAV_WAYPOINTS, "actual": len(raw_waypoints)})
    required_waypoints = [
        _point_from_raw(item, start, bounds, altitude)
        for item in raw_waypoints
    ]
    for point in required_waypoints:
        point[2] = altitude

    raw_bs = raw.get("base_stations", raw.get("bs_positions", []))
    if not isinstance(raw_bs, list):
        raw_bs = []
    base_stations = [_point_from_raw(item, defaults["tx"], bounds, defaults["tx"][2]) for item in raw_bs[:MAX_UAV_BS]]
    if not base_stations:
        raise UavDeploymentError("At least one base station position is required")

    ckm_raw = raw.get("ckm_plan") if isinstance(raw.get("ckm_plan"), dict) else {}
    cell_size = _clamp(ckm_raw.get("cell_size_m"), max(min(defaults["cell_size"]), 0.5), 0.05, 1000.0)
    planning_region = _normalize_region(raw.get("planning_region"), bounds, cell_size)

    constraints_raw = raw.get("constraints") if isinstance(raw.get("constraints"), dict) else {}
    quality_metric = str(constraints_raw.get("quality_metric", raw.get("quality_metric", "sinr"))).strip().lower()
    if quality_metric not in {"snr", "sinr"}:
        quality_metric = "sinr"
    default_corridor_width = max(2.0 * cell_size, 1.0)
    corridor_width = _clamp(constraints_raw.get("corridor_width_m"), default_corridor_width, 0.05, 10_000.0)
    constraints = {
        "quality_metric": quality_metric,
        "threshold_db": _clamp(
            constraints_raw.get("threshold_db", constraints_raw.get("snr_threshold_db", constraints_raw.get("sinr_threshold_db"))),
            5.0,
            -300.0,
            100.0,
        ),
        "exclude_dead_zones": _coerce_bool(constraints_raw.get("exclude_dead_zones"), True),
        "min_structure_clearance_m": _clamp(constraints_raw.get("min_structure_clearance_m"), 0.25, 0.0, 100.0),
        "corridor_width_m": corridor_width,
        "snap_radius_m": _clamp(constraints_raw.get("snap_radius_m"), max(2.5 * cell_size, corridor_width), cell_size, 10_000.0),
        "path_smoothing": _coerce_bool(constraints_raw.get("path_smoothing"), False),
    }
    radio_raw = raw.get("radio") if isinstance(raw.get("radio"), dict) else raw
    radio = {
        "frequency_ghz": _clamp(radio_raw.get("frequency_ghz"), 3.5, 0.01, 1000.0),
        "tx_power_dbm": _clamp(radio_raw.get("tx_power_dbm"), 10.0, -100.0, 100.0),
        "noise_floor_dbm": _clamp(radio_raw.get("noise_floor_dbm"), -80.0, -300.0, 50.0),
        "seed": int(_clamp(radio_raw.get("seed"), 42, 0, 2_147_483_647)),
        "display_min_dbm": _clamp(radio_raw.get("display_min_dbm"), -120.0, -300.0, 100.0),
        "display_min_db": _clamp(radio_raw.get("display_min_db"), -20.0, -300.0, 100.0),
        "los": _coerce_bool(radio_raw.get("los"), True),
        "specular_reflection": _coerce_bool(radio_raw.get("specular_reflection"), False),
        "diffuse_reflection": _coerce_bool(radio_raw.get("diffuse_reflection"), True),
        "refraction": _coerce_bool(radio_raw.get("refraction"), True),
        "diffraction": _coerce_bool(radio_raw.get("diffraction"), False),
        "tx_rows": int(_clamp(radio_raw.get("tx_rows"), 1, 1, 16)),
        "tx_cols": int(_clamp(radio_raw.get("tx_cols"), 1, 1, 16)),
        "antenna_pattern": str(radio_raw.get("antenna_pattern", "iso")),
    }
    if radio["antenna_pattern"] not in {"iso", "dipole", "tr38901"}:
        radio["antenna_pattern"] = "iso"
    return {
        "scene": scene_id,
        "start": [float(value) for value in start],
        "goal": [float(value) for value in goal],
        "required_waypoints": [[float(value) for value in point] for point in required_waypoints],
        "flight_altitude_m": float(altitude),
        "base_stations": [[float(value) for value in station] for station in base_stations],
        "planning_region": planning_region,
        "constraints": constraints,
        "ckm_plan": {
            "cell_size_m": cell_size,
            "samples_per_tx": int(_clamp(ckm_raw.get("samples_per_tx"), 200_000, 100, 10_000_000)),
            "max_depth": int(_clamp(ckm_raw.get("max_depth"), 3, 0, 12)),
        },
        "radio": radio,
    }


def _target_params(plan: dict[str, Any], scene_payload: dict[str, Any]) -> dict[str, Any]:
    region = plan["planning_region"]
    cell_size = plan["ckm_plan"]["cell_size_m"]
    ckm._validate_plane_height(plan["flight_altitude_m"], scene_payload["bounds"])
    payload = {
        "scene": plan["scene"],
        "area": {
            "center_x": (region["x_min"] + region["x_max"]) / 2.0,
            "center_y": (region["y_min"] + region["y_max"]) / 2.0,
            "center_z": plan["flight_altitude_m"],
            "size_x": region["x_max"] - region["x_min"],
            "size_y": region["y_max"] - region["y_min"],
            "cell_size_x": cell_size,
            "cell_size_y": cell_size,
        },
        "tx": {"x": plan["base_stations"][0][0], "y": plan["base_stations"][0][1], "z": plan["base_stations"][0][2]},
        "rt": {
            "frequency_ghz": plan["radio"]["frequency_ghz"],
            "tx_power_dbm": plan["radio"]["tx_power_dbm"],
            "samples_per_tx": plan["ckm_plan"]["samples_per_tx"],
            "max_depth": plan["ckm_plan"]["max_depth"],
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
    for station in plan["base_stations"]:
        if not _point_in_bounds(station, scene_payload["bounds"]):
            raise UavDeploymentError("Base station position is outside the selected scene boundary", station)
    return params


def _normalize_region(raw: Any, bounds: dict[str, list[float]], cell_size: float) -> dict[str, float]:
    source = raw if isinstance(raw, dict) else {}
    x_min = _clamp(source.get("x_min"), bounds["x"][0], bounds["x"][0], bounds["x"][1])
    x_max = _clamp(source.get("x_max"), bounds["x"][1], bounds["x"][0], bounds["x"][1])
    y_min = _clamp(source.get("y_min"), bounds["y"][0], bounds["y"][0], bounds["y"][1])
    y_max = _clamp(source.get("y_max"), bounds["y"][1], bounds["y"][0], bounds["y"][1])
    if x_max - x_min < cell_size or y_max - y_min < cell_size:
        raise UavDeploymentError("Planning region must have positive width and height", source)
    return {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max}


def _point_from_raw(raw: Any, default: list[float], bounds: dict[str, list[float]], default_z: float) -> list[float]:
    if isinstance(raw, dict):
        values = [raw.get("x", default[0]), raw.get("y", default[1]), raw.get("z", default_z)]
    elif isinstance(raw, (list, tuple)):
        values = [raw[0] if len(raw) > 0 else default[0], raw[1] if len(raw) > 1 else default[1], raw[2] if len(raw) > 2 else default_z]
    else:
        values = default
    return [
        _clamp(values[0], default[0], bounds["x"][0], bounds["x"][1]),
        _clamp(values[1], default[1], bounds["y"][0], bounds["y"][1]),
        _clamp(values[2], default_z, bounds["z"][0], bounds["z"][1]),
    ]


def _raw_point_z(raw: Any, default: float) -> float:
    if isinstance(raw, dict):
        return raw.get("z", default)
    if isinstance(raw, (list, tuple)) and len(raw) > 2:
        return raw[2]
    return default


def _link_quality_db(rx_power_dbm: np.ndarray, plan: dict[str, Any]) -> np.ndarray:
    values = np.asarray(rx_power_dbm, dtype=float)
    signal_mw = _dbm_to_mw(values)
    signal_mw[~np.isfinite(values)] = 0.0
    noise_mw = float(_dbm_to_mw(np.asarray(plan["radio"]["noise_floor_dbm"])))
    if plan["constraints"]["quality_metric"] == "sinr":
        strongest = np.max(signal_mw, axis=0)
        interference = np.maximum(np.sum(signal_mw, axis=0) - strongest, 0.0)
        ratio = strongest / np.maximum(interference + noise_mw, ckm.EPS)
    else:
        ratio = np.sum(signal_mw, axis=0) / max(noise_mw, ckm.EPS)
    return 10.0 * np.log10(np.maximum(ratio, ckm.EPS))


def _dbm_to_mw(values: np.ndarray) -> np.ndarray:
    return np.power(10.0, np.asarray(values, dtype=float) / 10.0)


def _snap_point_to_feasible(
    point: list[float],
    feasible_mask: np.ndarray,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    snap_radius: float,
) -> tuple[tuple[int, int], dict[str, Any]]:
    xx, yy = np.meshgrid(x_axis, y_axis)
    feasible_indices = np.flatnonzero(feasible_mask.ravel())
    if feasible_indices.size == 0:
        raise UavDeploymentError("No feasible UAV cells satisfy the current constraints")
    distances = np.sqrt((xx.ravel()[feasible_indices] - point[0]) ** 2 + (yy.ravel()[feasible_indices] - point[1]) ** 2)
    best_offset = int(np.argmin(distances))
    distance = float(distances[best_offset])
    if distance > snap_radius:
        nearest_row = int(np.argmin(np.abs(y_axis - point[1])))
        nearest_col = int(np.argmin(np.abs(x_axis - point[0])))
        raise UavDeploymentError(
            "UAV control point cannot be snapped to a feasible cell within snap_radius_m",
            {
                "point": point,
                "nearest_grid_index": [nearest_row, nearest_col],
                "snap_radius_m": snap_radius,
                "nearest_feasible_distance_m": distance,
            },
        )
    flat = int(feasible_indices[best_offset])
    row, col = np.unravel_index(flat, feasible_mask.shape)
    return (int(row), int(col)), {
        "requested": [float(value) for value in point],
        "snapped": [float(x_axis[col]), float(y_axis[row]), float(point[2])],
        "distance_m": distance,
        "grid_index": [int(row), int(col)],
    }


def _control_role(index: int, count: int) -> str:
    if index == 0:
        return "start"
    if index == count - 1:
        return "goal"
    return f"waypoint_{index}"


def _a_star_shortest_path(
    feasible_mask: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    x_axis: np.ndarray,
    y_axis: np.ndarray,
) -> list[tuple[int, int]]:
    rows, cols = feasible_mask.shape
    open_heap: list[tuple[float, float, tuple[int, int]]] = []
    heapq.heappush(open_heap, (_heuristic(start, goal, x_axis, y_axis), 0.0, start))
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    closed: set[tuple[int, int]] = set()
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    while open_heap:
        _, current_cost, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == goal:
            return _reconstruct_path(came_from, current)
        closed.add(current)
        row, col = current
        for dr, dc in offsets:
            nr, nc = row + dr, col + dc
            if nr < 0 or nc < 0 or nr >= rows or nc >= cols or not feasible_mask[nr, nc]:
                continue
            if dr and dc and (not feasible_mask[row, nc] or not feasible_mask[nr, col]):
                continue
            neighbor = (nr, nc)
            edge_cost = math.hypot(float(x_axis[nc] - x_axis[col]), float(y_axis[nr] - y_axis[row]))
            tentative = current_cost + edge_cost
            if tentative >= g_score.get(neighbor, math.inf):
                continue
            came_from[neighbor] = current
            g_score[neighbor] = tentative
            priority = tentative + _heuristic(neighbor, goal, x_axis, y_axis)
            heapq.heappush(open_heap, (priority, tentative, neighbor))
    return []


def _heuristic(a: tuple[int, int], b: tuple[int, int], x_axis: np.ndarray, y_axis: np.ndarray) -> float:
    return math.hypot(float(x_axis[a[1]] - x_axis[b[1]]), float(y_axis[a[0]] - y_axis[b[0]]))


def _reconstruct_path(came_from: dict[tuple[int, int], tuple[int, int]], current: tuple[int, int]) -> list[tuple[int, int]]:
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def _shortcut_path_indices(path: list[tuple[int, int]], feasible_mask: np.ndarray) -> list[tuple[int, int]]:
    if len(path) <= 2:
        return path
    smoothed = [path[0]]
    anchor = 0
    last = len(path) - 1
    while anchor < last:
        candidate = last
        while candidate > anchor + 1 and not _line_cells_feasible(path[anchor], path[candidate], feasible_mask):
            candidate -= 1
        smoothed.append(path[candidate])
        anchor = candidate
    return smoothed


def _line_cells_feasible(start: tuple[int, int], end: tuple[int, int], feasible_mask: np.ndarray) -> bool:
    for row, col in _line_cells(start, end, feasible_mask.shape, include_corner_guards=True):
        if row < 0 or col < 0 or row >= feasible_mask.shape[0] or col >= feasible_mask.shape[1]:
            return False
        if not feasible_mask[row, col]:
            return False
    return True


def _line_cells(
    start: tuple[int, int],
    end: tuple[int, int],
    shape: tuple[int, int],
    *,
    include_corner_guards: bool,
) -> list[tuple[int, int]]:
    row0, col0 = start
    row1, col1 = end
    steps = max(abs(row1 - row0), abs(col1 - col0))
    if steps <= 0:
        return [(row0, col0)]
    cells: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    def add(row: int, col: int) -> None:
        cell = (row, col)
        if cell in seen:
            return
        seen.add(cell)
        cells.append(cell)

    previous: tuple[int, int] | None = None
    for index in range(steps + 1):
        t = index / steps
        row = int(round(row0 + (row1 - row0) * t))
        col = int(round(col0 + (col1 - col0) * t))
        add(row, col)
        if include_corner_guards and previous is not None and row != previous[0] and col != previous[1]:
            add(previous[0], col)
            add(row, previous[1])
        previous = (row, col)
    return cells


def _path_sample_indices(path: list[tuple[int, int]], shape: tuple[int, int]) -> list[tuple[int, int]]:
    if len(path) <= 1:
        return list(path)
    samples: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for start, end in zip(path[:-1], path[1:]):
        for row, col in _line_cells(start, end, shape, include_corner_guards=True):
            if row < 0 or col < 0 or row >= shape[0] or col >= shape[1]:
                continue
            cell = (row, col)
            if cell in seen:
                continue
            seen.add(cell)
            samples.append(cell)
    return samples or list(path)


def _indices_to_points(path: list[tuple[int, int]], x_axis: np.ndarray, y_axis: np.ndarray, altitude: float) -> list[list[float]]:
    return [[float(x_axis[col]), float(y_axis[row]), float(altitude)] for row, col in path]


def _path_distance(points: list[list[float]]) -> float:
    if len(points) < 2:
        return 0.0
    return float(sum(math.dist(a, b) for a, b in zip(points, points[1:])))


def _turn_metrics(points: list[list[float]]) -> dict[str, float | int]:
    if len(points) < 3:
        return {"turn_count": 0, "total_turn_angle_deg": 0.0}
    turn_count = 0
    total_angle = 0.0
    for a, b, c in zip(points, points[1:], points[2:]):
        v1 = np.asarray([b[0] - a[0], b[1] - a[1]], dtype=float)
        v2 = np.asarray([c[0] - b[0], c[1] - b[1]], dtype=float)
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 <= 1e-9 or n2 <= 1e-9:
            continue
        cosine = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        angle = math.degrees(math.acos(cosine))
        if angle > 1.0:
            turn_count += 1
            total_angle += angle
    return {"turn_count": turn_count, "total_turn_angle_deg": total_angle}


def _corridor_mask(
    path_points: list[list[float]],
    feasible_mask: np.ndarray,
    width_m: float,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
) -> np.ndarray:
    points = np.asarray(path_points, dtype=float)
    if len(points) == 0 or width_m <= 0:
        return np.zeros_like(feasible_mask, dtype=bool)
    xx, yy = np.meshgrid(x_axis, y_axis)
    half_width = float(width_m) / 2.0
    tolerance = max(float(np.min(np.diff(x_axis))) if len(x_axis) > 1 else 1.0, 1.0) * 1e-9
    mask = np.zeros_like(feasible_mask, dtype=bool)
    if len(points) == 1:
        distance_sq = (xx - points[0, 0]) ** 2 + (yy - points[0, 1]) ** 2
        mask |= distance_sq <= (half_width + tolerance) ** 2
    else:
        for start, end in zip(points[:-1, :2], points[1:, :2]):
            direction = end - start
            length_sq = float(np.dot(direction, direction))
            if length_sq <= 1e-18:
                distance_sq = (xx - start[0]) ** 2 + (yy - start[1]) ** 2
            else:
                projection = ((xx - start[0]) * direction[0] + (yy - start[1]) * direction[1]) / length_sq
                projection = np.clip(projection, 0.0, 1.0)
                closest_x = start[0] + projection * direction[0]
                closest_y = start[1] + projection * direction[1]
                distance_sq = (xx - closest_x) ** 2 + (yy - closest_y) ** 2
            mask |= distance_sq <= (half_width + tolerance) ** 2
    return mask & feasible_mask


def _corridor_effective_width(width_m: float, params: dict[str, Any]) -> float:
    return float(max(width_m, 0.0))


def _centerline_feasible_mask(
    feasible_mask: np.ndarray,
    width_m: float,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
) -> np.ndarray:
    half_width = float(width_m) / 2.0
    if half_width <= 0:
        return np.asarray(feasible_mask, dtype=bool).copy()
    if len(x_axis) > 1:
        step_x = float(np.median(np.abs(np.diff(x_axis))))
    else:
        step_x = max(half_width, 1.0)
    if len(y_axis) > 1:
        step_y = float(np.median(np.abs(np.diff(y_axis))))
    else:
        step_y = max(half_width, 1.0)
    row_radius = int(math.ceil(half_width / max(step_y, 1e-9)))
    col_radius = int(math.ceil(half_width / max(step_x, 1e-9)))
    out = np.asarray(feasible_mask, dtype=bool).copy()
    rows, cols = feasible_mask.shape
    tolerance = max(step_x, step_y, 1.0) * 1e-9

    for dr in range(-row_radius, row_radius + 1):
        for dc in range(-col_radius, col_radius + 1):
            if dr == 0 and dc == 0:
                continue
            distance = math.hypot(dr * step_y, dc * step_x)
            if distance > half_width + tolerance:
                continue
            shifted = np.zeros_like(out, dtype=bool)
            src_r0 = max(0, -dr)
            src_r1 = min(rows, rows - dr)
            src_c0 = max(0, -dc)
            src_c1 = min(cols, cols - dc)
            dst_r0 = src_r0 + dr
            dst_r1 = src_r1 + dr
            dst_c0 = src_c0 + dc
            dst_c1 = src_c1 + dc
            shifted[dst_r0:dst_r1, dst_c0:dst_c1] = feasible_mask[src_r0:src_r1, src_c0:src_c1]
            out &= shifted
    return out


def _corridor_points(mask: np.ndarray, x_axis: np.ndarray, y_axis: np.ndarray, altitude: float, *, limit: int) -> list[list[float]]:
    rows, cols = np.nonzero(mask)
    if len(rows) > limit:
        step = int(math.ceil(len(rows) / limit))
        rows = rows[::step]
        cols = cols[::step]
    return [[float(x_axis[col]), float(y_axis[row]), float(altitude)] for row, col in zip(rows, cols)]


def _inflate_mask(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    if radius_cells <= 0:
        return np.asarray(mask, dtype=bool).copy()
    source = np.asarray(mask, dtype=bool)
    out = source.copy()
    rows, cols = source.shape
    for dr in range(-radius_cells, radius_cells + 1):
        for dc in range(-radius_cells, radius_cells + 1):
            if dr * dr + dc * dc > radius_cells * radius_cells:
                continue
            src_r0 = max(0, -dr)
            src_r1 = min(rows, rows - dr)
            src_c0 = max(0, -dc)
            src_c1 = min(cols, cols - dc)
            dst_r0 = src_r0 + dr
            dst_r1 = src_r1 + dr
            dst_c0 = src_c0 + dc
            dst_c1 = src_c1 + dc
            out[dst_r0:dst_r1, dst_c0:dst_c1] |= source[src_r0:src_r1, src_c0:src_c1]
    return out


def _plot_uav_result(
    scene_payload: dict[str, Any],
    params: dict[str, Any],
    plan: dict[str, Any],
    quality_db: np.ndarray,
    collision_mask: np.ndarray,
    structure_mask: np.ndarray,
    feasible_mask: np.ndarray,
    corridor_mask: np.ndarray,
    path_points: list[list[float]],
    control_points: list[list[float]],
    value_range: tuple[float, float] | list[float] | None = None,
) -> str:
    fig, axis = plt.subplots(figsize=(9.2, 6.6), dpi=150)
    extent = ckm._map_extent(params)
    display_params = ckm._structure_params(scene_payload, params["center_z"])
    display_extent = ckm._map_extent(display_params)
    ckm._draw_structure_base(axis, display_params, scene_payload, params["center_z"])
    threshold = plan["constraints"]["threshold_db"]
    vmin, vmax = _quality_display_range(quality_db, collision_mask, plan) if value_range is None else (float(value_range[0]), float(value_range[1]))
    image = axis.imshow(
        np.ma.masked_invalid(quality_db),
        extent=extent,
        origin="lower",
        cmap="turbo",
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
        alpha=0.78,
        zorder=4,
    )
    ckm._draw_dead_zone_overlay(axis, structure_mask, extent, label="Exclude blocked region", zorder=5.5)
    _draw_corridor_band(axis, path_points, plan["constraints"]["corridor_width_m"], zorder=6.0)
    path = np.asarray(path_points, dtype=float)
    axis.plot(path[:, 0], path[:, 1], color="#ef4444", linewidth=2.2, zorder=10, label="Shortest UAV path")
    axis.scatter(path[0, 0], path[0, 1], c="#16a34a", s=95, marker="o", edgecolors="white", linewidths=1.0, zorder=11, label="Start")
    axis.scatter(path[-1, 0], path[-1, 1], c="#dc2626", s=105, marker="X", edgecolors="white", linewidths=1.0, zorder=11, label="Goal")
    if len(control_points) > 2:
        via = np.asarray(control_points[1:-1], dtype=float)
        axis.scatter(via[:, 0], via[:, 1], c="#f59e0b", s=68, marker="D", edgecolors="white", linewidths=0.9, zorder=11, label="Required waypoints")
        for index, point in enumerate(via, start=1):
            axis.annotate(f"V{index}", (point[0], point[1]), xytext=(5, 5), textcoords="offset points", fontsize=8, weight="bold", zorder=12)
    stations = np.asarray(plan["base_stations"], dtype=float)
    axis.scatter(stations[:, 0], stations[:, 1], c="#2563eb", s=74, marker="^", edgecolors="white", linewidths=0.8, zorder=11, label="Base stations")
    axis.set_title("UAV trajectory planning result", fontsize=12, pad=8)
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
    colorbar.set_label(_quality_label(plan))
    if vmin <= threshold <= vmax:
        colorbar.ax.axhline(threshold, color="white", linewidth=1.4)
    fig.tight_layout()
    return ckm._fig_to_data_uri(fig)


def _quality_display_range(
    quality_db: np.ndarray,
    collision_mask: np.ndarray,
    plan: dict[str, Any],
) -> tuple[float, float]:
    threshold = float(plan["constraints"]["threshold_db"])
    valid_values = quality_db[np.isfinite(quality_db) & ~collision_mask]
    vmin = float(plan.get("radio", {}).get("display_min_db", -20.0))
    if valid_values.size:
        vmax = max(float(np.percentile(valid_values, 98)), threshold + 5.0)
    else:
        vmax = threshold + 20.0
    if vmax - vmin < 12.0:
        vmax = vmin + 12.0
    return float(vmin), float(vmax)


def _draw_mask_overlay(axis: Any, mask: np.ndarray, extent: list[float], color: str, alpha: float, *, zorder: float) -> None:
    if not np.any(mask):
        return
    rgba = np.zeros((*mask.shape, 4), dtype=float)
    rgb = np.asarray([int(color[i:i + 2], 16) / 255.0 for i in (1, 3, 5)], dtype=float)
    rgba[..., :3] = rgb
    rgba[..., 3] = np.where(mask, alpha, 0.0)
    axis.imshow(rgba, extent=extent, origin="lower", interpolation="nearest", aspect="equal", zorder=zorder)


def _draw_corridor_band(axis: Any, path_points: list[list[float]], width_m: float, *, zorder: float) -> None:
    points = np.asarray(path_points, dtype=float)
    if len(points) < 2 or width_m <= 0:
        return
    half = float(width_m) / 2.0
    first = True
    for start, end in zip(points[:-1, :2], points[1:, :2]):
        direction = end - start
        length = float(np.linalg.norm(direction))
        if length <= 1e-9:
            continue
        side = np.asarray([-direction[1], direction[0]], dtype=float) * (half / length)
        polygon = np.asarray([start + side, end + side, end - side, start - side])
        axis.add_patch(plt.Polygon(
            polygon,
            closed=True,
            facecolor="#16a34a",
            edgecolor="#15803d",
            linewidth=0.5,
            alpha=0.28,
            zorder=zorder,
            label="Feasible corridor" if first else None,
        ))
        first = False
    for point in points[:, :2]:
        axis.add_patch(plt.Circle(
            (float(point[0]), float(point[1])), half,
            facecolor="#16a34a", edgecolor="none", alpha=0.28, zorder=zorder,
        ))


def _quality_label(plan: dict[str, Any]) -> str:
    return "SINR [dB]" if plan["constraints"]["quality_metric"] == "sinr" else "SNR [dB]"


def _grid_step(params: dict[str, Any]) -> float:
    return min(float(params["cell_size_x"]), float(params["cell_size_y"]))


def _point_in_bounds(point: list[float], bounds: dict[str, list[float]]) -> bool:
    return (
        bounds["x"][0] <= point[0] <= bounds["x"][1]
        and bounds["y"][0] <= point[1] <= bounds["y"][1]
        and bounds["z"][0] <= point[2] <= bounds["z"][1]
    )


def _clamp(value: Any, default: float, minimum: float, maximum: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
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
