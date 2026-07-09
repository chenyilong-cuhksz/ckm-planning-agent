from __future__ import annotations

import json
import itertools
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import bs_deployment as bs
import candidate_modules as candidate_modules
import ckm_sionna as ckm
import optimization_modules as optimization


ROOT = Path(__file__).resolve().parent
DEPLOYMENT_ROOT = ROOT / "deployment_tasks"
MAX_IRS_CANDIDATES = 64
MAX_CASCADE_CELLS = 1_500_000


class IrsDeploymentError(Exception):
    def __init__(self, message: str, details: Any | None = None):
        super().__init__(message)
        self.details = details


def scene_context_for_irs_planner(scene_id: str) -> dict[str, Any]:
    if not ckm.scene_exists(scene_id):
        raise IrsDeploymentError("Unknown scene", scene_id)
    scene = ckm.get_scene_payload(scene_id)
    defaults = scene["defaults"]
    bounds = scene["bounds"]
    footprint_span = max(bounds["x"][1] - bounds["x"][0], bounds["y"][1] - bounds["y"][0])
    building_scale = footprint_span >= 30.0 and bounds["z"][1] - bounds["z"][0] >= 8.0
    suggested_mount_height = 3.0 if building_scale else defaults["map_center"][2]
    mount_height = min(max(suggested_mount_height, bounds["z"][0]), bounds["z"][1])
    wall_inventory: list[dict[str, str]] = []
    try:
        items, _, _ = ckm._structure_slice_items(scene_id, mount_height)
        seen: set[tuple[str, str, str]] = set()
        for item in items:
            if not _mountable_wall_item(item):
                continue
            category = str(item.get("category", ""))
            key = (str(item.get("label", "")), category, str(item.get("material", "")))
            if key not in seen:
                seen.add(key)
                wall_inventory.append({"label": key[0], "category": key[1], "material": key[2]})
    except Exception:
        wall_inventory = []
    spatial_context = candidate_modules.scene_spatial_context(scene_id, mount_height)
    wall_inventory = spatial_context.get("walls", [])[:80]
    return {
        "scene_id": scene_id,
        "scene_label": scene["label"],
        "scene_description": scene["description"],
        "bounds_m": bounds,
        "wall_inventory": wall_inventory[:80],
        "spatial_context": spatial_context,
        "defaults": {
            "target_mode": "specified_region",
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
            "bs_position": {"x": defaults["tx"][0], "y": defaults["tx"][1], "z": defaults["tx"][2]},
            "mount_constraints": {
                "x_min": bounds["x"][0], "x_max": bounds["x"][1],
                "y_min": bounds["y"][0], "y_max": bounds["y"][1],
                "mount_height_m": mount_height, "height_m": mount_height, "wall_scope": "all",
                "wall_selector": {"side": "all", "relation_to_target": "none"},
                "allowed_structures": [], "allowed_labels": [], "candidate_spacing_m": max(min(defaults["map_size"]) / 10.0, 0.5),
                "wall_offset_m": 0.08, "min_bs_distance_m": 1.0, "min_reference_distance_m": 1.0,
                "max_candidates": 24,
            },
            "candidate_region": {
                "x_min": bounds["x"][0], "x_max": bounds["x"][1],
                "y_min": bounds["y"][0], "y_max": bounds["y"][1],
            },
            "candidate_constraints": {
                "height_m": mount_height,
                "candidate_spacing_m": max(min(defaults["map_size"]) / 8.0, 0.5),
                "min_structure_clearance_m": 0.25,
                "max_candidates": 24,
            },
            "irs": {"rows": 8, "cols": 8, "phase_mode": "discrete", "phase_levels": 4},
            "ckm_plan": {
                "cell_size_m": max(min(defaults["cell_size"]), 0.25),
                "samples_per_tx": 200_000, "path_samples": 200_000,
                "validation_samples_per_tx": 200_000, "max_depth": 3,
            },
        },
    }


def normalize_irs_plan(raw: dict[str, Any], scene_id: str) -> dict[str, Any]:
    context = scene_context_for_irs_planner(scene_id)
    defaults = context["defaults"]
    bounds = context["bounds_m"]
    optimizer_raw = dict(raw.get("optimizer_config")) if isinstance(raw.get("optimizer_config"), dict) else {}
    if raw.get("objective") is not None:
        optimizer_raw["objective"] = raw.get("objective")
    if str(optimizer_raw.get("objective", "")).strip() == "maximize_coverage_gain":
        optimizer_raw["objective"] = "maximize_coverage"
    optimizer_config = optimization.normalize_optimizer_config(
        optimizer_raw,
        default_objective="maximize_coverage",
        allowed_objectives={"maximize_coverage", "maximize_mean_power", "maximize_worst_power"},
    )
    objective = optimizer_config["objective"]
    optimizer_id = str(raw.get("optimizer_id") or "optimizer.exhaustive_single_irs")
    ckm_raw = raw.get("ckm_plan") if isinstance(raw.get("ckm_plan"), dict) else {}
    raw_cell_size = _clamp(ckm_raw.get("cell_size_m"), defaults["ckm_plan"]["cell_size_m"], 0.05, 1000.0)
    target_mode = str(raw.get("target_mode", defaults["target_mode"]))
    if target_mode not in {"blindspot_scan", "specified_region", "explicit_receivers"}:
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
    target["receiver_height_m"] = _clamp(
        target_raw.get("receiver_height_m"), defaults["target_region"]["receiver_height_m"], bounds["z"][0], bounds["z"][1]
    )
    target["threshold_dbm"] = _clamp(target_raw.get("threshold_dbm"), -90.0, -200.0, 50.0)
    target["exclude_dead_zones"] = _coerce_bool(target_raw.get("exclude_dead_zones"), True)

    bs_raw = raw.get("bs_position") if isinstance(raw.get("bs_position"), dict) else raw.get("bs", {})
    if not isinstance(bs_raw, dict):
        bs_raw = {}
    bs_position = {
        "x": _clamp(bs_raw.get("x"), defaults["bs_position"]["x"], bounds["x"][0], bounds["x"][1]),
        "y": _clamp(bs_raw.get("y"), defaults["bs_position"]["y"], bounds["y"][0], bounds["y"][1]),
        "z": _clamp(bs_raw.get("z"), defaults["bs_position"]["z"], bounds["z"][0], bounds["z"][1]),
    }

    mount_raw = raw.get("mount_constraints") if isinstance(raw.get("mount_constraints"), dict) else {}
    mount_region = _normalize_region(mount_raw, defaults["mount_constraints"], bounds)
    wall_scope = str(mount_raw.get("wall_scope", "all"))
    if wall_scope not in {"all", "exterior", "interior"}:
        wall_scope = "all"
    labels = mount_raw.get("allowed_labels", [])
    if isinstance(labels, str):
        labels = [part.strip() for part in labels.split(",") if part.strip()]
    if not isinstance(labels, list):
        labels = []
    structures = mount_raw.get("allowed_structures", [])
    if isinstance(structures, str):
        structures = [part.strip() for part in structures.split(",") if part.strip()]
    if not isinstance(structures, list):
        structures = []
    wall_selector = mount_raw.get("wall_selector") if isinstance(mount_raw.get("wall_selector"), dict) else {}
    wall_side = str(wall_selector.get("side", "all")).lower()
    wall_relation = str(wall_selector.get("relation_to_target", "none")).lower()
    mount_constraints = {
        **mount_region,
        "mount_height_m": _clamp(mount_raw.get("height_m", mount_raw.get("mount_height_m")), defaults["mount_constraints"]["mount_height_m"], bounds["z"][0], bounds["z"][1]),
        "wall_scope": wall_scope,
        "allowed_structures": [str(value).strip() for value in structures if str(value).strip()][:40],
        "allowed_labels": [str(value).strip() for value in labels if str(value).strip()][:40],
        "wall_selector": {
            "side": wall_side if wall_side in candidate_modules.WALL_SIDES else "all",
            "relation_to_target": wall_relation if wall_relation in candidate_modules.TARGET_RELATIONS else "none",
        },
        "candidate_spacing_m": _clamp(mount_raw.get("candidate_spacing_m"), defaults["mount_constraints"]["candidate_spacing_m"], 0.05, 10_000.0),
        "wall_offset_m": _clamp(mount_raw.get("wall_offset_m"), 0.08, 0.01, 2.0),
        "min_bs_distance_m": _clamp(mount_raw.get("min_reference_distance_m", mount_raw.get("min_bs_distance_m")), 1.0, 0.0, 100_000.0),
        "max_candidates": int(_clamp(mount_raw.get("max_candidates"), 24, 1, MAX_IRS_CANDIDATES)),
        "flush_mount": _coerce_bool(mount_raw.get("flush_mount"), True),
    }
    mount_constraints["height_m"] = mount_constraints["mount_height_m"]
    mount_constraints["min_reference_distance_m"] = mount_constraints["min_bs_distance_m"]

    candidate_region_raw = raw.get("candidate_region") if isinstance(raw.get("candidate_region"), dict) else {}
    candidate_region = _normalize_region(candidate_region_raw, defaults["candidate_region"], bounds)
    candidate_selector = raw.get("candidate_selector") if isinstance(raw.get("candidate_selector"), dict) else {}
    candidate_region.update(candidate_modules.resolve_region_selector(
        ckm.get_scene_payload(scene_id), candidate_region, candidate_selector, mount_constraints["mount_height_m"]
    ))
    candidate_constraints_raw = raw.get("candidate_constraints") if isinstance(raw.get("candidate_constraints"), dict) else {}
    candidate_constraints = {
        "height_m": _clamp(candidate_constraints_raw.get("height_m"), defaults["candidate_constraints"]["height_m"], bounds["z"][0], bounds["z"][1]),
        "candidate_spacing_m": _clamp(candidate_constraints_raw.get("candidate_spacing_m"), defaults["candidate_constraints"]["candidate_spacing_m"], 0.05, 10_000.0),
        "min_structure_clearance_m": _clamp(candidate_constraints_raw.get("min_structure_clearance_m"), 0.25, 0.0, 100.0),
        "max_candidates": int(_clamp(candidate_constraints_raw.get("max_candidates"), 24, 1, MAX_IRS_CANDIDATES)),
    }
    candidate_mode = str(raw.get("candidate_mode", "wall_grid"))
    if candidate_mode not in {"region_grid", "wall_grid", "explicit_points"}:
        candidate_mode = "wall_grid"

    irs_raw = raw.get("irs") if isinstance(raw.get("irs"), dict) else {}
    phase_mode = str(irs_raw.get("phase_mode", irs_raw.get("phase_control", "discrete"))).strip().lower()
    if phase_mode not in {"discrete", "continuous"}:
        phase_mode = "discrete"
    irs = {
        "rows": int(_clamp(irs_raw.get("rows"), 8, 1, 32)),
        "cols": int(_clamp(irs_raw.get("cols"), 8, 1, 32)),
        "phase_mode": phase_mode,
        "phase_levels": int(_clamp(irs_raw.get("phase_levels"), 4, 2, 64)),
    }
    if irs["rows"] * irs["cols"] > ckm.MAX_IRS_ELEMENTS:
        raise IrsDeploymentError(f"IRS has too many elements. Maximum is {ckm.MAX_IRS_ELEMENTS}")

    target["receiver_points"] = target_receivers
    samples_per_tx = int(_clamp(ckm_raw.get("samples_per_tx"), defaults["ckm_plan"]["samples_per_tx"], 100, 10_000_000))
    ckm_plan = {
        "cell_size_m": raw_cell_size,
        "samples_per_tx": samples_per_tx,
        "path_samples": int(_clamp(ckm_raw.get("path_samples", ckm_raw.get("samples_per_tx")), samples_per_tx, 100, 10_000_000)),
        "validation_samples_per_tx": int(_clamp(ckm_raw.get("validation_samples_per_tx", ckm_raw.get("samples_per_tx")), samples_per_tx, 100, 20_000_000)),
        "max_depth": int(_clamp(ckm_raw.get("max_depth"), 3, 0, 12)),
    }
    radio_raw = raw.get("radio") if isinstance(raw.get("radio"), dict) else raw
    radio = {
        "frequency_ghz": _clamp(radio_raw.get("frequency_ghz"), 3.5, 0.01, 1000.0),
        "tx_power_dbm": _clamp(radio_raw.get("tx_power_dbm"), 10.0, -100.0, 100.0),
        "noise_floor_dbm": _clamp(radio_raw.get("noise_floor_dbm"), -80.0, -300.0, 50.0),
        "seed": int(_clamp(radio_raw.get("seed"), 42, 0, 2_147_483_647)),
        "display_min_dbm": _clamp(radio_raw.get("display_min_dbm"), -120.0, -300.0, 100.0),
        "los": bool(radio_raw.get("los", True)),
        "specular_reflection": bool(radio_raw.get("specular_reflection", False)),
        "diffuse_reflection": bool(radio_raw.get("diffuse_reflection", True)),
        "refraction": bool(radio_raw.get("refraction", True)),
        "diffraction": bool(radio_raw.get("diffraction", False)),
        "tx_rows": int(_clamp(radio_raw.get("tx_rows"), 1, 1, 16)),
        "tx_cols": int(_clamp(radio_raw.get("tx_cols"), 1, 1, 16)),
        "antenna_pattern": str(radio_raw.get("antenna_pattern", "iso")),
    }
    if radio["antenna_pattern"] not in {"iso", "dipole", "tr38901"}:
        radio["antenna_pattern"] = "iso"
    solver = raw.get("solver") if isinstance(raw.get("solver"), dict) else {}
    return {
        "scene": scene_id, "objective": objective, "target_mode": target_mode,
        "target_selector": target_selector,
        "target_region": target, "target_receivers": target_receivers, "bs_position": bs_position, "mount_constraints": mount_constraints,
        "candidate_mode": candidate_mode, "candidate_selector": candidate_selector,
        "orientation_mode": "wall_normal" if candidate_mode == "wall_grid" and mount_constraints["flush_mount"] else "optimized_bisector",
        "candidate_region": candidate_region, "candidate_constraints": candidate_constraints,
        "irs": irs, "ckm_plan": ckm_plan, "radio": radio,
        "optimizer_id": optimizer_id, "optimizer": optimizer_config,
        "solver": {"name": optimizer_id, "rationale": str(solver.get("rationale") or raw.get("explanation") or "")[:800]},
        "explanation": str(raw.get("explanation") or "")[:1000],
    }


def solve_single_irs_deployment(payload: dict[str, Any]) -> dict[str, Any]:
    scene_id = str(payload.get("scene", ""))
    plan = normalize_irs_plan(payload, scene_id)
    if not ckm.sionna_available():
        raise IrsDeploymentError("Sionna RT is required for IRS deployment", ckm.SIONNA_IMPORT_ERROR)
    scene_payload = ckm.get_scene_payload(scene_id)
    candidates, candidate_info = _generate_candidates(plan, scene_payload, payload.get("candidate_points"))
    generated_candidates = list(candidates)
    generated_wall_sides = sorted({str(candidate.get("wall_side", "")) for candidate in candidates if candidate.get("wall_side")})
    params = _target_params(plan, scene_payload)
    cells = params["cells_x"] * params["cells_y"]

    baseline_gain_db = ckm._solve_with_sionna(scene_id, params)
    baseline_dbm = params["tx_power_dbm"] + baseline_gain_db
    dead_zone = ckm._dead_zone_mask(params, scene_payload)
    exclude_dead_zones = bool(plan["target_region"].get("exclude_dead_zones", True))
    valid_mask = np.isfinite(baseline_dbm)
    if exclude_dead_zones:
        valid_mask &= ~dead_zone
    if not np.any(valid_mask):
        raise IrsDeploymentError("Target region contains no valid receiver cells")

    positions = [candidate["position"] for candidate in candidates]
    first_hop_db = _solve_point_links(scene_id, params, positions, plan["ckm_plan"]["path_samples"])
    reachable_mask = np.isfinite(first_hop_db) & (first_hop_db > ckm.IRS_BLOCKED_GAIN_DB + 3.0)
    rejected_unilluminated = int(np.count_nonzero(~reachable_mask))
    if not np.any(reachable_mask):
        raise IrsDeploymentError(
            "The known BS cannot illuminate any legal IRS candidate",
            {
                "candidate_count": len(candidates),
                "mount_height_m": plan["mount_constraints"]["mount_height_m"],
                "suggestion": "Choose walls facing the BS, adjust the mount height or BS position, or enable additional propagation mechanisms.",
            },
        )
    if rejected_unilluminated:
        candidates = [candidate for candidate, keep in zip(candidates, reachable_mask) if keep]
        first_hop_db = first_hop_db[reachable_mask]
        positions = [candidate["position"] for candidate in candidates]
    candidate_info["generated_candidate_count"] = int(candidate_info.get("candidate_count", len(reachable_mask)))
    candidate_info["generated_wall_sides"] = generated_wall_sides
    candidate_info["rejected_unilluminated_by_bs"] = rejected_unilluminated
    reachable_wall_sides = sorted({str(candidate.get("wall_side", "")) for candidate in candidates if candidate.get("wall_side")})
    candidate_info["reachable_wall_sides"] = reachable_wall_sides
    candidate_info["candidate_count"] = len(candidates)
    if len(candidates) * cells > MAX_CASCADE_CELLS:
        raise IrsDeploymentError(
            "Cascaded CKM is too large; increase receiver grid size or reduce IRS candidates",
            {"candidate_count": len(candidates), "receiver_cells": cells, "limit": MAX_CASCADE_CELLS},
        )
    second_hop_db = bs._solve_candidate_ckm(scene_id, params, positions, batch_size=8)
    focus_context = _cascade_eval_context(plan, params, baseline_dbm, valid_mask, scene_payload)
    focus_reachable_mask = np.asarray(
        [
            np.any(_candidate_focus_mask(focus_context, candidate["position"], candidate_second))
            for candidate, candidate_second in zip(candidates, second_hop_db)
        ],
        dtype=bool,
    )
    rejected_no_focus_path = int(np.count_nonzero(~focus_reachable_mask))
    if not np.any(focus_reachable_mask):
        raise IrsDeploymentError(
            "No IRS candidate has a direct path to any legal target focus cell",
            {
                "candidate_count": len(candidates),
                "target_region": plan["target_region"],
                "suggestion": "Choose walls facing the target region, adjust the target region, or change the IRS mount height.",
            },
        )
    if rejected_no_focus_path:
        candidates = [candidate for candidate, keep in zip(candidates, focus_reachable_mask) if keep]
        first_hop_db = first_hop_db[focus_reachable_mask]
        second_hop_db = second_hop_db[focus_reachable_mask]
        positions = [candidate["position"] for candidate in candidates]
    candidate_info["rejected_no_direct_focus_path"] = rejected_no_focus_path
    candidate_info["candidate_count"] = len(candidates)
    cascade_db, combined_dbm, results, focus_points, phase_alternatives = _evaluate_cascades(
        plan, params, scene_payload, candidates, baseline_dbm, first_hop_db, second_hop_db, valid_mask
    )
    def evaluate_set(indices: tuple[int, ...]) -> dict[str, Any]:
        _, metrics = _combine_screening_phase_assignment(
            phase_alternatives, indices, plan, baseline_dbm, params["tx_power_dbm"], valid_mask,
            plan["target_region"]["threshold_dbm"],
        )
        metrics["candidate_indices"] = list(indices)
        selected = [candidates[index] for index in indices]
        metrics["wall_side_diversity"] = len({str(item.get("wall_side", "")) for item in selected if item.get("wall_side")})
        metrics["wall_id_diversity"] = len({str(item.get("wall_id", "")) for item in selected if item.get("wall_id")})
        return metrics

    try:
        optimization_result = optimization.select_candidate_set(
            candidate_count=len(candidates),
            requested_module=plan["optimizer_id"],
            config=plan["optimizer"],
            task_type="irs",
            evaluate=evaluate_set,
        )
    except optimization.OptimizationModuleError as exc:
        raise IrsDeploymentError(str(exc)) from exc
    selected_indices = optimization_result["selected_indices"]
    selected_candidates = [candidates[index] for index in selected_indices]

    validation_params = dict(params)
    validation_params["samples_per_tx"] = plan["ckm_plan"]["validation_samples_per_tx"]
    validation_baseline_gain = ckm._solve_with_sionna(scene_id, validation_params)
    validation_baseline_dbm = validation_params["tx_power_dbm"] + validation_baseline_gain
    validation_valid_mask = np.isfinite(validation_baseline_dbm)
    if exclude_dead_zones:
        validation_valid_mask &= ~dead_zone
    validation_positions = [candidate["position"] for candidate in selected_candidates]
    validation_second = bs._solve_candidate_ckm(
        scene_id, validation_params, validation_positions, batch_size=min(8, len(validation_positions))
    )
    validation_first = _solve_point_links(
        scene_id, validation_params, validation_positions, plan["ckm_plan"]["validation_samples_per_tx"]
    )
    validation_cascade, validation_selected_map, validation_metrics, validation_focus, validation_focus_strategies = (
        _evaluate_selected_cascades_diverse(
            plan, validation_params, selected_candidates, validation_baseline_dbm,
            validation_first, validation_second, validation_valid_mask, scene_payload,
        )
    )
    validation_orientations = [
        _candidate_orientation(plan, candidate, validation_params, focus[0], focus[1])
        for candidate, focus in zip(selected_candidates, validation_focus)
    ]
    validation_metrics["orientation_modes"] = [item[1] for item in validation_orientations]
    validation_metrics["orientation_normals_xy"] = [item[0] for item in validation_orientations]
    validation_metrics["candidate_indices"] = selected_indices
    duplicate_focus_count = int(validation_metrics.get("duplicate_phase_focus_count", 0) or 0)
    baseline_metrics = _metrics(
        validation_baseline_dbm, validation_valid_mask, plan["target_region"]["threshold_dbm"]
    )
    mean_improvement_db = (
        float(validation_metrics["mean_rx_power_dbm"] - baseline_metrics["mean_rx_power_dbm"])
        if validation_metrics["mean_rx_power_dbm"] is not None and baseline_metrics["mean_rx_power_dbm"] is not None
        else 0.0
    )
    minimum_coverage_step = 1.0 / max(int(validation_metrics.get("valid_cells", 1)), 1)
    beneficial = bool(
        validation_metrics.get("coverage_gain", 0.0) >= minimum_coverage_step
        or mean_improvement_db >= 0.1
    )
    warnings: list[str] = []
    if (
        plan["candidate_mode"] == "wall_grid"
        and plan["mount_constraints"].get("wall_selector", {}).get("relation_to_target") == "corner"
        and len(generated_wall_sides) >= 2
        and len(reachable_wall_sides) < 2
    ):
        warnings.append(
            "The corner wall selector generated multiple wall-side candidates, but after BS-to-IRS illumination filtering only "
            f"{', '.join(reachable_wall_sides) or 'no wall side'} remained reachable. Adjust the BS position, mount height, "
            "or propagation mechanisms if the other wall side should participate."
        )
    if not beneficial:
        warnings.append(
            "No coverage lift was found under the current BS, target, wall, and propagation settings. "
            "This often means the baseline is already saturated, for example when specular reflection provides strong direct coverage."
        )
    if duplicate_focus_count:
        warnings.append(
            f"{duplicate_focus_count} IRS panels still share a phase focus because no higher-scoring distinct focus assignment was available."
        )

    task_id = uuid.uuid4().hex
    task_dir = DEPLOYMENT_ROOT / task_id
    task_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        task_dir / "cascaded_ckm.npz",
        baseline_path_gain_db=baseline_gain_db.astype(np.float32),
        first_hop_path_gain_db=first_hop_db.astype(np.float32),
        second_hop_path_gain_db=second_hop_db.astype(np.float32),
        cascade_path_gain_db=cascade_db.astype(np.float32),
        combined_rx_power_dbm=combined_dbm.astype(np.float32),
        candidates=np.asarray(positions, dtype=np.float32),
        valid_mask=valid_mask,
        selected_indices=np.asarray(selected_indices, dtype=np.int32),
        validation_combined_rx_power_dbm=validation_selected_map.astype(np.float32),
    )
    display_dead_zone = dead_zone if exclude_dead_zones else np.zeros_like(dead_zone, dtype=bool)
    display_range = _power_display_range(params, validation_selected_map, display_dead_zone, plan["target_region"]["threshold_dbm"])
    image, visualization = _plot_result(
        scene_payload, params, plan, candidates, results, selected_indices,
        validation_selected_map, display_dead_zone, validation_focus,
        [item[0] for item in validation_orientations], generated_candidates,
        display_range,
    )
    devices = [
        {
            "position": [float(params["tx_x"]), float(params["tx_y"]), float(params["tx_z"])],
            "label": "Known BS",
            "kind": "bs",
        },
        *[
            {
                "position": [float(value) for value in candidate["wall_point"]],
                "label": f"Selected IRS {index + 1}",
                "kind": "irs",
                "orientation_normal_xy": validation_orientations[index][0],
                "orientation_mode": validation_orientations[index][1],
            }
            for index, candidate in enumerate(selected_candidates)
        ],
        *[
            {
                "position": [float(focus[0]), float(focus[1]), float(params["center_z"])],
                "label": f"Phase focus {index + 1}",
                "kind": "focus",
            }
            for index, focus in enumerate(validation_focus)
        ],
    ]
    image_3d = None
    if bool(payload.get("include_static_3d", False)):
        static_styles = {
            "bs": {"marker": "^", "color": "#ef4444", "size": 86.0},
            "irs": {"marker": "s", "color": "#f59e0b", "size": 74.0},
            "focus": {"marker": "o", "color": "#22c55e", "size": 48.0},
        }
        image_3d = ckm._plot_coverage_3d(
            scene_payload,
            params,
            validation_selected_map,
            display_dead_zone,
            title="IRS-enhanced coverage 3D",
            colorbar_label="IRS-enhanced received power [dBm]",
            devices=[{**device, **static_styles[device["kind"]]} for device in devices],
            threshold_db=plan["target_region"]["threshold_dbm"],
            value_range=display_range,
        )
    viewer_3d = {
        "scene_id": scene_id,
        "coverage": ckm._coverage_viewer_payload(
            params,
            validation_selected_map,
            validation_valid_mask & ~display_dead_zone & np.isfinite(validation_selected_map),
            label="IRS-enhanced received power [dBm]",
            threshold_db=plan["target_region"]["threshold_dbm"],
            max_points=5500,
            value_range=display_range,
        ),
        "devices": devices,
        "path_points": [],
        "corridor_width_m": 0.0,
    }
    first_index = selected_indices[0]
    first_candidate = selected_candidates[0]
    result = {
        "task_id": task_id,
        "mode": "sionna-rt-cascaded-multi-irs-optimization" if len(selected_indices) > 1 else "sionna-rt-cascaded-single-irs-optimization",
        "plan": plan,
        "candidate_generation": candidate_info,
        "ckm": {
            "type": "bs-irs-rx-cascade",
            "shape": [int(value) for value in cascade_db.shape],
            "artifact": f"deployment_tasks/{task_id}/cascaded_ckm.npz",
            "first_hop_source": "sionna-path-solver",
            "second_hop_source": "sionna-radio-map",
            "cascade_model": "h2^T Phi h1",
        },
        "optimization": {
            **optimization_result,
            "combination_model": "noncoherent sum of independently phase-focused IRS contributions",
            "approximation": len(selected_indices) > 1,
            "phase_control_mode": plan["irs"]["phase_mode"],
            "phase_levels": None if plan["irs"]["phase_mode"] == "continuous" else plan["irs"]["phase_levels"],
            "phase_focus_search": "objective-scored single-focus and regional phase-codebook candidates",
        },
        "baseline_metrics": baseline_metrics,
        "diagnostics": {
            "beneficial_deployment_found": beneficial,
            "mean_power_improvement_db": mean_improvement_db,
            "rejected_unilluminated_candidates": rejected_unilluminated,
            "duplicate_phase_focus_count": duplicate_focus_count,
            "unique_phase_focus_count": int(validation_metrics.get("unique_phase_focus_count", len(validation_focus)) or 0),
        },
        "warnings": warnings,
        "best": {
            "candidate_index": first_index,
            "candidate_indices": selected_indices,
            "position": first_candidate["wall_point"],
            "positions": [candidate["wall_point"] for candidate in selected_candidates],
            "ray_tracing_position": first_candidate["position"],
            "ray_tracing_positions": [candidate["position"] for candidate in selected_candidates],
            "node_count": len(selected_indices),
            "wall": {
                key: first_candidate.get(key)
                for key in ("label", "category", "material", "wall_point", "normal", "wall_code", "wall_id", "wall_side", "wall_segment", "component_extent")
            },
            "walls": [
                {key: candidate.get(key) for key in ("label", "category", "material", "wall_point", "normal", "wall_code", "wall_id", "wall_side", "wall_segment", "component_extent")}
                for candidate in selected_candidates
            ],
            "focus": validation_focus[0],
            "focus_points": validation_focus,
            "focus_strategies": validation_focus_strategies,
            "orientation_mode": validation_orientations[0][1],
            "orientation_normal_xy": validation_orientations[0][0],
            "orientation_modes": [item[1] for item in validation_orientations],
            "orientation_normals_xy": [item[0] for item in validation_orientations],
            "first_hop_path_gain_db": float(validation_first[0]),
            "first_hop_path_gains_db": [float(value) for value in validation_first],
            "screening_metrics": optimization_result["metrics"],
            "validation_metrics": validation_metrics,
        },
        "candidates": results,
        "visualization": visualization,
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


def _normalize_region(raw: dict[str, Any], default: dict[str, Any], bounds: dict[str, list[float]]) -> dict[str, float]:
    x_min = _clamp(raw.get("x_min"), default["x_min"], bounds["x"][0], bounds["x"][1])
    x_max = _clamp(raw.get("x_max"), default["x_max"], bounds["x"][0], bounds["x"][1])
    y_min = _clamp(raw.get("y_min"), default["y_min"], bounds["y"][0], bounds["y"][1])
    y_max = _clamp(raw.get("y_max"), default["y_max"], bounds["y"][0], bounds["y"][1])
    if x_max <= x_min or y_max <= y_min:
        raise IrsDeploymentError("Region bounds must have positive width and height", raw)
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
            points.append([x, y, _clamp(z, default_z, bounds["z"][0], bounds["z"][1])])
    return points


def _region_from_receiver_points(
    points: list[list[float]],
    raw: dict[str, Any],
    default: dict[str, Any],
    bounds: dict[str, list[float]],
    cell_size: float,
) -> dict[str, float]:
    if not points:
        raise IrsDeploymentError("Explicit receiver target requires at least one valid receiver point")
    xy = np.asarray([[point[0], point[1]] for point in points], dtype=float)
    x_min, x_max = _receiver_axis_bounds(float(np.min(xy[:, 0])), float(np.max(xy[:, 0])), bounds["x"], cell_size)
    y_min, y_max = _receiver_axis_bounds(float(np.min(xy[:, 1])), float(np.max(xy[:, 1])), bounds["y"], cell_size)
    region = {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max}
    if region["x_max"] <= region["x_min"] or region["y_max"] <= region["y_min"]:
        raise IrsDeploymentError("Explicit receiver target is too close to scene bounds for the selected receiver grid", {
            "receiver_points": points,
            "cell_size_m": cell_size,
        })
    z_values = [point[2] for point in points]
    region["receiver_height_m"] = _clamp(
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


def _clamp(value: Any, default: float, minimum: float, maximum: float) -> float:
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


def _generate_wall_candidates(plan: dict[str, Any], scene_payload: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        constraints = dict(plan["mount_constraints"])
        candidates, info = candidate_modules.generate_wall_candidates(
            scene_payload,
            constraints,
            reference_position=[plan["bs_position"][key] for key in ("x", "y", "z")],
            target_region=plan["target_region"],
        )
        return candidates, info
    except candidate_modules.CandidateModuleError as exc:
        raise IrsDeploymentError(str(exc), exc.details) from exc


def _mountable_wall_item(item: dict[str, Any]) -> bool:
    return candidate_modules.mountable_wall_item(item)


def _generate_candidates(
    plan: dict[str, Any],
    scene_payload: dict[str, Any],
    explicit_points: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    mode = plan.get("candidate_mode", "wall_grid")
    if mode == "wall_grid" and (not isinstance(explicit_points, list) or not explicit_points):
        return _generate_wall_candidates(plan, scene_payload)
    if mode == "region_grid" and (not isinstance(explicit_points, list) or not explicit_points):
        try:
            return candidate_modules.generate_region_candidates(
                scene_payload, plan["candidate_region"], plan["candidate_constraints"]
            )
        except candidate_modules.CandidateModuleError as exc:
            raise IrsDeploymentError(str(exc), exc.details) from exc

    bounds = scene_payload["bounds"]
    mount = plan["mount_constraints"]
    parsed: list[dict[str, Any]] = []
    rejected_invalid = 0
    rejected_geometry = 0
    rejected_bs_distance = 0
    for point in explicit_points:
        try:
            coordinates = (
                [point.get("x"), point.get("y"), point.get("z")]
                if isinstance(point, dict)
                else list(point)
            )
            x = float(coordinates[0])
            y = float(coordinates[1])
            z = float(coordinates[2]) if len(coordinates) > 2 and coordinates[2] is not None else mount["mount_height_m"]
        except (TypeError, ValueError, IndexError):
            rejected_invalid += 1
            continue
        if not all(math.isfinite(value) for value in (x, y, z)):
            rejected_invalid += 1
            continue
        if not (
            bounds["x"][0] <= x <= bounds["x"][1]
            and bounds["y"][0] <= y <= bounds["y"][1]
            and bounds["z"][0] <= z <= bounds["z"][1]
        ):
            rejected_invalid += 1
            continue
        valid, _ = bs._candidate_validity(np.asarray([[x, y]], dtype=float), scene_payload, z, 0.0)
        if not bool(valid[0]):
            rejected_geometry += 1
            continue
        if math.dist([x, y, z], [plan["bs_position"]["x"], plan["bs_position"]["y"], plan["bs_position"]["z"]]) < mount["min_bs_distance_m"]:
            rejected_bs_distance += 1
            continue
        parsed.append(
            {
                "position": [x, y, z],
                "wall_point": [x, y, z],
                "normal": [0.0, 0.0],
                "label": "explicit_candidate",
                "category": "user-provided",
                "material": "unspecified",
            }
        )
    parsed = _dedupe_candidates(parsed, 0.01)
    if not parsed:
        raise IrsDeploymentError(
            "No legal explicit IRS candidate points remain after geometry checks",
            {
                "provided_points": len(explicit_points),
                "rejected_invalid": rejected_invalid,
                "rejected_geometry": rejected_geometry,
                "rejected_bs_distance": rejected_bs_distance,
            },
        )
    return parsed, {
        "source": "explicit-points",
        "provided_points": len(explicit_points),
        "legal_before_limit": len(parsed),
        "candidate_count": len(parsed),
        "rejected_invalid": rejected_invalid,
        "rejected_geometry": rejected_geometry,
        "rejected_bs_distance": rejected_bs_distance,
    }


def _item_segments(item: dict[str, Any]) -> list[tuple[float, float, float, float]]:
    points = item.get("points") or []
    if item.get("kind") == "segment" and len(points) >= 2:
        return [(float(points[0][0]), float(points[0][1]), float(points[1][0]), float(points[1][1]))]
    if item.get("kind") == "polygon" and len(points) >= 3:
        return [(float(x0), float(y0), float(points[(index + 1) % len(points)][0]), float(points[(index + 1) % len(points)][1]))
                for index, (x0, y0) in enumerate(points)]
    return []


def _sample_segment(segment: tuple[float, float, float, float], spacing: float) -> list[tuple[float, float, np.ndarray]]:
    x0, y0, x1, y1 = segment
    length = math.hypot(x1 - x0, y1 - y0)
    if length <= 1e-6:
        return []
    tangent = np.asarray([(x1 - x0) / length, (y1 - y0) / length], dtype=float)
    spacing = max(float(spacing), 1e-6)
    count = max(1, int(math.floor(length / spacing)))
    start = (length - (count - 1) * spacing) / 2.0
    distances = start + np.arange(count, dtype=float) * spacing
    return [
        (float(x0 + (distance / length) * (x1 - x0)), float(y0 + (distance / length) * (y1 - y0)), tangent)
        for distance in distances
    ]


def _dedupe_candidates(candidates: list[dict[str, Any]], tolerance: float) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for candidate in candidates:
        point = np.asarray(candidate["position"][:2], dtype=float)
        if any(np.linalg.norm(point - np.asarray(existing["position"][:2], dtype=float)) <= tolerance for existing in output):
            continue
        output.append(candidate)
    return output


def _target_params(plan: dict[str, Any], scene_payload: dict[str, Any]) -> dict[str, Any]:
    target = plan["target_region"]
    radio = plan["radio"]
    payload = {
        "scene": plan["scene"],
        "area": {
            "center_x": (target["x_min"] + target["x_max"]) / 2.0,
            "center_y": (target["y_min"] + target["y_max"]) / 2.0,
            "center_z": target["receiver_height_m"],
            "size_x": target["x_max"] - target["x_min"], "size_y": target["y_max"] - target["y_min"],
            "cell_size_x": plan["ckm_plan"]["cell_size_m"], "cell_size_y": plan["ckm_plan"]["cell_size_m"],
        },
        "tx": plan["bs_position"],
        "rt": {
            "frequency_ghz": radio["frequency_ghz"], "tx_power_dbm": radio["tx_power_dbm"],
            "samples_per_tx": plan["ckm_plan"]["samples_per_tx"], "max_depth": plan["ckm_plan"]["max_depth"],
            "seed": radio["seed"], "display_min_dbm": radio["display_min_dbm"], "los": radio["los"],
            "specular_reflection": radio["specular_reflection"], "diffuse_reflection": radio["diffuse_reflection"],
            "refraction": radio["refraction"], "diffraction": radio["diffraction"],
        },
        "array": {"tx_rows": radio["tx_rows"], "tx_cols": radio["tx_cols"], "antenna_pattern": radio["antenna_pattern"]},
    }
    params = ckm._normalize_payload(payload, scene_payload["bounds"])
    ckm._validate_payload(params, scene_payload["bounds"])
    return params


def _solve_point_links(
    scene_id: str,
    params: dict[str, Any],
    receivers: list[list[float]],
    samples: int,
    batch_size: int = 64,
) -> np.ndarray:
    if not receivers:
        return np.asarray([], dtype=float)
    outputs: list[np.ndarray] = []
    for start in range(0, len(receivers), max(int(batch_size), 1)):
        outputs.append(_solve_point_links_batch(scene_id, params, receivers[start : start + batch_size], samples))
    return np.concatenate(outputs, axis=0)


def _solve_point_links_batch(scene_id: str, params: dict[str, Any], receivers: list[list[float]], samples: int) -> np.ndarray:
    scene = ckm._load_sionna_scene(scene_id)
    scene.frequency = params["frequency_ghz"] * 1e9
    scene.tx_array = ckm.PlanarArray(
        num_rows=params["tx_rows"], num_cols=params["tx_cols"], vertical_spacing=0.5,
        horizontal_spacing=0.5, pattern=params["antenna_pattern"], polarization="V",
    )
    scene.rx_array = ckm.PlanarArray(
        num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5, pattern="iso", polarization="V",
    )
    transmitter = ckm.Transmitter(
        name="known-bs", position=[params["tx_x"], params["tx_y"], params["tx_z"]],
        orientation=[0.0, 0.0, 0.0], power_dbm=params["tx_power_dbm"],
    )
    scene.add(transmitter)
    transmitter.look_at([params["center_x"], params["center_y"], params["center_z"]])
    for index, position in enumerate(receivers):
        scene.add(ckm.sionna.rt.Receiver(name=f"irs-probe-{index}", position=position))
    with ckm._mitsuba_rectangle_null_bsdf_patch():
        paths = ckm.sionna.rt.PathSolver()(
            scene, max_depth=params["max_depth"], samples_per_src=int(samples), synthetic_array=True,
            los=params["los"], specular_reflection=params["specular_reflection"],
            diffuse_reflection=params["diffuse_reflection"], refraction=params["refraction"],
            diffraction=params["diffraction"], seed=params["seed"],
        )
    real, imag = paths.a
    amplitude = real.numpy() + 1j * imag.numpy()
    valid = paths.valid.numpy()[:, np.newaxis, :, np.newaxis, :]
    gain = np.sum(np.where(valid, np.abs(amplitude) ** 2, 0.0), axis=tuple(range(1, amplitude.ndim)))
    return 10.0 * np.log10(np.maximum(gain, ckm.EPS))


def _evaluate_cascades(
    plan: dict[str, Any], params: dict[str, Any], scene_payload: dict[str, Any], candidates: list[dict[str, Any]],
    baseline_dbm: np.ndarray, first_hop_db: np.ndarray, second_hop_db: np.ndarray, valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[list[float]], list[list[dict[str, Any]]]]:
    context = _cascade_eval_context(plan, params, baseline_dbm, valid_mask, scene_payload)
    cascades: list[np.ndarray] = []
    combined: list[np.ndarray] = []
    results: list[dict[str, Any]] = []
    focus_points: list[list[float]] = []
    screening_alternatives: list[list[dict[str, Any]]] = []
    option_limit = _screening_phase_option_limit(plan)
    for index, candidate in enumerate(candidates):
        alternatives = _candidate_cascade_alternatives(
            plan, params, candidate, index, baseline_dbm, first_hop_db[index], second_hop_db[index], valid_mask, context
        )
        if not alternatives:
            raise IrsDeploymentError("Could not evaluate IRS phase focus candidates")
        alternatives = sorted(
            alternatives,
            key=lambda item: optimization.score_metrics(item["metrics"], plan["objective"], "irs"),
            reverse=True,
        )
        kept = alternatives[:option_limit]
        regional = next((item for item in alternatives if int(item.get("phase_control_point_count", 1) or 1) > 1), None)
        if regional is not None and not any(item is regional for item in kept) and option_limit > 1:
            kept[-1] = regional
        best = kept[0]
        cascades.append(best["cascade"])
        combined.append(best["proposal"])
        results.append(best["metrics"])
        focus_points.append(best["focus"])
        screening_alternatives.append(kept)
    return np.asarray(cascades), np.asarray(combined), results, focus_points, screening_alternatives


def _cascade_eval_context(
    plan: dict[str, Any],
    params: dict[str, Any],
    baseline_dbm: np.ndarray,
    valid_mask: np.ndarray,
    scene_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    threshold = plan["target_region"]["threshold_dbm"]
    target_mask = valid_mask & (baseline_dbm < threshold)
    if not np.any(target_mask):
        finite = baseline_dbm[valid_mask]
        cutoff = float(np.percentile(finite, 20))
        target_mask = valid_mask & (baseline_dbm <= cutoff)
    wavelength = 3e8 / (params["frequency_ghz"] * 1e9)
    blockers: list[tuple[float, float, float, float]] = []
    if scene_payload is not None:
        blockers = ckm._irs_blocker_segments(
            scene_payload,
            float(params["center_z"]),
            include_shell=True,
            extent=ckm._padded_map_extent(params, max(params["cell_size_x"], params["cell_size_y"], 1.0)),
        )
    return {
        "xx": ckm._grid_xy(params)[0],
        "yy": ckm._grid_xy(params)[1],
        "threshold": threshold,
        "target_mask": target_mask,
        "blockers": blockers,
        "wavelength": wavelength,
        "min_distance": max(min(params["cell_size_x"], params["cell_size_y"]) * 0.5, wavelength / (4.0 * math.pi)),
        "efficiency_db": 10.0 * math.log10(max(ckm.IRS_REFLECTION_EFFICIENCY, ckm.EPS)),
        "baseline_mw": ckm._dbm_to_mw(baseline_dbm),
        "before": _metrics(baseline_dbm, valid_mask, threshold),
    }


def _candidate_cascade_alternatives(
    plan: dict[str, Any],
    params: dict[str, Any],
    candidate: dict[str, Any],
    candidate_index: int,
    baseline_dbm: np.ndarray,
    first_hop_db: float,
    second_hop_db: np.ndarray,
    valid_mask: np.ndarray,
    context: dict[str, Any],
) -> list[dict[str, Any]]:
    alternatives: list[dict[str, Any]] = []
    position = candidate["position"]
    direct_visible = ckm._visible_grid_from_point(
        float(position[0]), float(position[1]), context["xx"], context["yy"], context.get("blockers", [])
    )
    for phase_option in _candidate_phase_options(
        context["xx"], context["yy"], baseline_dbm, context["target_mask"], context["threshold"], second_hop_db, direct_visible,
        compute_budget=plan["optimizer"].get("compute_budget", "balanced"),
        objective=plan.get("objective", "maximize_coverage"),
        receiver_z=float(params["center_z"]),
    ):
        focus_x, focus_y = phase_option["focus"]
        orientation_normal, orientation_mode = _candidate_orientation(
            plan, candidate, params, focus_x, focus_y
        )
        elements = ckm._irs_element_positions(
            position[0], position[1], position[2], params["tx_x"], params["tx_y"],
            focus_x, focus_y, plan["irs"]["rows"], plan["irs"]["cols"], context["wavelength"],
            orientation_normal,
        )
        phases = _irs_phase_shifts(
            plan, elements, [params["tx_x"], params["tx_y"], params["tx_z"]],
            [focus_x, focus_y, params["center_z"]], context["wavelength"],
            phase_targets=phase_option.get("phase_targets"),
            phase_weights=phase_option.get("phase_weights"),
        )
        vector_gain = ckm._irs_channel_vector_gain_db(
            elements, phases, [params["tx_x"], params["tx_y"], params["tx_z"]],
            context["xx"], context["yy"], params["center_z"], context["wavelength"], context["min_distance"],
        )
        cascade = first_hop_db + second_hop_db + vector_gain + context["efficiency_db"]
        cascade = np.where(valid_mask, cascade, ckm.IRS_BLOCKED_GAIN_DB)
        proposal = ckm._mw_to_dbm(context["baseline_mw"] + ckm._dbm_to_mw(params["tx_power_dbm"] + cascade))
        proposal[~valid_mask] = np.nan
        metrics = _metrics(proposal, valid_mask, context["threshold"])
        metrics.update({
            "candidate_index": candidate_index, "position": position,
            "coverage_gain": metrics["coverage_ratio"] - context["before"]["coverage_ratio"],
            "newly_covered_cells": metrics["covered_cells"] - context["before"]["covered_cells"],
            "first_hop_path_gain_db": float(first_hop_db),
            "wall_label": candidate["label"], "wall_category": candidate["category"],
            "phase_focus_strategy": phase_option["strategy"],
            "phase_design_strategy": phase_option["phase_design"],
            "phase_control_point_count": len(phase_option.get("phase_targets") or []),
            "orientation_mode": orientation_mode,
            "orientation_normal_xy": orientation_normal,
            "phase_mode": plan["irs"]["phase_mode"],
            "phase_levels": None if plan["irs"]["phase_mode"] == "continuous" else plan["irs"]["phase_levels"],
            "direct_focus_cells": int(np.count_nonzero(_candidate_focus_mask(context, position, second_hop_db))),
        })
        alternatives.append(
            {
                "cascade": cascade,
                "proposal": proposal,
                "metrics": metrics,
                "focus": [float(focus_x), float(focus_y), float(params["center_z"])],
                "focus_strategy": phase_option["strategy"],
                "phase_design_strategy": phase_option["phase_design"],
                "phase_control_point_count": len(phase_option.get("phase_targets") or []),
                "orientation_mode": orientation_mode,
                "orientation_normal_xy": orientation_normal,
            }
        )
    return alternatives


def _candidate_orientation(
    plan: dict[str, Any],
    candidate: dict[str, Any],
    params: dict[str, Any],
    focus_x: float,
    focus_y: float,
) -> tuple[list[float], str]:
    if plan.get("orientation_mode") == "wall_normal":
        normal = np.asarray(candidate.get("normal", [0.0, 0.0]), dtype=float).reshape(-1)[:2]
        norm = float(np.linalg.norm(normal))
        if norm > 1e-9:
            normal /= norm
            return [float(normal[0]), float(normal[1])], "wall_normal"
    normal_x, normal_y, _, _ = ckm._irs_orientation_vectors(
        float(params["tx_x"]), float(params["tx_y"]),
        float(candidate["position"][0]), float(candidate["position"][1]),
        float(focus_x), float(focus_y),
    )
    return [float(normal_x), float(normal_y)], "optimized_bisector"


def _irs_phase_shifts(
    plan: dict[str, Any],
    elements: np.ndarray,
    tx: list[float],
    focus: list[float],
    wavelength: float,
    phase_targets: list[list[float]] | None = None,
    phase_weights: list[float] | None = None,
) -> np.ndarray:
    targets = phase_targets if phase_targets else [focus]
    if len(targets) > 1:
        phases = _irs_regional_phase_shifts(elements, tx, targets, wavelength, phase_weights)
        if plan["irs"].get("phase_mode") == "continuous":
            return phases
        return _quantize_phase_shifts(phases, plan["irs"]["phase_levels"])
    if plan["irs"].get("phase_mode") == "continuous":
        return ckm._irs_continuous_phase_shifts(elements, tx, focus, wavelength)
    return ckm._irs_quantized_phase_shifts(elements, tx, focus, wavelength, plan["irs"]["phase_levels"])


def _irs_regional_phase_shifts(
    element_positions: np.ndarray,
    tx: list[float],
    targets: list[list[float]],
    wavelength: float,
    weights: list[float] | None = None,
) -> np.ndarray:
    target_points = np.asarray(targets, dtype=float)
    if target_points.ndim == 1:
        target_points = target_points[np.newaxis, :]
    if target_points.shape[0] == 0:
        raise IrsDeploymentError("Regional IRS phase design requires at least one target point")
    tx_point = np.asarray(tx, dtype=float)
    d_tx = np.linalg.norm(element_positions - tx_point[None, :], axis=1)
    d_targets = np.linalg.norm(element_positions[:, None, :] - target_points[None, :, :], axis=2)
    k = 2.0 * np.pi / wavelength
    raw_weights = np.asarray(weights if weights is not None else np.ones(target_points.shape[0]), dtype=float).reshape(-1)
    if raw_weights.size != target_points.shape[0]:
        raw_weights = np.ones(target_points.shape[0], dtype=float)
    raw_weights = np.where(np.isfinite(raw_weights) & (raw_weights > 0.0), raw_weights, 0.0)
    if float(np.sum(raw_weights)) <= 0.0:
        raw_weights = np.ones(target_points.shape[0], dtype=float)
    raw_weights = raw_weights / float(np.sum(raw_weights))
    desired = np.exp(-1j * k * (d_tx[:, None] + d_targets))
    blended = np.sum(desired * raw_weights[None, :], axis=1)
    fallback_index = int(np.argmax(raw_weights))
    fallback = -k * (d_tx + d_targets[:, fallback_index])
    phases = np.where(np.abs(blended) > 1e-12, np.angle(blended), fallback)
    return np.mod(phases, 2.0 * np.pi)


def _quantize_phase_shifts(phases: np.ndarray, phase_levels: int) -> np.ndarray:
    step = 2.0 * np.pi / max(int(phase_levels), 2)
    return np.mod(np.round(np.asarray(phases, dtype=float) / step) * step, 2.0 * np.pi)


def _evaluate_selected_cascades_diverse(
    plan: dict[str, Any],
    params: dict[str, Any],
    selected_candidates: list[dict[str, Any]],
    baseline_dbm: np.ndarray,
    first_hop_db: np.ndarray,
    second_hop_db: np.ndarray,
    valid_mask: np.ndarray,
    scene_payload: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], list[list[float]], list[str]]:
    context = _cascade_eval_context(plan, params, baseline_dbm, valid_mask, scene_payload)
    alternatives_by_candidate = [
        _candidate_cascade_alternatives(
            plan, params, candidate, index, baseline_dbm, first_hop_db[index], second_hop_db[index], valid_mask, context
        )
        for index, candidate in enumerate(selected_candidates)
    ]
    if any(not alternatives for alternatives in alternatives_by_candidate):
        raise IrsDeploymentError("Could not evaluate selected IRS phase focus alternatives")

    best_score: tuple[float, ...] | None = None
    best_payload: tuple[np.ndarray, np.ndarray, dict[str, Any], list[list[float]], list[str], list[dict[str, Any]]] | None = None
    option_ranges = [range(len(alternatives)) for alternatives in alternatives_by_candidate]
    for combo in itertools.product(*option_ranges):
        chosen = [alternatives_by_candidate[index][option] for index, option in enumerate(combo)]
        cascades = np.asarray([item["cascade"] for item in chosen])
        combined, metrics = _combine_cascade_set(
            baseline_dbm, cascades, params["tx_power_dbm"], valid_mask, context["threshold"]
        )
        focuses = [item["focus"] for item in chosen]
        score = _joint_focus_assignment_score(metrics, plan["objective"], focuses)
        if best_score is None or score > best_score:
            best_score = score
            best_payload = (
                cascades,
                combined,
                metrics,
                focuses,
                [str(item["focus_strategy"]) for item in chosen],
                chosen,
            )
    if best_payload is None:
        raise IrsDeploymentError("Could not select a valid IRS focus assignment")
    unique_focus_count = _unique_focus_count(best_payload[3])
    best_payload[2]["phase_focus_mode"] = "joint_diverse_focus_assignment"
    best_payload[2]["phase_focus_strategies"] = best_payload[4]
    best_payload[2]["phase_design_strategies"] = [
        str(item.get("phase_design_strategy", "single_focus")) for item in best_payload[5]
    ]
    best_payload[2]["phase_control_point_counts"] = [
        int(item.get("phase_control_point_count", 1) or 1) for item in best_payload[5]
    ]
    best_payload[2]["regional_phase_count"] = int(sum(1 for value in best_payload[2]["phase_control_point_counts"] if value > 1))
    best_payload[2]["unique_phase_focus_count"] = unique_focus_count
    best_payload[2]["duplicate_phase_focus_count"] = len(best_payload[3]) - unique_focus_count
    best_payload[2]["phase_focus_min_separation_m"] = _focus_spread_m(best_payload[3])
    return best_payload[0], best_payload[1], best_payload[2], best_payload[3], best_payload[4]


def _joint_focus_assignment_score(
    metrics: dict[str, Any],
    objective: str,
    focuses: list[list[float]],
) -> tuple[float, ...]:
    base_score = optimization.score_metrics(metrics, objective, "irs")
    unique_focus_count = _unique_focus_count(focuses)
    duplicate_focus_count = len(focuses) - unique_focus_count
    focus_spread = _focus_spread_m(focuses)
    return (*base_score, unique_focus_count, -duplicate_focus_count, focus_spread)


def _unique_focus_count(focuses: list[list[float]]) -> int:
    return len({(round(focus[0], 2), round(focus[1], 2)) for focus in focuses})


def _focus_spread_m(focuses: list[list[float]]) -> float:
    if len(focuses) < 2:
        return 0.0
    distances = [
        math.dist(focuses[i][:2], focuses[j][:2])
        for i in range(len(focuses))
        for j in range(i + 1, len(focuses))
    ]
    return float(min(distances)) if distances else 0.0


def _candidate_phase_options(
    xx: np.ndarray,
    yy: np.ndarray,
    baseline_dbm: np.ndarray,
    target_mask: np.ndarray,
    threshold_dbm: float,
    second_hop_dbm: np.ndarray,
    direct_visible_mask: np.ndarray | None = None,
    compute_budget: str = "balanced",
    objective: str = "maximize_coverage",
    receiver_z: float = 1.5,
) -> list[dict[str, Any]]:
    focus_options = _candidate_focus_options(
        xx,
        yy,
        baseline_dbm,
        target_mask,
        threshold_dbm,
        second_hop_dbm,
        direct_visible_mask,
        compute_budget=compute_budget,
        objective=objective,
    )
    if not focus_options:
        return []
    flat_x = xx.reshape(-1)
    flat_y = yy.reshape(-1)
    flat_baseline = baseline_dbm.reshape(-1)
    flat_second = np.asarray(second_hop_dbm, dtype=float).reshape(-1)
    focus_mask = target_mask & np.isfinite(second_hop_dbm) & (np.asarray(second_hop_dbm) > ckm.IRS_BLOCKED_GAIN_DB + 3.0)
    if direct_visible_mask is not None:
        focus_mask &= direct_visible_mask
    focus_indices = np.flatnonzero(focus_mask.reshape(-1) & np.isfinite(flat_baseline))
    if focus_indices.size == 0:
        return []

    options: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()

    def add_option(
        focus_x: float,
        focus_y: float,
        strategy: str,
        phase_indices: list[int] | np.ndarray | None = None,
        phase_weights: list[float] | np.ndarray | None = None,
        design: str = "single_focus",
    ) -> None:
        if not (math.isfinite(focus_x) and math.isfinite(focus_y)):
            return
        focus_x, focus_y = _snap_focus_to_mask(float(focus_x), float(focus_y), flat_x, flat_y, focus_indices)
        if phase_indices is None:
            phase_indices_array = np.asarray([_nearest_focus_index(flat_x, flat_y, focus_indices, focus_x, focus_y)], dtype=int)
        else:
            phase_indices_array = _unique_indices(np.asarray(phase_indices, dtype=int))
        valid_set = set(int(value) for value in focus_indices)
        phase_indices_array = np.asarray([int(value) for value in phase_indices_array if int(value) in valid_set], dtype=int)
        if phase_indices_array.size == 0:
            phase_indices_array = np.asarray([_nearest_focus_index(flat_x, flat_y, focus_indices, focus_x, focus_y)], dtype=int)
        weights_array = _phase_control_weights(flat_baseline, flat_second, phase_indices_array, threshold_dbm, objective, phase_weights)
        key = (
            round(float(focus_x), 3),
            round(float(focus_y), 3),
            strategy,
            tuple(int(value) for value in phase_indices_array),
        )
        if key in seen:
            return
        seen.add(key)
        options.append(
            {
                "focus": [float(focus_x), float(focus_y)],
                "strategy": strategy,
                "phase_design": design,
                "phase_control_point_count": int(phase_indices_array.size),
                "phase_targets": [
                    [float(flat_x[index]), float(flat_y[index]), float(receiver_z)]
                    for index in phase_indices_array
                ],
                "phase_weights": [float(value) for value in weights_array],
            }
        )

    for focus_x, focus_y, strategy in focus_options:
        add_option(focus_x, focus_y, strategy, design="single_focus")

    budget_count = {"fast": 3, "balanced": 5, "quality": 7}.get(str(compute_budget), 5)
    if objective == "maximize_worst_power":
        weak_indices = _regional_phase_indices(flat_x, flat_y, flat_baseline, flat_second, focus_indices, threshold_dbm, objective, budget_count)
        if weak_indices.size >= 2:
            weights = _phase_control_weights(flat_baseline, flat_second, weak_indices, threshold_dbm, objective)
            focus_x, focus_y = _weighted_focus_xy(flat_x, flat_y, weak_indices, weights)
            add_option(focus_x, focus_y, "regional_weak_softmin", weak_indices, weights, "regional_softmin")
        weakness = _weakness_scores(flat_baseline[focus_indices], threshold_dbm)
        edge_indices = [index for _, index in _weak_edge_focus_indices(flat_x, flat_y, focus_indices, weakness)]
        edge_indices = _unique_indices(np.asarray(edge_indices, dtype=int))
        if edge_indices.size >= 2:
            weights = _phase_control_weights(flat_baseline, flat_second, edge_indices, threshold_dbm, objective)
            focus_x, focus_y = _weighted_focus_xy(flat_x, flat_y, edge_indices, weights)
            add_option(focus_x, focus_y, "regional_weak_edges", edge_indices, weights, "regional_edge_blend")
    elif objective == "maximize_mean_power":
        mean_indices = _regional_phase_indices(flat_x, flat_y, flat_baseline, flat_second, focus_indices, threshold_dbm, objective, budget_count)
        if mean_indices.size >= 2:
            weights = _phase_control_weights(flat_baseline, flat_second, mean_indices, threshold_dbm, objective)
            focus_x, focus_y = _weighted_focus_xy(flat_x, flat_y, mean_indices, weights)
            add_option(focus_x, focus_y, "regional_mean_spread", mean_indices, weights, "regional_mean_blend")
    else:
        frontier_indices = _regional_phase_indices(flat_x, flat_y, flat_baseline, flat_second, focus_indices, threshold_dbm, objective, budget_count)
        if frontier_indices.size >= 2:
            weights = _phase_control_weights(flat_baseline, flat_second, frontier_indices, threshold_dbm, objective)
            focus_x, focus_y = _weighted_focus_xy(flat_x, flat_y, frontier_indices, weights)
            add_option(focus_x, focus_y, "regional_coverage_frontier", frontier_indices, weights, "regional_frontier_blend")

    return options


def _candidate_focus_options(
    xx: np.ndarray,
    yy: np.ndarray,
    baseline_dbm: np.ndarray,
    target_mask: np.ndarray,
    threshold_dbm: float,
    second_hop_dbm: np.ndarray,
    direct_visible_mask: np.ndarray | None = None,
    compute_budget: str = "balanced",
    objective: str = "maximize_coverage",
) -> list[tuple[float, float, str]]:
    options: list[tuple[float, float, str]] = []
    seen: set[tuple[float, float]] = set()
    second_hop = np.asarray(second_hop_dbm, dtype=float)
    focus_mask = target_mask & np.isfinite(second_hop) & (second_hop > ckm.IRS_BLOCKED_GAIN_DB + 3.0)
    if direct_visible_mask is not None:
        focus_mask &= direct_visible_mask
    if not np.any(focus_mask):
        return []
    flat_x = xx.reshape(-1)
    flat_y = yy.reshape(-1)
    focus_indices = np.flatnonzero(focus_mask.reshape(-1))

    def add(x: float, y: float, strategy: str) -> None:
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        x, y = _snap_focus_to_mask(float(x), float(y), flat_x, flat_y, focus_indices)
        key = (round(float(x), 3), round(float(y), 3))
        if key in seen:
            return
        seen.add(key)
        options.append((float(x), float(y), strategy))

    focus_x, focus_y = ckm._blind_focus_point(xx, yy, baseline_dbm, focus_mask, threshold_dbm)
    add(focus_x, focus_y, "weighted_blind_centroid")

    flat_mask = focus_mask.reshape(-1)
    if not np.any(flat_mask):
        return options
    flat_baseline = baseline_dbm.reshape(-1)
    target_indices = np.flatnonzero(flat_mask & np.isfinite(flat_baseline))
    if not target_indices.size:
        return options

    deficits = np.maximum(threshold_dbm - flat_baseline[target_indices], 0.0)
    worst_index = int(target_indices[int(np.argmax(deficits))])
    add(flat_x[worst_index], flat_y[worst_index], "deepest_blind_cell")

    flat_second = np.asarray(second_hop_dbm, dtype=float).reshape(-1)
    reachable = target_indices[np.isfinite(flat_second[target_indices])]
    if reachable.size:
        hop_values = flat_second[reachable]
        hop_center = float(np.nanmedian(hop_values))
        reach_deficits = np.maximum(threshold_dbm - flat_baseline[reachable], 0.0)
        reach_scores = reach_deficits + 0.5 * np.clip(hop_values - hop_center, -20.0, 20.0)
        reach_index = int(reachable[int(np.argmax(reach_scores))])
        add(flat_x[reach_index], flat_y[reach_index], "reachable_blind_cell")
        extra_focuses = {"fast": 1, "balanced": 3, "quality": 5}.get(str(compute_budget), 3)
        if extra_focuses > 0:
            weights = np.maximum(reach_scores - float(np.nanmin(reach_scores)), 0.0) + 1.0
            for offset, index in enumerate(_spread_focus_indices(flat_x, flat_y, reachable, weights, extra_focuses), start=1):
                add(flat_x[index], flat_y[index], f"spread_blind_representative_{offset}")
        if objective == "maximize_worst_power":
            weak_scores = _weakness_scores(flat_baseline[reachable], threshold_dbm)
            for strategy, index in _weak_edge_focus_indices(flat_x, flat_y, reachable, weak_scores):
                add(flat_x[index], flat_y[index], strategy)

    return options


def _nearest_focus_index(
    flat_x: np.ndarray,
    flat_y: np.ndarray,
    focus_indices: np.ndarray,
    x: float,
    y: float,
) -> int:
    distances = (flat_x[focus_indices] - x) ** 2 + (flat_y[focus_indices] - y) ** 2
    return int(focus_indices[int(np.argmin(distances))])


def _unique_indices(indices: np.ndarray) -> np.ndarray:
    output: list[int] = []
    seen: set[int] = set()
    for value in np.asarray(indices, dtype=int).reshape(-1):
        index = int(value)
        if index in seen:
            continue
        seen.add(index)
        output.append(index)
    return np.asarray(output, dtype=int)


def _weakness_scores(values: np.ndarray, threshold_dbm: float) -> np.ndarray:
    baseline = np.asarray(values, dtype=float)
    weakness = np.maximum(float(threshold_dbm) - baseline, 0.0)
    if np.any(np.isfinite(weakness)) and float(np.nanmax(weakness)) > 0.0:
        return np.where(np.isfinite(weakness), weakness, 0.0)
    finite = baseline[np.isfinite(baseline)]
    if not finite.size:
        return np.ones(baseline.shape, dtype=float)
    cutoff = float(np.nanpercentile(finite, 30.0))
    return np.where(np.isfinite(baseline), np.maximum(cutoff - baseline, 0.0) + 1.0, 0.0)


def _phase_control_weights(
    flat_baseline: np.ndarray,
    flat_second: np.ndarray,
    indices: np.ndarray,
    threshold_dbm: float,
    objective: str,
    provided: list[float] | np.ndarray | None = None,
) -> np.ndarray:
    indices = np.asarray(indices, dtype=int).reshape(-1)
    if indices.size == 0:
        return np.asarray([], dtype=float)
    if provided is not None:
        weights = np.asarray(provided, dtype=float).reshape(-1)
        if weights.size == indices.size and np.any(np.isfinite(weights) & (weights > 0.0)):
            return np.where(np.isfinite(weights) & (weights > 0.0), weights, 0.0)
    baseline = np.asarray(flat_baseline, dtype=float)
    second = np.asarray(flat_second, dtype=float)
    if objective == "maximize_worst_power":
        weights = _weakness_scores(baseline[indices], threshold_dbm) + 0.25
    elif objective == "maximize_mean_power":
        hop = second[indices]
        hop_center = float(np.nanmedian(hop[np.isfinite(hop)])) if np.any(np.isfinite(hop)) else 0.0
        weights = 1.0 + 0.05 * np.clip(np.where(np.isfinite(hop), hop - hop_center, 0.0), -10.0, 10.0)
    else:
        margin = float(threshold_dbm) - baseline[indices]
        weights = np.where(np.isfinite(margin), np.exp(-np.abs(margin) / 6.0), 0.0)
        weights = np.where(margin >= -3.0, weights, weights * 0.35)
        weights += 0.15
    if not np.any(np.isfinite(weights) & (weights > 0.0)):
        weights = np.ones(indices.shape, dtype=float)
    return np.where(np.isfinite(weights) & (weights > 0.0), weights, 0.0)


def _regional_phase_indices(
    flat_x: np.ndarray,
    flat_y: np.ndarray,
    flat_baseline: np.ndarray,
    flat_second: np.ndarray,
    candidate_indices: np.ndarray,
    threshold_dbm: float,
    objective: str,
    count: int,
) -> np.ndarray:
    candidate_indices = np.asarray(candidate_indices, dtype=int).reshape(-1)
    if candidate_indices.size == 0 or count <= 0:
        return np.asarray([], dtype=int)
    if objective == "maximize_worst_power":
        weights = _weakness_scores(flat_baseline[candidate_indices], threshold_dbm)
        anchor = int(candidate_indices[int(np.nanargmin(flat_baseline[candidate_indices]))])
    elif objective == "maximize_mean_power":
        hop = flat_second[candidate_indices]
        center = float(np.nanmedian(hop[np.isfinite(hop)])) if np.any(np.isfinite(hop)) else 0.0
        weights = 1.0 + np.clip(np.where(np.isfinite(hop), hop - center, 0.0), -8.0, 8.0) / 8.0
        anchor = int(candidate_indices[int(np.argmax(weights))])
    else:
        margin = float(threshold_dbm) - flat_baseline[candidate_indices]
        weights = np.where(np.isfinite(margin), np.exp(-np.abs(margin) / 6.0), 0.0)
        weights = np.where(margin >= -3.0, weights, weights * 0.35)
        anchor = int(candidate_indices[int(np.argmax(weights))])
    selected = [anchor]
    spread = _spread_focus_indices(flat_x, flat_y, candidate_indices, weights, max(int(count) - 1, 0))
    selected.extend(spread)
    if objective == "maximize_worst_power":
        weak_edges = [index for _, index in _weak_edge_focus_indices(flat_x, flat_y, candidate_indices, _weakness_scores(flat_baseline[candidate_indices], threshold_dbm))]
        selected.extend(weak_edges)
    return _unique_indices(np.asarray(selected[: max(int(count), 1) + 4], dtype=int))


def _weighted_focus_xy(
    flat_x: np.ndarray,
    flat_y: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float]:
    indices = np.asarray(indices, dtype=int).reshape(-1)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    if indices.size == 0:
        return 0.0, 0.0
    if weights.size != indices.size or float(np.sum(weights)) <= 0.0:
        return float(np.mean(flat_x[indices])), float(np.mean(flat_y[indices]))
    return float(np.average(flat_x[indices], weights=weights)), float(np.average(flat_y[indices], weights=weights))


def _weak_edge_focus_indices(
    flat_x: np.ndarray,
    flat_y: np.ndarray,
    candidate_indices: np.ndarray,
    scores: np.ndarray,
) -> list[tuple[str, int]]:
    if candidate_indices.size == 0:
        return []
    finite = np.isfinite(scores)
    if not np.any(finite):
        ranked = candidate_indices
    else:
        cutoff = float(np.nanpercentile(scores[finite], 75.0))
        ranked = candidate_indices[np.asarray(scores, dtype=float) >= cutoff]
        if ranked.size == 0:
            ranked = candidate_indices
    selectors = [
        ("weak_left_edge", lambda values: int(np.argmin(flat_x[values]))),
        ("weak_right_edge", lambda values: int(np.argmax(flat_x[values]))),
        ("weak_lower_edge", lambda values: int(np.argmin(flat_y[values]))),
        ("weak_upper_edge", lambda values: int(np.argmax(flat_y[values]))),
    ]
    selected: list[tuple[str, int]] = []
    seen: set[int] = set()
    for strategy, selector in selectors:
        index = int(ranked[selector(ranked)])
        if index in seen:
            continue
        seen.add(index)
        selected.append((strategy, index))
    return selected


def _spread_focus_indices(
    flat_x: np.ndarray,
    flat_y: np.ndarray,
    candidate_indices: np.ndarray,
    weights: np.ndarray,
    count: int,
) -> list[int]:
    if candidate_indices.size == 0 or count <= 0:
        return []
    finite = np.isfinite(weights)
    if not np.any(finite):
        weights = np.ones(candidate_indices.shape, dtype=float)
    else:
        weights = np.where(finite, weights, 0.0)
    weights = np.maximum(weights, 0.0)
    if float(np.max(weights)) <= 0.0:
        weights = np.ones(candidate_indices.shape, dtype=float)
    selected: list[int] = []
    coords = np.column_stack((flat_x[candidate_indices], flat_y[candidate_indices]))
    span = max(float(np.ptp(coords[:, 0])), float(np.ptp(coords[:, 1])), 1.0)
    remaining = np.ones(candidate_indices.shape[0], dtype=bool)
    for _ in range(min(count, candidate_indices.size)):
        if not selected:
            score = weights.copy()
        else:
            selected_coords = np.column_stack((flat_x[selected], flat_y[selected]))
            distances = np.sqrt(
                np.min(np.sum((coords[:, None, :] - selected_coords[None, :, :]) ** 2, axis=2), axis=1)
            )
            score = weights * np.sqrt(np.maximum(distances, 0.0) / span + 0.05)
        score = np.where(remaining, score, -np.inf)
        if not np.any(np.isfinite(score)):
            break
        local_index = int(np.argmax(score))
        selected.append(int(candidate_indices[local_index]))
        remaining[local_index] = False
    return selected


def _snap_focus_to_mask(
    x: float,
    y: float,
    flat_x: np.ndarray,
    flat_y: np.ndarray,
    focus_indices: np.ndarray,
) -> tuple[float, float]:
    if focus_indices.size == 0:
        return x, y
    distances = (flat_x[focus_indices] - x) ** 2 + (flat_y[focus_indices] - y) ** 2
    index = int(focus_indices[int(np.argmin(distances))])
    return float(flat_x[index]), float(flat_y[index])


def _candidate_focus_mask(
    context: dict[str, Any],
    position: list[float],
    second_hop_dbm: np.ndarray,
) -> np.ndarray:
    direct_visible = ckm._visible_grid_from_point(
        float(position[0]), float(position[1]), context["xx"], context["yy"], context.get("blockers", [])
    )
    second = np.asarray(second_hop_dbm, dtype=float)
    return context["target_mask"] & direct_visible & np.isfinite(second) & (second > ckm.IRS_BLOCKED_GAIN_DB + 3.0)


def _screening_phase_option_limit(plan: dict[str, Any]) -> int:
    budget = str(plan.get("optimizer", {}).get("compute_budget", "balanced"))
    return {"fast": 2, "balanced": 3, "quality": 4}.get(budget, 3)


def _screening_phase_combo_limit(plan: dict[str, Any]) -> int:
    budget = str(plan.get("optimizer", {}).get("compute_budget", "balanced"))
    return {"fast": 32, "balanced": 128, "quality": 512}.get(budget, 128)


def _combine_screening_phase_assignment(
    alternatives_by_candidate: list[list[dict[str, Any]]],
    indices: tuple[int, ...],
    plan: dict[str, Any],
    baseline_dbm: np.ndarray,
    tx_power_dbm: float,
    valid_mask: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    selected_alternatives = [alternatives_by_candidate[index] for index in indices]
    option_counts = [max(len(alternatives), 1) for alternatives in selected_alternatives]
    combo_count = math.prod(option_counts) if option_counts else 0
    if combo_count <= 0:
        raise IrsDeploymentError("No IRS phase alternatives are available for screening")
    if combo_count > _screening_phase_combo_limit(plan):
        chosen = [alternatives[0] for alternatives in selected_alternatives]
        combined, metrics = _combine_cascade_set(
            baseline_dbm,
            np.asarray([item["cascade"] for item in chosen]),
            tx_power_dbm,
            valid_mask,
            threshold,
        )
        _annotate_phase_assignment_metrics(metrics, chosen, "per_candidate_best_screening")
        return combined, metrics

    best_score: tuple[float, ...] | None = None
    best_payload: tuple[np.ndarray, dict[str, Any], list[dict[str, Any]]] | None = None
    for combo in itertools.product(*[range(count) for count in option_counts]):
        chosen = [selected_alternatives[index][option] for index, option in enumerate(combo)]
        combined, metrics = _combine_cascade_set(
            baseline_dbm,
            np.asarray([item["cascade"] for item in chosen]),
            tx_power_dbm,
            valid_mask,
            threshold,
        )
        focuses = [item["focus"] for item in chosen]
        score = _joint_focus_assignment_score(metrics, plan["objective"], focuses)
        if best_score is None or score > best_score:
            best_score = score
            best_payload = (combined, metrics, chosen)
    if best_payload is None:
        raise IrsDeploymentError("Could not select a screening IRS phase assignment")
    _annotate_phase_assignment_metrics(best_payload[1], best_payload[2], "joint_screening_phase_assignment")
    return best_payload[0], best_payload[1]


def _annotate_phase_assignment_metrics(
    metrics: dict[str, Any],
    chosen: list[dict[str, Any]],
    mode: str,
) -> None:
    focuses = [item["focus"] for item in chosen]
    metrics["phase_focus_mode"] = mode
    metrics["phase_focus_strategies"] = [str(item.get("focus_strategy", "")) for item in chosen]
    metrics["phase_design_strategies"] = [str(item.get("phase_design_strategy", "single_focus")) for item in chosen]
    metrics["phase_control_point_counts"] = [int(item.get("phase_control_point_count", 1) or 1) for item in chosen]
    metrics["regional_phase_count"] = int(sum(1 for value in metrics["phase_control_point_counts"] if value > 1))
    metrics["unique_phase_focus_count"] = _unique_focus_count(focuses)
    metrics["duplicate_phase_focus_count"] = len(focuses) - metrics["unique_phase_focus_count"]
    metrics["phase_focus_min_separation_m"] = _focus_spread_m(focuses)


def _combine_cascade_set(
    baseline_dbm: np.ndarray,
    cascades_db: np.ndarray,
    tx_power_dbm: float,
    valid_mask: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    cascade_array = np.asarray(cascades_db, dtype=float)
    if cascade_array.ndim == 2:
        cascade_array = cascade_array[np.newaxis, ...]
    reflected_mw = np.sum(ckm._dbm_to_mw(tx_power_dbm + cascade_array), axis=0)
    proposal = ckm._mw_to_dbm(ckm._dbm_to_mw(baseline_dbm) + reflected_mw)
    proposal[~valid_mask] = np.nan
    metrics = _metrics(proposal, valid_mask, threshold)
    before = _metrics(baseline_dbm, valid_mask, threshold)
    metrics.update(
        {
            "coverage_gain": metrics["coverage_ratio"] - before["coverage_ratio"],
            "newly_covered_cells": metrics["covered_cells"] - before["covered_cells"],
        }
    )
    return proposal, metrics


def _metrics(values: np.ndarray, valid_mask: np.ndarray, threshold: float) -> dict[str, Any]:
    selected = values[valid_mask & np.isfinite(values)]
    if not selected.size:
        return {"coverage_ratio": 0.0, "mean_rx_power_dbm": None, "worst_rx_power_dbm": None,
                "p10_rx_power_dbm": None, "valid_cells": 0, "covered_cells": 0, "threshold_dbm": threshold}
    return {
        "coverage_ratio": float(np.mean(selected >= threshold)), "mean_rx_power_dbm": float(np.mean(selected)),
        "worst_rx_power_dbm": float(np.min(selected)), "p10_rx_power_dbm": float(np.percentile(selected, 10)),
        "valid_cells": int(selected.size), "covered_cells": int(np.count_nonzero(selected >= threshold)),
        "threshold_dbm": float(threshold),
    }


def _select_best(results: list[dict[str, Any]], objective: str) -> int:
    if objective == "maximize_mean_power":
        key = lambda item: (item["mean_rx_power_dbm"], item["coverage_ratio"], item["p10_rx_power_dbm"])
    elif objective == "maximize_worst_power":
        key = lambda item: (item["worst_rx_power_dbm"], item["p10_rx_power_dbm"], item["coverage_ratio"])
    else:
        key = lambda item: (item["coverage_ratio"], item["coverage_gain"], item["newly_covered_cells"], item["p10_rx_power_dbm"])
    return max(range(len(results)), key=lambda index: key(results[index]))


def _plot_result(
    scene_payload: dict[str, Any], params: dict[str, Any], plan: dict[str, Any],
    candidates: list[dict[str, Any]], results: list[dict[str, Any]], selected_indices: list[int],
    combined_dbm: np.ndarray, dead_zone: np.ndarray, focuses: list[list[float]],
    orientation_normals: list[list[float]],
    generated_candidates: list[dict[str, Any]] | None = None,
    value_range: tuple[float, float] | list[float] | None = None,
) -> tuple[str, dict[str, Any]]:
    fig, axis = plt.subplots(figsize=(9.2, 6.6), dpi=150)
    extent = ckm._map_extent(params)
    wall_mode = plan.get("candidate_mode", "wall_grid") == "wall_grid"
    mount = plan["mount_constraints"] if wall_mode else plan["candidate_region"]
    wall_selector = plan["mount_constraints"].get("wall_selector", {}) if wall_mode else {}
    semantic_wall_filter = wall_mode and (
        wall_selector.get("side", "all") != "all"
        or wall_selector.get("relation_to_target", "none") != "none"
        or bool(plan["mount_constraints"].get("allowed_labels"))
    )
    candidate_height = (
        plan["mount_constraints"]["mount_height_m"]
        if wall_mode
        else plan["candidate_constraints"]["height_m"]
    )
    wall_points = np.asarray([item["wall_point"] for item in candidates], dtype=float)
    generated_candidates = generated_candidates or candidates
    generated_wall_points = np.asarray([item["wall_point"] for item in generated_candidates], dtype=float)
    selected_candidates = [candidates[index] for index in selected_indices]
    selected_wall_points = np.asarray([item["wall_point"] for item in selected_candidates], dtype=float)
    selected_ray_points = np.asarray([item["position"] for item in selected_candidates], dtype=float)
    # Keep the result focused on the requested receiver region. Distant BS and
    # unselected candidates must not expand a local target back to the full scene.
    relevant_x = [extent[0], extent[1], *selected_wall_points[:, 0], *selected_ray_points[:, 0], *[item[0] for item in focuses]]
    relevant_y = [extent[2], extent[3], *selected_wall_points[:, 1], *selected_ray_points[:, 1], *[item[1] for item in focuses]]
    scene_area = max(
        (scene_payload["bounds"]["x"][1] - scene_payload["bounds"]["x"][0])
        * (scene_payload["bounds"]["y"][1] - scene_payload["bounds"]["y"][0]),
        1e-6,
    )
    for candidate in selected_candidates:
        segment = candidate.get("wall_segment") or []
        if len(segment) == 4:
            relevant_x.extend([float(segment[0]), float(segment[2])])
            relevant_y.extend([float(segment[1]), float(segment[3])])
        component_extent = candidate.get("component_extent") or []
        if len(component_extent) == 4:
            component_area = max(float(component_extent[1]) - float(component_extent[0]), 0.0) * max(
                float(component_extent[3]) - float(component_extent[2]), 0.0
            )
            if component_area <= 0.6 * scene_area:
                relevant_x.extend([float(component_extent[0]), float(component_extent[1])])
                relevant_y.extend([float(component_extent[2]), float(component_extent[3])])
    base_x_span = max(max(relevant_x) - min(relevant_x), 1e-6)
    base_y_span = max(max(relevant_y) - min(relevant_y), 1e-6)
    linked_x = [*relevant_x, float(params["tx_x"])]
    linked_y = [*relevant_y, float(params["tx_y"])]
    bs_visible = (
        max(linked_x) - min(linked_x) <= 1.8 * base_x_span
        and max(linked_y) - min(linked_y) <= 1.8 * base_y_span
    )
    if bs_visible:
        relevant_x.append(float(params["tx_x"]))
        relevant_y.append(float(params["tx_y"]))
    display_params = ckm._structure_params(scene_payload, candidate_height)
    display_extent = ckm._map_extent(display_params)
    view_x_min, view_x_max, view_y_min, view_y_max = display_extent
    bs_visible = (
        view_x_min <= float(params["tx_x"]) <= view_x_max
        and view_y_min <= float(params["tx_y"]) <= view_y_max
    )
    ckm._draw_structure_base(axis, display_params, scene_payload, candidate_height)
    threshold = plan["target_region"]["threshold_dbm"]
    vmin, vmax = _power_display_range(params, combined_dbm, dead_zone, threshold) if value_range is None else (float(value_range[0]), float(value_range[1]))
    power_cmap = plt.get_cmap("turbo").copy()
    power_cmap.set_under("#24124d")
    power_cmap.set_bad((0.0, 0.0, 0.0, 0.0))
    image = axis.imshow(np.ma.masked_invalid(combined_dbm), extent=extent, origin="lower", cmap=power_cmap, interpolation="nearest",
                        vmin=vmin, vmax=vmax, aspect="equal", alpha=0.78, zorder=4)
    ckm._draw_dead_zone_overlay(axis, dead_zone, extent, label="Exclude blocked region", zorder=5.5)
    axis.add_patch(
        plt.Rectangle(
            (extent[0], extent[2]), extent[1] - extent[0], extent[3] - extent[2],
            fill=False, edgecolor="#0f172a", linewidth=1.8, linestyle="--",
            label="Target receiver region", zorder=8,
        )
    )
    if len(generated_wall_points) > len(wall_points):
        axis.scatter(
            generated_wall_points[:, 0],
            generated_wall_points[:, 1],
            c="#94a3b8",
            s=18,
            alpha=0.42,
            edgecolors="none",
            zorder=8,
            label="Generated IRS candidates",
        )
    scores = np.asarray([item["coverage_ratio"] for item in results], dtype=float)
    axis.scatter(wall_points[:, 0], wall_points[:, 1], c=scores, cmap="viridis", s=34, edgecolors="white",
                 linewidths=0.5, zorder=9, label="Reachable IRS candidates")
    wavelength = 3e8 / (params["frequency_ghz"] * 1e9)
    physical_panel_length = wavelength * plan["irs"]["cols"] * 0.5
    display_panel_length = 0.025 * max(view_x_max - view_x_min, view_y_max - view_y_min)
    panel_length = min(3.0, max(0.35, physical_panel_length, display_panel_length))
    for selected_offset, candidate in enumerate(selected_candidates):
        anchor = np.asarray(candidate["wall_point"], dtype=float)
        ray_point = np.asarray(candidate["position"], dtype=float)
        normal = np.asarray(orientation_normals[selected_offset], dtype=float)
        normal_norm = float(np.linalg.norm(normal))
        if normal_norm > 1e-9:
            normal /= normal_norm
        tangent = np.asarray([-normal[1], normal[0]], dtype=float)
        label = "Selected IRS panel" if len(selected_candidates) == 1 else "Selected IRS panels"
        if normal_norm > 1e-9:
            panel_start = anchor[:2] - tangent * panel_length / 2.0
            panel_end = anchor[:2] + tangent * panel_length / 2.0
            axis.plot(
                [panel_start[0], panel_end[0]], [panel_start[1], panel_end[1]],
                color="#f59e0b", linewidth=6.0, solid_capstyle="round", zorder=12,
                label=label if selected_offset == 0 else None,
            )
            arrow_length = max(panel_length * 0.65, 0.5)
            axis.arrow(
                anchor[0], anchor[1], normal[0] * arrow_length, normal[1] * arrow_length,
                width=max(panel_length * 0.025, 0.02), head_width=max(panel_length * 0.18, 0.16),
                head_length=max(panel_length * 0.2, 0.18), color="#0f766e", length_includes_head=True,
                zorder=13, label="IRS normal" if selected_offset == 0 else None,
            )
        else:
            axis.scatter(
                anchor[0], anchor[1], marker="*", s=180, c="#f59e0b", edgecolors="#78350f",
                linewidths=0.8, zorder=12, label=label if selected_offset == 0 else None,
            )
        axis.plot([anchor[0], ray_point[0]], [anchor[1], ray_point[1]], color="#78350f", linewidth=1.2, zorder=11)
        focus = focuses[selected_offset]
        axis.scatter(
            focus[0], focus[1], marker="o", s=62, c="none", edgecolors="#f59e0b", linewidths=1.4,
            zorder=10, label="Phase focus" if selected_offset == 0 else None,
        )
        axis.plot([ray_point[0], focus[0]], [ray_point[1], focus[1]], color="#f59e0b", linewidth=1.0, alpha=0.8, zorder=8)
    if bs_visible:
        axis.scatter(params["tx_x"], params["tx_y"], marker="+", s=180, c="#ef4444", linewidths=2.5, zorder=11, label="Known BS")
    else:
        axis.text(
            0.01, 0.01, f"Known BS outside focused view: ({params['tx_x']:.1f}, {params['tx_y']:.1f})",
            transform=axis.transAxes, fontsize=8.5, color="#b91c1c", ha="left", va="bottom",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.78, "edgecolor": "#fecaca"},
            zorder=20,
        )
    if not semantic_wall_filter:
        axis.add_patch(plt.Rectangle((mount["x_min"], mount["y_min"]), mount["x_max"] - mount["x_min"],
                                     mount["y_max"] - mount["y_min"], fill=False, edgecolor="#7c3aed",
                                     linewidth=1.5, linestyle="--", label="Candidate region", zorder=8))
    axis.set_title("IRS deployment result", fontsize=12, pad=8)
    axis.set_xlabel("x [m]"); axis.set_ylabel("y [m]")
    axis.set_xlim(view_x_min, view_x_max)
    axis.set_ylim(view_y_min, view_y_max)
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
    colorbar.set_label("IRS-enhanced received power [dBm]")
    if vmin <= threshold <= vmax:
        colorbar.ax.axhline(threshold, color="white", linewidth=1.5)
    fig.tight_layout()
    return ckm._fig_to_data_uri(fig), {
        "target_x_range_m": [float(extent[0]), float(extent[1])],
        "target_y_range_m": [float(extent[2]), float(extent[3])],
        "x_range_m": [float(view_x_min), float(view_x_max)],
        "y_range_m": [float(view_y_min), float(view_y_max)],
        "power_range_dbm": [float(vmin), float(vmax)],
        "threshold_dbm": float(threshold),
        "mount_anchor": [float(value) for value in selected_wall_points[0]],
        "mount_anchors": [[float(value) for value in point] for point in selected_wall_points],
        "ray_tracing_position": [float(value) for value in selected_ray_points[0]],
        "ray_tracing_positions": [[float(value) for value in point] for point in selected_ray_points],
        "known_bs_visible": bool(bs_visible),
        "view_mode": "scene-structure",
        "generated_candidate_count": int(len(generated_candidates)),
        "reachable_candidate_count": int(len(candidates)),
        "orientation_normals_xy": [[float(value) for value in normal] for normal in orientation_normals],
    }


def _power_display_range(
    params: dict[str, Any],
    values_dbm: np.ndarray,
    dead_zone: np.ndarray,
    threshold_dbm: float,
) -> tuple[float, float]:
    valid = values_dbm[~dead_zone & np.isfinite(values_dbm)]
    vmin = float(params["display_min_dbm"])
    if valid.size:
        robust_high = float(np.percentile(valid, 98))
        vmax = max(robust_high, float(threshold_dbm) + 10.0, vmin + 1.0)
    else:
        vmax = max(float(threshold_dbm) + 20.0, vmin + 1.0)
    if vmax - vmin < 20.0:
        vmax = vmin + 20.0
    return float(vmin), float(vmax)
