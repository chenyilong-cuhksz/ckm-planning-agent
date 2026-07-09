from __future__ import annotations

import base64
import io
import math
import os
import sys
import tempfile
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.path as mpath
import numpy as np

from scene_importer import generated_scene_xml, list_generated_scene_ids, load_generated_manifest


def _configure_drjit_llvm() -> None:
    if os.environ.get("DRJIT_LIBLLVM_PATH"):
        return

    exe_dir = Path(sys.executable).resolve().parent
    candidates = [exe_dir / "Library" / "bin" / "LLVM-C.dll"]
    configured_python = os.environ.get("CKM_SIONNA_PYTHON", "").strip()
    if configured_python:
        candidates.append(Path(configured_python).resolve().parent / "Library" / "bin" / "LLVM-C.dll")
    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    if conda_prefix:
        candidates.append(Path(conda_prefix) / "Library" / "bin" / "LLVM-C.dll")
    for candidate in candidates:
        if candidate.exists():
            os.environ["DRJIT_LIBLLVM_PATH"] = str(candidate).replace("\\", "/")
            os.environ["PATH"] = f"{candidate.parent};{os.environ.get('PATH', '')}"
            return


_configure_drjit_llvm()


try:  # Sionna RT is optional so the UI can be developed before RT is installed.
    import drjit as dr  # type: ignore
    import mitsuba as mi  # type: ignore
    import sionna  # type: ignore
    from sionna.rt import Camera, PlanarArray, RadioMapSolver, Transmitter, load_scene  # type: ignore

    SIONNA_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - depends on local RT installation
    dr = None
    mi = None
    sionna = None
    Camera = None
    PlanarArray = None
    RadioMapSolver = None
    Transmitter = None
    load_scene = None
    SIONNA_IMPORT_ERROR = str(exc)


MAX_GRID_CELLS = 240_000
EPS = 1e-30
DEFAULT_DISPLAY_MIN_DB = -160.0
CHANNEL_MAP_CACHE_LIMIT = max(1, int(os.environ.get("CKM_CHANNEL_MAP_CACHE_LIMIT", "1")))
CHANNEL_MAP_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
BOUNDARY_PADDING_RATIO = 0.08
BOUNDARY_PADDING_MIN_M = 1.0
DEAD_ZONE_ALPHA = 0.58
MAX_IRS_ELEMENTS = 1024
MAX_IRS_PANELS = 4
IRS_CANDIDATE_LIMIT = 420
IRS_TARGET_LIMIT = 3200
IRS_PATH_GAIN_TARGET_BATCH = 8192
IRS_SECOND_HOP_SAMPLE_MIN = 10_000
IRS_SECOND_HOP_SAMPLE_LIMIT = 80_000
IRS_REFLECTION_EFFICIENCY = 0.85
IRS_MIN_TX_DISTANCE_M = 2.0
IRS_MOUNT_DISTANCE_M = 0.75
IRS_BLOCKED_GAIN_DB = -300.0


def _draw_dead_zone_overlay(
    ax: plt.Axes,
    dead_zone_mask: np.ndarray,
    extent: tuple[float, float, float, float],
    *,
    label: str | None = None,
    zorder: float = 5.5,
) -> bool:
    dead = np.asarray(dead_zone_mask, dtype=bool)
    if dead.size == 0 or not np.any(dead):
        return False
    dead_overlay = np.zeros((*dead.shape, 4), dtype=float)
    dead_overlay[..., 0] = 0.10
    dead_overlay[..., 1] = 0.12
    dead_overlay[..., 2] = 0.16
    dead_overlay[..., 3] = np.where(dead, DEAD_ZONE_ALPHA, 0.0)
    ax.imshow(dead_overlay, extent=extent, origin="lower", interpolation="nearest", aspect="equal", zorder=zorder)
    if label:
        ax.add_patch(
            plt.Rectangle(
                (extent[0], extent[2]), 0.0, 0.0,
                facecolor="#1f2937", alpha=DEAD_ZONE_ALPHA, edgecolor="none",
                label=label, zorder=zorder,
            )
        )
    return True


@dataclass(frozen=True)
class SceneDefaults:
    label: str
    description: str
    bounds: dict[str, list[float]]
    tx: list[float]
    rx: list[float]
    map_center: list[float]
    map_size: list[float]
    cell_size: list[float]


SCENE_OPTIONS: dict[str, SceneDefaults] = {
    "box": SceneDefaults(
        "Box",
        "Metallic box",
        {"x": [-6.0, 6.0], "y": [-6.0, 6.0], "z": [0.0, 8.0]},
        [0.0, -3.0, 2.0],
        [2.5, 2.5, 1.5],
        [0.0, 0.0, 1.5],
        [10.0, 10.0],
        [0.25, 0.25],
    ),
    "simple_reflector": SceneDefaults(
        "Simple Reflector",
        "Metallic reflector",
        {"x": [-12.0, 12.0], "y": [-12.0, 12.0], "z": [0.0, 10.0]},
        [-5.0, -4.0, 2.0],
        [5.0, 4.0, 1.5],
        [0.0, 0.0, 1.5],
        [18.0, 18.0],
        [0.5, 0.5],
    ),
    "simple_wedge": SceneDefaults(
        "Simple Wedge",
        "90 degree wedge",
        {"x": [-12.0, 12.0], "y": [-12.0, 12.0], "z": [0.0, 10.0]},
        [-6.0, -5.0, 2.0],
        [6.0, 4.0, 1.5],
        [0.0, 0.0, 1.5],
        [18.0, 18.0],
        [0.5, 0.5],
    ),
    "box_one_screen": SceneDefaults(
        "Box One Screen",
        "Metallic box and one glass screen",
        {"x": [-8.0, 8.0], "y": [-8.0, 8.0], "z": [0.0, 8.0]},
        [-3.0, -4.0, 2.0],
        [3.0, 4.0, 1.5],
        [0.0, 0.0, 1.5],
        [14.0, 14.0],
        [0.35, 0.35],
    ),
    "box_two_screens": SceneDefaults(
        "Box Two Screens",
        "Metallic box and two glass screens",
        {"x": [-8.0, 8.0], "y": [-8.0, 8.0], "z": [0.0, 8.0]},
        [-3.0, -4.0, 2.0],
        [3.0, 4.0, 1.5],
        [0.0, 0.0, 1.5],
        [14.0, 14.0],
        [0.35, 0.35],
    ),
    "box_knife": SceneDefaults(
        "Box Knife",
        "Metallic box and glass knife",
        {"x": [-8.0, 8.0], "y": [-8.0, 8.0], "z": [0.0, 8.0]},
        [-3.0, -4.0, 2.0],
        [3.0, 4.0, 1.5],
        [0.0, 0.0, 1.5],
        [14.0, 14.0],
        [0.35, 0.35],
    ),
    "floor_wall": SceneDefaults(
        "Floor Wall",
        "Ground plane and vertical wall",
        {"x": [-20.0, 20.0], "y": [-20.0, 20.0], "z": [0.0, 12.0]},
        [-8.0, -8.0, 3.0],
        [8.0, 8.0, 1.5],
        [0.0, 0.0, 1.5],
        [30.0, 30.0],
        [0.75, 0.75],
    ),
    "simple_street_canyon": SceneDefaults(
        "Simple Street Canyon",
        "Rectangular building blocks and ground",
        {"x": [-80.0, 80.0], "y": [-60.0, 60.0], "z": [0.0, 45.0]},
        [-35.0, -10.0, 18.0],
        [30.0, 10.0, 1.5],
        [0.0, 0.0, 1.5],
        [110.0, 80.0],
        [2.0, 2.0],
    ),
    "simple_street_canyon_with_cars": SceneDefaults(
        "Street Canyon With Cars",
        "Street canyon with car meshes",
        {"x": [-80.0, 80.0], "y": [-60.0, 60.0], "z": [0.0, 45.0]},
        [-35.0, -10.0, 18.0],
        [30.0, 10.0, 1.5],
        [0.0, 0.0, 1.5],
        [110.0, 80.0],
        [2.0, 2.0],
    ),
    "double_reflector": SceneDefaults(
        "Double Reflector",
        "Two metallic reflectors",
        {"x": [-25.0, 25.0], "y": [-25.0, 25.0], "z": [0.0, 20.0]},
        [-12.0, -10.0, 4.0],
        [12.0, 10.0, 1.5],
        [0.0, 0.0, 1.5],
        [40.0, 40.0],
        [1.0, 1.0],
    ),
    "triple_reflector": SceneDefaults(
        "Triple Reflector",
        "Three metallic reflectors",
        {"x": [-25.0, 25.0], "y": [-25.0, 25.0], "z": [0.0, 20.0]},
        [-12.0, -10.0, 4.0],
        [12.0, 10.0, 1.5],
        [0.0, 0.0, 1.5],
        [40.0, 40.0],
        [1.0, 1.0],
    ),
    "etoile": SceneDefaults(
        "Etoile",
        "Arc de Triomphe area in Paris",
        {"x": [-230.0, 230.0], "y": [-230.0, 230.0], "z": [0.0, 80.0]},
        [-80.0, -55.0, 30.0],
        [60.0, 60.0, 1.5],
        [0.0, 0.0, 1.5],
        [260.0, 220.0],
        [5.0, 5.0],
    ),
    "munich": SceneDefaults(
        "Munich",
        "Frauenkirche area in Munich",
        {"x": [-210.0, 210.0], "y": [-210.0, 210.0], "z": [0.0, 90.0]},
        [8.5, 21.0, 30.0],
        [40.0, 80.0, 1.5],
        [0.0, 0.0, 1.5],
        [240.0, 240.0],
        [5.0, 5.0],
    ),
    "florence": SceneDefaults(
        "Florence",
        "Florence Cathedral area",
        {"x": [-250.0, 250.0], "y": [-250.0, 250.0], "z": [0.0, 120.0]},
        [-75.0, -45.0, 35.0],
        [60.0, 70.0, 1.5],
        [0.0, 0.0, 1.5],
        [280.0, 260.0],
        [5.0, 5.0],
    ),
    "san_francisco": SceneDefaults(
        "San Francisco",
        "Urban block in San Francisco",
        {"x": [-260.0, 260.0], "y": [-260.0, 260.0], "z": [0.0, 140.0]},
        [-80.0, -60.0, 45.0],
        [85.0, 55.0, 1.5],
        [0.0, 0.0, 1.5],
        [300.0, 260.0],
        [5.0, 5.0],
    ),
}


class RenderError(Exception):
    def __init__(self, message: str, details: Any | None = None):
        super().__init__(message)
        self.details = details


def sionna_available() -> bool:
    return bool(sionna and load_scene and os.environ.get("CKM_FORCE_MOCK", "") != "1")


def list_scene_ids() -> list[str]:
    return [*SCENE_OPTIONS.keys(), *list_generated_scene_ids()]


def scene_exists(scene_id: str) -> bool:
    return scene_id in SCENE_OPTIONS or load_generated_manifest(scene_id) is not None


def clear_scene_payload_cache() -> None:
    get_scene_payload.cache_clear()
    _structure_slice_items_cached.cache_clear()
    _structure_footprints_cached.cache_clear()


def _mock_rendering_allowed() -> bool:
    return os.environ.get("CKM_FORCE_MOCK") == "1" or os.environ.get("CKM_ALLOW_MOCK") == "1"


def get_backend_status() -> dict[str, Any]:
    try:
        sionna_rt_version = version("sionna-rt")
    except PackageNotFoundError:
        sionna_rt_version = None

    return {
        "engine": "sionna-rt" if sionna_available() else "mock" if _mock_rendering_allowed() else "unavailable",
        "sionna_available": sionna_available(),
        "sionna_rt_version": sionna_rt_version,
        "python_executable": sys.executable,
        "drjit_libllvm_path": os.environ.get("DRJIT_LIBLLVM_PATH"),
        "mock_allowed": _mock_rendering_allowed(),
        "import_error": SIONNA_IMPORT_ERROR or None,
    }


@lru_cache(maxsize=32)
def get_scene_payload(scene_id: str) -> dict[str, Any]:
    defaults, custom_manifest = _scene_defaults(scene_id)
    payload = {
        "id": scene_id,
        "label": defaults.label,
        "description": defaults.description,
        "bounds": defaults.bounds,
        "defaults": {
            "tx": defaults.tx,
            "rx": defaults.rx,
            "map_center": defaults.map_center,
            "map_size": defaults.map_size,
            "cell_size": defaults.cell_size,
        },
        "sionna_available": sionna_available(),
        "warning": None,
        "source": "imported" if custom_manifest else "built-in",
        "source_filename": (custom_manifest or {}).get("source_filename"),
        "created_at": (custom_manifest or {}).get("created_at"),
        "scene_fingerprint": (custom_manifest or {}).get("scene_fingerprint"),
        "objects": (custom_manifest or {}).get("source_objects", (custom_manifest or {}).get("objects", [])),
    }

    if sionna_available():
        try:
            scene = _load_sionna_scene(scene_id)
            bounds = _scene_bounds(scene)
            if _should_use_static_scene_defaults(scene_id, defaults, bounds, custom_manifest):
                payload["warning"] = "Using packaged scene defaults because Sionna reported a degenerate geometry extent."
            else:
                payload["bounds"] = bounds
                payload["defaults"] = _fit_defaults_to_bounds(defaults, bounds)
        except Exception as exc:  # pragma: no cover - depends on local RT installation
            payload["warning"] = f"Loaded fallback bounds because Sionna scene metadata failed: {exc}"
    elif SIONNA_IMPORT_ERROR:
        if _mock_rendering_allowed():
            payload["warning"] = f"Sionna RT is unavailable; mock rendering is enabled. Import error: {SIONNA_IMPORT_ERROR}"
        else:
            payload["warning"] = f"Sionna RT is unavailable: {SIONNA_IMPORT_ERROR}"

    return payload


def get_scene_viewer_payload(scene_id: str) -> dict[str, Any]:
    if not scene_exists(scene_id):
        raise KeyError(scene_id)
    scene = get_scene_payload(scene_id)
    manifest = load_generated_manifest(scene_id)
    meshes: list[dict[str, Any]] = []
    if manifest:
        for item in manifest.get("objects", []):
            mesh_file = str(item.get("mesh_file", "")).replace("\\", "/")
            if not mesh_file.startswith("meshes/") or not mesh_file.lower().endswith(".ply"):
                continue
            meshes.append(
                {
                    "component_id": str(item.get("component_id", "mesh")),
                    "url": f"/api/scenes/{scene_id}/meshes/{Path(mesh_file).name}",
                    "material": str(item.get("material_type", "concrete")),
                    "label": str(item.get("semantic_label", item.get("component_id", "structure"))),
                }
            )

    primitives: list[dict[str, Any]] = []
    if not meshes:
        plane_height = float(scene["defaults"]["map_center"][2])
        items, _, _ = _structure_footprints(scene_id, plane_height)
        for item in items:
            primitive = {
                key: value
                for key, value in item.items()
                if key in {"kind", "points", "x", "y", "z", "category", "material", "label", "outline"}
            }
            primitives.append(primitive)
    return {
        "scene_id": scene_id,
        "label": scene["label"],
        "bounds": scene["bounds"],
        "source": scene["source"],
        "meshes": meshes,
        "primitives": primitives,
    }


def _scene_defaults(scene_id: str) -> tuple[SceneDefaults, dict[str, Any] | None]:
    if scene_id in SCENE_OPTIONS:
        return SCENE_OPTIONS[scene_id], None
    manifest = load_generated_manifest(scene_id)
    if manifest is None:
        raise KeyError(scene_id)
    defaults = manifest["defaults"]
    label = str(manifest.get("label", scene_id)).strip()
    if len(label) > 64:
        label = Path(str(manifest.get("source_filename", scene_id))).stem or scene_id
    return (
        SceneDefaults(
            label=label,
            description=str(manifest.get("description", "Imported scene")),
            bounds=manifest["bounds"],
            tx=defaults["tx"],
            rx=defaults["rx"],
            map_center=defaults["map_center"],
            map_size=defaults["map_size"],
            cell_size=defaults["cell_size"],
        ),
        manifest,
    )


def render_scene_structure(payload: dict[str, Any]) -> dict[str, Any]:
    scene_id = str(payload.get("scene", ""))
    if not scene_exists(scene_id):
        raise RenderError("Unknown scene", scene_id)

    scene_payload = get_scene_payload(scene_id)
    plane_height = _num(
        payload.get("plane_height", scene_payload["defaults"]["map_center"][2]),
        "plane_height",
    )
    _validate_plane_height(plane_height, scene_payload["bounds"])

    params = _structure_params(scene_payload, plane_height)
    view_mode = str(payload.get("view_mode", "2d")).strip().lower()
    image = _plot_structure_3d(scene_payload, plane_height, params) if view_mode == "3d" else _plot_structure_map(scene_payload, plane_height, params)
    material_image = _plot_materialized_scene_map(scene_payload, params)
    structure_source, structure_warning = _structure_source(scene_id, plane_height)
    image_3d = None
    if view_mode == "3d":
        image_3d = image
    elif bool(payload.get("include_3d", False)):
        image_3d = _plot_structure_3d(scene_payload, plane_height, params)

    result = {
        "mode": structure_source,
        "warning": structure_warning or scene_payload["warning"],
        "image": image,
        "material_image": material_image,
        "plane_height": plane_height,
        "scene": scene_payload,
        "params": params,
    }
    if image_3d:
        result["image_3d"] = image_3d
    return result


def render_channel_gain_map(payload: dict[str, Any]) -> dict[str, Any]:
    scene_id = str(payload.get("scene", ""))
    if not scene_exists(scene_id):
        raise RenderError("Unknown scene", scene_id)

    scene_payload = get_scene_payload(scene_id)
    params = _normalize_payload(payload, scene_payload["bounds"])
    _validate_payload(params, scene_payload["bounds"])

    if sionna_available():
        try:
            values_db = _solve_with_sionna(scene_id, params)
            mode = "sionna-rt"
            warning = None
        except Exception as exc:  # pragma: no cover - depends on local RT installation
            if not _mock_rendering_allowed():
                raise RenderError("Sionna RT render failed", str(exc)) from exc
            values_db = _mock_channel_gain(params)
            mode = "mock-after-sionna-error"
            warning = f"Sionna RT render failed, returned mock map instead: {exc}"
    else:
        if not _mock_rendering_allowed():
            raise RenderError("Sionna RT is unavailable", SIONNA_IMPORT_ERROR or "Sionna RT could not be initialized")
        values_db = _mock_channel_gain(params)
        mode = "mock"
        warning = scene_payload["warning"]

    rx_power_dbm = params["tx_power_dbm"] + values_db
    dead_zone_mask = _dead_zone_mask(params, scene_payload)
    display_values_db = _apply_display_floor(values_db, params)
    overlay_image = _plot_received_power_on_structure(rx_power_dbm, dead_zone_mask, params, scene_payload, mode)
    heatmap_image = _plot_heatmap(display_values_db, params, scene_payload, mode)
    finite_values = display_values_db[np.isfinite(display_values_db)]
    finite_rx_power = rx_power_dbm[np.isfinite(rx_power_dbm)]
    stats = {
        "min_db": float(np.min(finite_values)) if finite_values.size else None,
        "max_db": float(np.max(finite_values)) if finite_values.size else None,
        "mean_db": float(np.mean(finite_values)) if finite_values.size else None,
        "min_rx_power_dbm": float(np.min(finite_rx_power)) if finite_rx_power.size else None,
        "max_rx_power_dbm": float(np.max(finite_rx_power)) if finite_rx_power.size else None,
        "mean_rx_power_dbm": float(np.mean(finite_rx_power)) if finite_rx_power.size else None,
        "cells_x": int(values_db.shape[1]),
        "cells_y": int(values_db.shape[0]),
        "cell_size": [params["cell_size_x"], params["cell_size_y"]],
        "dead_cells": int(np.count_nonzero(dead_zone_mask)),
    }
    map_id = _cache_channel_map(values_db, display_values_db, params, scene_payload, mode, dead_zone_mask)

    return {
        "mode": mode,
        "warning": warning,
        "image": overlay_image,
        "overlay_image": overlay_image,
        "heatmap_image": heatmap_image,
        "stats": stats,
        "params": params,
        "map_id": map_id,
    }


def render_blind_spots(payload: dict[str, Any]) -> dict[str, Any]:
    map_id = str(payload.get("map_id", ""))
    if not map_id:
        raise RenderError("map_id is required")

    threshold_dbm = _num(payload.get("threshold_dbm"), "threshold_dbm")
    entry = _get_cached_channel_map(map_id)
    values_db = entry["values_db"]
    display_values_db = entry["display_values_db"]
    dead_zone_mask = entry.get("dead_zone_mask")
    params = entry["params"]
    scene_payload = entry["scene_payload"]
    mode = entry["mode"]

    rx_power_dbm = params["tx_power_dbm"] + values_db
    if dead_zone_mask is None:
        dead_zone_mask = _dead_zone_mask(params, scene_payload)
    valid_mask = ~dead_zone_mask
    blind_mask = (rx_power_dbm < threshold_dbm) & valid_mask
    finite_rx_power = rx_power_dbm[np.isfinite(rx_power_dbm) & valid_mask]
    blind_cells = int(np.count_nonzero(blind_mask))
    dead_cells = int(np.count_nonzero(dead_zone_mask))
    valid_cells = int(np.count_nonzero(valid_mask))

    image = _plot_blindspot_map(
        display_values_db,
        rx_power_dbm,
        blind_mask,
        dead_zone_mask,
        params,
        scene_payload,
        mode,
        threshold_dbm,
    )
    stats = {
        "threshold_dbm": threshold_dbm,
        "blind_cells": blind_cells,
        "valid_cells": valid_cells,
        "dead_cells": dead_cells,
        "total_cells": int(blind_mask.size),
        "blind_ratio": float(blind_cells / valid_cells) if valid_cells else None,
        "min_rx_power_dbm": float(np.min(finite_rx_power)) if finite_rx_power.size else None,
        "max_rx_power_dbm": float(np.max(finite_rx_power)) if finite_rx_power.size else None,
        "mean_rx_power_dbm": float(np.mean(finite_rx_power)) if finite_rx_power.size else None,
        "cells_x": int(values_db.shape[1]),
        "cells_y": int(values_db.shape[0]),
    }

    return {
        "mode": mode,
        "image": image,
        "stats": stats,
        "params": params,
        "map_id": map_id,
    }


def render_irs_deployment(payload: dict[str, Any]) -> dict[str, Any]:
    map_id = str(payload.get("map_id", ""))
    if not map_id:
        raise RenderError("map_id is required")

    threshold_dbm = _num(payload.get("threshold_dbm"), "threshold_dbm")
    irs_rows = int(_num(payload.get("irs_rows", 8), "irs_rows"))
    irs_cols = int(_num(payload.get("irs_cols", 8), "irs_cols"))
    phase_levels = int(_num(payload.get("phase_levels", 4), "phase_levels"))
    max_irs = int(_num(payload.get("max_irs", 1), "max_irs"))
    if irs_rows < 1 or irs_cols < 1:
        raise RenderError("IRS rows and columns must be positive")
    if irs_rows * irs_cols > MAX_IRS_ELEMENTS:
        raise RenderError(f"IRS has too many elements. Maximum is {MAX_IRS_ELEMENTS}.")
    if phase_levels < 2 or phase_levels > 64:
        raise RenderError("phase_levels must be between 2 and 64")
    if max_irs < 1 or max_irs > MAX_IRS_PANELS:
        raise RenderError(f"max_irs must be between 1 and {MAX_IRS_PANELS}")

    entry = _get_cached_channel_map(map_id)
    values_db = entry["values_db"]
    display_values_db = entry["display_values_db"]
    dead_zone_mask = entry.get("dead_zone_mask")
    params = entry["params"]
    scene_payload = entry["scene_payload"]
    mode = entry["mode"]
    if dead_zone_mask is None:
        dead_zone_mask = _dead_zone_mask(params, scene_payload)

    baseline_rx_power_dbm = params["tx_power_dbm"] + values_db
    deployment = _deploy_irs(
        baseline_rx_power_dbm,
        dead_zone_mask,
        params,
        scene_payload,
        threshold_dbm,
        irs_rows,
        irs_cols,
        phase_levels,
        max_irs,
        mode,
    )
    combined_rx_power_dbm = deployment["combined_rx_power_dbm"]
    valid_mask = ~dead_zone_mask
    before_blind_mask = (baseline_rx_power_dbm < threshold_dbm) & valid_mask
    after_blind_mask = (combined_rx_power_dbm < threshold_dbm) & valid_mask

    image = _plot_irs_map(
        baseline_rx_power_dbm,
        combined_rx_power_dbm,
        after_blind_mask,
        dead_zone_mask,
        deployment["irs"],
        params,
        scene_payload,
        mode,
        threshold_dbm,
    )
    valid_cells = int(np.count_nonzero(valid_mask))
    before_blind_cells = int(np.count_nonzero(before_blind_mask))
    after_blind_cells = int(np.count_nonzero(after_blind_mask))
    deployed_irs = deployment["irs"] or []
    first_hop_sources = sorted({str(item.get("first_hop_source")) for item in deployed_irs if item.get("first_hop_source")})
    second_hop_sources = sorted({str(item.get("second_hop_source")) for item in deployed_irs if item.get("second_hop_source")})
    stats = {
        "threshold_dbm": threshold_dbm,
        "irs_deployed": len(deployed_irs),
        "max_irs": max_irs,
        "before_blind_cells": before_blind_cells,
        "after_blind_cells": after_blind_cells,
        "improved_cells": before_blind_cells - after_blind_cells,
        "valid_cells": valid_cells,
        "dead_cells": int(np.count_nonzero(dead_zone_mask)),
        "before_blind_ratio": float(before_blind_cells / valid_cells) if valid_cells else None,
        "after_blind_ratio": float(after_blind_cells / valid_cells) if valid_cells else None,
        "before_coverage_ratio": float(1.0 - before_blind_cells / valid_cells) if valid_cells else None,
        "after_coverage_ratio": float(1.0 - after_blind_cells / valid_cells) if valid_cells else None,
        "irs_rows": irs_rows,
        "irs_cols": irs_cols,
        "irs_elements": irs_rows * irs_cols,
        "phase_levels": phase_levels,
        "focus_x": deployed_irs[0].get("focus_x") if deployed_irs else None,
        "focus_y": deployed_irs[0].get("focus_y") if deployed_irs else None,
        "tx_irs_gain_db": deployed_irs[0].get("tx_irs_gain_db") if deployed_irs else None,
        "visible_cells": int(sum(int(item.get("visible_cells", 0)) for item in deployed_irs)),
        "first_hop_source": "+".join(first_hop_sources) if first_hop_sources else None,
        "second_hop_source": "+".join(second_hop_sources) if second_hop_sources else None,
        "cascade_model": "h2^T Phi h1" if deployed_irs else None,
    }
    stats.update(deployment.get("search", {}))

    return {
        "mode": f"{mode}+irs-discrete-phase",
        "image": image,
        "stats": stats,
        "irs": deployment["irs"],
        "params": params,
        "map_id": map_id,
    }


def _load_sionna_scene(scene_id: str):
    custom_xml = generated_scene_xml(scene_id)
    if custom_xml is not None:
        return load_scene(str(custom_xml))
    scene_file = getattr(sionna.rt.scene, scene_id)
    return load_scene(scene_file)


def _scene_bounds(scene) -> dict[str, list[float]]:
    bbox = scene.mi_scene.bbox()
    p_min = _point3_to_list(bbox.min)
    p_max = _point3_to_list(bbox.max)
    if not all(math.isfinite(v) for v in [*p_min, *p_max]):
        raise ValueError("scene bounding box contains non-finite values")
    return {
        "x": [float(p_min[0]), float(p_max[0])],
        "y": [float(p_min[1]), float(p_max[1])],
        "z": [float(p_min[2]), float(p_max[2])],
    }


def _point3_to_list(point) -> list[float]:
    vals = []
    for key in ("x", "y", "z"):
        val = getattr(point, key)
        try:
            vals.append(float(val))
        except TypeError:
            try:
                vals.append(float(val[0]))
            except Exception:
                if dr is not None:
                    dr.eval(val)
                vals.append(float(val[0]))
    return vals


def _fit_defaults_to_bounds(defaults: SceneDefaults, bounds: dict[str, list[float]]) -> dict[str, Any]:
    width = bounds["x"][1] - bounds["x"][0]
    height = bounds["y"][1] - bounds["y"][0]
    cx = (bounds["x"][0] + bounds["x"][1]) / 2
    cy = (bounds["y"][0] + bounds["y"][1]) / 2
    z_map = min(max(1.5, bounds["z"][0]), bounds["z"][1])
    map_size = [
        min(defaults.map_size[0], max(width * 0.7, 1.0)),
        min(defaults.map_size[1], max(height * 0.7, 1.0)),
    ]
    tx = [
        min(max(defaults.tx[0], bounds["x"][0]), bounds["x"][1]),
        min(max(defaults.tx[1], bounds["y"][0]), bounds["y"][1]),
        min(max(defaults.tx[2], bounds["z"][0]), bounds["z"][1]),
    ]
    rx = [
        min(max(defaults.rx[0], bounds["x"][0]), bounds["x"][1]),
        min(max(defaults.rx[1], bounds["y"][0]), bounds["y"][1]),
        min(max(defaults.rx[2], bounds["z"][0]), bounds["z"][1]),
    ]
    return {
        "tx": tx,
        "rx": rx,
        "map_center": [cx, cy, z_map],
        "map_size": map_size,
        "cell_size": defaults.cell_size,
    }


def _should_use_static_scene_defaults(
    scene_id: str,
    defaults: SceneDefaults,
    bounds: dict[str, list[float]],
    custom_manifest: dict[str, Any] | None,
) -> bool:
    if custom_manifest is not None or scene_id not in SCENE_OPTIONS:
        return False
    span_x = float(bounds["x"][1] - bounds["x"][0])
    span_y = float(bounds["y"][1] - bounds["y"][0])
    span_z = float(bounds["z"][1] - bounds["z"][0])
    default_x = float(defaults.bounds["x"][1] - defaults.bounds["x"][0])
    default_y = float(defaults.bounds["y"][1] - defaults.bounds["y"][0])
    default_z = float(defaults.bounds["z"][1] - defaults.bounds["z"][0])
    if span_z <= 0.08 and default_z > 1.0:
        return True
    scene_area = max(span_x * span_y, 0.0)
    default_area = max(default_x * default_y, 1e-9)
    return scene_area < default_area * 0.05


def _normalize_payload(payload: dict[str, Any], bounds: dict[str, list[float]]) -> dict[str, Any]:
    area = payload.get("area", {})
    tx = payload.get("tx", {})
    rt = payload.get("rt", {})
    array = payload.get("array", {})
    center_x = _num(area.get("center_x"), "center_x")
    center_y = _num(area.get("center_y"), "center_y")
    center_z = _num(area.get("center_z", 1.5), "center_z")
    tx_power_dbm = _num(rt.get("tx_power_dbm", 10), "tx_power_dbm")
    if "display_min_dbm" in rt:
        display_min_dbm = _num(rt.get("display_min_dbm"), "display_min_dbm")
        display_min_db = _num(rt.get("display_min_db"), "display_min_db") if "display_min_db" in rt else display_min_dbm - tx_power_dbm
    else:
        display_min_db = _num(rt.get("display_min_db", DEFAULT_DISPLAY_MIN_DB), "display_min_db")
        display_min_dbm = tx_power_dbm + display_min_db

    params = {
        "scene": str(payload.get("scene")),
        "center_x": center_x,
        "center_y": center_y,
        "center_z": center_z,
        "size_x": _num(area.get("size_x"), "size_x"),
        "size_y": _num(area.get("size_y"), "size_y"),
        "cell_size_x": _num(area.get("cell_size_x"), "cell_size_x"),
        "cell_size_y": _num(area.get("cell_size_y"), "cell_size_y"),
        "tx_x": _num(tx.get("x"), "tx_x"),
        "tx_y": _num(tx.get("y"), "tx_y"),
        "tx_z": _num(tx.get("z"), "tx_z"),
        "frequency_ghz": _num(rt.get("frequency_ghz", 3.5), "frequency_ghz"),
        "tx_power_dbm": tx_power_dbm,
        "samples_per_tx": int(_num(rt.get("samples_per_tx", 200000), "samples_per_tx")),
        "max_depth": int(_num(rt.get("max_depth", 3), "max_depth")),
        "seed": int(_num(rt.get("seed", 42), "seed")),
        "los": bool(rt.get("los", True)),
        "specular_reflection": bool(rt.get("specular_reflection", False)),
        "diffuse_reflection": bool(rt.get("diffuse_reflection", True)),
        "refraction": bool(rt.get("refraction", True)),
        "diffraction": bool(rt.get("diffraction", False)),
        "render_samples": int(_num(rt.get("render_samples", 64), "render_samples")),
        "display_min_db": display_min_db,
        "display_min_dbm": display_min_dbm,
        "tx_rows": int(_num(array.get("tx_rows", 1), "tx_rows")),
        "tx_cols": int(_num(array.get("tx_cols", 1), "tx_cols")),
        "antenna_pattern": str(array.get("antenna_pattern", "iso")),
    }
    params["cells_x"] = _cell_count(params["size_x"], params["cell_size_x"])
    params["cells_y"] = _cell_count(params["size_y"], params["cell_size_y"])
    params["bounds"] = bounds
    return params


def _cell_count(size: float, cell_size: float) -> int:
    ratio = float(size) / float(cell_size)
    nearest = round(ratio)
    if abs(ratio - nearest) <= 1e-6:
        return max(1, int(nearest))
    return max(1, int(math.ceil(ratio)))


def _num(value: Any, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise RenderError(f"Invalid numeric value for {name}", value) from exc
    if not math.isfinite(out):
        raise RenderError(f"Non-finite numeric value for {name}", value)
    return out


def _validate_payload(params: dict[str, Any], bounds: dict[str, list[float]]) -> None:
    for name in ("size_x", "size_y", "cell_size_x", "cell_size_y", "frequency_ghz"):
        if params[name] <= 0:
            raise RenderError(f"{name} must be positive")

    if params["samples_per_tx"] < 1 or params["samples_per_tx"] > 100_000_000:
        raise RenderError("samples_per_tx must be between 1 and 100000000")
    if params["max_depth"] < 0 or params["max_depth"] > 12:
        raise RenderError("max_depth must be between 0 and 12")
    if params["render_samples"] < 1 or params["render_samples"] > 4096:
        raise RenderError("render_samples must be between 1 and 4096")
    if params["display_min_dbm"] < -300 or params["display_min_dbm"] > 100:
        raise RenderError("display_min_dbm must be between -300 and 100 dBm")
    if params["tx_rows"] < 1 or params["tx_rows"] > 16 or params["tx_cols"] < 1 or params["tx_cols"] > 16:
        raise RenderError("tx array dimensions must be between 1 and 16")

    x0 = params["center_x"] - params["size_x"] / 2
    x1 = params["center_x"] + params["size_x"] / 2
    y0 = params["center_y"] - params["size_y"] / 2
    y1 = params["center_y"] + params["size_y"] / 2
    allowed_bounds = _expanded_bounds(bounds)
    if x0 < allowed_bounds["x"][0] or x1 > allowed_bounds["x"][1] or y0 < allowed_bounds["y"][0] or y1 > allowed_bounds["y"][1]:
        raise RenderError(
            "CKM area exceeds the padded scene boundary",
            {"area": {"x": [x0, x1], "y": [y0, y1]}, "bounds": bounds, "allowed_bounds": allowed_bounds},
        )

    tx_point = [params["tx_x"], params["tx_y"], params["tx_z"]]
    if not _point_in_bounds(tx_point, bounds):
        raise RenderError("TX position is outside the selected scene boundary", tx_point)

    grid_cells = params["cells_x"] * params["cells_y"]
    if grid_cells > MAX_GRID_CELLS:
        raise RenderError(
            f"Grid is too large ({grid_cells} cells). Increase cell size or reduce CKM area.",
            {"max_cells": MAX_GRID_CELLS},
        )


def _validate_plane_height(plane_height: float, bounds: dict[str, list[float]]) -> None:
    if plane_height < bounds["z"][0] or plane_height > bounds["z"][1]:
        raise RenderError(
            "Receiver plane height is outside the selected scene boundary",
            {"plane_height": plane_height, "bounds_z": bounds["z"]},
        )


def _expanded_bounds(bounds: dict[str, list[float]]) -> dict[str, list[float]]:
    out = {axis: [float(values[0]), float(values[1])] for axis, values in bounds.items()}
    for axis in ("x", "y"):
        lo, hi = out[axis]
        pad = max((hi - lo) * BOUNDARY_PADDING_RATIO, BOUNDARY_PADDING_MIN_M)
        out[axis] = [lo - pad, hi + pad]
    return out


def _structure_params(scene_payload: dict[str, Any], plane_height: float) -> dict[str, Any]:
    bounds = _expanded_bounds(scene_payload["bounds"])
    return {
        "scene": scene_payload["id"],
        "center_x": (bounds["x"][0] + bounds["x"][1]) / 2,
        "center_y": (bounds["y"][0] + bounds["y"][1]) / 2,
        "center_z": plane_height,
        "size_x": bounds["x"][1] - bounds["x"][0],
        "size_y": bounds["y"][1] - bounds["y"][0],
        "bounds": bounds,
    }


def _point_in_bounds(point: list[float], bounds: dict[str, list[float]]) -> bool:
    return (
        bounds["x"][0] <= point[0] <= bounds["x"][1]
        and bounds["y"][0] <= point[1] <= bounds["y"][1]
        and bounds["z"][0] <= point[2] <= bounds["z"][1]
    )


def _cache_channel_map(
    values_db: np.ndarray,
    display_values_db: np.ndarray,
    params: dict[str, Any],
    scene_payload: dict[str, Any],
    mode: str,
    dead_zone_mask: np.ndarray | None = None,
) -> str:
    map_id = uuid.uuid4().hex
    CHANNEL_MAP_CACHE[map_id] = {
        "values_db": values_db,
        "display_values_db": display_values_db,
        "params": dict(params),
        "scene_payload": scene_payload,
        "mode": mode,
        "dead_zone_mask": dead_zone_mask,
    }
    CHANNEL_MAP_CACHE.move_to_end(map_id)
    while len(CHANNEL_MAP_CACHE) > CHANNEL_MAP_CACHE_LIMIT:
        CHANNEL_MAP_CACHE.popitem(last=False)
    return map_id


def _get_cached_channel_map(map_id: str) -> dict[str, Any]:
    try:
        entry = CHANNEL_MAP_CACHE[map_id]
    except KeyError as exc:
        raise RenderError("Channel map expired or was not found. Regenerate the channel gain map.", map_id) from exc
    CHANNEL_MAP_CACHE.move_to_end(map_id)
    return entry


def _solve_with_sionna(scene_id: str, params: dict[str, Any]) -> np.ndarray:
    scene = _load_sionna_scene(scene_id)
    scene.frequency = params["frequency_ghz"] * 1e9
    scene.tx_array = PlanarArray(
        num_rows=params["tx_rows"],
        num_cols=params["tx_cols"],
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern=params["antenna_pattern"],
        polarization="V",
    )
    scene.rx_array = PlanarArray(
        num_rows=1,
        num_cols=1,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="iso",
        polarization="V",
    )

    tx = Transmitter(
        name="tx0",
        position=[params["tx_x"], params["tx_y"], params["tx_z"]],
        orientation=[0.0, 0.0, 0.0],
        power_dbm=params["tx_power_dbm"],
    )
    scene.add(tx)
    tx.look_at([params["center_x"], params["center_y"], params["center_z"]])

    solver = RadioMapSolver()
    with _mitsuba_rectangle_null_bsdf_patch():
        rm = solver(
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
    values = rm.path_gain.numpy()
    values = np.max(values, axis=0) if values.ndim == 3 else values
    _sync_params_to_radio_map(params, values)
    values_db = 10.0 * np.log10(np.maximum(values, EPS))
    return values_db


def _apply_display_floor(values_db: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    return np.maximum(values_db, params["display_min_db"])


def _sync_params_to_radio_map(params: dict[str, Any], values: np.ndarray) -> None:
    array = np.asarray(values)
    if array.ndim < 2:
        return
    cells_y, cells_x = int(array.shape[-2]), int(array.shape[-1])
    if cells_x > 0 and cells_y > 0:
        params["cells_x"] = cells_x
        params["cells_y"] = cells_y


@contextmanager
def _mitsuba_rectangle_null_bsdf_patch():
    """Avoid Mitsuba's default diffuse plugin for synthetic radio-map planes."""
    if mi is None:
        yield
        return

    original_load_dict = mi.load_dict

    def patched_load_dict(description, *args, **kwargs):
        if isinstance(description, dict) and description.get("type") == "rectangle" and "bsdf" not in description:
            description = {**description, "bsdf": {"type": "null"}}
        return original_load_dict(description, *args, **kwargs)

    mi.load_dict = patched_load_dict
    try:
        yield
    finally:
        mi.load_dict = original_load_dict


@contextmanager
def _sionna_visual_material_patch():
    """Use Mitsuba plastic materials when diffuse.dll is blocked by policy."""
    if mi is None:
        yield
        return

    try:
        import sionna.rt.renderer as renderer  # type: ignore
        import sionna.rt.utils.render as render_utils  # type: ignore
    except Exception:
        yield
        return

    original_renderer_fn = getattr(renderer, "twosided_diffuse", None)
    original_utils_fn = getattr(render_utils, "twosided_diffuse", None)
    original_load_dict = mi.load_dict

    def twosided_plastic(color):
        return mi.load_dict(
            {
                "type": "twosided",
                "nested": {
                    "type": "plastic",
                    "diffuse_reflectance": {"type": "rgb", "value": list(color)},
                },
            }
        )

    def rgb_texture(value):
        if isinstance(value, dict):
            if value.get("type") == "rgb":
                return value
            return value
        if isinstance(value, (int, float)):
            return {"type": "rgb", "value": [float(value), float(value), float(value)]}
        if isinstance(value, (list, tuple)):
            values = list(value)
            if len(values) == 3:
                return {"type": "rgb", "value": values}
        return {"type": "rgb", "value": [0.7, 0.7, 0.7]}

    def replace_diffuse(node):
        if isinstance(node, dict):
            if node.get("type") == "diffuse":
                return {
                    "type": "plastic",
                    "diffuse_reflectance": rgb_texture(node.get("reflectance", [0.7, 0.7, 0.7])),
                }
            replaced = {key: replace_diffuse(value) for key, value in node.items()}
            if replaced.get("type") in {"rectangle", "sphere", "cylinder", "disk"} and "bsdf" not in replaced:
                replaced["bsdf"] = {
                    "type": "plastic",
                    "diffuse_reflectance": {"type": "rgb", "value": [0.7, 0.7, 0.7]},
                }
            return replaced
        if isinstance(node, list):
            return [replace_diffuse(value) for value in node]
        return node

    def patched_load_dict(description, *args, **kwargs):
        return original_load_dict(replace_diffuse(description), *args, **kwargs)

    renderer.twosided_diffuse = twosided_plastic
    render_utils.twosided_diffuse = twosided_plastic
    mi.load_dict = patched_load_dict
    try:
        yield
    finally:
        mi.load_dict = original_load_dict
        if original_renderer_fn is not None:
            renderer.twosided_diffuse = original_renderer_fn
        if original_utils_fn is not None:
            render_utils.twosided_diffuse = original_utils_fn


def _render_sionna_overlay(scene, rm, values_db: np.ndarray, params: dict[str, Any]) -> str:
    span = max(params["size_x"], params["size_y"], 1.0)
    camera = Camera(
        position=[
            params["center_x"] - 0.65 * span,
            params["center_y"] - 0.8 * span,
            params["center_z"] + 0.72 * span,
        ],
        look_at=[params["center_x"], params["center_y"], params["center_z"]],
    )
    finite = values_db[np.isfinite(values_db)]
    rm_vmin = float(np.nanpercentile(finite, 2)) if finite.size else None
    rm_vmax = float(np.nanpercentile(finite, 98)) if finite.size else None

    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_name = tmp.name
        with _sionna_visual_material_patch():
            scene.render_to_file(
                camera=camera,
                filename=tmp_name,
                resolution=[1100, 720],
                num_samples=params["render_samples"],
                radio_map=rm,
                rm_metric="path_gain",
                rm_db_scale=True,
                rm_vmin=rm_vmin,
                rm_vmax=rm_vmax,
                show_devices=True,
                show_orientations=False,
            )
        with open(tmp_name, "rb") as handle:
            return "data:image/png;base64," + base64.b64encode(handle.read()).decode("ascii")
    finally:
        if tmp_name:
            Path(tmp_name).unlink(missing_ok=True)


def _mock_channel_gain(params: dict[str, Any]) -> np.ndarray:
    cells_x = params["cells_x"]
    cells_y = params["cells_y"]
    x = np.linspace(
        params["center_x"] - params["size_x"] / 2,
        params["center_x"] + params["size_x"] / 2,
        cells_x,
    )
    y = np.linspace(
        params["center_y"] - params["size_y"] / 2,
        params["center_y"] + params["size_y"] / 2,
        cells_y,
    )
    xx, yy = np.meshgrid(x, y)
    dz = params["tx_z"] - params["center_z"]
    dist = np.sqrt((xx - params["tx_x"]) ** 2 + (yy - params["tx_y"]) ** 2 + dz**2)
    wavelength = 3e8 / (params["frequency_ghz"] * 1e9)
    fspl_db = 20.0 * np.log10(np.maximum(4.0 * np.pi * dist / wavelength, 1.0))
    values = -fspl_db

    if params["specular_reflection"]:
        values += 4.0 * np.cos((xx + yy) / max(params["cell_size_x"] * 7.0, 1.0))
    if params["diffuse_reflection"]:
        rng = np.random.default_rng(params["seed"])
        values += rng.normal(0.0, 1.4, size=values.shape)
    if params["diffraction"]:
        ridge = np.exp(-np.abs(xx - params["center_x"]) / max(params["size_x"] * 0.12, 1.0))
        values += 6.0 * ridge
    if not params["los"]:
        values -= 16.0
    if not params["refraction"]:
        values -= 2.5

    wall_shadow = 9.0 * (np.tanh((yy - params["center_y"]) / max(params["size_y"] * 0.06, 1.0)) + 1.0)
    values -= wall_shadow
    return values


def _plot_structure_map(scene_payload: dict[str, Any], plane_height: float, params: dict[str, Any]) -> str:
    fig, ax = plt.subplots(figsize=(8.8, 6.4), dpi=150)
    _draw_structure_base(ax, params, scene_payload, plane_height)
    ax.set_title("Constructed Sionna scene slice", fontsize=11, pad=10)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(color="#94a3b8", alpha=0.22, linewidth=0.7)
    fig.tight_layout()
    return _fig_to_data_uri(fig)


def _plot_materialized_scene_map(scene_payload: dict[str, Any], params: dict[str, Any]) -> str:
    fig, ax = plt.subplots(figsize=(8.8, 6.4), dpi=150)
    extent = _map_extent(params)
    ax.set_facecolor("#f8fafc")
    ax.add_patch(
        plt.Rectangle(
            (extent[0], extent[2]),
            extent[1] - extent[0],
            extent[3] - extent[2],
            facecolor="#f8fafc",
            edgecolor="#94a3b8",
            linewidth=1.1,
            zorder=0,
        )
    )

    objects = [item for item in scene_payload.get("objects", []) if isinstance(item, dict)]
    floor_objects = [item for item in objects if _scene_object_role(item) == "floor"]
    building_objects = [item for item in objects if _scene_object_role(item) != "floor"]
    legend_handles: dict[str, Any] = {}

    for item in floor_objects:
        face, edge, alpha = _material_style(item.get("material_type", "ground"), "floor")
        patch = _add_scene_object_rect(ax, item, face=face, edge=edge, alpha=alpha, zorder=1)
        if patch is not None:
            legend_handles.setdefault(_material_display_name(item.get("material_type", "ground")), patch)

    plane_height = float(params.get("center_z", scene_payload.get("defaults", {}).get("map_center", [0.0, 0.0, 1.5])[2]))
    structure_items, _, _ = _structure_slice_items(scene_payload["id"], plane_height)
    slice_polygons = _closed_slice_polygon_items(structure_items)
    footprint_items, _, _ = _structure_footprints(scene_payload["id"], plane_height)
    exact_keys = {
        (str(item.get("label", "")), str(item.get("category", "")))
        for item in slice_polygons
    }
    material_items = [
        *slice_polygons,
        *[
            item
            for item in footprint_items
            if (str(item.get("label", "")), str(item.get("category", ""))) not in exact_keys
        ],
    ]
    if not material_items:
        material_items = list(structure_items)

    drew_structures = False
    for item in material_items:
        material = item.get("material", "")
        category = str(item.get("category", "structure"))
        patch = _add_materialized_structure_item(ax, item, material=material, category=category)
        if patch is None:
            continue
        drew_structures = True
        legend_name = _material_display_name(material or category or "structure")
        face, edge, alpha = _material_style(material, category)
        legend_handles.setdefault(
            legend_name,
            plt.Rectangle((0.0, 0.0), 0.0, 0.0, facecolor=face, edgecolor=edge, alpha=alpha),
        )

    if not drew_structures:
        for item in building_objects:
            face, edge, alpha = _material_style(item.get("material_type", "concrete"), "structure")
            patch = _add_scene_object_rect(ax, item, face=face, edge=edge, alpha=alpha, zorder=3)
            if patch is not None:
                legend_handles.setdefault(_material_display_name(item.get("material_type", "concrete")), patch)

    ax.set_title("Materialized Sionna scene", fontsize=11, pad=10)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(color="#94a3b8", alpha=0.24, linewidth=0.7)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    if legend_handles:
        ax.legend(
            legend_handles.values(),
            legend_handles.keys(),
            loc="lower left",
            frameon=True,
            framealpha=1.0,
            facecolor="white",
            edgecolor="#cbd5e1",
        )
    fig.tight_layout()
    return _fig_to_data_uri(fig)


def _add_materialized_structure_item(
    ax: Any,
    item: dict[str, Any],
    *,
    material: Any,
    category: str,
) -> Any | None:
    face, edge, alpha = _material_style(material, category)
    kind = str(item.get("kind", ""))
    if kind == "polygon":
        points = np.asarray(item.get("points") or [], dtype=float)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] < 2:
            return None
        patch = plt.Polygon(
            points[:, :2],
            closed=True,
            facecolor=face,
            edgecolor=edge,
            linewidth=1.8,
            alpha=alpha,
            zorder=3,
        )
        ax.add_patch(patch)
        return patch
    if kind == "segment":
        points = item.get("points") or []
        if len(points) < 2:
            return None
        (x0, y0), (x1, y1) = points[:2]
        (line,) = ax.plot([x0, x1], [y0, y1], color=edge, linewidth=2.2, alpha=max(alpha, 0.75), zorder=3)
        return line
    if kind == "bbox":
        x = item.get("x") or []
        y = item.get("y") or []
        if len(x) < 2 or len(y) < 2:
            return None
        patch = plt.Rectangle(
            (float(x[0]), float(y[0])),
            float(x[1]) - float(x[0]),
            float(y[1]) - float(y[0]),
            facecolor=face,
            edgecolor=edge,
            linewidth=1.8,
            alpha=alpha,
            zorder=3,
        )
        ax.add_patch(patch)
        return patch
    return None


def _material_style(material: Any, category: str = "") -> tuple[str, str, float]:
    text = str(material or category or "").lower().replace("_", " ")
    category_lower = str(category or "").lower()
    if "ground" in text or category_lower == "floor":
        return "#fbfaf6", "#9ca3af", 0.90
    if "glass" in text or category_lower == "glass":
        return "#93c5fd", "#2563eb", 0.46
    if "brick" in text:
        return "#c46a55", "#7f3b2e", 0.78
    if "wood" in text:
        return "#a57a4a", "#6b4b2f", 0.78
    if "marble" in text:
        return "#e5e7eb", "#9ca3af", 0.86
    if "metal" in text or category_lower == "vehicle":
        return "#d1d5db", "#374151", 0.82
    if "concrete" in text:
        return "#cbd5e1", "#4b5563", 0.94
    return "#cbd5e1", "#4b5563", 0.88


def _scene_object_role(item: dict[str, Any]) -> str:
    role = str(item.get("geometry_role", "")).lower()
    label = str(item.get("semantic_label", "")).lower()
    material = str(item.get("material_type", "")).lower()
    if role == "floor" or "ground" in label or "ground" in material:
        return "floor"
    return "structure"


def _material_display_name(material: Any) -> str:
    text = str(material or "material").strip().replace("_", " ")
    return text or "material"


def _add_scene_object_rect(
    ax: Any,
    item: dict[str, Any],
    *,
    face: str,
    edge: str,
    alpha: float,
    zorder: int,
) -> Any | None:
    center = item.get("center_m") or []
    size = item.get("size_m") or []
    if len(center) < 2 or len(size) < 2:
        return None
    cx, cy = float(center[0]), float(center[1])
    sx, sy = abs(float(size[0])), abs(float(size[1]))
    if sx <= EPS or sy <= EPS:
        return None
    patch = plt.Rectangle(
        (cx - sx / 2, cy - sy / 2),
        sx,
        sy,
        facecolor=face,
        edgecolor=edge,
        linewidth=1.8 if zorder > 1 else 1.2,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _plot_structure_3d(scene_payload: dict[str, Any], plane_height: float, params: dict[str, Any]) -> str:
    fig = plt.figure(figsize=(9.0, 6.6), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    _draw_structure_3d_base(ax, scene_payload, plane_height)
    bounds = scene_payload["bounds"]
    ax.set_xlim(bounds["x"][0], bounds["x"][1])
    ax.set_ylim(bounds["y"][0], bounds["y"][1])
    ax.set_zlim(bounds["z"][0], bounds["z"][1])
    _set_3d_axes(ax, bounds, f"{_scene_title(scene_payload)} structure 3D (z={plane_height:.2f} m)")
    fig.tight_layout()
    return _fig_to_data_uri(fig)


def _scene_title(scene_payload: dict[str, Any]) -> str:
    label = str(scene_payload.get("label") or scene_payload.get("id") or "Scene").strip()
    scene_id = str(scene_payload.get("id") or "").strip()
    source = str(scene_payload.get("source_filename") or "").strip()
    parts = [label]
    if source and source != label:
        parts.append(source)
    if scene_id and scene_id != label:
        parts.append(scene_id)
    return " / ".join(parts[:3])


def _draw_structure_3d_base(ax: Any, scene_payload: dict[str, Any], plane_height: float) -> None:
    bounds = scene_payload["bounds"]
    ground = [
        [bounds["x"][0], bounds["y"][0], bounds["z"][0]],
        [bounds["x"][1], bounds["y"][0], bounds["z"][0]],
        [bounds["x"][1], bounds["y"][1], bounds["z"][0]],
        [bounds["x"][0], bounds["y"][1], bounds["z"][0]],
    ]
    _add_3d_poly(ax, ground, face="#e2e8f0", edge="#94a3b8", alpha=0.24)
    items, _, _ = _structure_footprints(scene_payload["id"], plane_height)
    if not items:
        items, _, _ = _structure_slice_items(scene_payload["id"], plane_height)
    for item in items:
        _add_structure_item_3d(ax, item, bounds)


def _add_structure_item_3d(ax: Any, item: dict[str, Any], bounds: dict[str, list[float]]) -> None:
    z_extent = item.get("z") or bounds["z"]
    z0 = float(z_extent[0])
    z1 = float(z_extent[1])
    if z1 <= z0:
        z1 = z0 + max((bounds["z"][1] - bounds["z"][0]) * 0.05, 0.1)
    category = str(item.get("category", ""))
    face = _structure_face_color(item)
    if face == "none":
        face = "#dbe3ee"
    edge = _structure_edge_color(item)
    alpha = 0.16 if category == "shell" else 0.30 if category == "glass" else 0.42
    if item.get("kind") == "bbox" and "x" in item and "y" in item:
        x0, x1 = [float(value) for value in item["x"]]
        y0, y1 = [float(value) for value in item["y"]]
        _add_prism(ax, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], z0, z1, face, edge, alpha)
        return
    points = [[float(x), float(y)] for x, y in (item.get("points") or [])]
    if item.get("kind") == "polygon" and len(points) >= 3:
        _add_prism(ax, points, z0, z1, face, edge, alpha)
        return
    if item.get("kind") == "segment" and len(points) >= 2:
        xs = [points[0][0], points[1][0]]
        ys = [points[0][1], points[1][1]]
        ax.plot(xs, ys, [z0, z0], color=edge, linewidth=1.2, alpha=0.9)
        ax.plot(xs, ys, [z1, z1], color=edge, linewidth=1.2, alpha=0.7)
        for x, y in points[:2]:
            ax.plot([x, x], [y, y], [z0, z1], color=edge, linewidth=0.8, alpha=0.5)


def _add_prism(
    ax: Any,
    polygon: list[list[float]],
    z0: float,
    z1: float,
    face: str,
    edge: str,
    alpha: float,
) -> None:
    if len(polygon) < 3:
        return
    bottom = [[x, y, z0] for x, y in polygon]
    top = [[x, y, z1] for x, y in polygon]
    faces = [top]
    for index, point in enumerate(polygon):
        nxt = polygon[(index + 1) % len(polygon)]
        faces.append([[point[0], point[1], z0], [nxt[0], nxt[1], z0], [nxt[0], nxt[1], z1], [point[0], point[1], z1]])
    _add_3d_collection(ax, faces, face, edge, alpha)
    ax.plot([p[0] for p in [*polygon, polygon[0]]], [p[1] for p in [*polygon, polygon[0]]], [z1] * (len(polygon) + 1), color=edge, linewidth=0.8, alpha=0.85)


def _add_3d_poly(ax: Any, vertices: list[list[float]], *, face: str, edge: str, alpha: float) -> None:
    _add_3d_collection(ax, [vertices], face, edge, alpha)


def _add_3d_collection(ax: Any, faces: list[list[list[float]]], face: str, edge: str, alpha: float) -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    collection = Poly3DCollection(faces, facecolors=face, edgecolors=edge, linewidths=0.45, alpha=alpha)
    ax.add_collection3d(collection)


def _set_3d_axes(ax: Any, bounds: dict[str, list[float]], title: str) -> None:
    ax.set_title(title, fontsize=12, pad=12)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.view_init(elev=31, azim=-57)
    try:
        ax.set_box_aspect(
            (
                max(bounds["x"][1] - bounds["x"][0], 1e-6),
                max(bounds["y"][1] - bounds["y"][0], 1e-6),
                max(bounds["z"][1] - bounds["z"][0], 1e-6),
            )
        )
    except Exception:
        pass
    ax.grid(True, color="#cbd5e1", alpha=0.28)


def _plot_coverage_3d(
    scene_payload: dict[str, Any],
    params: dict[str, Any],
    values_db: np.ndarray,
    dead_zone_mask: np.ndarray,
    *,
    title: str,
    colorbar_label: str,
    devices: list[dict[str, Any]] | None = None,
    path_points: list[list[float]] | None = None,
    corridor_points: list[list[float]] | None = None,
    threshold_db: float | None = None,
    value_range: tuple[float, float] | list[float] | None = None,
) -> str:
    fig = plt.figure(figsize=(9.4, 6.8), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    _draw_structure_3d_base(ax, scene_payload, float(params["center_z"]))
    xx, yy = _grid_xy(params)
    values = np.asarray(values_db, dtype=float)
    mask = np.isfinite(values) & ~np.asarray(dead_zone_mask, dtype=bool)
    if np.any(mask):
        flat_indices = np.flatnonzero(mask.ravel())
        max_points = 7000
        if len(flat_indices) > max_points:
            step = int(math.ceil(len(flat_indices) / max_points))
            flat_indices = flat_indices[::step]
        xs = xx.ravel()[flat_indices]
        ys = yy.ravel()[flat_indices]
        zs = np.full_like(xs, float(params["center_z"]), dtype=float)
        vals = values.ravel()[flat_indices]
        scatter_kwargs: dict[str, Any] = {}
        if value_range is not None and len(value_range) >= 2:
            vmin, vmax = float(value_range[0]), float(value_range[1])
            if math.isfinite(vmin) and math.isfinite(vmax) and vmax > vmin:
                scatter_kwargs.update({"vmin": vmin, "vmax": vmax})
        scatter = ax.scatter(xs, ys, zs, c=vals, cmap="turbo", s=8, alpha=0.76, depthshade=False, **scatter_kwargs)
        cbar = fig.colorbar(scatter, ax=ax, fraction=0.038, pad=0.08)
        cbar.set_label(colorbar_label)
        if threshold_db is not None:
            cbar.ax.axhline(float(threshold_db), color="white", linewidth=1.2)
    if corridor_points:
        corridor = np.asarray(corridor_points, dtype=float)
        if corridor.ndim == 2 and corridor.shape[1] >= 3:
            ax.scatter(corridor[:, 0], corridor[:, 1], corridor[:, 2], c="#22c55e", s=5, alpha=0.20, depthshade=False, label="Corridor")
    if path_points:
        path = np.asarray(path_points, dtype=float)
        if path.ndim == 2 and path.shape[1] >= 3:
            ax.plot(path[:, 0], path[:, 1], path[:, 2], color="#ef4444", linewidth=2.6, label="UAV path")
            ax.scatter(path[0, 0], path[0, 1], path[0, 2], c="#16a34a", s=72, marker="o", edgecolors="white", linewidths=0.8, label="Start")
            ax.scatter(path[-1, 0], path[-1, 1], path[-1, 2], c="#dc2626", s=84, marker="X", edgecolors="white", linewidths=0.8, label="Goal")
    for device in devices or []:
        point = np.asarray(device.get("position", []), dtype=float)
        if point.size < 3:
            continue
        ax.scatter(
            point[0],
            point[1],
            point[2],
            marker=str(device.get("marker", "^")),
            s=float(device.get("size", 80.0)),
            c=str(device.get("color", "#2563eb")),
            edgecolors="white",
            linewidths=0.7,
            label=str(device.get("label", "")) or None,
        )
    bounds = scene_payload["bounds"]
    ax.set_xlim(bounds["x"][0], bounds["x"][1])
    ax.set_ylim(bounds["y"][0], bounds["y"][1])
    ax.set_zlim(bounds["z"][0], bounds["z"][1])
    _set_3d_axes(ax, bounds, title)
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        unique: dict[str, Any] = {}
        for handle, label in zip(handles, labels):
            if label and label not in unique:
                unique[label] = handle
        ax.legend(unique.values(), unique.keys(), loc="upper left", fontsize=8, frameon=True)
    fig.tight_layout()
    return _fig_to_data_uri(fig)


def _coverage_viewer_payload(
    params: dict[str, Any],
    values_db: np.ndarray,
    mask: np.ndarray,
    *,
    label: str,
    threshold_db: float | None,
    max_points: int = 5000,
    value_range: tuple[float, float] | list[float] | None = None,
) -> dict[str, Any]:
    xx, yy = _grid_xy(params)
    values = np.asarray(values_db, dtype=float)
    valid = np.asarray(mask, dtype=bool) & np.isfinite(values)
    sampled_values = values[valid]
    if value_range is not None and len(value_range) >= 2:
        value_min = float(value_range[0])
        value_max = float(value_range[1])
        if not math.isfinite(value_min) or not math.isfinite(value_max) or value_max <= value_min:
            value_min, value_max = 0.0, 1.0
    elif sampled_values.size:
        value_min = float(np.percentile(sampled_values, 3))
        value_max = float(np.percentile(sampled_values, 97))
        if value_max - value_min < 1e-6:
            value_min -= 1.0
            value_max += 1.0
    else:
        value_min, value_max = 0.0, 1.0
    normalized = np.clip((values - value_min) / max(value_max - value_min, EPS), 0.0, 1.0)
    rgba = np.asarray(matplotlib.colormaps["turbo"](normalized, bytes=True), dtype=np.uint8)
    rgba[..., 3] = np.where(valid, 232, 0).astype(np.uint8)
    return {
        "points": [],
        **_rgba_viewer_texture(params, rgba),
        "label": label,
        "threshold_db": float(threshold_db) if threshold_db is not None else None,
        "value_range": [value_min, value_max],
        "cell_size": [float(params["cell_size_x"]), float(params["cell_size_y"])],
    }


def _mask_viewer_payload(
    params: dict[str, Any],
    mask: np.ndarray,
    *,
    color: tuple[int, int, int] = (47, 179, 111),
    alpha: int = 82,
) -> dict[str, Any]:
    valid = np.asarray(mask, dtype=bool)
    rgba = np.zeros((*valid.shape, 4), dtype=np.uint8)
    rgba[..., :3] = np.asarray(color, dtype=np.uint8)
    rgba[..., 3] = np.where(valid, int(min(max(alpha, 0), 255)), 0).astype(np.uint8)
    return _rgba_viewer_texture(params, rgba)


def _rgba_viewer_texture(params: dict[str, Any], rgba: np.ndarray) -> dict[str, Any]:
    image_buffer = io.BytesIO()
    plt.imsave(image_buffer, np.flipud(np.asarray(rgba, dtype=np.uint8)), format="png")
    return {
        "texture_data_uri": "data:image/png;base64," + base64.b64encode(image_buffer.getvalue()).decode("ascii"),
        "texture_size": [int(rgba.shape[1]), int(rgba.shape[0])],
        "extent": [float(value) for value in _map_extent(params)],
        "altitude_m": float(params["center_z"]),
    }


def _plot_received_power_on_structure(
    rx_power_dbm: np.ndarray,
    dead_zone_mask: np.ndarray,
    params: dict[str, Any],
    scene_payload: dict[str, Any],
    mode: str,
) -> str:
    fig, ax = plt.subplots(figsize=(9.0, 6.4), dpi=150)
    extent = _map_extent(params)
    display_params = _structure_params(scene_payload, params["center_z"])
    display_extent = _map_extent(display_params)
    _draw_structure_base(ax, display_params, scene_payload, params["center_z"])

    vmin, vmax = _rx_power_display_range(rx_power_dbm, dead_zone_mask, params)
    image = ax.imshow(
        rx_power_dbm,
        extent=extent,
        origin="lower",
        cmap="turbo",
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
        aspect="auto",
        alpha=0.58,
        zorder=4,
    )
    dead_overlay = np.zeros((*dead_zone_mask.shape, 4), dtype=float)
    dead_overlay[..., 0] = 0.10
    dead_overlay[..., 1] = 0.12
    dead_overlay[..., 2] = 0.16
    dead_overlay[..., 3] = np.where(dead_zone_mask, DEAD_ZONE_ALPHA, 0.0)
    ax.imshow(dead_overlay, extent=extent, origin="lower", interpolation="nearest", aspect="auto", zorder=5.5)

    _draw_devices(ax, params)
    ax.set_title(f"{scene_payload['label']} received power map ({mode})", fontsize=12, pad=10)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(color="#ffffff", alpha=0.24, linewidth=0.7)
    ax.legend(loc="upper right", frameon=True, facecolor="#111827", edgecolor="#374151", labelcolor="#ffffff")
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Received power [dBm]")
    fig.tight_layout()
    return _fig_to_data_uri(fig)


def _plot_blindspot_map(
    values_db: np.ndarray,
    rx_power_dbm: np.ndarray,
    blind_mask: np.ndarray,
    dead_zone_mask: np.ndarray,
    params: dict[str, Any],
    scene_payload: dict[str, Any],
    mode: str,
    threshold_dbm: float,
) -> str:
    fig, ax = plt.subplots(figsize=(9.0, 6.4), dpi=150)
    extent = _map_extent(params)
    display_params = _structure_params(scene_payload, params["center_z"])
    display_extent = _map_extent(display_params)
    _draw_structure_base(ax, display_params, scene_payload, params["center_z"])

    vmin, vmax = _rx_power_display_range(rx_power_dbm, dead_zone_mask, params)
    image = ax.imshow(
        rx_power_dbm,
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

    overlay = np.zeros((*blind_mask.shape, 4), dtype=float)
    overlay[..., 0] = 0.73
    overlay[..., 1] = 0.11
    overlay[..., 2] = 0.10
    overlay[..., 3] = np.where(blind_mask, 0.44, 0.0)
    ax.imshow(overlay, extent=extent, origin="lower", interpolation="nearest", aspect="equal", zorder=5)
    if np.any(blind_mask):
        ax.add_patch(
            plt.Rectangle(
                (extent[0], extent[2]),
                0.0,
                0.0,
                facecolor="#b91c1c",
                alpha=0.44,
                edgecolor="none",
                label="Blind spots",
                zorder=5,
            )
        )

    _draw_dead_zone_overlay(ax, dead_zone_mask, extent, label="Exclude blocked region", zorder=5.5)

    valid_power = np.ma.array(rx_power_dbm, mask=dead_zone_mask | ~np.isfinite(rx_power_dbm))
    finite_power = valid_power.compressed()
    if finite_power.size and float(np.min(finite_power)) <= threshold_dbm <= float(np.max(finite_power)):
        x = np.linspace(extent[0], extent[1], rx_power_dbm.shape[1])
        y = np.linspace(extent[2], extent[3], rx_power_dbm.shape[0])
        ax.contour(x, y, valid_power, levels=[threshold_dbm], colors=["#7f1d1d"], linewidths=1.3, zorder=6)

    _draw_devices(ax, params)
    ax.set_title(f"Blind spots under {threshold_dbm:.1f} dBm", fontsize=12, pad=10)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_xlim(display_extent[0], display_extent[1])
    ax.set_ylim(display_extent[2], display_extent[3])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#ffffff", alpha=0.24, linewidth=0.7)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        framealpha=1.0,
    )
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Received power [dBm]")
    if vmin is not None and vmax is not None and vmin <= threshold_dbm <= vmax:
        cbar.ax.axhline(threshold_dbm, color="white", linewidth=1.4)
    fig.tight_layout()
    return _fig_to_data_uri(fig)


def _plot_irs_map(
    baseline_rx_power_dbm: np.ndarray,
    combined_rx_power_dbm: np.ndarray,
    blind_mask: np.ndarray,
    dead_zone_mask: np.ndarray,
    irs: list[dict[str, Any]] | None,
    params: dict[str, Any],
    scene_payload: dict[str, Any],
    mode: str,
    threshold_dbm: float,
) -> str:
    fig, ax = plt.subplots(figsize=(9.0, 6.4), dpi=150)
    extent = _map_extent(params)
    _draw_structure_base(ax, params, scene_payload, params["center_z"])

    vmin, vmax = _rx_power_display_range(baseline_rx_power_dbm, dead_zone_mask, params)
    image = ax.imshow(
        combined_rx_power_dbm,
        extent=extent,
        origin="lower",
        cmap="turbo",
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
        aspect="auto",
        alpha=0.58,
        zorder=4,
    )

    blind_overlay = np.zeros((*blind_mask.shape, 4), dtype=float)
    blind_overlay[..., 0] = 0.73
    blind_overlay[..., 1] = 0.11
    blind_overlay[..., 2] = 0.10
    blind_overlay[..., 3] = np.where(blind_mask, 0.54, 0.0)
    ax.imshow(blind_overlay, extent=extent, origin="lower", interpolation="nearest", aspect="auto", zorder=5)

    dead_overlay = np.zeros((*dead_zone_mask.shape, 4), dtype=float)
    dead_overlay[..., 0] = 0.10
    dead_overlay[..., 1] = 0.12
    dead_overlay[..., 2] = 0.16
    dead_overlay[..., 3] = np.where(dead_zone_mask, DEAD_ZONE_ALPHA, 0.0)
    ax.imshow(dead_overlay, extent=extent, origin="lower", interpolation="nearest", aspect="auto", zorder=5.5)

    _draw_devices(ax, params)
    if irs:
        for index, item in enumerate(irs, start=1):
            ax.scatter(item["x"], item["y"], marker="*", s=230, c="#f59e0b", edgecolors="#78350f", linewidths=1.0, zorder=9)
            ax.text(item["x"], item["y"], f" IRS{index}", color="#78350f", fontsize=8, fontweight="bold", zorder=10)
            ax.scatter(item["focus_x"], item["focus_y"], marker="o", s=52, c="none", edgecolors="#f59e0b", linewidths=1.4, zorder=9)
            ax.plot([item["x"], item["focus_x"]], [item["y"], item["focus_y"]], color="#f59e0b", linewidth=1.0, alpha=0.7, zorder=8)
            arrow_len = max(min(params["size_x"], params["size_y"]) * 0.055, 0.35)
            ax.arrow(
                item["x"],
                item["y"],
                item.get("normal_x", 0.0) * arrow_len,
                item.get("normal_y", 0.0) * arrow_len,
                width=0.015 * arrow_len,
                head_width=0.16 * arrow_len,
                head_length=0.22 * arrow_len,
                color="#7c3aed",
                alpha=0.9,
                length_includes_head=True,
                zorder=9,
            )

    ax.set_title(f"{scene_payload['label']} IRS-enhanced coverage ({mode})", fontsize=12, pad=10)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(color="#ffffff", alpha=0.24, linewidth=0.7)
    ax.legend(loc="upper right", frameon=True, facecolor="#111827", edgecolor="#374151", labelcolor="#ffffff")
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Received power [dBm]")
    fig.tight_layout()
    return _fig_to_data_uri(fig)


def _draw_structure_base(
    ax: Any,
    params: dict[str, Any],
    scene_payload: dict[str, Any],
    plane_height: float,
) -> None:
    extent = _map_extent(params)
    ax.set_facecolor("#eef2f7")
    ax.add_patch(
        plt.Rectangle(
            (extent[0], extent[2]),
            extent[1] - extent[0],
            extent[3] - extent[2],
            facecolor="#f8fafc",
            edgecolor="#94a3b8",
            linewidth=1.1,
            zorder=0,
        )
    )

    structure_items, _, _ = _structure_slice_items(scene_payload["id"], plane_height)
    if structure_items:
        for item in structure_items:
            if item["kind"] == "polygon":
                points = np.asarray(item["points"], dtype=float)
                ax.add_patch(
                    plt.Polygon(
                        points,
                        closed=True,
                        facecolor=_structure_face_color(item),
                        edgecolor=_structure_edge_color(item),
                        linewidth=_structure_linewidth(item),
                        alpha=_structure_alpha(item),
                        zorder=3 if item.get("category") != "vehicle" else 4,
                    )
                )
            elif item["kind"] == "segment":
                (x0, y0), (x1, y1) = item["points"]
                if max(x0, x1) < extent[0] or min(x0, x1) > extent[1] or max(y0, y1) < extent[2] or min(y0, y1) > extent[3]:
                    continue
                ax.plot(
                    [x0, x1],
                    [y0, y1],
                    color=_structure_edge_color(item),
                    linewidth=_structure_linewidth(item),
                    solid_capstyle="round",
                    alpha=0.9,
                    zorder=3,
                )
            elif item["kind"] == "bbox":
                x0, x1 = item["x"]
                y0, y1 = item["y"]
                if x1 < extent[0] or x0 > extent[1] or y1 < extent[2] or y0 > extent[3]:
                    continue
                ax.add_patch(
                    plt.Rectangle(
                        (x0, y0),
                        x1 - x0,
                        y1 - y0,
                        facecolor="none" if item.get("outline") else _material_color(item.get("material", "")),
                        edgecolor=_material_color(item.get("material", "")),
                        linewidth=2.0 if item.get("outline") else 0.8,
                        alpha=0.82,
                        zorder=2,
                    )
                )
    else:
        _draw_mock_scene_geometry(ax, params, scene_payload)

    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")


def _draw_devices(ax: Any, params: dict[str, Any]) -> None:
    ax.scatter(params["tx_x"], params["tx_y"], marker="+", s=180, c="#ef4444", linewidths=2.5, zorder=8, label="Tx")


def _map_extent(params: dict[str, Any]) -> list[float]:
    return [
        params["center_x"] - params["size_x"] / 2,
        params["center_x"] + params["size_x"] / 2,
        params["center_y"] - params["size_y"] / 2,
        params["center_y"] + params["size_y"] / 2,
    ]


def _grid_xy(params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    extent = _map_extent(params)
    x = np.linspace(extent[0], extent[1], int(params["cells_x"]))
    y = np.linspace(extent[2], extent[3], int(params["cells_y"]))
    return np.meshgrid(x, y)


def _dead_zone_mask(params: dict[str, Any], scene_payload: dict[str, Any]) -> np.ndarray:
    xx, yy = _grid_xy(params)
    points = np.column_stack([xx.ravel(), yy.ravel()])
    occupancy = _structure_occupancy_masks(points, scene_payload, params["center_z"])
    dead = np.asarray(occupancy["inside_solid"], dtype=bool) | np.asarray(occupancy["outside_enclosure"], dtype=bool)
    if not occupancy["solid_groups"] and not occupancy["enclosure_groups"]:
        bounds = scene_payload["bounds"]
        dead |= (
            (points[:, 0] < bounds["x"][0])
            | (points[:, 0] > bounds["x"][1])
            | (points[:, 1] < bounds["y"][0])
            | (points[:, 1] > bounds["y"][1])
        )

    return dead.reshape(xx.shape)


def _structure_occupancy_masks(points: np.ndarray, scene_payload: dict[str, Any], height: float) -> dict[str, Any]:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] < 2:
        points = np.reshape(points, (-1, 2))
    inside_solid = np.zeros(points.shape[0], dtype=bool)
    enclosure_masks: list[np.ndarray] = []
    solid_groups = 0
    enclosure_groups = 0

    structure_items, _, _ = _structure_slice_items(scene_payload["id"], height)
    footprint_items, _, _ = _structure_footprints(scene_payload["id"], height)
    slice_polygons = _closed_slice_polygon_items(structure_items)
    exact_keys = {
        (str(item.get("label", "")), str(item.get("category", "")))
        for item in slice_polygons
    }
    fallback_footprints = [
        item
        for item in footprint_items
        if (str(item.get("label", "")), str(item.get("category", ""))) not in exact_keys
    ]
    grouped_masks: dict[tuple[str, str, str], list[np.ndarray]] = {}
    grouped_polygons: dict[tuple[str, str, str], list[list[list[float]]]] = {}
    for item in [*slice_polygons, *fallback_footprints]:
        category = str(item.get("category", ""))
        key = (str(item.get("label", "")), str(item.get("component", "")), category)
        for polygon in _structure_item_polygons(item):
            grouped_masks.setdefault(key, []).append(_points_in_polygon(points, polygon))
            grouped_polygons.setdefault(key, []).append(polygon)

    for key, masks in grouped_masks.items():
        category = key[2]
        # Even-odd filling preserves courtyards while still handling disconnected
        # loops from merged meshes.
        combined = np.logical_xor.reduce(masks) if len(masks) > 1 else masks[0]
        if category == "shell":
            if _shell_polygons_enclose_scene(grouped_polygons.get(key, []), scene_payload):
                enclosure_masks.append(combined)
                enclosure_groups += 1
            else:
                inside_solid |= combined
                solid_groups += 1
        elif category in {"structure", "glass", "vehicle", ""}:
            inside_solid |= combined
            solid_groups += 1

    outside_enclosure = ~np.logical_or.reduce(enclosure_masks) if enclosure_masks else np.zeros(points.shape[0], dtype=bool)
    enclosure_relaxed = _should_relax_unreliable_enclosure(
        points, scene_payload, inside_solid, outside_enclosure, solid_groups, enclosure_groups
    )
    if enclosure_relaxed:
        outside_enclosure = np.zeros(points.shape[0], dtype=bool)
    return {
        "inside_solid": inside_solid,
        "outside_enclosure": outside_enclosure,
        "solid_groups": solid_groups,
        "enclosure_groups": enclosure_groups,
        "enclosure_relaxed": enclosure_relaxed,
    }


def _should_relax_unreliable_enclosure(
    points: np.ndarray,
    scene_payload: dict[str, Any],
    inside_solid: np.ndarray,
    outside_enclosure: np.ndarray,
    solid_groups: int,
    enclosure_groups: int,
) -> bool:
    if not enclosure_groups or not solid_groups:
        return False
    if str(scene_payload.get("source", "")).lower() != "imported" and not scene_payload.get("source_filename"):
        return False
    strict_valid = ~(inside_solid | outside_enclosure)
    solid_only_valid = ~inside_solid
    if np.any(strict_valid) or not np.any(solid_only_valid):
        return False
    bounds = scene_payload.get("bounds", {})
    try:
        in_bounds = (
            (points[:, 0] >= float(bounds["x"][0]))
            & (points[:, 0] <= float(bounds["x"][1]))
            & (points[:, 1] >= float(bounds["y"][0]))
            & (points[:, 1] <= float(bounds["y"][1]))
        )
    except (KeyError, TypeError, ValueError):
        return False
    return bool(np.count_nonzero(in_bounds) >= max(1, int(0.5 * len(points))))


def _shell_polygons_enclose_scene(polygons: list[list[list[float]]], scene_payload: dict[str, Any]) -> bool:
    if not polygons:
        return False
    try:
        points = np.asarray([point for polygon in polygons for point in polygon], dtype=float)
    except (TypeError, ValueError):
        return False
    if points.ndim != 2 or points.shape[0] < 3:
        return False
    bounds = scene_payload["bounds"]
    bx0, bx1 = float(bounds["x"][0]), float(bounds["x"][1])
    by0, by1 = float(bounds["y"][0]), float(bounds["y"][1])
    scene_x = max(bx1 - bx0, 1e-9)
    scene_y = max(by1 - by0, 1e-9)
    px0, py0 = np.min(points[:, :2], axis=0)
    px1, py1 = np.max(points[:, :2], axis=0)
    cover_x = float((px1 - px0) / scene_x)
    cover_y = float((py1 - py0) / scene_y)
    tolerance_x = 0.08 * scene_x
    tolerance_y = 0.08 * scene_y
    touches_bounds = (
        px0 <= bx0 + tolerance_x
        and px1 >= bx1 - tolerance_x
        and py0 <= by0 + tolerance_y
        and py1 >= by1 - tolerance_y
    )
    return bool(touches_bounds or (cover_x >= 0.85 and cover_y >= 0.85))


def _closed_slice_polygon_items(items: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for item in items:
        if item.get("kind") != "segment" or len(item.get("points") or []) < 2:
            continue
        key = (
            str(item.get("label", "")),
            str(item.get("component", "")),
            str(item.get("category", "")),
            str(item.get("material", "")),
        )
        groups.setdefault(key, []).append(item)

    polygons: list[dict[str, Any]] = []
    for (label, component, category, material), segments in groups.items():
        for loop in _segments_to_closed_loops(segments):
            polygons.append(
                {
                    "kind": "polygon",
                    "points": loop,
                    "material": material,
                    "category": category,
                    "label": label,
                    "component": component,
                }
            )
    return polygons


def _segments_to_closed_loops(
    items: list[dict[str, Any]],
    tolerance: float = 1e-3,
) -> list[list[list[float]]]:
    coordinates: dict[tuple[int, int], list[tuple[float, float]]] = {}
    edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()

    def node(point: list[float]) -> tuple[int, int]:
        x, y = float(point[0]), float(point[1])
        key = (round(x / tolerance), round(y / tolerance))
        coordinates.setdefault(key, []).append((x, y))
        return key

    for item in items:
        p0, p1 = item["points"][:2]
        start, end = node(p0), node(p1)
        if start == end:
            continue
        edges.add(tuple(sorted((start, end))))
    if not edges:
        return []

    adjacency: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for start, end in edges:
        adjacency.setdefault(start, set()).add(end)
        adjacency.setdefault(end, set()).add(start)
    averaged = {
        key: np.mean(np.asarray(values, dtype=float), axis=0)
        for key, values in coordinates.items()
    }
    unused = set(edges)
    loops: list[list[list[float]]] = []

    while unused:
        first_edge = next(iter(unused))
        unused.remove(first_edge)
        start, current = first_edge
        previous = start
        path = [start, current]
        while current != start and len(path) <= len(edges) + 1:
            candidates = [
                candidate
                for candidate in adjacency.get(current, set())
                if tuple(sorted((current, candidate))) in unused
            ]
            if not candidates:
                break
            incoming = averaged[current] - averaged[previous]

            def continuation_score(candidate: tuple[int, int]) -> float:
                outgoing = averaged[candidate] - averaged[current]
                denominator = float(np.linalg.norm(incoming) * np.linalg.norm(outgoing))
                return float(np.dot(incoming, outgoing) / denominator) if denominator > 1e-12 else -1.0

            following = max(candidates, key=continuation_score)
            unused.remove(tuple(sorted((current, following))))
            previous, current = current, following
            path.append(current)
        if current != start or len(path) < 4:
            continue
        polygon = _simplify_closed_polygon([averaged[key] for key in path[:-1]], tolerance)
        if len(polygon) >= 3 and abs(_polygon_area([(point[0], point[1]) for point in polygon])) > tolerance**2:
            loops.append([[float(point[0]), float(point[1])] for point in polygon])
    return loops


def _simplify_closed_polygon(points: list[np.ndarray], tolerance: float) -> list[np.ndarray]:
    simplified = list(points)
    changed = True
    while changed and len(simplified) > 3:
        changed = False
        for index in range(len(simplified)):
            previous = simplified[index - 1]
            current = simplified[index]
            following = simplified[(index + 1) % len(simplified)]
            first = current - previous
            second = following - current
            scale = max(float(np.linalg.norm(first) + np.linalg.norm(second)), 1.0)
            if abs(float(np.cross(first, second))) <= tolerance * scale:
                simplified.pop(index)
                changed = True
                break
    return simplified


def _structure_item_polygons(item: dict[str, Any]) -> list[list[list[float]]]:
    if item.get("kind") == "polygon" and len(item.get("points") or []) >= 3:
        return [[[float(x), float(y)] for x, y in item["points"]]]
    if item.get("kind") == "bbox" and "x" in item and "y" in item:
        x0, x1 = [float(value) for value in item["x"]]
        y0, y1 = [float(value) for value in item["y"]]
        if x1 <= x0 or y1 <= y0:
            return []
        return [[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]
    return []


def _points_in_polygon(points: np.ndarray, polygon: list[list[float]]) -> np.ndarray:
    if len(polygon) < 3:
        return np.zeros(points.shape[0], dtype=bool)
    path = mpath.Path(np.asarray(polygon, dtype=float))
    return path.contains_points(points, radius=1e-9)


def _deploy_irs(
    baseline_rx_power_dbm: np.ndarray,
    dead_zone_mask: np.ndarray,
    params: dict[str, Any],
    scene_payload: dict[str, Any],
    threshold_dbm: float,
    irs_rows: int,
    irs_cols: int,
    phase_levels: int,
    max_irs: int,
    first_hop_source: str,
) -> dict[str, Any]:
    xx, yy = _grid_xy(params)
    valid_mask = ~dead_zone_mask & np.isfinite(baseline_rx_power_dbm)
    baseline_mw = _dbm_to_mw(baseline_rx_power_dbm)
    baseline_mw[~valid_mask] = 0.0
    baseline_dbm = _mw_to_dbm(baseline_mw)
    wavelength = 3e8 / (params["frequency_ghz"] * 1e9)
    cell_span = min(params["cell_size_x"], params["cell_size_y"])
    min_distance = max(cell_span * 0.5, wavelength / (4 * math.pi))
    min_tx_distance = max(IRS_MIN_TX_DISTANCE_M, 4.0 * cell_span, 10.0 * wavelength)

    blocker_extent = _irs_blocker_extent(params, max(2.0 * cell_span, IRS_MOUNT_DISTANCE_M))
    mount_extent = _padded_map_extent(params, max(2.0 * cell_span, IRS_MOUNT_DISTANCE_M))
    blockers = _irs_blocker_segments(scene_payload, float(params["center_z"]), include_shell=True, extent=blocker_extent)
    mount_segments = _irs_mount_segments(scene_payload, float(params["center_z"]), extent=mount_extent)
    mount_mask = _irs_mountable_mask(xx, yy, mount_segments, max(IRS_MOUNT_DISTANCE_M, 1.75 * cell_span))
    tx_visible_mask = _visible_grid_from_point(float(params["tx_x"]), float(params["tx_y"]), xx, yy, blockers)
    tx_distance = np.sqrt((xx - params["tx_x"]) ** 2 + (yy - params["tx_y"]) ** 2 + (params["center_z"] - params["tx_z"]) ** 2)
    base_candidate_mask = valid_mask & mount_mask & tx_visible_mask & (tx_distance >= min_tx_distance)
    if not np.any(base_candidate_mask):
        base_candidate_mask = valid_mask & tx_visible_mask & (tx_distance >= min_tx_distance)
    search_stats = {
        "irs_blocker_segments": len(blockers),
        "irs_mount_segments": len(mount_segments),
        "irs_candidate_cells": int(np.count_nonzero(base_candidate_mask)),
        "irs_candidate_samples": 0,
        "irs_target_samples": 0,
    }
    threshold_mw = float(_dbm_to_mw(np.asarray(threshold_dbm)))
    efficiency_db = 10.0 * math.log10(max(IRS_REFLECTION_EFFICIENCY, EPS))

    current_mw = baseline_mw.copy()
    deployed: list[dict[str, Any]] = []

    for _ in range(max_irs):
        current_dbm = _mw_to_dbm(current_mw)
        current_dbm[~valid_mask] = np.nan
        blind_mask = (current_dbm < threshold_dbm) & valid_mask
        if not np.any(blind_mask):
            break

        candidate_mask = base_candidate_mask.copy()
        for item in deployed:
            spacing = max(2.0 * IRS_MOUNT_DISTANCE_M, 3.0 * cell_span)
            candidate_mask &= (xx - item["x"]) ** 2 + (yy - item["y"]) ** 2 >= spacing * spacing
        candidate_limit = _irs_candidate_sample_limit(len(blockers))
        target_limit = _irs_target_sample_limit(len(blockers))
        candidate_indices = _sample_indices_by_weight(candidate_mask, baseline_dbm, candidate_limit)
        target_indices = _sample_indices(blind_mask, target_limit)
        search_stats["irs_candidate_samples"] = max(search_stats["irs_candidate_samples"], int(len(candidate_indices)))
        search_stats["irs_target_samples"] = max(search_stats["irs_target_samples"], int(len(target_indices)))
        if not len(candidate_indices) or not len(target_indices):
            break

        best = _select_irs_candidate(
            candidate_indices,
            target_indices,
            xx,
            yy,
            baseline_dbm,
            current_mw,
            blockers,
            params,
            threshold_dbm,
            threshold_mw,
            efficiency_db,
            irs_rows,
            irs_cols,
            phase_levels,
            wavelength,
            min_distance,
            min_tx_distance,
        )
        if best is None:
            break

        full_visible = _visible_grid_from_point(best["x"], best["y"], xx, yy, blockers) & valid_mask
        irs_rx_gain_db, second_hop_source = _irs_second_hop_gain_db(
            scene_payload,
            params,
            [best["x"], best["y"], best["z"]],
            full_visible,
            wavelength,
            min_distance,
        )
        vector_gain_db = _irs_channel_vector_gain_db(
            best["element_positions"],
            best["phase_shifts"],
            [params["tx_x"], params["tx_y"], params["tx_z"]],
            xx,
            yy,
            float(params["center_z"]),
            wavelength,
            min_distance,
        )
        full_gain_db = best["tx_irs_gain_db"] + irs_rx_gain_db + vector_gain_db + efficiency_db
        full_gain_db = np.where(full_visible, full_gain_db, IRS_BLOCKED_GAIN_DB)

        proposal_mw = current_mw.copy()
        proposal_mw[valid_mask] += _dbm_to_mw((params["tx_power_dbm"] + full_gain_db)[valid_mask])
        proposal_dbm = _mw_to_dbm(proposal_mw)
        proposal_dbm[~valid_mask] = np.nan

        before_blind = (current_dbm < threshold_dbm) & valid_mask
        after_blind = (proposal_dbm < threshold_dbm) & valid_mask
        newly_covered_cells = int(np.count_nonzero(before_blind & ~after_blind))
        if newly_covered_cells <= 0:
            break

        phases = np.mod(best["phase_shifts"], 2 * np.pi)
        visible_valid = valid_mask & full_visible
        normal_x, normal_y, tangent_x, tangent_y = _irs_orientation_vectors(
            float(params["tx_x"]),
            float(params["tx_y"]),
            best["x"],
            best["y"],
            best["focus_x"],
            best["focus_y"],
        )
        deployed.append(
            {
                "x": best["x"],
                "y": best["y"],
                "z": best["z"],
                "focus_x": best["focus_x"],
                "focus_y": best["focus_y"],
                "normal_x": normal_x,
                "normal_y": normal_y,
                "tangent_x": tangent_x,
                "tangent_y": tangent_y,
                "rows": irs_rows,
                "cols": irs_cols,
                "elements": irs_rows * irs_cols,
                "phase_levels": phase_levels,
                "unique_phase_states": int(len(np.unique(np.round(phases, 6)))),
                "newly_covered_cells": newly_covered_cells,
                "tx_irs_gain_db": best["tx_irs_gain_db"],
                "visible_target_samples": best["visible_target_samples"],
                "visible_cells": int(np.count_nonzero(visible_valid)),
                "first_hop_source": first_hop_source,
                "second_hop_source": second_hop_source,
                "cascade_model": "h2^T Phi h1",
                "mean_irs_gain_db": float(np.mean(full_gain_db[visible_valid])) if np.any(visible_valid) else None,
                "max_irs_gain_db": float(np.max(full_gain_db[visible_valid])) if np.any(visible_valid) else None,
            }
        )
        current_mw = proposal_mw

    combined_dbm = _mw_to_dbm(current_mw)
    combined_dbm[~valid_mask] = np.nan
    return {"combined_rx_power_dbm": combined_dbm, "irs": deployed or None, "search": search_stats}


def _select_irs_candidate(
    candidate_indices: np.ndarray,
    target_indices: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    baseline_dbm: np.ndarray,
    current_mw: np.ndarray,
    blockers: list[tuple[float, float, float, float]],
    params: dict[str, Any],
    threshold_dbm: float,
    threshold_mw: float,
    efficiency_db: float,
    irs_rows: int,
    irs_cols: int,
    phase_levels: int,
    wavelength: float,
    min_distance: float,
    min_tx_distance: float,
) -> dict[str, Any] | None:
    target_x = xx[target_indices[:, 0], target_indices[:, 1]]
    target_y = yy[target_indices[:, 0], target_indices[:, 1]]
    target_current_mw = current_mw[target_indices[:, 0], target_indices[:, 1]]
    target_current_dbm = _mw_to_dbm(target_current_mw)

    best: dict[str, Any] | None = None
    for row, col in candidate_indices:
        irs_x = float(xx[row, col])
        irs_y = float(yy[row, col])
        if math.hypot(irs_x - params["tx_x"], irs_y - params["tx_y"]) < min_tx_distance:
            continue

        target_visible = _visible_points_from_point(irs_x, irs_y, target_x, target_y, blockers)
        if not np.any(target_visible):
            continue
        focus_x, focus_y = _blind_focus_point(target_x, target_y, target_current_dbm, target_visible, threshold_dbm)
        element_positions = _irs_element_positions(
            irs_x,
            irs_y,
            float(params["center_z"]),
            float(params["tx_x"]),
            float(params["tx_y"]),
            focus_x,
            focus_y,
            irs_rows,
            irs_cols,
            wavelength,
        )
        phase_shifts = _irs_quantized_phase_shifts(
            element_positions,
            [params["tx_x"], params["tx_y"], params["tx_z"]],
            [focus_x, focus_y, params["center_z"]],
            wavelength,
            phase_levels,
        )
        tx_irs_gain_db = float(baseline_dbm[row, col] - params["tx_power_dbm"])
        irs_rx_gain_db = _free_space_path_gain_db(
            irs_x,
            irs_y,
            target_x,
            target_y,
            float(params["center_z"]),
            float(params["center_z"]),
            wavelength,
            min_distance,
        )
        vector_gain_db = _irs_channel_vector_gain_db(
            element_positions,
            phase_shifts,
            [params["tx_x"], params["tx_y"], params["tx_z"]],
            target_x,
            target_y,
            float(params["center_z"]),
            wavelength,
            min_distance,
        )
        irs_gain_db = tx_irs_gain_db + irs_rx_gain_db + vector_gain_db + efficiency_db
        irs_gain_db = np.where(target_visible, irs_gain_db, IRS_BLOCKED_GAIN_DB)
        combined_sample_mw = target_current_mw + _dbm_to_mw(params["tx_power_dbm"] + irs_gain_db)
        newly_covered = int(np.count_nonzero(combined_sample_mw >= threshold_mw))
        mean_gain = float(np.mean(irs_gain_db[target_visible])) if np.any(target_visible) else -math.inf
        if best is None or newly_covered > best["score"] or (newly_covered == best["score"] and mean_gain > best["mean_gain"]):
            best = {
                "row": int(row),
                "col": int(col),
                "x": irs_x,
                "y": irs_y,
                "z": float(params["center_z"]),
                "focus_x": float(focus_x),
                "focus_y": float(focus_y),
                "score": newly_covered,
                "mean_gain": mean_gain,
                "tx_irs_gain_db": tx_irs_gain_db,
                "visible_target_samples": int(np.count_nonzero(target_visible)),
                "element_positions": element_positions,
                "phase_shifts": phase_shifts,
            }
    return best if best and best["score"] > 0 else None


def _sample_indices(mask: np.ndarray, max_points: int) -> np.ndarray:
    indices = np.argwhere(mask)
    if len(indices) <= max_points:
        return indices
    step = int(math.ceil(len(indices) / max_points))
    return indices[::step][:max_points]


def _sample_indices_by_weight(mask: np.ndarray, weights: np.ndarray, max_points: int) -> np.ndarray:
    indices = np.argwhere(mask)
    if len(indices) <= max_points:
        return indices
    values = weights[indices[:, 0], indices[:, 1]]
    values = np.where(np.isfinite(values), values, -math.inf)
    order = np.argsort(values)[::-1]
    return indices[order[:max_points]]


def _irs_candidate_sample_limit(blocker_count: int) -> int:
    if blocker_count > 350:
        return min(IRS_CANDIDATE_LIMIT, 120)
    if blocker_count > 150:
        return min(IRS_CANDIDATE_LIMIT, 220)
    return IRS_CANDIDATE_LIMIT


def _irs_target_sample_limit(blocker_count: int) -> int:
    if blocker_count > 350:
        return min(IRS_TARGET_LIMIT, 600)
    if blocker_count > 150:
        return min(IRS_TARGET_LIMIT, 1000)
    if blocker_count > 60:
        return min(IRS_TARGET_LIMIT, 1600)
    return IRS_TARGET_LIMIT


def _padded_map_extent(params: dict[str, Any], padding: float) -> list[float]:
    x0, x1, y0, y1 = _map_extent(params)
    return [x0 - padding, x1 + padding, y0 - padding, y1 + padding]


def _irs_blocker_extent(params: dict[str, Any], padding: float) -> list[float]:
    x0, x1, y0, y1 = _padded_map_extent(params, padding)
    return [
        min(x0, float(params["tx_x"]) - padding),
        max(x1, float(params["tx_x"]) + padding),
        min(y0, float(params["tx_y"]) - padding),
        max(y1, float(params["tx_y"]) + padding),
    ]


def _segment_overlaps_extent(
    segment: tuple[float, float, float, float],
    extent: list[float] | None,
) -> bool:
    if extent is None:
        return True
    x0, y0, x1, y1 = segment
    return not (
        max(x0, x1) < extent[0]
        or min(x0, x1) > extent[1]
        or max(y0, y1) < extent[2]
        or min(y0, y1) > extent[3]
    )


def _irs_blocker_segments(
    scene_payload: dict[str, Any],
    plane_height: float,
    *,
    include_shell: bool,
    extent: list[float] | None = None,
) -> list[tuple[float, float, float, float]]:
    segments: list[tuple[float, float, float, float]] = []
    blocking_categories = {"structure", "glass", "vehicle"}
    if include_shell:
        blocking_categories.add("shell")

    structure_items, _, _ = _structure_slice_items(scene_payload["id"], plane_height)
    for item in structure_items:
        category = str(item.get("category", ""))
        if category not in blocking_categories:
            continue
        points = item.get("points") or []
        if item.get("kind") == "segment" and len(points) >= 2:
            (x0, y0), (x1, y1) = points[:2]
            segment = (float(x0), float(y0), float(x1), float(y1))
            if _segment_overlaps_extent(segment, extent):
                segments.append(segment)
        elif item.get("kind") == "polygon" and len(points) >= 3:
            for index, (x0, y0) in enumerate(points):
                x1, y1 = points[(index + 1) % len(points)]
                segment = (float(x0), float(y0), float(x1), float(y1))
                if _segment_overlaps_extent(segment, extent):
                    segments.append(segment)
    return segments


def _irs_mount_segments(
    scene_payload: dict[str, Any],
    plane_height: float,
    extent: list[float] | None = None,
) -> list[tuple[float, float, float, float]]:
    segments: list[tuple[float, float, float, float]] = []
    mount_categories = {"shell", "structure", "glass"}
    structure_items, _, _ = _structure_slice_items(scene_payload["id"], plane_height)
    for item in structure_items:
        category = str(item.get("category", ""))
        if category not in mount_categories:
            continue
        points = item.get("points") or []
        if item.get("kind") == "segment" and len(points) >= 2:
            (x0, y0), (x1, y1) = points[:2]
            segment = (float(x0), float(y0), float(x1), float(y1))
            if _segment_overlaps_extent(segment, extent):
                segments.append(segment)
        elif item.get("kind") == "polygon" and len(points) >= 3:
            for index, (x0, y0) in enumerate(points):
                x1, y1 = points[(index + 1) % len(points)]
                segment = (float(x0), float(y0), float(x1), float(y1))
                if _segment_overlaps_extent(segment, extent):
                    segments.append(segment)
    return segments


def _irs_mountable_mask(
    xx: np.ndarray,
    yy: np.ndarray,
    segments: list[tuple[float, float, float, float]],
    max_distance: float,
) -> np.ndarray:
    if not segments:
        return np.ones_like(xx, dtype=bool)
    min_dist2 = np.full(xx.shape, np.inf, dtype=float)
    for x0, y0, x1, y1 in segments:
        vx = x1 - x0
        vy = y1 - y0
        denom = vx * vx + vy * vy
        if denom <= 1e-12:
            dist2 = (xx - x0) ** 2 + (yy - y0) ** 2
        else:
            t = ((xx - x0) * vx + (yy - y0) * vy) / denom
            t = np.clip(t, 0.0, 1.0)
            px = x0 + t * vx
            py = y0 + t * vy
            dist2 = (xx - px) ** 2 + (yy - py) ** 2
        min_dist2 = np.minimum(min_dist2, dist2)
    return min_dist2 <= max_distance * max_distance


def _visible_grid_from_point(
    origin_x: float,
    origin_y: float,
    xx: np.ndarray,
    yy: np.ndarray,
    blockers: list[tuple[float, float, float, float]],
) -> np.ndarray:
    return _visible_points_from_point(origin_x, origin_y, xx.ravel(), yy.ravel(), blockers).reshape(xx.shape)


def _visible_points_from_point(
    origin_x: float,
    origin_y: float,
    target_x: np.ndarray,
    target_y: np.ndarray,
    blockers: list[tuple[float, float, float, float]],
) -> np.ndarray:
    tx = np.asarray(target_x, dtype=float).reshape(-1)
    ty = np.asarray(target_y, dtype=float).reshape(-1)
    visible = np.ones(tx.shape, dtype=bool)
    rx = tx - origin_x
    ry = ty - origin_y
    target_dist2 = rx * rx + ry * ry
    visible &= target_dist2 > 1e-12

    for x0, y0, x1, y1 in blockers:
        sx = x1 - x0
        sy = y1 - y0
        qpx = x0 - origin_x
        qpy = y0 - origin_y
        denom = _cross2(rx, ry, sx, sy)
        parallel = np.abs(denom) <= 1e-10

        t = np.full(tx.shape, np.inf, dtype=float)
        u = np.full(tx.shape, np.inf, dtype=float)
        non_parallel = ~parallel
        if np.any(non_parallel):
            t[non_parallel] = _cross2(qpx, qpy, sx, sy) / denom[non_parallel]
            u[non_parallel] = _cross2(qpx, qpy, rx[non_parallel], ry[non_parallel]) / denom[non_parallel]
        intersects = non_parallel & (t > 1e-5) & (t < 1.0 - 1e-5) & (u >= -1e-5) & (u <= 1.0 + 1e-5)

        if np.any(parallel):
            collinear = parallel & (np.abs(_cross2(qpx, qpy, rx, ry)) <= 1e-8)
            if np.any(collinear):
                seg0 = ((x0 - origin_x) * rx + (y0 - origin_y) * ry) / np.maximum(target_dist2, EPS)
                seg1 = ((x1 - origin_x) * rx + (y1 - origin_y) * ry) / np.maximum(target_dist2, EPS)
                lo = np.minimum(seg0, seg1)
                hi = np.maximum(seg0, seg1)
                overlaps = collinear & (hi > 1e-5) & (lo < 1.0 - 1e-5)
                intersects |= overlaps

        visible &= ~intersects
        if not np.any(visible):
            break
    return visible.reshape(np.shape(target_x))


def _cross2(ax: np.ndarray | float, ay: np.ndarray | float, bx: np.ndarray | float, by: np.ndarray | float) -> np.ndarray:
    return np.asarray(ax) * np.asarray(by) - np.asarray(ay) * np.asarray(bx)


def _irs_second_hop_gain_db(
    scene_payload: dict[str, Any],
    params: dict[str, Any],
    irs_position: list[float],
    visible_mask: np.ndarray,
    wavelength: float,
    min_distance: float,
) -> tuple[np.ndarray, str]:
    xx, yy = _grid_xy(params)
    geometric = _free_space_path_gain_db(
        float(irs_position[0]),
        float(irs_position[1]),
        xx,
        yy,
        float(irs_position[2]),
        float(params["center_z"]),
        wavelength,
        min_distance,
    )
    geometric = np.where(visible_mask, geometric, IRS_BLOCKED_GAIN_DB)
    if not sionna_available():
        return geometric, "geometric-los"

    try:
        traced = _solve_irs_second_hop_with_sionna(scene_payload["id"], params, irs_position, wavelength)
    except Exception:
        return geometric, "geometric-los-fallback"

    traced = np.where(visible_mask, traced, IRS_BLOCKED_GAIN_DB)
    visible_count = int(np.count_nonzero(visible_mask))
    usable_count = int(np.count_nonzero((traced > -250.0) & visible_mask))
    if visible_count and usable_count / visible_count >= 0.15:
        return traced, "sionna-rt"
    return geometric, "geometric-los-fallback"


def _solve_irs_second_hop_with_sionna(
    scene_id: str,
    params: dict[str, Any],
    irs_position: list[float],
    wavelength: float,
) -> np.ndarray:
    scene = _load_sionna_scene(scene_id)
    scene.frequency = params["frequency_ghz"] * 1e9
    scene.tx_array = PlanarArray(
        num_rows=1,
        num_cols=1,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="iso",
        polarization="V",
    )
    scene.rx_array = PlanarArray(
        num_rows=1,
        num_cols=1,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="iso",
        polarization="V",
    )
    probe_z = float(irs_position[2]) + max(0.05, wavelength / 2.0)
    tx = Transmitter(
        name="irs_second_hop",
        position=[float(irs_position[0]), float(irs_position[1]), probe_z],
        orientation=[0.0, 0.0, 0.0],
        power_dbm=params["tx_power_dbm"],
    )
    scene.add(tx)
    tx.look_at([params["center_x"], params["center_y"], params["center_z"]])

    solver = RadioMapSolver()
    samples = max(IRS_SECOND_HOP_SAMPLE_MIN, min(int(params["samples_per_tx"]), IRS_SECOND_HOP_SAMPLE_LIMIT))
    with _mitsuba_rectangle_null_bsdf_patch():
        rm = solver(
            scene=scene,
            center=[params["center_x"], params["center_y"], params["center_z"]],
            orientation=[0.0, 0.0, 0.0],
            size=[params["size_x"], params["size_y"]],
            cell_size=[params["cell_size_x"], params["cell_size_y"]],
            samples_per_tx=samples,
            max_depth=max(0, min(int(params["max_depth"]), 4)),
            los=True,
            specular_reflection=params["specular_reflection"],
            diffuse_reflection=params["diffuse_reflection"],
            refraction=False,
            diffraction=params["diffraction"],
            seed=params["seed"] + 7919,
        )
    values = rm.path_gain.numpy()
    values = np.max(values, axis=0) if values.ndim == 3 else values
    return 10.0 * np.log10(np.maximum(values, EPS))


def _blind_focus_point(
    xx: np.ndarray,
    yy: np.ndarray,
    baseline_dbm: np.ndarray,
    blind_mask: np.ndarray,
    threshold_dbm: float,
) -> tuple[float, float]:
    weights = np.maximum(threshold_dbm - baseline_dbm[blind_mask], 0.0)
    if not weights.size or float(np.sum(weights)) <= 0:
        return float(np.mean(xx[blind_mask])), float(np.mean(yy[blind_mask]))
    return (
        float(np.average(xx[blind_mask], weights=weights)),
        float(np.average(yy[blind_mask], weights=weights)),
    )


def _irs_element_positions(
    irs_x: float,
    irs_y: float,
    irs_z: float,
    tx_x: float,
    tx_y: float,
    focus_x: float,
    focus_y: float,
    rows: int,
    cols: int,
    wavelength: float,
    normal_xy: list[float] | tuple[float, float] | np.ndarray | None = None,
) -> np.ndarray:
    if normal_xy is None:
        _, _, tangent_x, tangent_y = _irs_orientation_vectors(tx_x, tx_y, irs_x, irs_y, focus_x, focus_y)
    else:
        normal = np.asarray(normal_xy, dtype=float).reshape(-1)[:2]
        norm = float(np.linalg.norm(normal))
        if norm <= 1e-9:
            _, _, tangent_x, tangent_y = _irs_orientation_vectors(tx_x, tx_y, irs_x, irs_y, focus_x, focus_y)
        else:
            normal /= norm
            tangent_x, tangent_y = -float(normal[1]), float(normal[0])
    tangent = np.asarray([tangent_x, tangent_y], dtype=float)
    spacing = wavelength / 2.0
    row_offsets = (np.arange(rows, dtype=float) - (rows - 1) / 2.0) * spacing
    col_offsets = (np.arange(cols, dtype=float) - (cols - 1) / 2.0) * spacing
    elements: list[list[float]] = []
    for rz in row_offsets:
        for cx in col_offsets:
            xy = np.asarray([irs_x, irs_y], dtype=float) + tangent * cx
            elements.append([float(xy[0]), float(xy[1]), float(irs_z + rz)])
    return np.asarray(elements, dtype=float)


def _irs_orientation_vectors(
    tx_x: float,
    tx_y: float,
    irs_x: float,
    irs_y: float,
    focus_x: float,
    focus_y: float,
) -> tuple[float, float, float, float]:
    to_tx = _unit2(tx_x - irs_x, tx_y - irs_y)
    to_focus = _unit2(focus_x - irs_x, focus_y - irs_y)
    normal = np.asarray([to_tx[0] + to_focus[0], to_tx[1] + to_focus[1]], dtype=float)
    norm = float(np.linalg.norm(normal))
    if norm <= 1e-9:
        normal = np.asarray([to_focus[0], to_focus[1]], dtype=float)
        norm = float(np.linalg.norm(normal))
    if norm <= 1e-9:
        normal = np.asarray([1.0, 0.0], dtype=float)
        norm = 1.0
    normal = normal / norm
    tangent = np.asarray([-normal[1], normal[0]], dtype=float)
    return float(normal[0]), float(normal[1]), float(tangent[0]), float(tangent[1])


def _unit2(x: float, y: float) -> tuple[float, float]:
    norm = math.hypot(x, y)
    if norm <= 1e-9:
        return 0.0, 0.0
    return float(x / norm), float(y / norm)


def _irs_quantized_phase_shifts(
    element_positions: np.ndarray,
    tx: list[float],
    focus: list[float],
    wavelength: float,
    phase_levels: int,
) -> np.ndarray:
    tx_point = np.asarray(tx, dtype=float)
    focus_point = np.asarray(focus, dtype=float)
    d_tx = np.linalg.norm(element_positions - tx_point[None, :], axis=1)
    d_focus = np.linalg.norm(element_positions - focus_point[None, :], axis=1)
    k = 2.0 * np.pi / wavelength
    desired = np.mod(-k * (d_tx + d_focus), 2.0 * np.pi)
    step = 2.0 * np.pi / phase_levels
    return np.mod(np.round(desired / step) * step, 2.0 * np.pi)


def _irs_continuous_phase_shifts(
    element_positions: np.ndarray,
    tx: list[float],
    focus: list[float],
    wavelength: float,
) -> np.ndarray:
    tx_point = np.asarray(tx, dtype=float)
    focus_point = np.asarray(focus, dtype=float)
    d_tx = np.linalg.norm(element_positions - tx_point[None, :], axis=1)
    d_focus = np.linalg.norm(element_positions - focus_point[None, :], axis=1)
    k = 2.0 * np.pi / wavelength
    return np.mod(-k * (d_tx + d_focus), 2.0 * np.pi)


def _irs_channel_vector_gain_db(
    element_positions: np.ndarray,
    phase_shifts: np.ndarray,
    tx: list[float],
    target_x: np.ndarray,
    target_y: np.ndarray,
    target_z: float,
    wavelength: float,
    min_distance: float,
) -> np.ndarray:
    """Return |h2^T Phi h1|^2 normalized by center-link gains."""
    original_shape = np.shape(target_x)
    flat_x = np.asarray(target_x, dtype=float).reshape(-1)
    flat_y = np.asarray(target_y, dtype=float).reshape(-1)
    out = np.empty(flat_x.shape, dtype=float)
    tx_point = np.asarray(tx, dtype=float)
    d_tx = np.linalg.norm(element_positions - tx_point[None, :], axis=1)
    d_tx = np.maximum(d_tx, min_distance)
    ex = element_positions[:, 0][:, None]
    ey = element_positions[:, 1][:, None]
    ez = element_positions[:, 2][:, None]
    k = 2.0 * np.pi / wavelength
    batch_size = max(1, min(IRS_PATH_GAIN_TARGET_BATCH, max(1024, int(8_000_000 / max(len(element_positions), 1)))))
    for start in range(0, flat_x.size, batch_size):
        stop = min(start + batch_size, flat_x.size)
        bx = flat_x[start:stop]
        by = flat_y[start:stop]
        d_rx = np.sqrt((ex - bx[None, :]) ** 2 + (ey - by[None, :]) ** 2 + (ez - target_z) ** 2)
        d_rx = np.maximum(d_rx, min_distance)
        phase = k * (d_tx[:, None] + d_rx) + phase_shifts[:, None]
        array_factor = np.maximum(np.abs(np.sum(np.exp(1j * phase), axis=0)) ** 2, EPS)
        out[start:stop] = 10.0 * np.log10(array_factor)
    return out.reshape(original_shape)


def _irs_path_gain_db(
    element_positions: np.ndarray,
    phase_shifts: np.ndarray,
    tx: list[float],
    target_x: np.ndarray,
    target_y: np.ndarray,
    target_z: float,
    wavelength: float,
    min_distance: float,
) -> np.ndarray:
    original_shape = np.shape(target_x)
    flat_x = np.asarray(target_x, dtype=float).reshape(-1)
    flat_y = np.asarray(target_y, dtype=float).reshape(-1)
    out = np.empty(flat_x.shape, dtype=float)
    tx_point = np.asarray(tx, dtype=float)
    d_tx = np.linalg.norm(element_positions - tx_point[None, :], axis=1)
    d_tx = np.maximum(d_tx, min_distance)
    ex = element_positions[:, 0][:, None]
    ey = element_positions[:, 1][:, None]
    ez = element_positions[:, 2][:, None]
    k = 2.0 * np.pi / wavelength
    batch_size = max(1, min(IRS_PATH_GAIN_TARGET_BATCH, max(1024, int(8_000_000 / max(len(element_positions), 1)))))
    for start in range(0, flat_x.size, batch_size):
        stop = min(start + batch_size, flat_x.size)
        bx = flat_x[start:stop]
        by = flat_y[start:stop]
        d_rx = np.sqrt((ex - bx[None, :]) ** 2 + (ey - by[None, :]) ** 2 + (ez - target_z) ** 2)
        d_rx = np.maximum(d_rx, min_distance)
        amplitude = math.sqrt(IRS_REFLECTION_EFFICIENCY) * (wavelength / (4.0 * np.pi)) ** 2 / (d_tx[:, None] * d_rx)
        phase = k * (d_tx[:, None] + d_rx) + phase_shifts[:, None]
        field = np.sum(amplitude * np.exp(1j * phase), axis=0)
        gain = np.maximum(np.abs(field) ** 2, EPS)
        out[start:stop] = 10.0 * np.log10(gain)
    return out.reshape(original_shape)


def _free_space_path_gain_db(
    x0: float,
    y0: float,
    x: np.ndarray,
    y: np.ndarray,
    z0: float,
    z: float,
    wavelength: float,
    min_distance: float,
) -> np.ndarray:
    dist = np.sqrt((x - x0) ** 2 + (y - y0) ** 2 + (z - z0) ** 2)
    dist = np.maximum(dist, min_distance)
    fspl_db = 20.0 * np.log10(np.maximum(4.0 * np.pi * dist / wavelength, 1.0))
    return -fspl_db


def _dbm_to_mw(dbm: np.ndarray | float) -> np.ndarray:
    return np.power(10.0, np.asarray(dbm, dtype=float) / 10.0)


def _mw_to_dbm(mw: np.ndarray | float) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(np.asarray(mw, dtype=float), EPS))


def _display_range(values_db: np.ndarray) -> tuple[float | None, float | None]:
    finite = values_db[np.isfinite(values_db)]
    if not finite.size:
        return None, None
    return float(np.nanpercentile(finite, 2)), float(np.nanpercentile(finite, 98))


def _channel_gain_display_range(values_db: np.ndarray, params: dict[str, Any]) -> tuple[float, float]:
    vmin = float(params["display_min_db"])
    finite = values_db[np.isfinite(values_db)]
    if not finite.size:
        return vmin, vmin + 1.0
    vmax = float(np.nanpercentile(finite, 98))
    vmax = max(vmax, vmin + 1.0)
    return vmin, vmax


def _rx_power_display_range(
    rx_power_dbm: np.ndarray,
    dead_zone_mask: np.ndarray,
    params: dict[str, Any],
) -> tuple[float | None, float | None]:
    finite = rx_power_dbm[np.isfinite(rx_power_dbm) & ~dead_zone_mask]
    vmin = float(params["display_min_dbm"])
    if not finite.size:
        return vmin, vmin + 1.0
    vmax = float(np.nanpercentile(finite, 98))
    vmax = max(vmax, vmin + 1.0)
    return vmin, vmax


def _fig_to_data_uri(fig: Any) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _structure_source(scene_id: str, plane_height: float) -> tuple[str, str | None]:
    _, source, warning = _structure_slice_items(scene_id, plane_height)
    return source, warning


def _structure_slice_items(scene_id: str, plane_height: float) -> tuple[tuple[dict[str, Any], ...], str, str | None]:
    return _structure_slice_items_cached(scene_id, round(float(plane_height), 3))


@lru_cache(maxsize=64)
def _structure_slice_items_cached(
    scene_id: str,
    plane_height: float,
) -> tuple[tuple[dict[str, Any], ...], str, str | None]:
    if sionna_available():
        try:
            scene = _load_sionna_scene(scene_id)
            items = _extract_sionna_plane_slice(scene, plane_height, scene_id)
            if items:
                footprint_items = _extract_sionna_footprints(scene, plane_height, scene_id)
                items = _merge_manifest_editable_footprints(scene_id, plane_height, items)
                footprint_items = _merge_manifest_editable_footprints(scene_id, plane_height, footprint_items)
                if _structure_label_count(footprint_items) > _structure_label_count(items):
                    return tuple(footprint_items), "sionna-rt-footprint", None
                return tuple(items), "sionna-rt-plane-slice", None

            items = _extract_sionna_footprints(scene, plane_height, scene_id)
            items = _merge_manifest_editable_footprints(scene_id, plane_height, items)
            if items:
                return tuple(items), "sionna-rt-footprint", None

            bbox_items = _extract_mitsuba_footprints(scene, plane_height)
            bbox_items = _merge_manifest_editable_footprints(scene_id, plane_height, bbox_items)
            if bbox_items:
                return tuple(bbox_items), "sionna-rt-bbox", None
        except Exception as exc:  # pragma: no cover - depends on local RT installation
            if not _mock_rendering_allowed():
                raise RenderError("Sionna RT scene structure extraction failed", str(exc)) from exc
            return tuple(), "mock-structure", f"Sionna scene structure extraction failed; using schematic layout: {exc}"
        if not _mock_rendering_allowed():
            raise RenderError("Sionna RT scene did not provide structure geometry", scene_id)
    elif not _mock_rendering_allowed():
        raise RenderError("Sionna RT is unavailable", SIONNA_IMPORT_ERROR or "Sionna RT could not be initialized")
    return tuple(), "mock-structure", None


def _structure_label_count(items: list[dict[str, Any]]) -> int:
    return len({str(item.get("label", "")) for item in items if str(item.get("label", ""))})


def _extract_sionna_plane_slice(scene: Any, plane_height: float, scene_id: str = "") -> list[dict[str, Any]]:
    params = scene.mi_scene_params
    items: list[dict[str, Any]] = []

    for obj_name, obj in scene.objects.items():
        mesh = getattr(obj, "mi_mesh", None)
        if mesh is None:
            continue

        mesh_id = mesh.id()
        vertex_key = f"{mesh_id}.vertex_positions"
        face_key = f"{mesh_id}.faces"
        if vertex_key not in params or face_key not in params:
            continue

        vertices = np.asarray(params[vertex_key].numpy(), dtype=float).reshape((-1, 3))
        faces = np.asarray(params[face_key].numpy(), dtype=int).reshape((-1, 3))
        material = _object_material_name(obj)
        bbox = _component_bbox(vertices)
        scene_bounds = _scene_bounds(scene)
        scene_area = max(
            (scene_bounds["x"][1] - scene_bounds["x"][0]) * (scene_bounds["y"][1] - scene_bounds["y"][0]),
            1e-9,
        )
        if _is_floor_like(str(obj_name), material, bbox, scene_area, scene_id):
            continue
        footprint_area = _bbox_area(bbox)
        fill_ratio = _mesh_component_fill_ratio(vertices, faces, set(range(len(vertices))), bbox)
        category = _component_category(str(obj_name), material, bbox, footprint_area, scene_area, fill_ratio)
        for face in faces:
            triangle = vertices[face]
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            normal_norm = float(np.linalg.norm(normal))
            if normal_norm <= EPS:
                continue
            # IRS wall candidates and structure slices should follow near-vertical
            # surfaces. Roofs and other sloped faces also intersect the plane, but
            # their intersection lines are not mountable wall outlines.
            if abs(float(normal[2]) / normal_norm) > 0.25:
                continue
            segment = _triangle_plane_segment(triangle, plane_height)
            if segment is None:
                continue
            items.append(
                {
                    "kind": "segment",
                    "points": segment,
                    "material": material,
                    "category": category,
                    "label": str(obj_name),
                    "component": str(obj_name),
                    "z": [float(bbox["z"][0]), float(bbox["z"][1])],
                    "plane_height": plane_height,
                }
            )

    return _dedupe_segments(items)


def _triangle_plane_segment(triangle: np.ndarray, plane_height: float, eps: float = 1e-6) -> list[list[float]] | None:
    intersections: list[tuple[float, float]] = []

    for i in range(3):
        p0 = triangle[i]
        p1 = triangle[(i + 1) % 3]
        d0 = float(p0[2] - plane_height)
        d1 = float(p1[2] - plane_height)

        if abs(d0) <= eps and abs(d1) <= eps:
            intersections.extend([(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))])
            continue
        if abs(d0) <= eps:
            intersections.append((float(p0[0]), float(p0[1])))
            continue
        if abs(d1) <= eps:
            intersections.append((float(p1[0]), float(p1[1])))
            continue
        if d0 * d1 < 0:
            t = abs(d0) / (abs(d0) + abs(d1))
            point = p0 + t * (p1 - p0)
            intersections.append((float(point[0]), float(point[1])))

    unique = _unique_points(intersections)
    if len(unique) < 2:
        return None

    best_pair = max(
        ((a, b) for index, a in enumerate(unique) for b in unique[index + 1 :]),
        key=lambda pair: (pair[0][0] - pair[1][0]) ** 2 + (pair[0][1] - pair[1][1]) ** 2,
    )
    if (best_pair[0][0] - best_pair[1][0]) ** 2 + (best_pair[0][1] - best_pair[1][1]) ** 2 <= eps**2:
        return None
    return [[best_pair[0][0], best_pair[0][1]], [best_pair[1][0], best_pair[1][1]]]


def _unique_points(points: list[tuple[float, float]], precision: int = 5) -> list[tuple[float, float]]:
    seen: set[tuple[float, float]] = set()
    unique: list[tuple[float, float]] = []
    for x, y in points:
        key = (round(x, precision), round(y, precision))
        if key in seen:
            continue
        seen.add(key)
        unique.append((x, y))
    return unique


def _dedupe_segments(items: list[dict[str, Any]], precision: int = 4) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[tuple[float, float], tuple[float, float], str]] = set()
    for item in items:
        p0, p1 = item["points"]
        key_points = sorted([(round(p0[0], precision), round(p0[1], precision)), (round(p1[0], precision), round(p1[1], precision))])
        key = (key_points[0], key_points[1], str(item.get("material", "")))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _extract_sionna_footprints(scene: Any, plane_height: float, scene_id: str = "") -> list[dict[str, Any]]:
    bounds = _scene_bounds(scene)
    scene_area = max((bounds["x"][1] - bounds["x"][0]) * (bounds["y"][1] - bounds["y"][0]), 1e-9)
    items: list[dict[str, Any]] = []

    for obj_name, obj in scene.objects.items():
        mesh = getattr(obj, "mi_mesh", None)
        if mesh is None:
            continue

        vertices, faces = _mesh_vertices_faces(mesh)
        if not len(vertices):
            continue

        material = _object_material_name(obj)
        bbox = _component_bbox(vertices)
        planar_reflector = _is_planar_reflector_like(str(obj_name), material, bbox, scene_id)
        if (plane_height < bbox["z"][0] - 0.05 or plane_height > bbox["z"][1] + 0.05) and not planar_reflector:
            continue
        if _is_floor_like(str(obj_name), material, bbox, scene_area, scene_id):
            continue

        for component_index, vertex_indices in enumerate(_mesh_vertex_components(vertices, faces)):
            component_vertices = vertices[list(vertex_indices)]
            component_bbox = _component_bbox(component_vertices)
            hull = _convex_hull(component_vertices[:, :2])
            footprint_area = abs(_polygon_area(hull)) if len(hull) >= 3 else _bbox_area(component_bbox)
            fill_ratio = _mesh_component_fill_ratio(vertices, faces, vertex_indices, component_bbox)
            category = "structure" if planar_reflector else _component_category(
                str(obj_name), material, component_bbox, footprint_area, scene_area, fill_ratio
            )
            if len(hull) >= 3 and abs(_polygon_area(hull)) > 1e-5:
                items.append(
                    {
                        "kind": "polygon",
                        "points": [[float(x), float(y)] for x, y in hull],
                        "material": material,
                        "category": category,
                        "label": str(obj_name),
                        "component": component_index,
                        "z": [float(component_bbox["z"][0]), float(component_bbox["z"][1])],
                        "plane_height": plane_height,
                    }
                )
            else:
                segment = _farthest_xy_pair(component_vertices[:, :2])
                if segment is None:
                    continue
                items.append(
                    {
                        "kind": "segment",
                        "points": segment,
                        "material": material,
                        "category": category,
                        "label": str(obj_name),
                        "component": component_index,
                        "z": [float(component_bbox["z"][0]), float(component_bbox["z"][1])],
                        "plane_height": plane_height,
                    }
                )

    return _sort_structure_items(items)


def _mesh_vertices_faces(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    vertices: list[list[float]] = []
    faces: list[list[int]] = []

    for index in range(int(mesh.vertex_count())):
        vertices.append(_point3_to_list(mesh.vertex_position(index)))

    for index in range(int(mesh.face_count())):
        faces.append([int(round(value)) for value in _point3_to_list(mesh.face_indices(index))])

    return np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int)


def _mesh_vertex_components(vertices: np.ndarray, faces: np.ndarray) -> list[set[int]]:
    if not len(vertices):
        return []
    if not len(faces):
        return [{index} for index in range(len(vertices))]

    neighbors: list[set[int]] = [set() for _ in range(len(vertices))]
    for face in faces:
        valid = [int(index) for index in face if 0 <= int(index) < len(vertices)]
        for index in valid:
            neighbors[index].update(valid)

    components: list[set[int]] = []
    seen: set[int] = set()
    for start in range(len(vertices)):
        if start in seen:
            continue
        stack = [start]
        component: set[int] = set()
        seen.add(start)
        while stack:
            current = stack.pop()
            component.add(current)
            for nxt in neighbors[current]:
                if nxt in seen:
                    continue
                seen.add(nxt)
                stack.append(nxt)
        components.append(component)
    return components


def _component_bbox(vertices: np.ndarray) -> dict[str, list[float]]:
    mins = np.min(vertices, axis=0)
    maxs = np.max(vertices, axis=0)
    return {
        "x": [float(mins[0]), float(maxs[0])],
        "y": [float(mins[1]), float(maxs[1])],
        "z": [float(mins[2]), float(maxs[2])],
    }


def _bbox_area(bbox: dict[str, list[float]]) -> float:
    return max(bbox["x"][1] - bbox["x"][0], 0.0) * max(bbox["y"][1] - bbox["y"][0], 0.0)


def _mesh_component_fill_ratio(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_indices: set[int],
    bbox: dict[str, list[float]],
) -> float:
    bbox_volume = math.prod(max(bbox[axis][1] - bbox[axis][0], 0.0) for axis in ("x", "y", "z"))
    if bbox_volume <= 1e-9 or not len(faces):
        return 1.0
    component_faces = np.asarray(
        [face for face in faces if all(int(index) in vertex_indices for index in face)],
        dtype=int,
    )
    if not len(component_faces):
        return 1.0
    triangles = vertices[component_faces]
    signed_volume = np.sum(
        np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2]))
    ) / 6.0
    return min(abs(float(signed_volume)) / bbox_volume, 1.0)


def _is_floor_like(
    obj_name: str,
    material: str,
    bbox: dict[str, list[float]],
    scene_area: float,
    scene_id: str = "",
) -> bool:
    height = bbox["z"][1] - bbox["z"][0]
    area = _bbox_area(bbox)
    name = obj_name.lower()
    material_lower = material.lower()
    if _is_planar_reflector_like(obj_name, material, bbox, scene_id):
        return False
    if "floor" in name or "ground" in name:
        return True
    if "ground" in material_lower:
        return True
    if height <= 0.08 and area > scene_area * 0.4:
        return True
    return "concrete" in material_lower and height <= 0.08 and area > scene_area * 0.25


def _is_planar_reflector_like(
    obj_name: str,
    material: str,
    bbox: dict[str, list[float]],
    scene_id: str = "",
) -> bool:
    height = bbox["z"][1] - bbox["z"][0]
    if height > 0.08:
        return False
    text = f"{scene_id} {obj_name} {material}".lower()
    return any(token in text for token in ("reflector", "metal", "pec", "perfect_conductor"))


def _component_category(
    obj_name: str,
    material: str,
    bbox: dict[str, list[float]],
    footprint_area: float,
    scene_area: float,
    fill_ratio: float,
) -> str:
    height = bbox["z"][1] - bbox["z"][0]
    material_lower = material.lower()
    name_lower = obj_name.lower()
    large_enclosure = footprint_area >= scene_area * 0.55
    hollow_enclosure = large_enclosure and fill_ratio <= 0.35
    named_enclosure = large_enclosure and any(
        token in name_lower for token in ("box", "merged", "shell", "perimeter", "boundary", "wall")
    )
    if hollow_enclosure or named_enclosure:
        return "shell"
    if "glass" in material_lower:
        return "glass"
    if "metal" in material_lower and height <= 2.5 and footprint_area <= 80.0:
        return "vehicle"
    return "structure"


def _convex_hull(points: np.ndarray) -> list[tuple[float, float]]:
    unique = sorted({(round(float(x), 6), round(float(y), 6)) for x, y in points})
    if len(unique) <= 1:
        return unique

    def cross(origin: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)

    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)

    return lower[:-1] + upper[:-1]


def _polygon_area(points: list[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    area = 0.0
    for index, (x0, y0) in enumerate(points):
        x1, y1 = points[(index + 1) % len(points)]
        area += x0 * y1 - x1 * y0
    return area / 2.0


def _farthest_xy_pair(points: np.ndarray) -> list[list[float]] | None:
    if len(points) < 2:
        return None
    best_distance = -1.0
    best_pair: tuple[np.ndarray, np.ndarray] | None = None
    for i, p0 in enumerate(points):
        for p1 in points[i + 1 :]:
            distance = float(np.sum((p0 - p1) ** 2))
            if distance > best_distance:
                best_distance = distance
                best_pair = (p0, p1)
    if best_pair is None or best_distance <= 1e-10:
        return None
    return [[float(best_pair[0][0]), float(best_pair[0][1])], [float(best_pair[1][0]), float(best_pair[1][1])]]


def _sort_structure_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    order = {"shell": 0, "structure": 1, "glass": 2, "vehicle": 3}
    return sorted(
        items,
        key=lambda item: (
            order.get(str(item.get("category", "")), 9),
            str(item.get("label", "")),
            _structure_component_sort_key(item.get("component", 0)),
        ),
    )


def _structure_component_sort_key(value: Any) -> tuple[int, Any]:
    try:
        return (0, int(value))
    except (TypeError, ValueError):
        return (1, str(value))


def _structure_face_color(item: dict[str, Any]) -> str:
    category = str(item.get("category", ""))
    if category == "shell":
        return "none"
    if category == "vehicle":
        return "#d97706"
    if category == "glass":
        return "#93c5fd"
    return "#64748b"


def _structure_edge_color(item: dict[str, Any]) -> str:
    category = str(item.get("category", ""))
    if category == "shell":
        return "#1f2937"
    if category == "vehicle":
        return "#92400e"
    if category == "glass":
        return "#2563eb"
    material = str(item.get("material", ""))
    if "metal" in material.lower():
        return "#1f2937"
    return "#334155"


def _structure_linewidth(item: dict[str, Any]) -> float:
    if item.get("category") == "shell":
        return 2.8
    if item.get("category") == "vehicle":
        return 1.2
    if item.get("category") == "glass":
        return 2.0
    return 1.4


def _structure_alpha(item: dict[str, Any]) -> float:
    if item.get("category") == "shell":
        return 1.0
    if item.get("category") == "vehicle":
        return 0.86
    if item.get("category") == "glass":
        return 0.58
    return 0.72


def _object_material_name(obj: Any) -> str:
    try:
        material = obj.radio_material
        material_type = getattr(material, "itu_type", "")
        if material_type:
            return str(material_type)
        material_type = getattr(material, "type", "")
        if material_type:
            return str(material_type)
    except Exception:
        pass
    return ""


def _material_color(material: str) -> str:
    material = material.lower()
    if "glass" in material:
        return "#2563eb"
    if "metal" in material:
        return "#1f2937"
    if "concrete" in material or "brick" in material or "marble" in material or "wood" in material:
        return "#64748b"
    return "#475569"


def _material_linewidth(material: str) -> float:
    material = material.lower()
    if "glass" in material:
        return 2.2
    if "metal" in material:
        return 2.8
    return 2.4


def _structure_footprints(scene_id: str, plane_height: float) -> tuple[tuple[dict[str, Any], ...], str, str | None]:
    return _structure_footprints_cached(scene_id, round(float(plane_height), 3))


@lru_cache(maxsize=64)
def _structure_footprints_cached(
    scene_id: str,
    plane_height: float,
) -> tuple[tuple[dict[str, Any], ...], str, str | None]:
    if sionna_available():
        try:
            scene = _load_sionna_scene(scene_id)
            footprints = _extract_sionna_footprints(scene, plane_height, scene_id)
            footprints = _merge_manifest_editable_footprints(scene_id, plane_height, footprints)
            if footprints:
                return tuple(footprints), "sionna-rt-footprint", None

            footprints = _extract_mitsuba_footprints(scene, plane_height)
            footprints = _merge_manifest_editable_footprints(scene_id, plane_height, footprints)
            if footprints:
                return tuple(footprints), "sionna-rt-bbox", None
        except Exception as exc:  # pragma: no cover - depends on local RT installation
            if not _mock_rendering_allowed():
                raise RenderError("Sionna RT scene structure extraction failed", str(exc)) from exc
            return tuple(), "mock-structure", f"Sionna scene structure extraction failed; using schematic layout: {exc}"
        if not _mock_rendering_allowed():
            raise RenderError("Sionna RT scene did not provide structure geometry", scene_id)
    elif not _mock_rendering_allowed():
        raise RenderError("Sionna RT is unavailable", SIONNA_IMPORT_ERROR or "Sionna RT could not be initialized")
    return tuple(), "mock-structure", None


def _extract_mitsuba_footprints(scene: Any, plane_height: float) -> list[dict[str, Any]]:
    shapes = scene.mi_scene.shapes()
    scene_bounds = _scene_bounds(scene)
    scene_area = max((scene_bounds["x"][1] - scene_bounds["x"][0]) * (scene_bounds["y"][1] - scene_bounds["y"][0]), 1e-9)
    footprints: list[dict[str, Any]] = []

    for index, shape in enumerate(shapes):
        try:
            bbox = shape.bbox()
            p_min = _point3_to_list(bbox.min)
            p_max = _point3_to_list(bbox.max)
        except Exception:
            continue

        if not all(math.isfinite(v) for v in [*p_min, *p_max]):
            continue

        x0, y0, z0 = p_min
        x1, y1, z1 = p_max
        if x1 <= x0 or y1 <= y0 or z1 < z0:
            continue
        if plane_height < z0 - 0.05 or plane_height > z1 + 0.05:
            continue

        footprint_area = (x1 - x0) * (y1 - y0)
        is_scene_sized_floor = footprint_area > scene_area * 0.88 and z1 <= plane_height + 0.05
        if is_scene_sized_floor:
            continue

        if (x1 - x0) < 0.02 or (y1 - y0) < 0.02:
            continue

        label = _shape_label(shape, index)
        outline = footprint_area > scene_area * 0.7
        footprints.append(
            {
                "kind": "bbox",
                "x": [float(x0), float(x1)],
                "y": [float(y0), float(y1)],
                "z": [float(z0), float(z1)],
                "label": label,
                "material": "",
                "outline": outline,
            }
        )

    return footprints


def _merge_manifest_editable_footprints(
    scene_id: str,
    plane_height: float,
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    manifest_items = _manifest_editable_footprints(scene_id, plane_height)
    if not manifest_items:
        return items
    merged = list(items)
    existing_labels = " ".join(str(item.get("label", "")).lower() for item in merged)
    for item in manifest_items:
        component_id = str(item.get("component", item.get("label", ""))).lower()
        if component_id and component_id in existing_labels:
            continue
        merged.append(item)
    return _sort_structure_items(merged)


def _manifest_editable_footprints(scene_id: str, plane_height: float) -> list[dict[str, Any]]:
    manifest = load_generated_manifest(scene_id)
    if manifest is None:
        return []
    source_objects = manifest.get("source_objects")
    if not isinstance(source_objects, list):
        source_objects = manifest.get("objects") if isinstance(manifest.get("objects"), list) else []
    items: list[dict[str, Any]] = []
    for item in source_objects:
        if not isinstance(item, dict):
            continue
        component_id = str(item.get("component_id", ""))
        primitive = str(item.get("primitive", ""))
        if not component_id.startswith("custom_") and primitive != "cuboid":
            continue
        center = item.get("center_m") or []
        size = item.get("size_m") or []
        if len(center) < 3 or len(size) < 3:
            continue
        try:
            cx, cy, cz = (float(center[index]) for index in range(3))
            sx, sy, sz = (abs(float(size[index])) for index in range(3))
        except (TypeError, ValueError):
            continue
        if sx <= EPS or sy <= EPS or sz <= EPS:
            continue
        z0, z1 = cz - sz / 2.0, cz + sz / 2.0
        if plane_height < z0 - 0.05 or plane_height > z1 + 0.05:
            continue
        if _scene_object_role(item) == "floor":
            continue
        material = str(item.get("material_type", ""))
        label = str(item.get("semantic_label") or component_id)
        category = _manifest_object_category(label, material)
        items.append(
            {
                "kind": "bbox",
                "x": [float(cx - sx / 2.0), float(cx + sx / 2.0)],
                "y": [float(cy - sy / 2.0), float(cy + sy / 2.0)],
                "z": [float(z0), float(z1)],
                "label": label,
                "component": component_id,
                "material": material,
                "category": category,
                "outline": False,
                "plane_height": plane_height,
                "source": "scene-manifest-edit",
            }
        )
    return items


def _manifest_object_category(label: str, material: str) -> str:
    text = f"{label} {material}".lower()
    if "glass" in text:
        return "glass"
    if "metal" in text or "vehicle" in text:
        return "vehicle"
    return "structure"


def _shape_label(shape: Any, index: int) -> str:
    try:
        shape_id = shape.id()
        if shape_id:
            return str(shape_id)
    except Exception:
        pass
    return f"shape_{index}"


def _plot_heatmap(
    values_db: np.ndarray,
    params: dict[str, Any],
    scene_payload: dict[str, Any],
    mode: str,
) -> str:
    fig, ax = plt.subplots(figsize=(8.6, 6.2), dpi=150)
    extent = [
        params["center_x"] - params["size_x"] / 2,
        params["center_x"] + params["size_x"] / 2,
        params["center_y"] - params["size_y"] / 2,
        params["center_y"] + params["size_y"] / 2,
    ]
    vmin = np.nanpercentile(values_db, 2)
    vmax = np.nanpercentile(values_db, 98)
    image = ax.imshow(
        values_db,
        extent=extent,
        origin="lower",
        cmap="turbo",
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
        aspect="auto",
    )
    ax.scatter(params["tx_x"], params["tx_y"], marker="+", s=180, c="#111827", linewidths=2.2, label="Tx")
    ax.set_title(f"{scene_payload['label']} channel gain map ({mode})", fontsize=12, pad=10)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(color="white", alpha=0.18, linewidth=0.7)
    ax.legend(loc="upper right", frameon=True, facecolor="#111827", edgecolor="#374151", labelcolor="#ffffff")
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Path gain [dB]")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _plot_mock_scene_overlay(
    values_db: np.ndarray,
    params: dict[str, Any],
    scene_payload: dict[str, Any],
    mode: str,
) -> str:
    fig, ax = plt.subplots(figsize=(9.4, 6.2), dpi=150)
    extent = [
        params["center_x"] - params["size_x"] / 2,
        params["center_x"] + params["size_x"] / 2,
        params["center_y"] - params["size_y"] / 2,
        params["center_y"] + params["size_y"] / 2,
    ]
    ax.set_facecolor("#d9dde3")
    ax.add_patch(
        plt.Rectangle(
            (extent[0], extent[2]),
            extent[1] - extent[0],
            extent[3] - extent[2],
            facecolor="#e8ebef",
            edgecolor="#aab2bd",
            linewidth=1.1,
            zorder=0,
        )
    )
    _draw_mock_scene_geometry(ax, params, scene_payload)

    vmin = np.nanpercentile(values_db, 2)
    vmax = np.nanpercentile(values_db, 98)
    image = ax.imshow(
        values_db,
        extent=extent,
        origin="lower",
        cmap="turbo",
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
        aspect="auto",
        alpha=0.58,
        zorder=3,
    )
    ax.scatter(params["tx_x"], params["tx_y"], marker="+", s=170, c="#ef4444", linewidths=2.5, zorder=5, label="Tx")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"{scene_payload['label']} 3D scene + CKM overlay ({mode})", fontsize=12, pad=10)
    ax.grid(color="#ffffff", alpha=0.2, linewidth=0.7)
    ax.legend(loc="upper right", frameon=True, facecolor="#111827", edgecolor="#374151", labelcolor="#ffffff")
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Path gain [dB]")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _draw_mock_scene_geometry(ax: Any, params: dict[str, Any], scene_payload: dict[str, Any]) -> None:
    scene_id = scene_payload["id"]
    x0 = params["center_x"] - params["size_x"] / 2
    x1 = params["center_x"] + params["size_x"] / 2
    y0 = params["center_y"] - params["size_y"] / 2
    y1 = params["center_y"] + params["size_y"] / 2
    sx = params["size_x"]
    sy = params["size_y"]

    if "street_canyon" in scene_id:
        building_width = sy * 0.22
        for y in (y0, y1 - building_width):
            ax.add_patch(
                plt.Rectangle(
                    (x0, y),
                    sx,
                    building_width,
                    facecolor="#677281",
                    edgecolor="#394150",
                    linewidth=1.0,
                    alpha=0.82,
                    zorder=1,
                )
            )
        for i in range(7):
            cx = x0 + sx * (0.12 + i * 0.12)
            cy = params["center_y"] + (0.12 if i % 2 else -0.12) * sy
            ax.add_patch(
                plt.Rectangle(
                    (cx, cy),
                    sx * 0.055,
                    sy * 0.05,
                    facecolor="#0f766e" if i % 2 else "#b42318",
                    edgecolor="#111827",
                    linewidth=0.7,
                    alpha=0.9,
                    zorder=2,
                )
            )
    elif "reflector" in scene_id or "wedge" in scene_id:
        for angle in (-22, 28):
            rect = plt.Rectangle(
                (params["center_x"] - sx * 0.24, params["center_y"] - sy * 0.02),
                sx * 0.48,
                sy * 0.035,
                facecolor="#4b5563",
                edgecolor="#111827",
                alpha=0.82,
                zorder=1,
            )
            transform = plt.matplotlib.transforms.Affine2D().rotate_deg_around(
                params["center_x"], params["center_y"], angle
            ) + ax.transData
            rect.set_transform(transform)
            ax.add_patch(rect)
    else:
        margin_x = sx * 0.08
        margin_y = sy * 0.08
        ax.add_patch(
            plt.Rectangle(
                (x0 + margin_x, y0 + margin_y),
                sx - 2 * margin_x,
                sy - 2 * margin_y,
                facecolor="none",
                edgecolor="#4b5563",
                linewidth=3.0,
                alpha=0.78,
                zorder=1,
            )
        )
