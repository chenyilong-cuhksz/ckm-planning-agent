from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import shutil
import struct
import sys
import uuid
import xml.etree.ElementTree as ET
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from llm_api import LlmApiError, analyze_scene_model, plan_scene_edits
from run_summary import (
    ReuseConfigError,
    build_scene_summary,
    parse_reuse_config,
    scene_config_fingerprint,
    validate_scene_reuse,
)


ROOT = Path(__file__).resolve().parent
IMPORT_ROOT = ROOT / "scene_imports"
GENERATED_ROOT = ROOT / "generated_scenes"
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_TRIANGLES = 1_000_000
MAX_MODEL_COMPONENT_SAMPLES = 32
MAX_PREVIEW_TRIANGLES = 30_000
MAX_SIONNA_SCENE_OBJECTS = 64
MAX_EDITABLE_SCENE_OBJECTS = 256
GENERATED_SCENE_LIST_LIMIT = int(os.environ.get("CKM_GENERATED_SCENE_LIST_LIMIT", "10"))
OSM_LEVEL_HEIGHT_M = 3.2
OSM_DEFAULT_LEVELS_BY_BUILDING = {
    "apartments": 5.0,
    "commercial": 4.0,
    "retail": 3.0,
    "office": 6.0,
    "hotel": 5.0,
    "dormitory": 5.0,
    "hospital": 4.0,
    "school": 3.0,
    "university": 4.0,
    "residential": 3.0,
    "terrace": 2.0,
    "house": 2.0,
    "detached": 2.0,
    "semidetached_house": 2.0,
    "industrial": 2.0,
    "warehouse": 2.0,
    "service": 1.0,
    "garage": 1.0,
    "garages": 1.0,
    "shed": 1.0,
    "roof": 1.0,
}
ITU_MATERIALS = {
    "concrete",
    "brick",
    "plasterboard",
    "wood",
    "glass",
    "ceiling_board",
    "chipboard",
    "plywood",
    "marble",
    "metal",
    "very_dry_ground",
    "medium_dry_ground",
    "wet_ground",
}


class SceneImportError(Exception):
    def __init__(self, message: str, details: Any | None = None):
        super().__init__(message)
        self.details = details


def create_scene_import(
    filename: str,
    stream: BinaryIO,
    *,
    description: str = "",
    unit: str = "m",
    up_axis: str = "z",
) -> dict[str, Any]:
    source_name = _safe_filename(filename)
    suffix = Path(source_name).suffix.lower()
    if suffix not in {".stl", ".ply", ".osm"}:
        raise SceneImportError("Scene imports support STL, PLY, and OpenStreetMap OSM files")

    scene_reuse_envelope: dict[str, Any] | None = None
    try:
        scene_reuse_envelope = parse_reuse_config(description)
    except ReuseConfigError as exc:
        raise SceneImportError(str(exc), getattr(exc, "details", None)) from exc
    if suffix == ".osm" and scene_reuse_envelope is not None:
        source_name = _source_name_for_osm_reuse(source_name, scene_reuse_envelope)
        suffix = Path(source_name).suffix.lower()

    data = stream.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise SceneImportError("Uploaded scene is larger than 100 MB")
    if not data:
        raise SceneImportError("Uploaded scene file is empty")

    vertices, faces, source_info = _read_mesh(data, suffix)
    if len(faces) == 0:
        raise SceneImportError(
            "Point-cloud PLY is not supported in the first version",
            {"code": "point_cloud_not_supported_v1", "vertices": int(len(vertices)), "faces": 0},
        )
    if len(faces) > MAX_TRIANGLES:
        raise SceneImportError("Mesh has too many triangles", {"limit": MAX_TRIANGLES, "actual": int(len(faces))})

    effective_unit = "m" if suffix == ".osm" else unit
    effective_up_axis = "z" if suffix == ".osm" else up_axis
    transformed, transform = _normalize_coordinates(vertices, effective_unit, effective_up_axis)
    transformed, faces, cleanup = _clean_mesh(transformed, faces)
    components = _split_components(transformed, faces)
    if not components:
        raise SceneImportError("Mesh contains no usable triangle components")

    import_id = uuid.uuid4().hex
    import_dir = IMPORT_ROOT / import_id
    mesh_dir = import_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=False)
    (import_dir / source_name).write_bytes(data)

    component_payloads: list[dict[str, Any]] = []
    preview_components: list[tuple[np.ndarray, np.ndarray]] = []
    for index, (component_vertices, component_faces) in enumerate(components):
        component_id = f"component_{index:03d}"
        mesh_name = f"{component_id}.ply"
        _write_binary_ply(mesh_dir / mesh_name, component_vertices, component_faces)
        stats = _component_stats(component_id, component_vertices, component_faces)
        stats["mesh_file"] = f"meshes/{mesh_name}"
        component_payloads.append(stats)
        preview_components.append((component_vertices, component_faces))

    bounds = _bounds(transformed)
    geometry = {
        "source_filename": source_name,
        "source_format": suffix[1:],
        "description": description.strip(),
        "unit_input": effective_unit,
        "up_axis_input": effective_up_axis,
        "bounds_m": bounds,
        "vertex_count": int(len(transformed)),
        "triangle_count": int(len(faces)),
        "component_count": len(component_payloads),
        "components": component_payloads,
        "cleanup": cleanup,
        "transform": transform,
        "source_info": source_info,
    }
    preview_path = import_dir / "preview.png"
    preview_data_uri = _render_preview(preview_components, preview_path)

    analysis_warning = ""
    scene_reuse: dict[str, Any] | None = None
    try:
        if scene_reuse_envelope is not None:
            scene_reuse = validate_scene_reuse(scene_reuse_envelope, source_name)
    except ReuseConfigError as exc:
        raise SceneImportError(str(exc), getattr(exc, "details", None)) from exc

    if scene_reuse is not None:
        raw_proposal = {
            "scene_type": "reused_scene_configuration",
            "summary": f"Loaded reusable scene configuration for {source_name}.",
            "objects": [],
        }
    elif suffix == ".osm":
        raw_proposal = {
            "scene_type": "openstreetmap_buildings",
            "summary": f"OpenStreetMap scene with {source_info['building_count']} extruded buildings.",
            "objects": [
                {
                    "component_id": component["component_id"],
                    "semantic_label": "ground" if _component_role(component, bounds) == "floor" else "building",
                    "material_type": "concrete",
                    "thickness_m": 0.2,
                    "confidence": 0.95,
                    "reasoning": "Generated from OpenStreetMap building geometry and tags.",
                }
                for component in component_payloads
            ],
        }
        if source_info.get("skipped_multipolygon_relations"):
            analysis_warning = (
                f"Skipped {source_info['skipped_multipolygon_relations']} building multipolygon relations; "
                "ordinary closed building ways were imported."
            )
        estimated_heights = int(source_info.get("height_sources", {}).get("estimated_by_building_type", 0))
        if estimated_heights:
            estimated_text = (
                f"{estimated_heights} OSM building height(s) were estimated from building type because OSM did not provide "
                "height or building:levels tags."
            )
            analysis_warning = f"{analysis_warning} {estimated_text}".strip()
    else:
        try:
            raw_proposal = analyze_scene_model(_model_geometry_summary(geometry), preview_data_uri, description.strip())
        except LlmApiError as exc:
            raw_proposal = {
                "scene_type": "unknown",
                "summary": f"Imported {source_name}; model analysis was unavailable, so editable geometry-based materials were applied.",
            }
            analysis_warning = f"Model analysis failed; geometry-based material defaults were used: {exc}"
    proposal = _normalize_proposal(raw_proposal, component_payloads, bounds)
    if scene_reuse is not None:
        proposal["objects"] = _validate_selected_objects(scene_reuse.get("objects"), component_payloads)
        if scene_reuse.get("bounds_margin_percent") is not None:
            proposal["bounds_margin_percent"] = scene_reuse.get("bounds_margin_percent")
    if analysis_warning:
        proposal["analysis_warning"] = analysis_warning

    record = {
        "import_id": import_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "analyzed",
        "geometry": geometry,
        "proposal": proposal,
        "bounds_margin_percent": scene_reuse.get("bounds_margin_percent") if scene_reuse else None,
        "preview_file": "preview.png",
    }
    _write_json(import_dir / "import.json", record)
    return _public_import(record, include_preview=True)


def get_scene_import(import_id: str) -> dict[str, Any]:
    record = _load_import(import_id)
    return _public_import(record, include_preview=True)


def plan_scene_import_edits(import_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    record = _load_import(import_id)
    instruction = str(payload.get("instruction", "")).strip()
    if not instruction:
        raise SceneImportError("Scene edit instruction is required")
    current = payload.get("objects", record["proposal"]["objects"])
    current_objects = _validate_selected_objects(current, record["geometry"]["components"])
    context = {
        "scene_bounds_m": record["geometry"]["bounds_m"],
        "source_filename": record["geometry"]["source_filename"],
        "objects": [
            {
                key: item.get(key)
                for key in ("component_id", "semantic_label", "material_type", "thickness_m", "primitive", "center_m", "size_m")
            }
            for item in current_objects
        ],
    }
    try:
        reuse = parse_reuse_config(instruction)
        if reuse is not None:
            reused, canonical_source = _validate_scene_reuse_for_record(reuse, record)
            edited = reused.get("objects")
            raw = {
                "explanation": f"Loaded reusable scene configuration {reuse.get('fingerprint', '')}.",
                "bounds_margin_percent": reused.get("bounds_margin_percent"),
            }
            if canonical_source:
                record["geometry"]["source_filename"] = canonical_source
                _write_json(IMPORT_ROOT / import_id / "import.json", record)
        else:
            deterministic = _deterministic_scene_edit_operations(instruction, context)
            raw = (
                deterministic
                if deterministic is not None
                else plan_scene_edits(instruction, context)
            )
            edited = (
                _apply_scene_edit_operations(current_objects, raw["operations"])
                if isinstance(raw.get("operations"), list)
                else raw.get("objects")
            )
    except (LlmApiError, ReuseConfigError) as exc:
        raise SceneImportError(str(exc), getattr(exc, "details", None)) from exc
    planned = _validate_selected_objects(edited, record["geometry"]["components"])
    result = {
        "objects": planned,
        "explanation": str(raw.get("explanation") or "Scene edit instruction applied.")[:1000],
    }
    if reuse is not None:
        result["geometry"] = record["geometry"]
    return result


def _deterministic_scene_edit_operations(
    instruction: str,
    context: dict[str, Any],
) -> dict[str, Any] | None:
    text = str(instruction).strip().lower()
    add_ground = re.search(r"(增加|添加|新建|创建|add|create).{0,160}(地面|地板|ground|floor)", text)
    whole_scene = re.search(
        r"(覆盖.{0,16}场景|整个场景|全场景|场景范围|长宽.{0,24}场景|scene.{0,16}(range|extent|bounds))",
        text,
    )
    if not add_ground or not whole_scene:
        return None
    bounds = context["scene_bounds_m"]
    thickness_match = re.search(r"(?:厚度|厚|thickness)\s*(?:为|是|=|:)?\s*([0-9]+(?:\.[0-9]+)?)\s*(m|米|cm|厘米|mm|毫米)?", text)
    thickness = float(thickness_match.group(1)) if thickness_match else 0.2
    if thickness_match and thickness_match.group(2) in {"cm", "厘米"}:
        thickness *= 0.01
    elif thickness_match and thickness_match.group(2) in {"mm", "毫米"}:
        thickness *= 0.001
    thickness = min(max(thickness, 0.001), 10.0)
    margin_match = re.search(r"(?:\+|加|增加|扩大|扩展|外扩|余量|margin|plus)\s*([0-9]+(?:\.[0-9]+)?)\s*%", text)
    if margin_match:
        margin_percent = min(max(float(margin_match.group(1)), 0.0), 100.0)
    else:
        margin_percent = 0.0
    x_min, x_max = (float(value) for value in bounds["x"])
    y_min, y_max = (float(value) for value in bounds["y"])
    z_min = float(bounds["z"][0])
    ratio = margin_percent / 100.0
    x_pad = max(x_max - x_min, 1.0) * ratio
    y_pad = max(y_max - y_min, 1.0) * ratio
    ground_x_min, ground_x_max = x_min - x_pad, x_max + x_pad
    ground_y_min, ground_y_max = y_min - y_pad, y_max + y_pad
    return {
        "operations": [{
        "op": "add_cuboid",
        "semantic_label": "ground",
        "material_type": "medium_dry_ground",
        "thickness_m": thickness,
        "center_m": [(ground_x_min + ground_x_max) / 2.0, (ground_y_min + ground_y_max) / 2.0, z_min - thickness / 2.0],
        "size_m": [max(ground_x_max - ground_x_min, 0.001), max(ground_y_max - ground_y_min, 0.001), thickness],
        "reasoning": f"Ground slab generated from the current scene bounds plus {margin_percent:.3g}% horizontal margin.",
        }],
        "explanation": f"Generated a ground slab from the current scene bounds plus {margin_percent:.3g}% explicit object margin.",
    }


def _apply_scene_edit_operations(
    current_objects: list[dict[str, Any]],
    operations: list[Any],
) -> list[dict[str, Any]]:
    objects = {item["component_id"]: dict(item) for item in current_objects}
    for index, operation in enumerate(operations):
        if not isinstance(operation, dict):
            raise SceneImportError("Each scene edit operation must be an object", index)
        action = _canonical_scene_edit_action(operation)
        operation = _normalize_scene_edit_fields(operation)
        if action == "delete":
            component_ids = operation.get("component_ids", [operation.get("component_id")])
            if not isinstance(component_ids, list):
                component_ids = [component_ids]
            for component_id in component_ids:
                objects.pop(str(component_id), None)
            continue
        if action == "update":
            component_ids = operation.get("component_ids", [operation.get("component_id")])
            if not isinstance(component_ids, list):
                component_ids = [component_ids]
            updates = {
                key: operation[key]
                for key in ("semantic_label", "material_type", "thickness_m", "center_m", "size_m")
                if key in operation
            }
            for component_id in component_ids:
                key = str(component_id)
                if key not in objects:
                    raise SceneImportError("Scene edit references an unknown component", key)
                objects[key].update(updates)
            continue
        if action == "add_cuboid":
            component_id = str(operation.get("component_id") or f"custom_{uuid.uuid4().hex[:12]}")
            if component_id in objects:
                raise SceneImportError("Scene edit creates a duplicate component ID", component_id)
            action_text = " ".join(str(operation.get(key, "")).lower() for key in ("op", "action", "operation", "type"))
            inferred_label = "ground" if any(token in action_text for token in ("ground", "floor")) else "ceiling" if "ceiling" in action_text else "custom_structure"
            inferred_material = "medium_dry_ground" if inferred_label == "ground" else "ceiling_board" if inferred_label == "ceiling" else "concrete"
            objects[component_id] = {
                "component_id": component_id,
                "primitive": "cuboid",
                "semantic_label": operation.get("semantic_label", inferred_label),
                "material_type": operation.get("material_type", inferred_material),
                "thickness_m": operation.get("thickness_m", 0.2),
                "center_m": operation.get("center_m"),
                "size_m": operation.get("size_m"),
                "confidence": 1.0,
                "reasoning": operation.get("reasoning", "Added from the user's scene edit instruction"),
            }
            continue
        raise SceneImportError(
            "Unsupported scene edit operation",
            {
                "index": index,
                "received": operation,
                "supported": ["add_cuboid", "update", "delete"],
            },
        )
    return list(objects.values())


def _canonical_scene_edit_action(operation: dict[str, Any]) -> str:
    raw = str(operation.get("op", operation.get("action", operation.get("operation", operation.get("type", ""))))).strip().lower()
    normalized = re.sub(r"[\s-]+", "_", raw)
    aliases = {
        "remove": "delete", "remove_object": "delete", "delete_object": "delete",
        "modify": "update", "edit": "update", "move": "update", "resize": "update", "update_object": "update",
        "add": "add_cuboid", "create": "add_cuboid", "add_box": "add_cuboid", "create_box": "add_cuboid",
        "add_cube": "add_cuboid", "create_cube": "add_cuboid", "create_cuboid": "add_cuboid",
        "add_ground": "add_cuboid", "add_floor": "add_cuboid", "add_ceiling": "add_cuboid",
    }
    if normalized in aliases:
        return aliases[normalized]
    if normalized.startswith(("add_", "create_")):
        return "add_cuboid"
    return normalized


def _normalize_scene_edit_fields(operation: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(operation)
    for nested_key in ("parameters", "object", "properties"):
        nested = normalized.get(nested_key)
        if isinstance(nested, dict):
            normalized = {**nested, **normalized}
    field_aliases = {
        "ids": "component_ids",
        "id": "component_id",
        "label": "semantic_label",
        "material": "material_type",
        "thickness": "thickness_m",
        "center": "center_m",
        "position": "center_m",
        "dimensions": "size_m",
        "size": "size_m",
    }
    for source, target in field_aliases.items():
        if target not in normalized and source in normalized:
            normalized[target] = normalized[source]
    for field in ("center_m", "size_m"):
        value = normalized.get(field)
        if isinstance(value, dict):
            normalized[field] = [value.get(axis) for axis in ("x", "y", "z")]
    return normalized


def build_scene_import(import_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    record = _load_import(import_id)
    import_dir = IMPORT_ROOT / import_id
    proposal = record["proposal"]
    selected_objects = payload.get("objects", proposal["objects"])
    objects = _validate_selected_objects(selected_objects, record["geometry"]["components"])
    try:
        bounds_margin_percent = float(payload.get("bounds_margin_percent", record.get("bounds_margin_percent", 0.0) or 0.0))
    except (TypeError, ValueError) as exc:
        raise SceneImportError("Scene boundary margin must be numeric") from exc
    if not math.isfinite(bounds_margin_percent) or not 0.0 <= bounds_margin_percent <= 100.0:
        raise SceneImportError("Scene boundary margin must be between 0 and 100 percent")
    component_by_id = {item["component_id"]: item for item in record["geometry"]["components"]}
    for item in objects:
        if item["component_id"] in component_by_id:
            item["geometry_role"] = _component_role(
                component_by_id[item["component_id"]],
                record["geometry"]["bounds_m"],
            )
        else:
            item["geometry_role"] = _semantic_geometry_role(item["semantic_label"])

    label = str(payload.get("label") or proposal.get("summary") or record["geometry"]["source_filename"]).strip()
    if not label:
        label = f"Imported scene {import_id[:8]}"
    label = label[:120]
    scene_id = f"custom_{import_id[:12]}"
    scene_dir = GENERATED_ROOT / scene_id
    if scene_dir.exists():
        shutil.rmtree(scene_dir)
    (scene_dir / "meshes").mkdir(parents=True, exist_ok=False)

    try:
        editable_objects, edited_bounds = _materialize_editable_objects(import_dir, scene_dir, objects)
        scene_bounds = edited_bounds
        scene_objects, merge_report = _prepare_sionna_objects(scene_dir, scene_dir, editable_objects)
        shutil.rmtree(scene_dir / "editable_meshes", ignore_errors=True)
        xml_path = scene_dir / "scene.xml"
        _write_scene_xml(xml_path, scene_objects)
        validation = _validate_sionna_scene(xml_path)
        defaults = _scene_defaults(scene_bounds)
        scene_config = {
            "source_filename": record["geometry"]["source_filename"],
            "bounds_margin_percent": bounds_margin_percent,
            "objects": objects,
        }
        scene_fingerprint = scene_config_fingerprint(scene_config)
        manifest = {
            "scene_id": scene_id,
            "label": label,
            "description": str(proposal.get("summary") or "Imported triangle-mesh scene"),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_import_id": import_id,
            "source_filename": record["geometry"]["source_filename"],
            "xml_file": "scene.xml",
            "bounds": scene_bounds,
            "geometry_bounds": edited_bounds,
            "bounds_margin_percent": bounds_margin_percent,
            "scene_fingerprint": scene_fingerprint,
            "defaults": defaults,
            "objects": scene_objects,
            "source_objects": objects,
            "mesh_merge": merge_report,
            "validation": validation,
        }
        _write_json(scene_dir / "manifest.json", manifest)
        _write_json(
            scene_dir / "conversion_report.json",
            {"geometry": record["geometry"], "proposal": proposal, "mesh_merge": merge_report},
        )
        shutil.copy2(import_dir / "preview.png", scene_dir / "preview.png")
    except Exception:
        shutil.rmtree(scene_dir, ignore_errors=True)
        raise

    record["status"] = "built"
    record["scene_id"] = scene_id
    record["selected_objects"] = objects
    record["bounds_margin_percent"] = bounds_margin_percent
    _write_json(import_dir / "import.json", record)
    return {
        "scene_id": scene_id,
        "manifest": manifest,
        "validation": validation,
        "reproducibility": build_scene_summary(scene_id, record["geometry"]["source_filename"], scene_config),
    }


def list_generated_scene_ids() -> list[str]:
    if not GENERATED_ROOT.exists():
        return []
    scenes = [path for path in GENERATED_ROOT.iterdir() if (path / "manifest.json").is_file()]
    scenes.sort(key=lambda path: (path / "manifest.json").stat().st_mtime, reverse=True)
    if GENERATED_SCENE_LIST_LIMIT >= 0:
        scenes = scenes[:GENERATED_SCENE_LIST_LIMIT]
    return [path.name for path in scenes]


def load_generated_manifest(scene_id: str) -> dict[str, Any] | None:
    if not re.fullmatch(r"custom_[a-f0-9]{12}", scene_id):
        return None
    path = GENERATED_ROOT / scene_id / "manifest.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def generated_scene_xml(scene_id: str) -> Path | None:
    manifest = load_generated_manifest(scene_id)
    if manifest is None:
        return None
    path = GENERATED_ROOT / scene_id / str(manifest.get("xml_file", "scene.xml"))
    return path if path.is_file() else None


def _read_mesh(data: bytes, suffix: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if suffix == ".stl":
        return _read_stl(data)
    if suffix == ".osm":
        return _read_osm(data)
    return _read_ply(data)


def _read_osm(data: bytes) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise SceneImportError("OSM XML is invalid", str(exc)) from exc
    if root.tag.rsplit("}", 1)[-1] != "osm":
        raise SceneImportError("Uploaded XML is not an OpenStreetMap OSM document")

    geographic_nodes: dict[str, tuple[float, float]] = {}
    for node in root.findall("node"):
        try:
            geographic_nodes[str(node.attrib["id"])] = (float(node.attrib["lat"]), float(node.attrib["lon"]))
        except (KeyError, TypeError, ValueError):
            continue
    if not geographic_nodes:
        raise SceneImportError("OSM extract contains no geographic nodes")

    latitudes = [item[0] for item in geographic_nodes.values()]
    longitudes = [item[1] for item in geographic_nodes.values()]
    declared_bounds: tuple[float, float, float, float] | None = None
    bounds_element = root.find("bounds")
    if bounds_element is not None:
        try:
            declared_bounds = (
                float(bounds_element.attrib["minlat"]),
                float(bounds_element.attrib["minlon"]),
                float(bounds_element.attrib["maxlat"]),
                float(bounds_element.attrib["maxlon"]),
            )
        except (KeyError, TypeError, ValueError):
            declared_bounds = None
    if declared_bounds is not None:
        minimum_latitude, minimum_longitude, maximum_latitude, maximum_longitude = declared_bounds
    else:
        minimum_latitude, maximum_latitude = min(latitudes), max(latitudes)
        minimum_longitude, maximum_longitude = min(longitudes), max(longitudes)
    latitude_origin = (minimum_latitude + maximum_latitude) / 2.0
    longitude_origin = (minimum_longitude + maximum_longitude) / 2.0
    earth_radius = 6_378_137.0
    longitude_scale = math.cos(math.radians(latitude_origin))

    def project(coordinate: tuple[float, float]) -> tuple[float, float]:
        latitude, longitude = coordinate
        x = earth_radius * math.radians(longitude - longitude_origin) * longitude_scale
        y = earth_radius * math.radians(latitude - latitude_origin)
        return x, y

    projected_nodes = {node_id: project(coordinate) for node_id, coordinate in geographic_nodes.items()}
    relation_way_tags: dict[str, dict[str, str]] = {}
    relation_count = 0
    for relation in root.findall("relation"):
        relation_tags = {str(tag.attrib.get("k", "")): str(tag.attrib.get("v", "")) for tag in relation.findall("tag")}
        if not relation_tags.get("building") or relation_tags.get("building") == "no":
            continue
        relation_count += 1
        for member in relation.findall("member"):
            if member.attrib.get("type") != "way" or member.attrib.get("role", "outer") not in {"", "outer"}:
                continue
            reference = str(member.attrib.get("ref", ""))
            if not reference:
                continue
            relation_way_tags.setdefault(reference, {}).update(relation_tags)
    vertices_parts: list[np.ndarray] = []
    faces_parts: list[np.ndarray] = []
    building_count = 0
    skipped_buildings = 0
    vertex_offset = 0
    building_xy_points: list[tuple[float, float]] = []
    building_metadata: list[dict[str, Any]] = []
    height_sources: dict[str, int] = {}
    for way in root.findall("way"):
        way_id = str(way.attrib.get("id", ""))
        tags = {str(tag.attrib.get("k", "")): str(tag.attrib.get("v", "")) for tag in way.findall("tag")}
        if way_id in relation_way_tags:
            tags = {**relation_way_tags[way_id], **tags}
        if not tags.get("building") or tags.get("building") == "no":
            continue
        node_ids = [str(reference.attrib.get("ref", "")) for reference in way.findall("nd")]
        if len(node_ids) >= 2 and node_ids[0] == node_ids[-1]:
            node_ids.pop()
        footprint = [projected_nodes[node_id] for node_id in node_ids if node_id in projected_nodes]
        footprint = _dedupe_polygon_points(footprint)
        if len(footprint) < 3:
            skipped_buildings += 1
            continue
        minimum_height, height, height_source, levels = _osm_building_vertical_extent(tags)
        try:
            building_vertices, building_faces = _extrude_polygon(footprint, minimum_height, height)
        except SceneImportError:
            skipped_buildings += 1
            continue
        vertices_parts.append(building_vertices)
        faces_parts.append(building_faces + vertex_offset)
        vertex_offset += len(building_vertices)
        building_xy_points.extend(footprint)
        building_count += 1
        height_sources[height_source] = height_sources.get(height_source, 0) + 1
        building_metadata.append(
            {
                "osm_way_id": way_id,
                "building": tags.get("building", "yes"),
                "height_m": round(float(height), 3),
                "min_height_m": round(float(minimum_height), 3),
                "levels": round(float(levels), 3) if levels is not None else None,
                "height_source": height_source,
            }
        )

    if not building_count:
        raise SceneImportError(
            "OSM extract contains no supported closed building ways",
            {"hint": "Select an area containing building=* features or use a smaller urban extract."},
        )

    if declared_bounds is not None:
        projected_extent = np.asarray(
            [
                project((minimum_latitude, minimum_longitude)),
                project((maximum_latitude, maximum_longitude)),
            ],
            dtype=np.float64,
        )
    else:
        projected_extent = np.asarray(building_xy_points, dtype=np.float64)
    minimum_xy = np.min(projected_extent, axis=0)
    maximum_xy = np.max(projected_extent, axis=0)
    span = np.maximum(maximum_xy - minimum_xy, 1.0)
    margin = max(float(np.max(span)) * 0.02, 2.0)
    x0, y0 = minimum_xy - margin
    x1, y1 = maximum_xy + margin
    ground_vertices = np.asarray([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]], dtype=np.float64)
    ground_faces = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    vertices_parts.append(ground_vertices)
    faces_parts.append(ground_faces + vertex_offset)

    return (
        np.concatenate(vertices_parts, axis=0),
        np.concatenate(faces_parts, axis=0),
        {
            "encoding": "osm_xml",
            "projection": "local_equirectangular_m",
            "origin_lat_lon": [latitude_origin, longitude_origin],
            "geographic_bounds": [minimum_longitude, minimum_latitude, maximum_longitude, maximum_latitude],
            "building_count": building_count,
            "skipped_building_ways": skipped_buildings,
            "skipped_multipolygon_relations": relation_count,
            "relation_tagged_way_count": len(relation_way_tags),
            "node_count": len(geographic_nodes),
            "default_level_height_m": OSM_LEVEL_HEIGHT_M,
            "height_sources": height_sources,
            "buildings": building_metadata[:500],
        },
    )


def _osm_number(value: Any, default: float) -> float:
    match = re.search(r"[-+]?\d+(?:\.\d+)?", str(value or ""))
    if not match:
        return default
    try:
        return float(match.group(0))
    except ValueError:
        return default


def _osm_length(value: Any, default: float) -> float:
    text = str(value or "").strip().lower()
    number = _osm_number(text, default)
    if "ft" in text or "feet" in text or "foot" in text:
        return number * 0.3048
    return number


def _osm_building_vertical_extent(tags: dict[str, str]) -> tuple[float, float, str, float | None]:
    minimum_height = _osm_length(tags.get("min_height"), 0.0)
    if "building:min_level" in tags and minimum_height <= 0:
        minimum_height = max(_osm_number(tags.get("building:min_level"), 0.0), 0.0) * OSM_LEVEL_HEIGHT_M

    explicit_height = _osm_length(
        tags.get("height")
        or tags.get("building:height")
        or tags.get("est_height"),
        0.0,
    )
    if explicit_height > minimum_height + 0.25:
        return minimum_height, explicit_height, "height", None

    levels = _osm_number(tags.get("building:levels"), 0.0)
    if levels > 0:
        roof_levels = max(_osm_number(tags.get("roof:levels"), 0.0), 0.0)
        roof_height = max(_osm_length(tags.get("roof:height"), 0.0), 0.0)
        height = minimum_height + levels * OSM_LEVEL_HEIGHT_M + max(roof_height, roof_levels * OSM_LEVEL_HEIGHT_M * 0.55)
        return minimum_height, height, "building:levels", levels

    building_type = str(tags.get("building") or "yes").strip().lower()
    inferred_levels = OSM_DEFAULT_LEVELS_BY_BUILDING.get(building_type, 3.0)
    height = minimum_height + inferred_levels * OSM_LEVEL_HEIGHT_M
    return minimum_height, height, "estimated_by_building_type", inferred_levels


def _dedupe_polygon_points(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    output: list[tuple[float, float]] = []
    for point in points:
        if not output or math.dist(point, output[-1]) > 1e-5:
            output.append(point)
    if len(output) > 2 and math.dist(output[0], output[-1]) <= 1e-5:
        output.pop()
    return output


def _extrude_polygon(
    footprint: list[tuple[float, float]],
    minimum_height: float,
    height: float,
) -> tuple[np.ndarray, np.ndarray]:
    polygon = np.asarray(footprint, dtype=np.float64)
    signed_area = 0.5 * float(
        np.sum(polygon[:, 0] * np.roll(polygon[:, 1], -1) - np.roll(polygon[:, 0], -1) * polygon[:, 1])
    )
    if abs(signed_area) <= 1e-8:
        raise SceneImportError("OSM building footprint is degenerate")
    if signed_area < 0:
        polygon = polygon[::-1]
    roof_triangles = _triangulate_polygon_2d(polygon)
    count = len(polygon)
    bottom = np.column_stack([polygon, np.full(count, minimum_height)])
    top = np.column_stack([polygon, np.full(count, max(height, minimum_height + 0.5))])
    vertices = np.concatenate([bottom, top], axis=0)
    faces: list[tuple[int, int, int]] = []
    for a, b, c in roof_triangles:
        faces.append((a + count, b + count, c + count))
        faces.append((c, b, a))
    for index in range(count):
        following = (index + 1) % count
        faces.extend(
            [
                (index, following, following + count),
                (index, following + count, index + count),
            ]
        )
    return vertices, np.asarray(faces, dtype=np.int64)


def _triangulate_polygon_2d(polygon: np.ndarray) -> list[tuple[int, int, int]]:
    remaining = list(range(len(polygon)))
    triangles: list[tuple[int, int, int]] = []
    guard = 0
    while len(remaining) > 3 and guard < len(polygon) ** 2:
        clipped = False
        for offset, current in enumerate(remaining):
            previous = remaining[offset - 1]
            following = remaining[(offset + 1) % len(remaining)]
            a, b, c = polygon[[previous, current, following]]
            cross = float(np.cross(b - a, c - b))
            if cross <= 1e-10:
                continue
            if any(
                _point_in_triangle_2d(polygon[index], a, b, c)
                for index in remaining
                if index not in {previous, current, following}
            ):
                continue
            triangles.append((previous, current, following))
            remaining.pop(offset)
            clipped = True
            break
        if not clipped:
            break
        guard += 1
    if len(remaining) == 3:
        triangles.append(tuple(remaining))
    if len(triangles) != len(polygon) - 2:
        raise SceneImportError("OSM building footprint could not be triangulated")
    return triangles


def _point_in_triangle_2d(point: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    def cross(left: np.ndarray, middle: np.ndarray, right: np.ndarray) -> float:
        return float(np.cross(middle - left, right - left))

    epsilon = 1e-9
    return cross(a, b, point) >= -epsilon and cross(b, c, point) >= -epsilon and cross(c, a, point) >= -epsilon


def _read_stl(data: bytes) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if len(data) >= 84:
        triangle_count = struct.unpack_from("<I", data, 80)[0]
        if 84 + triangle_count * 50 == len(data):
            triangles = np.empty((triangle_count, 3, 3), dtype=np.float64)
            for index in range(triangle_count):
                values = struct.unpack_from("<12fH", data, 84 + index * 50)
                triangles[index] = np.asarray(values[3:12], dtype=np.float64).reshape(3, 3)
            vertices, faces = _deduplicate_triangles(triangles)
            return vertices, faces, {"encoding": "binary", "declared_triangles": int(triangle_count)}

    text = data.decode("utf-8", errors="replace")
    matches = re.findall(
        r"vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)",
        text,
        flags=re.IGNORECASE,
    )
    if not matches or len(matches) % 3:
        raise SceneImportError("STL file is neither valid binary STL nor supported ASCII STL")
    triangles = np.asarray(matches, dtype=np.float64).reshape(-1, 3, 3)
    vertices, faces = _deduplicate_triangles(triangles)
    return vertices, faces, {"encoding": "ascii", "declared_triangles": int(len(faces))}


def _deduplicate_triangles(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = triangles.reshape(-1, 3)
    rounded = np.round(flat, decimals=9)
    vertices, inverse = np.unique(rounded, axis=0, return_inverse=True)
    return vertices.astype(np.float64), inverse.reshape(-1, 3).astype(np.int64)


def _read_ply(data: bytes) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    marker = b"end_header"
    marker_index = data.find(marker)
    if marker_index < 0:
        raise SceneImportError("PLY header is missing end_header")
    line_end = data.find(b"\n", marker_index)
    if line_end < 0:
        line_end = marker_index + len(marker)
    else:
        line_end += 1
    header = data[:line_end].decode("ascii", errors="strict").replace("\r", "").splitlines()
    format_line = next((line for line in header if line.startswith("format ")), "")
    vertex_count = _ply_element_count(header, "vertex")
    face_count = _ply_element_count(header, "face")
    vertex_properties = _ply_vertex_properties(header)
    xyz_indices = [_property_index(vertex_properties, axis) for axis in ("x", "y", "z")]

    if format_line == "format binary_little_endian 1.0":
        vertices, faces = _read_binary_ply_body(data[line_end:], vertex_count, face_count, vertex_properties, xyz_indices)
        encoding = "binary_little_endian"
    elif format_line == "format ascii 1.0":
        vertices, faces = _read_ascii_ply_body(data[line_end:], vertex_count, face_count, xyz_indices)
        encoding = "ascii"
    else:
        raise SceneImportError("First-version PLY imports support ASCII and binary little-endian files")
    return vertices, faces, {"encoding": encoding, "declared_vertices": vertex_count, "declared_faces": face_count}


def _ply_element_count(header: list[str], name: str) -> int:
    line = next((line for line in header if line.startswith(f"element {name} ")), None)
    return int(line.split()[2]) if line else 0


def _ply_vertex_properties(header: list[str]) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    active = False
    for line in header:
        if line.startswith("element vertex "):
            active = True
            continue
        if line.startswith("element "):
            active = False
        if active and line.startswith("property "):
            parts = line.split()
            if len(parts) != 3:
                raise SceneImportError("List properties are not supported on PLY vertices")
            result.append((parts[1], parts[2]))
    return result


def _property_index(properties: list[tuple[str, str]], name: str) -> int:
    for index, (_, property_name) in enumerate(properties):
        if property_name == name:
            return index
    raise SceneImportError(f"PLY vertex property '{name}' is required")


def _read_binary_ply_body(
    body: bytes,
    vertex_count: int,
    face_count: int,
    properties: list[tuple[str, str]],
    xyz_indices: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    scalar_formats = {
        "char": "b", "int8": "b", "uchar": "B", "uint8": "B",
        "short": "h", "int16": "h", "ushort": "H", "uint16": "H",
        "int": "i", "int32": "i", "uint": "I", "uint32": "I",
        "float": "f", "float32": "f", "double": "d", "float64": "d",
    }
    try:
        vertex_format = "<" + "".join(scalar_formats[data_type] for data_type, _ in properties)
    except KeyError as exc:
        raise SceneImportError("PLY contains an unsupported vertex scalar type", str(exc)) from exc
    stride = struct.calcsize(vertex_format)
    vertex_bytes = vertex_count * stride
    if len(body) < vertex_bytes:
        raise SceneImportError("PLY vertex data is truncated")
    vertices = np.empty((vertex_count, 3), dtype=np.float64)
    for index in range(vertex_count):
        values = struct.unpack_from(vertex_format, body, index * stride)
        vertices[index] = [values[position] for position in xyz_indices]

    offset = vertex_bytes
    faces: list[tuple[int, int, int]] = []
    for _ in range(face_count):
        if offset >= len(body):
            raise SceneImportError("PLY face data is truncated")
        count = body[offset]
        offset += 1
        needed = count * 4
        if offset + needed > len(body):
            raise SceneImportError("PLY face indices are truncated")
        indices = struct.unpack_from("<" + "I" * count, body, offset)
        offset += needed
        faces.extend(_triangulate_face(indices))
    return vertices, np.asarray(faces, dtype=np.int64).reshape(-1, 3)


def _read_ascii_ply_body(
    body: bytes,
    vertex_count: int,
    face_count: int,
    xyz_indices: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    lines = body.decode("utf-8", errors="strict").splitlines()
    if len(lines) < vertex_count + face_count:
        raise SceneImportError("ASCII PLY body is truncated")
    vertices = np.asarray(
        [[float(lines[index].split()[position]) for position in xyz_indices] for index in range(vertex_count)],
        dtype=np.float64,
    )
    faces: list[tuple[int, int, int]] = []
    for line in lines[vertex_count : vertex_count + face_count]:
        values = [int(value) for value in line.split()]
        count = values[0]
        faces.extend(_triangulate_face(values[1 : 1 + count]))
    return vertices, np.asarray(faces, dtype=np.int64).reshape(-1, 3)


def _triangulate_face(indices: Any) -> list[tuple[int, int, int]]:
    values = list(indices)
    if len(values) < 3:
        return []
    return [(values[0], values[index], values[index + 1]) for index in range(1, len(values) - 1)]


def _normalize_coordinates(vertices: np.ndarray, unit: str, up_axis: str) -> tuple[np.ndarray, dict[str, Any]]:
    scales = {"m": 1.0, "cm": 0.01, "mm": 0.001}
    if unit not in scales:
        raise SceneImportError("Unit must be one of m, cm, or mm")
    if up_axis not in {"x", "y", "z"}:
        raise SceneImportError("Up axis must be x, y, or z")
    result = np.asarray(vertices, dtype=np.float64) * scales[unit]
    if not np.all(np.isfinite(result)):
        raise SceneImportError("Mesh contains non-finite vertex coordinates")
    if up_axis == "x":
        result = result[:, [1, 2, 0]] * np.asarray([1.0, -1.0, 1.0])
    elif up_axis == "y":
        result = result[:, [0, 2, 1]] * np.asarray([1.0, -1.0, 1.0])
    translation = -np.min(result, axis=0)
    result = result + translation
    return result, {"scale_to_m": scales[unit], "up_axis_to_z": up_axis, "translation_m": translation.tolist()}


def _clean_mesh(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    if len(vertices) == 0 or len(faces) == 0:
        raise SceneImportError("Mesh has no vertices or faces")
    if np.min(faces) < 0 or np.max(faces) >= len(vertices):
        raise SceneImportError("Mesh contains out-of-range face indices")
    repeated = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])
    triangles = vertices[faces]
    area2 = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    degenerate = repeated | (area2 <= 1e-12)
    cleaned_faces = faces[~degenerate]
    if len(cleaned_faces) == 0:
        raise SceneImportError("All mesh faces are degenerate")
    used = np.unique(cleaned_faces.reshape(-1))
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return vertices[used], remap[cleaned_faces], {
        "removed_degenerate_faces": int(np.count_nonzero(degenerate)),
        "removed_unused_vertices": int(len(vertices) - len(used)),
    }


def _split_components(vertices: np.ndarray, faces: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    vertex_faces: list[list[int]] = [[] for _ in range(len(vertices))]
    for face_index, face in enumerate(faces):
        for vertex_index in face:
            vertex_faces[int(vertex_index)].append(face_index)
    unvisited = set(range(len(faces)))
    components: list[tuple[np.ndarray, np.ndarray]] = []
    while unvisited:
        start = unvisited.pop()
        queue = deque([start])
        face_indices = [start]
        while queue:
            current = queue.popleft()
            for vertex_index in faces[current]:
                for neighbor in vertex_faces[int(vertex_index)]:
                    if neighbor in unvisited:
                        unvisited.remove(neighbor)
                        queue.append(neighbor)
                        face_indices.append(neighbor)
        component_faces = faces[np.asarray(face_indices, dtype=np.int64)]
        used = np.unique(component_faces.reshape(-1))
        remap = np.full(len(vertices), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        components.append((vertices[used], remap[component_faces]))
    components.sort(key=lambda item: len(item[1]), reverse=True)
    return components


def _component_stats(component_id: str, vertices: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    bounds = _bounds(vertices)
    triangles = vertices[faces]
    area = 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
    ).sum()
    return {
        "component_id": component_id,
        "vertex_count": int(len(vertices)),
        "triangle_count": int(len(faces)),
        "bounds_m": bounds,
        "centroid_m": np.mean(vertices, axis=0).round(6).tolist(),
        "surface_area_m2": round(float(area), 6),
    }


def _bounds(vertices: np.ndarray) -> dict[str, list[float]]:
    minimum = np.min(vertices, axis=0)
    maximum = np.max(vertices, axis=0)
    return {
        "x": [float(minimum[0]), float(maximum[0])],
        "y": [float(minimum[1]), float(maximum[1])],
        "z": [float(minimum[2]), float(maximum[2])],
    }


def _render_preview(components: list[tuple[np.ndarray, np.ndarray]], output: Path) -> str:
    colors = [
        (65, 105, 225, 155), (239, 108, 86, 155), (69, 179, 157, 155),
        (245, 166, 35, 155), (139, 92, 246, 155), (42, 157, 143, 155),
        (231, 111, 81, 155), (76, 114, 176, 155),
    ]
    canvas_width, canvas_height = 1800, 620
    image = Image.new("RGBA", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(image, "RGBA")
    title_font = _preview_font(30)
    view_font = _preview_font(23)
    views = [((0, 1), "Top (X-Y)"), ((0, 2), "Front (X-Z)"), ((1, 2), "Side (Y-Z)")]
    all_vertices = np.concatenate([vertices for vertices, _ in components], axis=0)
    minimum = np.min(all_vertices, axis=0)
    maximum = np.max(all_vertices, axis=0)
    triangle_budget = max(1, MAX_PREVIEW_TRIANGLES // max(len(components), 1))
    preview_items = []
    for index, (vertices, faces) in enumerate(components):
        sample_faces = faces
        if len(sample_faces) > triangle_budget:
            positions = np.linspace(0, len(sample_faces) - 1, triangle_budget, dtype=int)
            sample_faces = sample_faces[positions]
        preview_items.append((vertices[sample_faces], colors[index % len(colors)]))
    panel_width = canvas_width // 3
    for panel_index, (dimensions, title) in enumerate(views):
        panel_left = panel_index * panel_width
        plot_left, plot_top = panel_left + 44, 116
        plot_width, plot_height = panel_width - 78, canvas_height - 168
        first, second = dimensions
        first_span = max(float(maximum[first] - minimum[first]), 1.0)
        second_span = max(float(maximum[second] - minimum[second]), 1.0)
        scale = min(plot_width / first_span, plot_height / second_span)
        rendered_width = first_span * scale
        rendered_height = second_span * scale
        offset_x = plot_left + (plot_width - rendered_width) / 2.0
        offset_y = plot_top + (plot_height - rendered_height) / 2.0

        def project(points: np.ndarray) -> list[tuple[float, float]]:
            return [
                (
                    offset_x + (float(point[first]) - float(minimum[first])) * scale,
                    offset_y + rendered_height - (float(point[second]) - float(minimum[second])) * scale,
                )
                for point in points
            ]

        for polygons, color in preview_items:
            for polygon in polygons:
                projected = project(polygon)
                draw.polygon(projected, fill=color, outline=(31, 41, 55, 90))
        draw.rectangle(
            [offset_x, offset_y, offset_x + rendered_width, offset_y + rendered_height],
            outline=(100, 116, 139, 180), width=2,
        )
        draw.text((panel_left + panel_width / 2.0, 82), title, fill=(15, 23, 42, 255), anchor="ma", font=view_font)
    draw.text(
        (canvas_width / 2.0, 28), "Imported mesh preview",
        fill=(15, 23, 42, 255), anchor="ma", font=title_font,
    )
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG", optimize=True)
    png = buffer.getvalue()
    output.write_bytes(png)
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _preview_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "arial.ttf",
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "segoeui.ttf",
    ]
    for candidate in candidates:
        try:
            if candidate.exists():
                return ImageFont.truetype(str(candidate), size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _model_geometry_summary(geometry: dict[str, Any]) -> dict[str, Any]:
    bounds = geometry["bounds_m"]
    grouped: dict[str, list[dict[str, Any]]] = {role: [] for role in ("floor", "wall", "furniture", "object")}
    for component in geometry["components"]:
        role = _component_role(component, bounds)
        grouped[role].append(component)

    samples: list[dict[str, Any]] = []
    roles = [role for role, items in grouped.items() if items]
    per_role = max(1, MAX_MODEL_COMPONENT_SAMPLES // max(len(roles), 1))
    for role in roles:
        items = sorted(grouped[role], key=lambda item: item["surface_area_m2"], reverse=True)
        for component in items[:per_role]:
            samples.append(
                {
                    "component_id": component["component_id"],
                    "geometry_role": role,
                    "bounds_m": component["bounds_m"],
                    "centroid_m": component["centroid_m"],
                    "triangle_count": component["triangle_count"],
                    "surface_area_m2": component["surface_area_m2"],
                }
            )
    return {
        "source_filename": geometry["source_filename"],
        "description": geometry["description"],
        "bounds_m": bounds,
        "vertex_count": geometry["vertex_count"],
        "triangle_count": geometry["triangle_count"],
        "component_count": geometry["component_count"],
        "geometry_role_counts": {role: len(items) for role, items in grouped.items() if items},
        "representative_components": samples[:MAX_MODEL_COMPONENT_SAMPLES],
        "analysis_note": (
            "The full mesh is retained locally. Representative components are sent to the model so large scenes "
            "do not require one generated JSON object per disconnected mesh component."
        ),
    }


def _component_role(component: dict[str, Any], scene_bounds: dict[str, list[float]]) -> str:
    bounds = component["bounds_m"]
    dimensions = np.asarray(
        [bounds[axis][1] - bounds[axis][0] for axis in ("x", "y", "z")],
        dtype=float,
    )
    scene_dimensions = np.asarray(
        [scene_bounds[axis][1] - scene_bounds[axis][0] for axis in ("x", "y", "z")],
        dtype=float,
    )
    horizontal_span = max(dimensions[0], dimensions[1])
    horizontal_minor = min(dimensions[0], dimensions[1])
    scene_horizontal = max(scene_dimensions[0], scene_dimensions[1], 1e-6)
    thin_limit = max(0.08, scene_horizontal * 0.012)
    if dimensions[2] <= thin_limit and horizontal_span >= scene_horizontal * 0.35:
        return "floor"
    if dimensions[2] >= max(0.8, scene_dimensions[2] * 0.35) and horizontal_minor <= thin_limit * 2.0:
        return "wall"
    if dimensions[2] <= max(2.5, scene_dimensions[2] * 0.75) and horizontal_span <= scene_horizontal * 0.2:
        return "furniture"
    return "object"


def _normalize_proposal(
    raw: dict[str, Any],
    components: list[dict[str, Any]],
    scene_bounds: dict[str, list[float]],
) -> dict[str, Any]:
    raw_objects = raw.get("objects") if isinstance(raw.get("objects"), list) else []
    by_id = {str(item.get("component_id")): item for item in raw_objects if isinstance(item, dict)}
    raw_categories = raw.get("category_materials") if isinstance(raw.get("category_materials"), dict) else {}
    defaults = {
        "floor": {"semantic_label": "floor_or_ceiling", "material_type": "concrete", "thickness_m": 0.2},
        "wall": {"semantic_label": "wall", "material_type": "concrete", "thickness_m": 0.2},
        "furniture": {"semantic_label": "furniture", "material_type": "wood", "thickness_m": 0.05},
        "object": {"semantic_label": "scene_object", "material_type": "concrete", "thickness_m": 0.1},
    }
    objects: list[dict[str, Any]] = []
    for component in components:
        component_id = component["component_id"]
        role = _component_role(component, scene_bounds)
        category = raw_categories.get(role) if isinstance(raw_categories.get(role), dict) else {}
        item = {**defaults[role], **category, **by_id.get(component_id, {})}
        material = str(item.get("material_type", "concrete"))
        if material not in ITU_MATERIALS:
            material = "concrete"
        try:
            thickness = float(item.get("thickness_m", 0.2))
        except (TypeError, ValueError):
            thickness = 0.2
        try:
            confidence = float(item.get("confidence", 0.35))
        except (TypeError, ValueError):
            confidence = 0.35
        objects.append(
            {
                "component_id": component_id,
                "semantic_label": str(item.get("semantic_label") or defaults[role]["semantic_label"])[:80],
                "material_type": material,
                "thickness_m": min(max(thickness, 0.001), 10.0),
                "confidence": min(max(confidence, 0.0), 1.0),
                "reasoning": str(
                    item.get("reasoning")
                    or f"Applied the model or local geometry default for the '{role}' component class."
                )[:500],
                "mesh_file": component["mesh_file"],
                "geometry_role": role,
            }
        )
    return {
        "scene_type": str(raw.get("scene_type") or "unknown")[:80],
        "summary": str(raw.get("summary") or "Imported triangle-mesh scene")[:500],
        "category_materials": raw_categories,
        "objects": objects,
    }


def _validate_selected_objects(items: Any, components: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        raise SceneImportError("objects must be a list")
    expected = {component["component_id"]: component for component in components}
    selected: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            raise SceneImportError("Each object selection must be a JSON object")
        component_id = str(item.get("component_id", ""))
        is_custom = component_id.startswith("custom_")
        if (component_id not in expected and not is_custom) or component_id in selected:
            raise SceneImportError("Object IDs must be imported component IDs or unique custom_* IDs", component_id)
        if is_custom and not re.fullmatch(r"custom_[A-Za-z0-9_-]{1,64}", component_id):
            raise SceneImportError("Custom object ID is invalid", component_id)
        material = str(item.get("material_type", ""))
        if material not in ITU_MATERIALS:
            raise SceneImportError("Unsupported ITU material", material)
        try:
            thickness = float(item.get("thickness_m"))
        except (TypeError, ValueError) as exc:
            raise SceneImportError("Material thickness must be numeric", component_id) from exc
        if not 0.001 <= thickness <= 10.0:
            raise SceneImportError("Material thickness must be between 0.001 and 10 meters", component_id)
        source = expected.get(component_id)
        default_center, default_size = _component_center_size(source) if source else ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        center = _validate_vector3(item.get("center_m", item.get("position_m")), default_center, "center_m", component_id)
        size = _validate_vector3(item.get("size_m"), default_size, "size_m", component_id, positive=True)
        selected[component_id] = {
            "component_id": component_id,
            "semantic_label": str(item.get("semantic_label") or component_id)[:80],
            "material_type": material,
            "thickness_m": thickness,
            "confidence": float(item.get("confidence", 1.0)),
            "reasoning": str(item.get("reasoning") or "User confirmed")[:500],
            "source_mesh_file": source["mesh_file"] if source else None,
            "primitive": "source_mesh" if source else "cuboid",
            "center_m": center,
            "size_m": size,
        }
    if not selected:
        raise SceneImportError("At least one scene object must remain")
    if len(selected) > MAX_EDITABLE_SCENE_OBJECTS:
        raise SceneImportError("Scene contains too many editable objects", {"limit": MAX_EDITABLE_SCENE_OBJECTS})
    ordered = [selected[item["component_id"]] for item in components if item["component_id"] in selected]
    ordered.extend(item for key, item in selected.items() if key not in expected)
    return ordered


def _component_center_size(component: dict[str, Any]) -> tuple[list[float], list[float]]:
    bounds = component["bounds_m"]
    center = [(float(bounds[axis][0]) + float(bounds[axis][1])) / 2.0 for axis in ("x", "y", "z")]
    size = [max(float(bounds[axis][1]) - float(bounds[axis][0]), 1e-3) for axis in ("x", "y", "z")]
    return center, size


def _validate_vector3(
    raw: Any,
    default: list[float],
    field: str,
    component_id: str,
    *,
    positive: bool = False,
) -> list[float]:
    values = raw if isinstance(raw, (list, tuple)) and len(raw) >= 3 else default
    try:
        result = [float(values[index]) for index in range(3)]
    except (TypeError, ValueError, IndexError) as exc:
        raise SceneImportError(f"{field} must contain three numeric values", component_id) from exc
    if not all(math.isfinite(value) for value in result):
        raise SceneImportError(f"{field} values must be finite", component_id)
    if positive and (any(value < 1e-3 for value in result) or any(value > 100_000.0 for value in result)):
        raise SceneImportError("Object sizes must be between 0.001 and 100000 meters", component_id)
    return result


def _semantic_geometry_role(label: str) -> str:
    normalized = str(label).strip().lower()
    if any(token in normalized for token in ("ground", "floor", "地面", "地板")):
        return "floor"
    if any(token in normalized for token in ("ceiling", "天花板", "顶棚")):
        return "ceiling"
    if any(token in normalized for token in ("wall", "building", "墙", "建筑")):
        return "wall"
    return "object"


def _materialize_editable_objects(
    import_dir: Path,
    scene_dir: Path,
    objects: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    editable_dir = scene_dir / "editable_meshes"
    editable_dir.mkdir(parents=True, exist_ok=False)
    output: list[dict[str, Any]] = []
    vertices_for_bounds: list[np.ndarray] = []
    for item in objects:
        if item["primitive"] == "source_mesh":
            source = import_dir / str(item["source_mesh_file"])
            vertices, faces, _ = _read_ply(source.read_bytes())
            source_bounds = _bounds(vertices)
            source_center = np.asarray(
                [(source_bounds[axis][0] + source_bounds[axis][1]) / 2.0 for axis in ("x", "y", "z")],
                dtype=float,
            )
            source_size = np.asarray(
                [max(source_bounds[axis][1] - source_bounds[axis][0], 1e-3) for axis in ("x", "y", "z")],
                dtype=float,
            )
            scale = np.asarray(item["size_m"], dtype=float) / source_size
            vertices = (vertices - source_center) * scale + np.asarray(item["center_m"], dtype=float)
        else:
            vertices, faces = _cuboid_mesh(item["center_m"], item["size_m"])
        mesh_name = f"{item['component_id']}.ply"
        relative = f"editable_meshes/{mesh_name}"
        _write_binary_ply(scene_dir / relative, vertices, faces)
        output.append({**item, "mesh_file": relative})
        vertices_for_bounds.append(vertices)
    return output, _bounds(np.concatenate(vertices_for_bounds, axis=0))


def _cuboid_mesh(center: list[float], size: list[float]) -> tuple[np.ndarray, np.ndarray]:
    half = np.asarray(size, dtype=float) / 2.0
    cx, cy, cz = np.asarray(center, dtype=float)
    hx, hy, hz = half
    vertices = np.asarray(
        [
            [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
        ],
        dtype=float,
    )
    faces = np.asarray(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return vertices, faces


def _prepare_sionna_objects(
    import_dir: Path,
    scene_dir: Path,
    objects: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if len(objects) <= MAX_SIONNA_SCENE_OBJECTS:
        scene_objects: list[dict[str, Any]] = []
        for item in objects:
            source = import_dir / item["mesh_file"]
            mesh_file = f"meshes/{item['component_id']}.ply"
            destination = scene_dir / mesh_file
            if source.resolve() != destination.resolve():
                shutil.copy2(source, destination)
            scene_objects.append({**item, "mesh_file": mesh_file})
        return scene_objects, {
            "applied": False,
            "source_object_count": len(objects),
            "sionna_object_count": len(objects),
        }

    grouped: dict[tuple[str, str, float], list[dict[str, Any]]] = {}
    for item in objects:
        key = (
            str(item.get("geometry_role") or "object"),
            item["material_type"],
            round(float(item["thickness_m"]), 6),
        )
        grouped.setdefault(key, []).append(item)

    scene_objects: list[dict[str, Any]] = []
    for index, ((role, material, thickness), members) in enumerate(grouped.items()):
        vertices_parts: list[np.ndarray] = []
        faces_parts: list[np.ndarray] = []
        vertex_offset = 0
        for member in members:
            vertices, faces, _ = _read_ply((import_dir / member["mesh_file"]).read_bytes())
            vertices_parts.append(vertices)
            faces_parts.append(faces + vertex_offset)
            vertex_offset += len(vertices)
        merged_vertices = np.concatenate(vertices_parts, axis=0)
        merged_faces = np.concatenate(faces_parts, axis=0)
        component_id = f"merged_{index:03d}_{role}"
        mesh_file = f"meshes/{component_id}.ply"
        _write_binary_ply(scene_dir / mesh_file, merged_vertices, merged_faces)
        scene_objects.append(
            {
                "component_id": component_id,
                "semantic_label": role,
                "material_type": material,
                "thickness_m": thickness,
                "confidence": min(float(member.get("confidence", 1.0)) for member in members),
                "reasoning": f"Merged {len(members)} disconnected {role} components with identical radio material.",
                "mesh_file": mesh_file,
                "geometry_role": role,
                "source_component_ids": [item["component_id"] for item in members],
            }
        )
    return scene_objects, {
        "applied": True,
        "source_object_count": len(objects),
        "sionna_object_count": len(scene_objects),
        "groups": [
            {
                "component_id": item["component_id"],
                "geometry_role": item["geometry_role"],
                "material_type": item["material_type"],
                "source_component_count": len(item["source_component_ids"]),
            }
            for item in scene_objects
        ],
    }


def _write_scene_xml(path: Path, objects: list[dict[str, Any]]) -> None:
    root = ET.Element("scene", {"version": "2.1.0"})
    for item in objects:
        material_id = f"material-{item['component_id']}"
        bsdf = ET.SubElement(root, "bsdf", {"type": "itu-radio-material", "id": material_id})
        ET.SubElement(bsdf, "string", {"name": "type", "value": item["material_type"]})
        ET.SubElement(bsdf, "float", {"name": "thickness", "value": f"{item['thickness_m']:.6g}"})
    for item in objects:
        shape = ET.SubElement(root, "shape", {"type": "ply", "id": f"mesh-{item['component_id']}"})
        mesh_path = (path.parent / item["mesh_file"]).resolve()
        ET.SubElement(shape, "string", {"name": "filename", "value": mesh_path.as_posix()})
        ET.SubElement(shape, "boolean", {"name": "face_normals", "value": "true"})
        ET.SubElement(shape, "ref", {"id": f"material-{item['component_id']}", "name": "bsdf"})
    ET.indent(root, space="    ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _write_binary_ply(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        f"element face {len(faces)}\n"
        "property list uchar uint vertex_indices\n"
        "end_header\n"
    ).encode("ascii")
    with path.open("wb") as file:
        file.write(header)
        file.write(np.asarray(vertices, dtype="<f4").tobytes(order="C"))
        for face in np.asarray(faces, dtype=np.uint32):
            file.write(struct.pack("<BIII", 3, int(face[0]), int(face[1]), int(face[2])))


def _validate_sionna_scene(xml_path: Path) -> dict[str, Any]:
    try:
        _configure_drjit_runtime()
        from sionna.rt import load_scene

        scene = load_scene(str(xml_path), merge_shapes=False, remove_duplicate_vertices=True)
        bbox = scene.mi_scene.bbox()
        minimum = [float(bbox.min[index]) for index in range(3)]
        maximum = [float(bbox.max[index]) for index in range(3)]
        if not all(math.isfinite(value) for value in [*minimum, *maximum]):
            raise ValueError("Sionna scene bounds are non-finite")
        return {
            "status": "passed",
            "object_count": len(scene.objects),
            "material_count": len(scene.radio_materials),
            "bounds_min": minimum,
            "bounds_max": maximum,
        }
    except Exception as exc:
        raise SceneImportError("Generated scene failed Sionna RT validation", str(exc)) from exc


def _configure_drjit_runtime() -> None:
    if os.environ.get("DRJIT_LIBLLVM_PATH"):
        return
    executable_dir = Path(sys.executable).resolve().parent
    candidates = [executable_dir / "Library" / "bin" / "LLVM-C.dll"]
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


def _scene_defaults(bounds: dict[str, list[float]]) -> dict[str, Any]:
    x0, x1 = bounds["x"]
    y0, y1 = bounds["y"]
    z0, z1 = bounds["z"]
    width = max(x1 - x0, 1.0)
    depth = max(y1 - y0, 1.0)
    height = max(z1 - z0, 1.0)
    plane_z = min(max(z0 + min(1.5, height * 0.5), z0 + 0.01), z1 - 0.01) if z1 - z0 > 0.02 else z0
    return {
        "tx": [x0 + width * 0.2, y0 + depth * 0.2, min(z1, plane_z + min(1.0, height * 0.25))],
        "rx": [x0 + width * 0.8, y0 + depth * 0.8, plane_z],
        "map_center": [(x0 + x1) / 2.0, (y0 + y1) / 2.0, plane_z],
        "map_size": [width * 1.05, depth * 1.05],
        "cell_size": [max(width / 80.0, 0.1), max(depth / 80.0, 0.1)],
    }


def _load_import(import_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"[a-f0-9]{32}", import_id):
        raise SceneImportError("Invalid scene import ID")
    path = IMPORT_ROOT / import_id / "import.json"
    if not path.is_file():
        raise SceneImportError("Scene import was not found", import_id)
    return json.loads(path.read_text(encoding="utf-8"))


def _public_import(record: dict[str, Any], include_preview: bool) -> dict[str, Any]:
    result = dict(record)
    if include_preview:
        preview_path = IMPORT_ROOT / record["import_id"] / record["preview_file"]
        result["preview_image"] = "data:image/png;base64," + base64.b64encode(preview_path.read_bytes()).decode("ascii")
    return result


def _validate_scene_reuse_for_record(envelope: dict[str, Any], record: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    source_name = str(record.get("geometry", {}).get("source_filename") or "")
    try:
        return validate_scene_reuse(envelope, source_name), None
    except ReuseConfigError:
        if envelope.get("kind") != "scene":
            raise
        required = _safe_filename(str(envelope.get("source_filename") or ""))
        if _record_matches_osm_reuse_source(record, source_name, required):
            return dict(envelope["payload"]), required
        raise


def _record_matches_osm_reuse_source(record: dict[str, Any], source_name: str, required_source: str) -> bool:
    if source_name != "openstreetmap_extract.osm":
        return False
    geometry = record.get("geometry", {})
    if geometry.get("source_format") != "osm":
        return False
    required_bounds = _osm_bbox_from_source_name(required_source)
    if required_bounds is None:
        return False
    current_bounds = geometry.get("source_info", {}).get("geographic_bounds")
    if not (isinstance(current_bounds, list) and len(current_bounds) >= 4):
        return True
    try:
        current = tuple(float(current_bounds[index]) for index in range(4))
    except (TypeError, ValueError):
        return True
    # OSM API bounds can differ by a few final decimals from the query bbox.
    return all(abs(current[index] - required_bounds[index]) <= 3e-4 for index in range(4))


def _osm_bbox_from_source_name(source_name: str) -> tuple[float, float, float, float] | None:
    match = re.fullmatch(
        r"osm_([m-]?\d+(?:\.\d+)?)_([m-]?\d+(?:\.\d+)?)_([m-]?\d+(?:\.\d+)?)_([m-]?\d+(?:\.\d+)?)\.osm",
        source_name,
        flags=re.IGNORECASE,
    )
    if not match:
        return None

    def parse_token(token: str) -> float:
        return -float(token[1:]) if token.lower().startswith("m") else float(token)

    try:
        south, west, north, east = (parse_token(token) for token in match.groups())
    except ValueError:
        return None
    return west, south, east, north


def _source_name_for_osm_reuse(source_name: str, envelope: dict[str, Any]) -> str:
    if source_name != "openstreetmap_extract.osm" or envelope.get("kind") != "scene":
        return source_name
    required = _safe_filename(str(envelope.get("source_filename") or ""))
    if _osm_bbox_from_source_name(required) is not None:
        return required
    return source_name


def _safe_filename(filename: str) -> str:
    name = Path(filename or "scene").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return cleaned or "scene"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
