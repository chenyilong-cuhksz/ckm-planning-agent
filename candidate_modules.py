from __future__ import annotations

import math
from typing import Any

import numpy as np

import ckm_sionna as ckm


WALL_SIDES = {
    "all",
    "left",
    "right",
    "top",
    "bottom",
    "upper_left",
    "upper_right",
    "lower_left",
    "lower_right",
}
TARGET_RELATIONS = {"none", "left", "right", "top", "bottom", "corner"}


class CandidateModuleError(Exception):
    def __init__(self, message: str, details: Any | None = None):
        super().__init__(message)
        self.details = details


def scene_spatial_context(scene_id: str, height: float | None = None) -> dict[str, Any]:
    scene = ckm.get_scene_payload(scene_id)
    if height is None:
        height = float(scene["defaults"]["map_center"][2])
    walls = describe_walls(scene, float(height))
    structures = describe_structures(scene, float(height))
    named_regions = {
        name: resolve_named_region(scene["bounds"], walls, name)
        for name in ("lower", "upper", "left", "right")
    }
    return {
        "coordinate_convention": "x increases left-to-right; y increases bottom-to-top in the result plot",
        "named_regions": named_regions,
        "wall_selectors": {
            "side": sorted(WALL_SIDES),
            "relation_to_target": sorted(TARGET_RELATIONS),
        },
        "walls": [
            {
                "wall_code": wall["wall_code"],
                "wall_id": wall["wall_id"],
                "display_name": wall["display_name"],
                "center": wall["center"],
                "extent": wall["extent"],
                "segment": wall["segment"],
                "sample_segments": wall.get("sample_segments", [wall["segment"]]),
                "length": wall["length"],
                "side": wall["side"],
                "side_label": wall.get("side_label", wall["side"]),
                "label": wall["label"],
                "category": wall["category"],
                "material": wall["material"],
            }
            for wall in walls[:80]
        ],
        "wall_count": len(walls),
        "structures": structures[:80],
    }


def describe_structures(scene_payload: dict[str, Any], height: float) -> list[dict[str, Any]]:
    items, _, _ = ckm._structure_footprints(scene_payload["id"], height)
    bounds = scene_payload["bounds"]
    scene_center = np.asarray(
        [sum(bounds["x"]) / 2.0, sum(bounds["y"]) / 2.0], dtype=float
    )
    scene_span = np.asarray(
        [max(bounds["x"][1] - bounds["x"][0], 1e-6), max(bounds["y"][1] - bounds["y"][0], 1e-6)],
        dtype=float,
    )
    structures: list[dict[str, Any]] = []
    seen: set[str] = set()
    semantic_labels = {
        str(item.get("component_id", "")): str(item.get("semantic_label", "")).strip()
        for item in scene_payload.get("objects", [])
        if str(item.get("component_id", "")).strip()
    }
    for item in items:
        if not mountable_wall_item(item):
            continue
        label = str(item.get("label", ""))
        if not label or label in seen:
            continue
        points = np.asarray(item.get("points") or [], dtype=float)
        if len(points) < 2:
            continue
        seen.add(label)
        minimum = np.min(points, axis=0)
        maximum = np.max(points, axis=0)
        center = np.mean(points, axis=0)
        z_extent = item.get("z") or scene_payload["bounds"]["z"]
        z_min, z_max = float(z_extent[0]), float(z_extent[1])
        recommended_height = z_min + 0.35 * max(z_max - z_min, 0.0)
        relative = _relative_position(center, scene_center, scene_span)
        semantic_label = semantic_labels.get(label, "")
        display_identity = f"{semantic_label} ({label})" if semantic_label and semantic_label != label else label
        structures.append(
            {
                "structure_id": label,
                "label": label,
                "semantic_label": semantic_label,
                "category": str(item.get("category", "")),
                "material": str(item.get("material", "")),
                "center": [float(center[0]), float(center[1])],
                "extent": [float(minimum[0]), float(maximum[0]), float(minimum[1]), float(maximum[1])],
                "z_extent": [z_min, z_max],
                "recommended_mount_height_m": float(recommended_height),
                "relative_position": relative,
                "display_name": f"{_relative_position_label(relative)} · {display_identity} · 高 {z_max:.1f}m",
            }
        )
    return structures


def resolve_region_selector(
    scene_payload: dict[str, Any],
    region: dict[str, Any],
    selector: dict[str, Any] | None,
    height: float,
) -> dict[str, float]:
    zone = str((selector or {}).get("zone", "all")).strip().lower()
    if zone in {"lower_room", "bottom", "south"}:
        zone = "lower"
    elif zone in {"upper_room", "top", "north"}:
        zone = "upper"
    elif zone in {"left_room", "west"}:
        zone = "left"
    elif zone in {"right_room", "east"}:
        zone = "right"
    if zone not in {"lower", "upper", "left", "right"}:
        return {key: float(region[key]) for key in ("x_min", "x_max", "y_min", "y_max")}
    walls = describe_walls(scene_payload, height)
    return resolve_named_region(scene_payload["bounds"], walls, zone)


def describe_walls(scene_payload: dict[str, Any], height: float) -> list[dict[str, Any]]:
    items, _, _ = ckm._structure_slice_items(scene_payload["id"], height)
    footprint_items, _, _ = ckm._structure_footprints(scene_payload["id"], height)
    footprint_polygons = {
        str(item.get("label", "")): item
        for item in _bbox_items_as_polygons(footprint_items)
        if mountable_wall_item(item)
        and item.get("kind") == "polygon"
        and len(item.get("points") or []) >= 3
    }
    component_extents: dict[str, list[float]] = {}
    for footprint in footprint_polygons.values():
        if footprint.get("kind") != "polygon" or len(footprint.get("points") or []) < 3:
            continue
        points = np.asarray(footprint.get("points") or [], dtype=float)
        component_extents[str(footprint.get("label", ""))] = [
            float(np.min(points[:, 0])), float(np.max(points[:, 0])),
            float(np.min(points[:, 1])), float(np.max(points[:, 1])),
        ]
    slice_segments = _slice_wall_segments(items, height, component_extents)
    slice_walls = _walls_from_slice_segments(slice_segments)
    if slice_walls:
        return _assign_wall_codes(slice_walls)
    source_items = [*footprint_polygons.values()]
    source_items.extend(
        item for item in items
        if str(item.get("label", "")) not in footprint_polygons
    )
    walls: list[dict[str, Any]] = []
    for index, item in enumerate(source_items):
        if not mountable_wall_item(item):
            continue
        item_z = item.get("z")
        if item_z and (height < float(item_z[0]) - 1e-6 or height > float(item_z[1]) + 1e-6):
            continue
        item_points = np.asarray(item.get("points") or [], dtype=float)
        fallback_extent = [
            float(np.min(item_points[:, 0])), float(np.max(item_points[:, 0])),
            float(np.min(item_points[:, 1])), float(np.max(item_points[:, 1])),
        ]
        item_extent = component_extents.get(str(item.get("label", "")), fallback_extent)
        item_center = np.asarray(
            [(item_extent[0] + item_extent[1]) / 2.0, (item_extent[2] + item_extent[3]) / 2.0],
            dtype=float,
        )
        for segment_index, centerline in enumerate(item_wall_segments(item)):
            x0, y0, x1, y1 = centerline
            span_x = abs(x1 - x0)
            span_y = abs(y1 - y0)
            orientation = "horizontal" if span_x >= span_y else "vertical"
            wall_center = [(x0 + x1) / 2.0, (y0 + y1) / 2.0]
            delta = np.asarray(wall_center, dtype=float) - item_center
            if abs(delta[0]) >= abs(delta[1]):
                side = "left" if delta[0] < 0 else "right"
            else:
                side = "bottom" if delta[1] < 0 else "top"
            component = str(item.get("label") or item.get("component", index))
            tangent = np.asarray([x1 - x0, y1 - y0], dtype=float)
            tangent_norm = float(np.linalg.norm(tangent))
            if tangent_norm > 1e-9:
                tangent = tangent / tangent_norm
            else:
                tangent = np.asarray([1.0, 0.0], dtype=float)
            walls.append(
                {
                    "wall_id": f"wall_{component}_{index}_{segment_index}",
                    "segment": [float(x0), float(y0), float(x1), float(y1)],
                    "orientation": orientation,
                    "center": [float(wall_center[0]), float(wall_center[1])],
                    "extent": [float(min(x0, x1)), float(max(x0, x1)), float(min(y0, y1)), float(max(y0, y1))],
                    "length": float(max(span_x, span_y)),
                    "side": side,
                    "side_label": _side_label(side),
                    "tangent": [float(tangent[0]), float(tangent[1])],
                    "label": str(item.get("label", "")),
                    "category": str(item.get("category", "")),
                    "material": str(item.get("material", "")),
                    "component_extent": [float(value) for value in item_extent],
                }
            )
    return _assign_wall_codes(_attach_sampling_segments(walls, slice_segments))


def _slice_wall_segments(
    items: tuple[dict[str, Any], ...],
    height: float,
    component_extents: dict[str, list[float]],
) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        if not mountable_wall_item(item):
            continue
        item_z = item.get("z")
        if item_z and (height < float(item_z[0]) - 1e-6 or height > float(item_z[1]) + 1e-6):
            continue
        item_points = np.asarray(item.get("points") or [], dtype=float)
        if len(item_points) < 2:
            continue
        fallback_extent = [
            float(np.min(item_points[:, 0])), float(np.max(item_points[:, 0])),
            float(np.min(item_points[:, 1])), float(np.max(item_points[:, 1])),
        ]
        label = str(item.get("label", ""))
        for segment_index, segment in enumerate(item_wall_segments(item)):
            segments.append(
                {
                    "label": label,
                    "segment": [float(value) for value in segment],
                    "source_id": f"slice_{label}_{index}_{segment_index}",
                    "category": str(item.get("category", "")),
                    "material": str(item.get("material", "")),
                    "component_extent": [float(value) for value in component_extents.get(label, fallback_extent)],
                }
            )
    return segments


def _walls_from_slice_segments(slice_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_label: dict[str, list[dict[str, Any]]] = {}
    for segment in slice_segments:
        values = [float(value) for value in segment.get("segment", [])]
        if len(values) != 4 or math.hypot(values[2] - values[0], values[3] - values[1]) <= 0.15:
            continue
        by_label.setdefault(str(segment.get("label", "")), []).append(segment)

    walls: list[dict[str, Any]] = []
    for label in sorted(by_label):
        walls.extend(_merge_label_slice_segments(label, by_label[label]))
    return walls


def _merge_label_slice_segments(label: str, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    line_groups: list[dict[str, Any]] = []
    line_tolerance = 0.25
    angle_tolerance = 0.035
    for item in segments:
        normalized = _normalized_line_segment(item)
        if normalized is None:
            continue
        best_group: dict[str, Any] | None = None
        best_score = math.inf
        for group in line_groups:
            angle_delta = _angle_distance(normalized["angle"], group["angle"])
            offset_delta = abs(normalized["offset"] - group["offset"])
            if angle_delta <= angle_tolerance and offset_delta <= line_tolerance:
                score = angle_delta / angle_tolerance + offset_delta / line_tolerance
                if score < best_score:
                    best_group = group
                    best_score = score
        if best_group is None:
            best_group = {
                "angle": normalized["angle"],
                "tangent": normalized["tangent"],
                "normal": normalized["normal"],
                "offset": normalized["offset"],
                "items": [],
            }
            line_groups.append(best_group)
        best_group["items"].append({**item, **normalized})

    walls: list[dict[str, Any]] = []
    component_extent = _combined_component_extent(segments)
    component_center = np.asarray(
        [
            (component_extent[0] + component_extent[1]) / 2.0,
            (component_extent[2] + component_extent[3]) / 2.0,
        ],
        dtype=float,
    )
    for line_index, group in enumerate(line_groups):
        intervals = sorted(
            (
                min(float(item["projection0"]), float(item["projection1"])),
                max(float(item["projection0"]), float(item["projection1"])),
                item,
            )
            for item in group["items"]
        )
        for span_index, merged_items in enumerate(_merge_projection_intervals(intervals, gap_tolerance=0.35)):
            start = min(float(item["projection0"]) for item in merged_items)
            start = min(start, min(float(item["projection1"]) for item in merged_items))
            end = max(float(item["projection0"]) for item in merged_items)
            end = max(end, max(float(item["projection1"]) for item in merged_items))
            if end - start <= 0.15:
                continue
            tangent = np.asarray(group["tangent"], dtype=float)
            normal = np.asarray(group["normal"], dtype=float)
            offset = float(group["offset"])
            base = normal * offset
            p0 = base + tangent * start
            p1 = base + tangent * end
            span_x = abs(float(p1[0] - p0[0]))
            span_y = abs(float(p1[1] - p0[1]))
            orientation = "horizontal" if span_x >= span_y else "vertical"
            wall_center = (p0 + p1) / 2.0
            delta = wall_center - component_center
            if abs(delta[0]) >= abs(delta[1]):
                side = "left" if delta[0] < 0 else "right"
            else:
                side = "bottom" if delta[1] < 0 else "top"
            category = _most_common_text(item.get("category", "") for item in merged_items)
            material = _most_common_text(item.get("material", "") for item in merged_items)
            segment = [float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])]
            walls.append(
                {
                    "wall_id": f"wall_{label}_{line_index}_{span_index}",
                    "segment": segment,
                    "sample_segments": [segment],
                    "orientation": orientation,
                    "center": [float(wall_center[0]), float(wall_center[1])],
                    "extent": [
                        float(min(p0[0], p1[0])),
                        float(max(p0[0], p1[0])),
                        float(min(p0[1], p1[1])),
                        float(max(p0[1], p1[1])),
                    ],
                    "length": float(end - start),
                    "side": side,
                    "side_label": _side_label(side),
                    "tangent": [float(tangent[0]), float(tangent[1])],
                    "label": label,
                    "category": category,
                    "material": material,
                    "component_extent": [float(value) for value in component_extent],
                }
            )
    return sorted(walls, key=lambda wall: (str(wall["label"]), float(wall["center"][1]), float(wall["center"][0])))


def _normalized_line_segment(item: dict[str, Any]) -> dict[str, Any] | None:
    x0, y0, x1, y1 = [float(value) for value in item.get("segment", [])]
    direction = np.asarray([x1 - x0, y1 - y0], dtype=float)
    length = float(np.linalg.norm(direction))
    if length <= 1e-9:
        return None
    tangent = direction / length
    if tangent[0] < -1e-9 or (abs(float(tangent[0])) <= 1e-9 and tangent[1] < 0):
        tangent = -tangent
    normal = np.asarray([-tangent[1], tangent[0]], dtype=float)
    p0 = np.asarray([x0, y0], dtype=float)
    p1 = np.asarray([x1, y1], dtype=float)
    offset = float(np.dot(normal, p0))
    return {
        "angle": float(math.atan2(tangent[1], tangent[0]) % math.pi),
        "tangent": tangent,
        "normal": normal,
        "offset": offset,
        "projection0": float(np.dot(tangent, p0)),
        "projection1": float(np.dot(tangent, p1)),
        "length": length,
    }


def _angle_distance(a: float, b: float) -> float:
    delta = abs((a - b + math.pi / 2.0) % math.pi - math.pi / 2.0)
    return float(delta)


def _merge_projection_intervals(
    intervals: list[tuple[float, float, dict[str, Any]]],
    gap_tolerance: float,
) -> list[list[dict[str, Any]]]:
    merged: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_end: float | None = None
    for start, end, item in intervals:
        if not current or current_end is None or start > current_end + gap_tolerance:
            if current:
                merged.append(current)
            current = [item]
            current_end = end
        else:
            current.append(item)
            current_end = max(current_end, end)
    if current:
        merged.append(current)
    return merged


def _combined_component_extent(segments: list[dict[str, Any]]) -> list[float]:
    extents = [
        [float(value) for value in segment.get("component_extent", [])]
        for segment in segments
        if len(segment.get("component_extent", [])) == 4
    ]
    if extents:
        return [
            min(extent[0] for extent in extents),
            max(extent[1] for extent in extents),
            min(extent[2] for extent in extents),
            max(extent[3] for extent in extents),
        ]
    points: list[list[float]] = []
    for segment in segments:
        x0, y0, x1, y1 = [float(value) for value in segment.get("segment", [])]
        points.extend([[x0, y0], [x1, y1]])
    array = np.asarray(points, dtype=float)
    return [float(np.min(array[:, 0])), float(np.max(array[:, 0])), float(np.min(array[:, 1])), float(np.max(array[:, 1]))]


def _most_common_text(values: Any) -> str:
    counts: dict[str, int] = {}
    for value in values:
        text = str(value or "")
        counts[text] = counts.get(text, 0) + 1
    return max(counts, key=counts.get) if counts else ""


def _attach_sampling_segments(
    walls: list[dict[str, Any]],
    slice_segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_label: dict[str, list[dict[str, Any]]] = {}
    for segment in slice_segments:
        by_label.setdefault(str(segment.get("label", "")), []).append(segment)
    walls_by_label: dict[str, list[int]] = {}
    for index, wall in enumerate(walls):
        walls_by_label.setdefault(str(wall.get("label", "")), []).append(index)

    attached = [dict(wall, sample_segments=[wall["segment"]]) for wall in walls]
    for label, segments in by_label.items():
        indices = walls_by_label.get(label, [])
        if not indices:
            continue
        for index in indices:
            attached[index]["sample_segments"] = []
        for segment in segments:
            best_index = min(
                indices,
                key=lambda wall_index: _segment_group_distance(segment["segment"], walls[wall_index]["segment"]),
            )
            attached[best_index].setdefault("sample_segments", []).append(segment["segment"])
        for index in indices:
            samples = attached[index].get("sample_segments") or [attached[index]["segment"]]
            _update_wall_geometry_from_samples(attached[index], samples)
    return attached


def _segment_group_distance(sample: list[float], display: list[float]) -> float:
    sample_mid = np.asarray([(sample[0] + sample[2]) / 2.0, (sample[1] + sample[3]) / 2.0], dtype=float)
    distance = _segment_point_distance(display, sample_mid)
    sample_vec = np.asarray([sample[2] - sample[0], sample[3] - sample[1]], dtype=float)
    display_vec = np.asarray([display[2] - display[0], display[3] - display[1]], dtype=float)
    sample_norm = float(np.linalg.norm(sample_vec))
    display_norm = float(np.linalg.norm(display_vec))
    if sample_norm <= 1e-9 or display_norm <= 1e-9:
        return distance
    cosine = abs(float(np.dot(sample_vec, display_vec)) / (sample_norm * display_norm))
    return distance + max(display_norm, 1.0) * 0.15 * (1.0 - cosine)


def _update_wall_geometry_from_samples(wall: dict[str, Any], samples: list[list[float]]) -> None:
    points = np.asarray([[seg[0], seg[1]] for seg in samples] + [[seg[2], seg[3]] for seg in samples], dtype=float)
    lengths = [float(math.hypot(seg[2] - seg[0], seg[3] - seg[1])) for seg in samples]
    total = max(sum(lengths), 1e-9)
    centers = np.asarray([[(seg[0] + seg[2]) / 2.0, (seg[1] + seg[3]) / 2.0] for seg in samples], dtype=float)
    weighted_center = np.average(centers, axis=0, weights=np.asarray(lengths, dtype=float))
    wall["center"] = [float(weighted_center[0]), float(weighted_center[1])]
    wall["extent"] = [float(np.min(points[:, 0])), float(np.max(points[:, 0])), float(np.min(points[:, 1])), float(np.max(points[:, 1]))]
    wall["length"] = float(total)


def _assign_wall_codes(walls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    coded: list[dict[str, Any]] = []
    for index, wall in enumerate(walls, start=1):
        enriched = dict(wall)
        code = f"W{index:03d}"
        label = str(enriched.get("label") or "structure")
        center = enriched.get("center", [0.0, 0.0])
        enriched["wall_code"] = code
        enriched["display_name"] = (
            f"{code} · {label} · ({float(center[0]):.2f}, {float(center[1]):.2f})"
        )
        coded.append(enriched)
    return coded


def _normalize_label_filters(values: Any) -> set[str]:
    raw_values = values if isinstance(values, list) else [values] if isinstance(values, str) else []
    filters: set[str] = set()
    for value in raw_values:
        parts = (
            str(value)
            .replace("，", " ")
            .replace(",", " ")
            .replace("；", " ")
            .replace(";", " ")
            .split()
        )
        for part in parts:
            text = part.strip().lower()
            if not text:
                continue
            filters.add(text)
            if text.startswith("w") and text[1:].isdigit():
                number = text[1:].lstrip("0") or "0"
                filters.add(number)
                filters.add(f"w{int(number):03d}")
            elif text.isdigit():
                filters.add(text.lstrip("0") or "0")
                filters.add(f"w{int(text):03d}")
    return filters


def _wall_filter_aliases(wall: dict[str, Any]) -> set[str]:
    aliases = _wall_identifier_aliases(wall)
    aliases.add(str(wall.get("label", "")).strip().lower())
    return {alias for alias in aliases if alias}


def _wall_identifier_aliases(wall: dict[str, Any]) -> set[str]:
    aliases = {
        str(wall.get("wall_id", "")).strip().lower(),
        str(wall.get("wall_code", "")).strip().lower(),
    }
    code = str(wall.get("wall_code", "")).strip().lower()
    if code.startswith("w") and code[1:].isdigit():
        aliases.add(code[1:])
        aliases.add(code[1:].lstrip("0") or "0")
    return {alias for alias in aliases if alias}


def _filters_contain_wall_identifier(filters: set[str]) -> bool:
    return any(
        (token.startswith("w") and token[1:].isdigit())
        or token.startswith("wall_")
        or token.isdigit()
        for token in filters
    )


def _wall_matches_label_filter(wall: dict[str, Any], filters: set[str]) -> bool:
    if _filters_contain_wall_identifier(filters):
        return bool(_wall_identifier_aliases(wall) & filters)
    return bool(_wall_filter_aliases(wall) & filters)


def _preferred_path_direction(
    wall_point: np.ndarray,
    reference_position: list[float] | None,
    target_center: np.ndarray | None,
) -> np.ndarray | None:
    direction = np.zeros(2, dtype=float)
    for point in (
        np.asarray(reference_position[:2], dtype=float) if reference_position else None,
        target_center,
    ):
        if point is None:
            continue
        vector = point - wall_point
        norm = float(np.linalg.norm(vector))
        if norm > 1e-9:
            direction += vector / norm
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-9:
        return None
    return direction / norm


def resolve_named_region(
    bounds: dict[str, list[float]], walls: list[dict[str, Any]], zone: str
) -> dict[str, float]:
    x_min, x_max = (float(value) for value in bounds["x"])
    y_min, y_max = (float(value) for value in bounds["y"])
    width = x_max - x_min
    depth = y_max - y_min
    horizontal = _major_partitions(walls, "horizontal", x_min, x_max, y_min, y_max)
    vertical = _major_partitions(walls, "vertical", x_min, x_max, y_min, y_max)

    if zone in {"lower", "upper"}:
        split = _best_split(horizontal, (y_min + y_max) / 2.0)
        if split is None:
            split = y_min + depth / 2.0
        if zone == "lower":
            region = {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": split}
        else:
            region = {"x_min": x_min, "x_max": x_max, "y_min": split, "y_max": y_max}
        _refine_horizontal_room_width(region, walls)
        return region

    split = _best_split(vertical, (x_min + x_max) / 2.0)
    if split is None:
        split = x_min + width / 2.0
    if zone == "left":
        region = {"x_min": x_min, "x_max": split, "y_min": y_min, "y_max": y_max}
    else:
        region = {"x_min": split, "x_max": x_max, "y_min": y_min, "y_max": y_max}
    _refine_vertical_room_height(region, walls)
    return region


def generate_region_candidates(
    scene_payload: dict[str, Any],
    region: dict[str, float],
    constraints: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    height = float(constraints["height_m"])
    spacing = float(constraints["candidate_spacing_m"])
    clearance = float(constraints.get("min_structure_clearance_m", 0.0))
    xs = axis_samples(region["x_min"], region["x_max"], spacing)
    ys = axis_samples(region["y_min"], region["y_max"], spacing)
    raw = np.asarray([[x, y] for y in ys for x in xs], dtype=float)
    valid, report = candidate_validity(raw, scene_payload, height, clearance)
    accepted = raw[valid]
    legal_before_limit = len(accepted)
    if not legal_before_limit:
        raise CandidateModuleError("No legal region candidates remain after geometry constraints", report)
    candidates = [
        {
            "position": [float(x), float(y), height],
            "wall_point": [float(x), float(y), height],
            "normal": [0.0, 0.0],
            "label": "region_candidate",
            "category": "region",
            "material": "unspecified",
        }
        for x, y in accepted
    ]
    return candidates, {
        "source": "region-grid",
        "raw_grid_points": int(len(raw)),
        "legal_before_limit": int(legal_before_limit),
        "candidate_count": len(candidates),
        "candidate_spacing_m": spacing,
        "min_structure_clearance_m": clearance,
        "geometry_filter": report,
    }


def generate_wall_candidates(
    scene_payload: dict[str, Any],
    constraints: dict[str, Any],
    *,
    reference_position: list[float] | None = None,
    target_region: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    height = float(constraints["height_m"])
    walls = describe_walls(scene_payload, height)
    selector = constraints.get("wall_selector") if isinstance(constraints.get("wall_selector"), dict) else {}
    side = str(selector.get("side", "all")).lower()
    relation = str(selector.get("relation_to_target", "none")).lower()
    if side not in WALL_SIDES:
        side = "all"
    if relation not in TARGET_RELATIONS:
        relation = "none"
    labels = _normalize_label_filters(constraints.get("allowed_labels", []))
    structure_labels = _normalize_label_filters(constraints.get("allowed_structures", []))
    wall_scope = str(constraints.get("wall_scope", "all"))

    eligible: list[dict[str, Any]] = []
    for wall in walls:
        if wall_scope == "exterior" and wall["category"] != "shell":
            continue
        if wall_scope == "interior" and wall["category"] == "shell":
            continue
        if structure_labels and str(wall.get("label", "")).strip().lower() not in structure_labels:
            continue
        if labels and not _wall_matches_label_filter(wall, labels):
            continue
        if not _wall_matches_side(wall, side):
            continue
        eligible.append(wall)
    if relation == "corner" and target_region:
        eligible = _walls_near_target_corner(eligible, target_region, reference_position)
    elif relation != "none" and target_region:
        eligible = _walls_near_target_boundary(eligible, target_region, relation)

    bounds = scene_payload["bounds"]
    all_items, _, _ = ckm._structure_slice_items(scene_payload["id"], height)
    footprint_items, _, _ = ckm._structure_footprints(scene_payload["id"], height)
    all_polygons = [
        item
        for item in [*all_items, *_bbox_items_as_polygons(footprint_items)]
        if item.get("kind") == "polygon" and len(item.get("points") or []) >= 3
    ]
    shell_polygons = [item for item in all_polygons if item.get("category") == "shell"]
    scene_center = np.asarray([sum(bounds["x"]) / 2.0, sum(bounds["y"]) / 2.0], dtype=float)
    target_center = None
    if target_region:
        target_center = np.asarray(
            [
                (target_region["x_min"] + target_region["x_max"]) / 2.0,
                (target_region["y_min"] + target_region["y_max"]) / 2.0,
            ],
            dtype=float,
        )
    selected: list[dict[str, Any]] = []
    rejected_region = rejected_geometry = rejected_reference_distance = 0
    for wall in eligible:
        for segment in wall.get("sample_segments") or [wall["segment"]]:
            for wall_x, wall_y, tangent in sample_segment(segment, float(constraints["candidate_spacing_m"])):
                normal = np.asarray([-tangent[1], tangent[0]], dtype=float)
                signs = [1.0, -1.0]
                preferred_center = target_center if target_center is not None else scene_center
                if wall["category"] == "shell":
                    inward = preferred_center - np.asarray([wall_x, wall_y], dtype=float)
                    signs.sort(key=lambda sign: float(np.dot(sign * normal, inward)), reverse=True)
                    signs = signs[:1]
                else:
                    path_direction = _preferred_path_direction(
                        np.asarray([wall_x, wall_y], dtype=float),
                        reference_position,
                        target_center,
                    )
                    if path_direction is not None:
                        signs.sort(key=lambda sign: float(np.dot(sign * normal, path_direction)), reverse=True)
                        signs = signs[:1]
                    else:
                        component_extent = wall.get("component_extent") or []
                        if len(component_extent) == 4:
                            component_center = np.asarray(
                                [
                                    (float(component_extent[0]) + float(component_extent[1])) / 2.0,
                                    (float(component_extent[2]) + float(component_extent[3])) / 2.0,
                                ],
                                dtype=float,
                            )
                            outward = np.asarray([wall_x, wall_y], dtype=float) - component_center
                            signs.sort(key=lambda sign: float(np.dot(sign * normal, outward)), reverse=True)
                            signs = signs[:1]
                        elif relation != "none" or side != "all":
                            inward = preferred_center - np.asarray([wall_x, wall_y], dtype=float)
                            signs.sort(key=lambda sign: float(np.dot(sign * normal, inward)), reverse=True)
                for sign in signs:
                    normal_xy = sign * normal
                    offset = float(constraints.get("wall_offset_m", 0.08))
                    x = wall_x + normal_xy[0] * offset
                    y = wall_y + normal_xy[1] * offset
                    if not (
                        float(constraints["x_min"]) <= x <= float(constraints["x_max"])
                        and float(constraints["y_min"]) <= y <= float(constraints["y_max"])
                    ):
                        rejected_region += 1
                        continue
                    point = np.asarray([[x, y]], dtype=float)
                    inside_shell = not shell_polygons or any(ckm._points_in_polygon(point, poly["points"])[0] for poly in shell_polygons)
                    inside_solid = any(
                        poly.get("category") != "shell"
                        and str(poly.get("label", "")) != wall["label"]
                        and ckm._points_in_polygon(point, poly["points"])[0]
                        for poly in all_polygons
                    )
                    if not inside_shell or inside_solid:
                        rejected_geometry += 1
                        continue
                    min_distance = float(constraints.get("min_reference_distance_m", 0.0))
                    if reference_position and math.dist([x, y, height], reference_position) < min_distance:
                        rejected_reference_distance += 1
                        continue
                    selected.append(
                        {
                            "position": [float(x), float(y), height],
                            "wall_point": [float(wall_x), float(wall_y), height],
                            "normal": [float(normal_xy[0]), float(normal_xy[1])],
                            "label": wall["label"],
                            "wall_code": wall["wall_code"],
                            "wall_id": wall["wall_id"],
                            "wall_side": wall["side"],
                            "wall_side_label": wall.get("side_label", wall["side"]),
                            "wall_segment": [float(value) for value in segment],
                            "display_wall_segment": [float(value) for value in wall["segment"]],
                            "component_extent": [float(value) for value in wall["component_extent"]],
                            "category": wall["category"],
                            "material": wall["material"],
                        }
                    )
    selected = dedupe_candidates(selected, max(float(constraints.get("wall_offset_m", 0.08)) * 0.5, 0.01))
    legal_before_limit = len(selected)
    if not selected:
        raise CandidateModuleError(
            "No legal wall candidates remain after spatial and geometry constraints",
            {
                "eligible_walls": len(eligible),
                "wall_side": side,
                "relation_to_target": relation,
                "allowed_structures": sorted(structure_labels),
                "allowed_wall_filters": sorted(labels),
                "rejected_region": rejected_region,
                "rejected_geometry": rejected_geometry,
                "rejected_reference_distance": rejected_reference_distance,
            },
        )
    return selected, {
        "source": "wall-grid",
        "eligible_walls": len(eligible),
        "wall_side": side,
        "relation_to_target": relation,
        "allowed_structures": sorted(structure_labels),
        "allowed_wall_filters": sorted(labels),
        "legal_before_limit": legal_before_limit,
        "candidate_count": len(selected),
        "rejected_region": rejected_region,
        "rejected_geometry": rejected_geometry,
        "rejected_reference_distance": rejected_reference_distance,
        "candidate_spacing_m": float(constraints["candidate_spacing_m"]),
        "wall_offset_m": float(constraints.get("wall_offset_m", 0.08)),
    }


def _wall_matches_side(wall: dict[str, Any], side: str) -> bool:
    if side == "all":
        return True
    return wall["side"] in _side_components(side)


def _side_components(side: str) -> set[str]:
    return {
        "upper_left": {"top", "left"},
        "upper_right": {"top", "right"},
        "lower_left": {"bottom", "left"},
        "lower_right": {"bottom", "right"},
    }.get(side, {side})


def _side_label(side: str) -> str:
    return {
        "left": "left/west side",
        "right": "right/east side",
        "top": "top/north side",
        "bottom": "bottom/south side",
    }.get(side, side)


def _bbox_items_as_polygons(items: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for item in items:
        if item.get("kind") == "bbox":
            x0, x1 = item["x"]
            y0, y1 = item["y"]
            converted = dict(item)
            converted["kind"] = "polygon"
            converted["points"] = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
            output.append(converted)
        else:
            output.append(item)
    return output


def candidate_validity(
    points: np.ndarray,
    scene_payload: dict[str, Any],
    height: float,
    clearance: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    occupancy = ckm._structure_occupancy_masks(points, scene_payload, height)
    inside_structure = np.asarray(occupancy["inside_solid"], dtype=bool)
    outside_shell = np.asarray(occupancy["outside_enclosure"], dtype=bool)
    within_clearance = np.zeros(len(points), dtype=bool)
    if clearance > 0:
        segments = [wall["segment"] for wall in describe_walls(scene_payload, height)]
        if segments:
            xx = points[:, 0].reshape(-1, 1)
            yy = points[:, 1].reshape(-1, 1)
            within_clearance = ckm._irs_mountable_mask(xx, yy, segments, clearance).reshape(-1)
    valid = ~inside_structure & ~outside_shell & ~within_clearance
    return valid, {
        "raw_grid_points": int(len(points)),
        "inside_structure_points": int(np.count_nonzero(inside_structure)),
        "outside_shell_points": int(np.count_nonzero(outside_shell)),
        "within_clearance_points": int(np.count_nonzero(within_clearance)),
        "legal_points": int(np.count_nonzero(valid)),
        "height_m": float(height),
        "min_structure_clearance_m": float(clearance),
        "enclosure_shell_groups": int(occupancy["enclosure_groups"]),
        "solid_structure_groups": int(occupancy["solid_groups"]),
    }


def mountable_wall_item(item: dict[str, Any]) -> bool:
    if str(item.get("category", "")) not in {"shell", "structure", "glass"}:
        return False
    label = str(item.get("label", "")).lower()
    return not any(token in label for token in ("furniture", "floor", "ceiling", "ground", "scene_object"))


def item_centerline(item: dict[str, Any]) -> tuple[float, float, float, float] | None:
    points = np.asarray(item.get("points") or [], dtype=float)
    if len(points) < 2:
        return None
    minimum = np.min(points, axis=0)
    maximum = np.max(points, axis=0)
    center = np.mean(points, axis=0)
    if maximum[0] - minimum[0] >= maximum[1] - minimum[1]:
        return float(minimum[0]), float(center[1]), float(maximum[0]), float(center[1])
    return float(center[0]), float(minimum[1]), float(center[0]), float(maximum[1])


def item_wall_segments(item: dict[str, Any]) -> list[tuple[float, float, float, float]]:
    points = np.asarray(item.get("points") or [], dtype=float)
    if len(points) < 2:
        return []
    if item.get("kind") == "segment":
        return [(float(points[0, 0]), float(points[0, 1]), float(points[1, 0]), float(points[1, 1]))]
    if item.get("kind") == "polygon" and len(points) >= 3:
        points = _simplify_wall_polygon(points)
        segments = []
        for index, point in enumerate(points):
            following = points[(index + 1) % len(points)]
            if float(np.linalg.norm(following - point)) > 1e-6:
                segments.append((float(point[0]), float(point[1]), float(following[0]), float(following[1])))
        return segments
    centerline = item_centerline(item)
    return [centerline] if centerline is not None else []


def _simplify_wall_polygon(points: np.ndarray) -> np.ndarray:
    cleaned: list[np.ndarray] = []
    for point in np.asarray(points, dtype=float):
        if not cleaned or float(np.linalg.norm(point - cleaned[-1])) > 1e-6:
            cleaned.append(point.copy())
    if len(cleaned) > 1 and float(np.linalg.norm(cleaned[0] - cleaned[-1])) <= 1e-6:
        cleaned.pop()
    if len(cleaned) < 4:
        return np.asarray(cleaned, dtype=float)

    array = np.asarray(cleaned, dtype=float)
    span = max(float(np.ptp(array[:, 0])), float(np.ptp(array[:, 1])), 1.0)
    distance_tol = max(0.05, 0.004 * span)
    sin_tol = math.sin(math.radians(8.0))
    simplified = cleaned
    changed = True
    while changed and len(simplified) >= 4:
        changed = False
        next_points: list[np.ndarray] = []
        total = len(simplified)
        for index, current in enumerate(simplified):
            previous = simplified[(index - 1) % total]
            following = simplified[(index + 1) % total]
            v1 = current - previous
            v2 = following - current
            l1 = float(np.linalg.norm(v1))
            l2 = float(np.linalg.norm(v2))
            if l1 <= 1e-9 or l2 <= 1e-9:
                changed = True
                continue
            cross = float(v1[0] * v2[1] - v1[1] * v2[0])
            dot = float(np.dot(v1, v2))
            chord = following - previous
            chord_len = float(np.linalg.norm(chord))
            distance = abs(float((current[0] - previous[0]) * chord[1] - (current[1] - previous[1]) * chord[0])) / max(chord_len, 1e-9)
            nearly_collinear = dot > 0.0 and abs(cross) / max(l1 * l2, 1e-9) <= sin_tol and distance <= distance_tol
            if nearly_collinear:
                changed = True
                continue
            next_points.append(current)
        simplified = next_points
    return np.asarray(simplified, dtype=float)


def _relative_position(center: np.ndarray, scene_center: np.ndarray, scene_span: np.ndarray) -> str:
    delta = (center - scene_center) / scene_span
    horizontal = "left" if delta[0] < -0.12 else "right" if delta[0] > 0.12 else "center"
    vertical = "lower" if delta[1] < -0.12 else "upper" if delta[1] > 0.12 else "middle"
    if horizontal == "center" and vertical == "middle":
        return "center"
    if horizontal == "center":
        return vertical
    if vertical == "middle":
        return horizontal
    return f"{vertical}_{horizontal}"


def _relative_position_label(position: str) -> str:
    return {
        "upper_left": "左上",
        "upper_right": "右上",
        "lower_left": "左下",
        "lower_right": "右下",
        "upper": "上方",
        "lower": "下方",
        "left": "左侧",
        "right": "右侧",
        "center": "中央",
    }.get(position, position)


def axis_samples(minimum: float, maximum: float, spacing: float) -> np.ndarray:
    minimum = float(minimum)
    maximum = float(maximum)
    spacing = max(float(spacing), 1e-6)
    span = maximum - minimum
    if span <= spacing:
        return np.asarray([(minimum + maximum) / 2.0])
    count = max(1, int(math.floor(span / spacing)))
    start = minimum + (span - (count - 1) * spacing) / 2.0
    return start + np.arange(count, dtype=float) * spacing


def sample_segment(segment: list[float], spacing: float) -> list[tuple[float, float, np.ndarray]]:
    x0, y0, x1, y1 = segment
    direction = np.asarray([x1 - x0, y1 - y0], dtype=float)
    length = float(np.linalg.norm(direction))
    if length <= 1e-9:
        return []
    tangent = direction / length
    spacing = max(float(spacing), 1e-6)
    count = max(int(math.floor(length / spacing)), 1)
    start = (length - (count - 1) * spacing) / 2.0
    distances = start + np.arange(count, dtype=float) * spacing
    return [
        (float(x0 + (distance / length) * direction[0]), float(y0 + (distance / length) * direction[1]), tangent)
        for distance in distances
    ]


def dedupe_candidates(candidates: list[dict[str, Any]], tolerance: float) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    accepted: list[np.ndarray] = []
    for candidate in candidates:
        point = np.asarray(candidate["position"][:2], dtype=float)
        if any(float(np.linalg.norm(point - previous)) <= tolerance for previous in accepted):
            continue
        accepted.append(point)
        output.append(candidate)
    return output


def _walls_near_target_boundary(
    walls: list[dict[str, Any]], target: dict[str, float], relation: str
) -> list[dict[str, Any]]:
    orientation = "vertical" if relation in {"left", "right"} else "horizontal"
    coordinate_index = 0 if orientation == "vertical" else 1
    target_coordinate = target[f"{'x' if coordinate_index == 0 else 'y'}_{'min' if relation in {'left', 'bottom'} else 'max'}"]
    compatible = []
    for wall in walls:
        if wall["orientation"] != orientation:
            continue
        extent = wall["extent"]
        if orientation == "vertical":
            overlap = _interval_overlap(extent[2], extent[3], target["y_min"], target["y_max"])
            target_span = target["y_max"] - target["y_min"]
        else:
            overlap = _interval_overlap(extent[0], extent[1], target["x_min"], target["x_max"])
            target_span = target["x_max"] - target["x_min"]
        if overlap >= max(0.2, 0.15 * target_span):
            compatible.append(wall)
    if not compatible:
        return []
    distances = [abs(wall["center"][coordinate_index] - target_coordinate) for wall in compatible]
    minimum = min(distances)
    tolerance = max(0.25, 0.03 * max(target["x_max"] - target["x_min"], target["y_max"] - target["y_min"]))
    return [wall for wall, distance in zip(compatible, distances) if distance <= minimum + tolerance]


def _walls_near_target_corner(
    walls: list[dict[str, Any]],
    target: dict[str, float],
    reference_position: list[float] | None = None,
) -> list[dict[str, Any]]:
    if not walls:
        return []
    target_center = np.asarray(
        [(target["x_min"] + target["x_max"]) / 2.0, (target["y_min"] + target["y_max"]) / 2.0],
        dtype=float,
    )
    selected: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for wall in walls:
        grouped.setdefault(str(wall.get("label", "")), []).append(wall)

    for group in grouped.values():
        extent = _group_component_extent(group)
        if extent is None:
            continue
        x_min, x_max, y_min, y_max = extent
        center = np.asarray([(x_min + x_max) / 2.0, (y_min + y_max) / 2.0], dtype=float)
        target_horizontal, target_vertical = _point_sides(target_center, center)
        if reference_position:
            reference_horizontal, reference_vertical = _point_sides(
                np.asarray(reference_position[:2], dtype=float), center
            )
            if target_horizontal == reference_horizontal:
                desired_sides = {target_horizontal, reference_vertical}
            elif target_vertical == reference_vertical:
                desired_sides = {target_vertical, reference_horizontal}
            else:
                desired_sides = {reference_horizontal, target_vertical}
        else:
            desired_sides = {target_horizontal, target_vertical}
        horizontal_side = next((side for side in desired_sides if side in {"left", "right"}), target_horizontal)
        vertical_side = next((side for side in desired_sides if side in {"top", "bottom"}), target_vertical)
        corner = np.asarray(
            [
                x_max if horizontal_side == "right" else x_min,
                y_max if vertical_side == "top" else y_min,
            ],
            dtype=float,
        )
        compatible = [wall for wall in group if wall["side"] in desired_sides]
        if not compatible:
            continue
        span = max(min(x_max - x_min, y_max - y_min), 1e-6)
        corner_limit = max(2.0, 0.30 * span)
        near_corner = [
            wall for wall in compatible
            if _segment_point_distance(wall["segment"], corner) <= corner_limit
        ]
        selected.extend(near_corner if _covers_two_sides(near_corner, desired_sides) else compatible)
    return selected


def _point_sides(point: np.ndarray, center: np.ndarray) -> tuple[str, str]:
    return (
        "right" if point[0] >= center[0] else "left",
        "top" if point[1] >= center[1] else "bottom",
    )


def _group_component_extent(walls: list[dict[str, Any]]) -> tuple[float, float, float, float] | None:
    extents = [wall.get("component_extent") for wall in walls if len(wall.get("component_extent") or []) == 4]
    if not extents:
        return None
    return (
        float(min(extent[0] for extent in extents)),
        float(max(extent[1] for extent in extents)),
        float(min(extent[2] for extent in extents)),
        float(max(extent[3] for extent in extents)),
    )


def _covers_two_sides(walls: list[dict[str, Any]], sides: set[str]) -> bool:
    return len({wall["side"] for wall in walls if wall["side"] in sides}) >= min(2, len(sides))


def _segment_point_distance(segment: list[float], point: np.ndarray) -> float:
    x0, y0, x1, y1 = segment
    start = np.asarray([x0, y0], dtype=float)
    end = np.asarray([x1, y1], dtype=float)
    direction = end - start
    length_sq = float(np.dot(direction, direction))
    if length_sq <= 1e-12:
        return float(np.linalg.norm(point - start))
    t = float(np.clip(np.dot(point - start, direction) / length_sq, 0.0, 1.0))
    projection = start + t * direction
    return float(np.linalg.norm(point - projection))


def _major_partitions(
    walls: list[dict[str, Any]],
    orientation: str,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> list[tuple[float, float]]:
    coordinate_index = 1 if orientation == "horizontal" else 0
    scene_min = y_min if orientation == "horizontal" else x_min
    scene_max = y_max if orientation == "horizontal" else x_max
    orthogonal_span = (x_max - x_min) if orientation == "horizontal" else (y_max - y_min)
    tolerance = max(0.2, 0.012 * orthogonal_span)
    clusters: list[list[dict[str, Any]]] = []
    for wall in sorted((item for item in walls if item["orientation"] == orientation), key=lambda item: item["center"][coordinate_index]):
        coordinate = wall["center"][coordinate_index]
        if not clusters or abs(coordinate - np.mean([item["center"][coordinate_index] for item in clusters[-1]])) > tolerance:
            clusters.append([wall])
        else:
            clusters[-1].append(wall)
    output: list[tuple[float, float]] = []
    for cluster in clusters:
        coordinate = float(np.mean([item["center"][coordinate_index] for item in cluster]))
        if coordinate <= scene_min + tolerance or coordinate >= scene_max - tolerance:
            continue
        intervals = [
            (item["extent"][0], item["extent"][1]) if orientation == "horizontal" else (item["extent"][2], item["extent"][3])
            for item in cluster
        ]
        coverage = _merged_interval_length(intervals) / max(orthogonal_span, 1e-6)
        if coverage >= 0.5:
            output.append((coordinate, coverage))
    return output


def _best_split(partitions: list[tuple[float, float]], center: float) -> float | None:
    if not partitions:
        return None
    return max(partitions, key=lambda item: (item[1], -abs(item[0] - center)))[0]


def _refine_horizontal_room_width(region: dict[str, float], walls: list[dict[str, Any]]) -> None:
    span = region["y_max"] - region["y_min"]
    boundaries = _boundary_coordinates(
        walls, "vertical", region["y_min"], region["y_max"], span
    )
    if len(boundaries) >= 2:
        region["x_min"] = float(min(boundaries))
        region["x_max"] = float(max(boundaries))


def _refine_vertical_room_height(region: dict[str, float], walls: list[dict[str, Any]]) -> None:
    span = region["x_max"] - region["x_min"]
    boundaries = _boundary_coordinates(
        walls, "horizontal", region["x_min"], region["x_max"], span
    )
    if len(boundaries) >= 2:
        region["y_min"] = float(min(boundaries))
        region["y_max"] = float(max(boundaries))


def _boundary_coordinates(
    walls: list[dict[str, Any]],
    orientation: str,
    interval_min: float,
    interval_max: float,
    interval_span: float,
) -> list[float]:
    coordinate_index = 0 if orientation == "vertical" else 1
    tolerance = max(0.2, 0.012 * interval_span)
    clusters: list[list[dict[str, Any]]] = []
    matching = sorted(
        (wall for wall in walls if wall["orientation"] == orientation),
        key=lambda wall: wall["center"][coordinate_index],
    )
    for wall in matching:
        coordinate = wall["center"][coordinate_index]
        if not clusters or abs(coordinate - np.mean([item["center"][coordinate_index] for item in clusters[-1]])) > tolerance:
            clusters.append([wall])
        else:
            clusters[-1].append(wall)
    boundaries: list[float] = []
    for cluster in clusters:
        intervals = [
            (max(item["extent"][2], interval_min), min(item["extent"][3], interval_max))
            if orientation == "vertical"
            else (max(item["extent"][0], interval_min), min(item["extent"][1], interval_max))
            for item in cluster
        ]
        intervals = [(start, end) for start, end in intervals if end > start]
        if _merged_interval_length(intervals) >= 0.55 * interval_span:
            boundaries.append(float(np.mean([item["center"][coordinate_index] for item in cluster])))
    return boundaries


def _interval_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _merged_interval_length(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1] + 0.15:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return float(sum(end - start for start, end in merged))
