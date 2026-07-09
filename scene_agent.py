from __future__ import annotations

import math
import re
from collections import Counter
from copy import deepcopy
from typing import Any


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


def check_scene_import(payload: dict[str, Any]) -> dict[str, Any]:
    geometry = payload.get("geometry") if isinstance(payload.get("geometry"), dict) else {}
    objects = _objects(payload.get("objects"))
    previous_objects = _objects(payload.get("previous_objects"))
    description = str(payload.get("description") or geometry.get("description") or "").strip()
    edit_instruction = str(payload.get("edit_instruction") or "").strip()
    stage = str(payload.get("stage") or "proposal").strip().lower()

    issues: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []

    checks.append(_description_check(description, objects, issues, actions))
    checks.append(_geometry_check(geometry, objects, issues, actions))
    checks.append(_obstruction_check(objects, issues, actions))
    if edit_instruction:
        checks.append(_edit_check(edit_instruction, previous_objects, objects, issues))
    actions = _dedupe_actions(actions)

    severity_rank = {"info": 0, "warning": 1, "review": 2}
    highest = max((severity_rank.get(str(issue.get("severity")), 0) for issue in issues), default=0)
    status = "needs_review" if highest >= 2 else "warnings" if highest == 1 or actions else "clean"
    return {
        "status": status,
        "stage": stage,
        "summary": _summary(status, issues, actions),
        "checks": checks,
        "issues": issues,
        "actions": actions,
    }


def _description_check(
    description: str,
    objects: list[dict[str, Any]],
    issues: list[dict[str, Any]],
    actions: list[dict[str, Any]],
) -> dict[str, Any]:
    text = description.lower()
    labels = " ".join(str(item.get("semantic_label") or "").lower() for item in objects)
    materials = Counter(str(item.get("material_type") or "").lower() for item in objects)
    found = 0

    if not text:
        issues.append(_issue(
            "scene_description_missing",
            "warning",
            "description_consistency",
            "Scene description is empty",
            "The initial material proposal must rely only on geometry heuristics.",
            "Add a short description before re-analyzing if material semantics matter.",
        ))
        return _check("description_consistency", "warnings", "No scene description was provided.")

    if _has_any(text, ("road", "street", "outdoor", "道路", "街道", "室外")):
        found += 1
        if not _has_any(labels, ("road", "street", "ground", "building", "wall", "道路", "地面", "建筑", "墙")):
            issues.append(_issue(
                "outdoor_description_no_ground_or_building",
                "warning",
                "description_consistency",
                "Outdoor/road description is not reflected in object labels",
                "Deployment masks and materials may look like generic indoor objects.",
                "Review labels and mark road/ground/building surfaces explicitly.",
            ))
        for item in objects:
            label = str(item.get("semantic_label") or "").lower()
            if _has_any(label, ("road", "street", "asphalt", "ground", "道路", "地面")) and item.get("material_type") not in {"medium_dry_ground", "very_dry_ground", "wet_ground"}:
                actions.append(_patch_action(
                    item,
                    {"material_type": "medium_dry_ground"},
                    "Use ground material for road/ground-like surface.",
                    "Road and ground labels should use an ITU ground material rather than a building material.",
                ))

    if _has_any(text, ("room", "indoor", "office", "meeting", "室内", "房间", "办公室", "会议室")):
        found += 1
        if not _has_any(labels, ("wall", "floor", "ceiling", "ground", "墙", "地面", "天花")):
            issues.append(_issue(
                "indoor_description_no_room_surfaces",
                "warning",
                "description_consistency",
                "Indoor description lacks room-surface labels",
                "The scene may miss floor/wall semantics used by structure maps and deployment constraints.",
                "Review the component labels; add or relabel floor/wall surfaces where appropriate.",
            ))

    if _has_any(text, ("glass", "window", "玻璃", "窗")):
        found += 1
        glass_like = [item for item in objects if _has_any(str(item.get("semantic_label") or "").lower(), ("glass", "window", "玻璃", "窗"))]
        for item in glass_like:
            if item.get("material_type") != "glass":
                actions.append(_patch_action(
                    item,
                    {"material_type": "glass"},
                    "Use glass material for glass/window-like component.",
                    "The user description mentions glass/window semantics.",
                ))
        if not glass_like and materials.get("glass", 0) == 0:
            issues.append(_issue(
                "glass_description_no_glass_material",
                "warning",
                "description_consistency",
                "Glass/window description is not reflected in materials",
                "Transparent or weakly blocking surfaces may be modeled as opaque materials.",
                "Review components that correspond to windows or glass walls.",
            ))

    status = "clean" if found and not any(issue["category"] == "description_consistency" for issue in issues) else "warnings" if found else "clean"
    return _check("description_consistency", status, "Compared scene description with object labels and material choices.")


def _geometry_check(
    geometry: dict[str, Any],
    objects: list[dict[str, Any]],
    issues: list[dict[str, Any]],
    actions: list[dict[str, Any]],
) -> dict[str, Any]:
    bounds = geometry.get("bounds_m") if isinstance(geometry.get("bounds_m"), dict) else {}
    spans = [_span(bounds, axis) for axis in ("x", "y", "z")]
    finite_spans = [span for span in spans if span is not None and math.isfinite(span)]
    if len(finite_spans) == 3:
        horizontal = max(finite_spans[0], finite_spans[1])
        vertical = finite_spans[2]
        if horizontal > 3000 or vertical > 500:
            issues.append(_issue(
                "scene_scale_large",
                "review",
                "geometry_sanity",
                "Scene scale is unusually large",
                f"Bounds span roughly {horizontal:.1f} m horizontally and {vertical:.1f} m vertically.",
                "Confirm the input unit and up axis before building the scene.",
            ))
        if 0 < horizontal < 0.5 or 0 < vertical < 0.05:
            issues.append(_issue(
                "scene_scale_small",
                "review",
                "geometry_sanity",
                "Scene scale is unusually small",
                f"Bounds span roughly {horizontal:.3g} m horizontally and {vertical:.3g} m vertically.",
                "Confirm whether the file was imported with meters, centimeters, or millimeters.",
            ))
        if horizontal > 0 and vertical / horizontal > 5:
            issues.append(_issue(
                "scene_up_axis_suspicious",
                "review",
                "geometry_sanity",
                "Vertical span dominates horizontal span",
                "The selected up axis may be wrong, or the model may be rotated.",
                "Check the preview and re-import with the correct up axis if necessary.",
            ))

    empty_labels = [item for item in objects if not str(item.get("semantic_label") or "").strip()]
    for item in empty_labels[:12]:
        actions.append(_patch_action(
            item,
            {"semantic_label": str(item.get("component_id") or "scene_object")},
            "Fill empty semantic label.",
            "Empty labels make later structure and material review harder.",
        ))

    for item in objects:
        thickness = _float(item.get("thickness_m"))
        if thickness is not None and thickness < 0.005:
            actions.append(_patch_action(
                item,
                {"thickness_m": 0.02},
                "Raise very small electromagnetic thickness.",
                "Extremely small radio-material thickness can make RT behavior brittle.",
            ))
        size = _vector(item.get("size_m"))
        if size and max(size) / max(min(size), 1e-9) > 2000:
            issues.append(_issue(
                f"object_extreme_aspect_{item.get('component_id')}",
                "warning",
                "geometry_sanity",
                "Object has an extreme aspect ratio",
                f"{item.get('component_id')} may be a thin shell, floor, or accidental sliver.",
                "Review whether this object should be a boundary surface or ignored.",
                component_id=item.get("component_id"),
            ))

    status = "needs_review" if any(issue["category"] == "geometry_sanity" and issue["severity"] == "review" for issue in issues) else "warnings" if any(issue["category"] == "geometry_sanity" for issue in issues) or actions else "clean"
    return _check("geometry_sanity", status, "Checked scale, axis plausibility, labels, thickness, and object dimensions.")


def _obstruction_check(
    objects: list[dict[str, Any]],
    issues: list[dict[str, Any]],
    actions: list[dict[str, Any]],
) -> dict[str, Any]:
    labels = [str(item.get("semantic_label") or "").lower() for item in objects]
    blocker_like = [
        item for item, label in zip(objects, labels)
        if _has_any(label, ("wall", "building", "structure", "glass", "vehicle", "墙", "建筑", "结构", "玻璃"))
    ]
    floor_like = [
        item for item, label in zip(objects, labels)
        if _has_any(label, ("ground", "floor", "road", "地面", "地板", "道路"))
    ]
    if not blocker_like:
        issues.append(_issue(
            "no_blocker_like_objects",
            "warning",
            "obstruction_semantics",
            "No obvious blocking structures are labeled",
            "Blocked regions may be empty or dominated by generic object geometry.",
            "Label walls, buildings, glass, or large structures explicitly before build.",
        ))
    if not floor_like:
        issues.append(_issue(
            "no_floor_or_ground_label",
            "warning",
            "obstruction_semantics",
            "No floor/ground-like object is labeled",
            "Scene bounds and visual structure maps may be harder to interpret.",
            "If the file lacks a ground plane, use the scene edit input to add one.",
        ))

    for item in objects:
        label = str(item.get("semantic_label") or "").lower()
        material = str(item.get("material_type") or "").lower()
        if _has_any(label, ("wall", "building", "structure", "墙", "建筑")) and material in {"medium_dry_ground", "very_dry_ground", "wet_ground"}:
            actions.append(_patch_action(
                item,
                {"material_type": "concrete"},
                "Use building material for wall/building-like object.",
                "Ground material on vertical blockers can make the scene semantics confusing.",
            ))
        if _has_any(label, ("glass", "window", "玻璃", "窗")) and material != "glass":
            actions.append(_patch_action(
                item,
                {"material_type": "glass"},
                "Use glass material for glass/window-like blocker.",
                "Glass-like objects should remain visible as weak blockers in structure maps.",
            ))

    status = "warnings" if any(issue["category"] == "obstruction_semantics" for issue in issues) or actions else "clean"
    return _check("obstruction_semantics", status, "Reviewed labels and materials that affect blocked-region interpretation.")


def _edit_check(
    instruction: str,
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    issues: list[dict[str, Any]],
) -> dict[str, Any]:
    if not before:
        return _check("scene_edit_consistency", "clean", "No previous object list was supplied for edit comparison.")
    before_by_id = {str(item.get("component_id")): item for item in before}
    after_by_id = {str(item.get("component_id")): item for item in after}
    removed = [key for key in before_by_id if key not in after_by_id]
    added = [key for key in after_by_id if key not in before_by_id]
    changed = [
        key for key in after_by_id
        if key in before_by_id and _object_signature(before_by_id[key]) != _object_signature(after_by_id[key])
    ]
    if not added and not removed and not changed:
        issues.append(_issue(
            "scene_edit_no_effect",
            "review",
            "scene_edit_consistency",
            "Scene edit did not change any object",
            "The edit instruction may not have been understood.",
            "Revise the edit instruction or adjust the object rows manually.",
        ))
    if before and len(removed) / max(len(before), 1) > 0.5:
        issues.append(_issue(
            "scene_edit_large_deletion",
            "review",
            "scene_edit_consistency",
            "Scene edit removed more than half of the objects",
            "This may be intentional, but it has a large impact on blockers and materials.",
            "Review the deleted components before building.",
        ))
    summary = f"Compared edit instruction with object changes: {len(added)} added, {len(changed)} changed, {len(removed)} removed."
    status = "needs_review" if any(issue["category"] == "scene_edit_consistency" and issue["severity"] == "review" for issue in issues) else "clean"
    return _check("scene_edit_consistency", status, summary)


def _objects(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    return [deepcopy(item) for item in raw if isinstance(item, dict)]


def _check(check_id: str, status: str, summary: str) -> dict[str, Any]:
    return {"id": check_id, "status": status, "summary": summary}


def _issue(
    issue_id: str,
    severity: str,
    category: str,
    title: str,
    impact: str,
    suggestion: str,
    *,
    component_id: Any | None = None,
) -> dict[str, Any]:
    issue = {
        "id": issue_id,
        "severity": severity,
        "category": category,
        "title": title,
        "impact": impact,
        "suggestion": suggestion,
    }
    if component_id is not None:
        issue["component_id"] = str(component_id)
    return issue


def _patch_action(item: dict[str, Any], fields: dict[str, Any], summary: str, rationale: str) -> dict[str, Any]:
    clean_fields = {
        key: value
        for key, value in fields.items()
        if key in {"semantic_label", "material_type", "thickness_m"} and value is not None
    }
    return {
        "id": f"patch_{item.get('component_id')}_{'_'.join(clean_fields)}",
        "type": "patch_object_fields",
        "component_id": str(item.get("component_id") or ""),
        "fields": clean_fields,
        "summary": summary,
        "rationale": rationale,
        "auto_apply": True,
        "requires_user": False,
    }


def _dedupe_actions(actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for action in actions:
        fields = action.get("fields") if isinstance(action.get("fields"), dict) else {}
        key = (
            action.get("type"),
            action.get("component_id"),
            tuple(sorted((str(name), str(value)) for name, value in fields.items())),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(action)
    return deduped


def _summary(status: str, issues: list[dict[str, Any]], actions: list[dict[str, Any]]) -> str:
    if status == "clean":
        return "Scene self-check found no obvious consistency issues."
    review = sum(1 for issue in issues if issue.get("severity") == "review")
    warnings = sum(1 for issue in issues if issue.get("severity") == "warning")
    fix_count = len(actions)
    if review:
        return f"Scene self-check needs review: {review} review item(s), {warnings} warning(s), {fix_count} low-risk fix(es)."
    return f"Scene self-check found {warnings} warning(s) and {fix_count} low-risk fix(es)."


def _has_any(text: str, tokens: tuple[str, ...]) -> bool:
    return any(token in text for token in tokens)


def _span(bounds: dict[str, Any], axis: str) -> float | None:
    values = bounds.get(axis)
    if not isinstance(values, (list, tuple)) or len(values) < 2:
        return None
    try:
        return float(values[1]) - float(values[0])
    except (TypeError, ValueError):
        return None


def _float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _vector(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    try:
        result = [float(value[index]) for index in range(3)]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(item) and item > 0 for item in result):
        return None
    return result


def _object_signature(item: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(item.get("semantic_label") or ""),
        str(item.get("material_type") or ""),
        round(_float(item.get("thickness_m")) or 0.0, 6),
        tuple(round(value, 6) for value in (_vector(item.get("center_m")) or [])),
        tuple(round(value, 6) for value in (_vector(item.get("size_m")) or [])),
    )
