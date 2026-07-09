from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
REUSE_ROOT = ROOT / "reuse_configs"
GENERATED_ROOT = ROOT / "generated_scenes"
REUSE_BEGIN = "CKM_REUSE_CONFIG_BEGIN"
REUSE_END = "CKM_REUSE_CONFIG_END"
REUSE_REF_BEGIN = "CKM_REUSE_REF_BEGIN"
REUSE_REF_END = "CKM_REUSE_REF_END"
REUSE_SCHEMA = "ckm-reuse-config/v2"
REUSE_REF_SCHEMA = "ckm-reuse-ref/v1"
MAX_REUSE_CACHE_FILES = max(1, int(os.environ.get("CKM_REUSE_CACHE_LIMIT", "20")))


class ReuseConfigError(Exception):
    def __init__(self, message: str, details: Any | None = None):
        super().__init__(message)
        self.details = details


def build_run_summary(task_type: str, scene_id: str, config: dict[str, Any]) -> dict[str, Any]:
    compact = _compact_deployment_config(config)
    scene_fingerprint = _scene_fingerprint_for_scene(scene_id)
    source_filename = _source_filename_for_scene(scene_id)
    envelope = _envelope(
        "deployment",
        scene_id,
        compact,
        task_type=task_type,
        scene_fingerprint=scene_fingerprint,
        source_filename=source_filename,
    )
    summary = _deployment_summary(task_type, scene_id, compact)
    return _summary_payload(envelope, summary)


def build_scene_summary(
    scene_id: str,
    source_filename: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    compact = _compact_scene_config(config)
    scene_fingerprint = scene_config_fingerprint(compact)
    envelope = _envelope(
        "scene",
        scene_id,
        compact,
        source_filename=source_filename,
        scene_fingerprint=scene_fingerprint,
    )
    object_count = len(compact.get("objects", []))
    summary = f"Scene {scene_id}, source {source_filename}, {object_count} structures."
    return _summary_payload(envelope, summary)


def save_reuse_config(envelope: dict[str, Any]) -> dict[str, Any]:
    validated = _validate_envelope(dict(envelope or {}))
    cache_file = _write_cached_envelope(validated)
    _prune_reuse_cache()
    summary = _summary_from_envelope(validated)
    prompt = _reuse_prompt(validated, summary, cache_file)
    return {
        "schema": validated["schema"],
        "fingerprint": validated["fingerprint"],
        "summary": summary,
        "prompt": prompt,
        "cache_file": _relative_cache_path(cache_file),
        "config": validated,
        "saved": True,
    }


def parse_reuse_config(text: str) -> dict[str, Any] | None:
    source = str(text or "")
    full = _extract_marked_json(source, REUSE_BEGIN, REUSE_END)
    if full is not None:
        return _augment_scene_reuse_from_manifest(_validate_envelope(full))
    ref = _extract_marked_json(source, REUSE_REF_BEGIN, REUSE_REF_END)
    if ref is not None:
        return _load_reuse_reference(ref)
    return None


def validate_deployment_reuse(envelope: dict[str, Any], scene_id: str, task_type: str) -> dict[str, Any]:
    if envelope.get("kind") != "deployment":
        raise ReuseConfigError(
            "The pasted configuration is for scene modeling and cannot be reused as a deployment requirement.",
            {"expected_kind": "deployment", "actual_kind": envelope.get("kind")},
        )
    mismatches: dict[str, Any] = {}
    if str(envelope.get("task_type")) != task_type:
        mismatches["task_type"] = {"current": task_type, "required": envelope.get("task_type")}

    required_scene = str(envelope.get("scene_id"))
    if required_scene != scene_id:
        required_fingerprint = str(envelope.get("scene_fingerprint") or "")
        current_fingerprint = _scene_fingerprint_for_scene(scene_id)
        required_source = str(envelope.get("source_filename") or _source_filename_for_scene(required_scene) or "")
        current_source = str(_source_filename_for_scene(scene_id) or "")
        same_fingerprint = bool(required_fingerprint and required_fingerprint == current_fingerprint)
        same_custom_source = bool(
            required_source
            and current_source
            and required_source == current_source
            and required_scene.startswith("custom_")
            and str(scene_id).startswith("custom_")
        )
        if not same_fingerprint and not same_custom_source:
            mismatches["scene"] = {
                "current": scene_id,
                "required": required_scene,
                "current_source_filename": current_source or None,
                "required_source_filename": required_source or None,
                "current_fingerprint": current_fingerprint,
                "required_fingerprint": required_fingerprint,
            }

    if mismatches:
        raise ReuseConfigError("The reuse configuration does not match the current scene or task.", mismatches)
    return dict(envelope["payload"])


def validate_scene_reuse(envelope: dict[str, Any], source_filename: str) -> dict[str, Any]:
    if envelope.get("kind") != "scene":
        raise ReuseConfigError(
            "The pasted configuration is for deployment and cannot be used for scene modeling.",
            {"expected_kind": "scene", "actual_kind": envelope.get("kind")},
        )
    if str(envelope.get("source_filename")) != source_filename:
        raise ReuseConfigError(
            "The scene reuse configuration does not match the current import file.",
            {"current": source_filename, "required": envelope.get("source_filename")},
        )
    return dict(envelope["payload"])


def scene_config_fingerprint(config: dict[str, Any]) -> str:
    compact = _compact_scene_config(config)
    match_payload = {
        "source_filename": compact.get("source_filename"),
        "objects": sorted(
            (_scene_match_object(item) for item in compact.get("objects", [])),
            key=lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        ),
    }
    return "CKM-SCENE-" + _hash_payload(match_payload)[:16]


def _extract_marked_json(text: str, begin: str, end: str) -> dict[str, Any] | None:
    pattern = re.escape(begin) + r"\s*(\{.*?\})\s*" + re.escape(end)
    match = re.search(pattern, text, flags=re.DOTALL)
    if not match:
        return None
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        raise ReuseConfigError("Reuse configuration JSON could not be parsed.", {"line": exc.lineno, "column": exc.colno}) from exc
    if not isinstance(payload, dict):
        raise ReuseConfigError("Reuse configuration must be a JSON object.")
    return payload


def _validate_envelope(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("schema") != REUSE_SCHEMA:
        raise ReuseConfigError("Unsupported reuse configuration version.", payload.get("schema"))
    if payload.get("kind") not in {"scene", "deployment"} or not isinstance(payload.get("payload"), dict):
        raise ReuseConfigError("Reuse configuration is missing a valid kind or payload.")
    return payload


def _load_reuse_reference(ref: dict[str, Any]) -> dict[str, Any]:
    if ref.get("schema") != REUSE_REF_SCHEMA:
        raise ReuseConfigError("Unsupported reuse reference version.", ref.get("schema"))
    kind = str(ref.get("kind", ""))
    fingerprint = str(ref.get("fingerprint", ""))
    if kind not in {"scene", "deployment"}:
        raise ReuseConfigError("Invalid reuse reference kind.", kind)
    if not re.fullmatch(r"CKM-[0-9a-f]{16}", fingerprint):
        raise ReuseConfigError("Invalid reuse reference fingerprint.", fingerprint)
    path = _cache_path(kind, fingerprint)
    if not path.is_file():
        raise ReuseConfigError(
            "Local reuse cache not found. Save the configuration from the original result page, then copy the generated reuse prompt.",
            {"fingerprint": fingerprint, "expected_file": _relative_cache_path(path)},
        )
    envelope = _validate_envelope(json.loads(path.read_text(encoding="utf-8")))
    if envelope.get("kind") != kind or envelope.get("fingerprint") != fingerprint:
        raise ReuseConfigError("Local reuse cache does not match the reference.", {"fingerprint": fingerprint})
    return _augment_scene_reuse_from_manifest(envelope)


def _augment_scene_reuse_from_manifest(envelope: dict[str, Any]) -> dict[str, Any]:
    if envelope.get("kind") != "scene":
        return envelope
    payload = envelope.get("payload")
    objects = payload.get("objects") if isinstance(payload, dict) else None
    if not isinstance(objects, list) or not objects:
        return envelope
    if all(_has_scene_geometry_fields(item) for item in objects if isinstance(item, dict)):
        return envelope
    scene_id = str(envelope.get("scene_id") or "")
    manifest_path = GENERATED_ROOT / scene_id / "manifest.json"
    if not manifest_path.is_file():
        return envelope
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return envelope
    if envelope.get("source_filename") and manifest.get("source_filename") != envelope.get("source_filename"):
        return envelope
    source_by_id = {
        str(item.get("component_id")): item
        for item in manifest.get("source_objects", [])
        if isinstance(item, dict) and item.get("component_id")
    }
    changed = False
    augmented_objects: list[Any] = []
    for item in objects:
        if not isinstance(item, dict):
            augmented_objects.append(item)
            continue
        source = source_by_id.get(str(item.get("component_id")))
        if not source:
            augmented_objects.append(item)
            continue
        merged = dict(item)
        for key in ("primitive", "center_m", "size_m"):
            if merged.get(key) is None and source.get(key) is not None:
                merged[key] = _round_sequence(source.get(key)) if key in {"center_m", "size_m"} else source.get(key)
                changed = True
        augmented_objects.append(merged)
    if not changed:
        return envelope
    augmented_payload = {**payload, "objects": augmented_objects}
    return {**envelope, "payload": augmented_payload}


def _has_scene_geometry_fields(item: dict[str, Any]) -> bool:
    return item.get("center_m") is not None and item.get("size_m") is not None


def _envelope(kind: str, scene_id: str, payload: dict[str, Any], **metadata: Any) -> dict[str, Any]:
    fingerprint_payload = dict(payload)
    if kind == "scene":
        fingerprint_payload.pop("bounds_margin_percent", None)
    return {
        "schema": REUSE_SCHEMA,
        "kind": kind,
        "scene_id": scene_id,
        **{key: value for key, value in metadata.items() if value is not None},
        "fingerprint": "CKM-" + _hash_payload(fingerprint_payload)[:16],
        "payload": payload,
    }


def _summary_payload(envelope: dict[str, Any], summary: str) -> dict[str, Any]:
    return {
        "schema": envelope["schema"],
        "fingerprint": envelope["fingerprint"],
        "summary": summary,
        "prompt": "",
        "cache_file": None,
        "config": envelope,
        "saved": False,
    }


def _reuse_prompt(envelope: dict[str, Any], summary: str, cache_file: Path) -> str:
    label = "scene configuration" if envelope["kind"] == "scene" else "deployment configuration"
    ref = {
        "schema": REUSE_REF_SCHEMA,
        "kind": envelope["kind"],
        "fingerprint": envelope["fingerprint"],
        "scene_id": envelope["scene_id"],
        "cache_file": _relative_cache_path(cache_file),
    }
    for key in ("source_filename", "task_type", "scene_fingerprint"):
        if key in envelope:
            ref[key] = envelope[key]
    return (
        f"Please reuse the locally saved {label} {envelope['fingerprint']}. {summary}\n"
        f"{_usage_hint(envelope)}\n"
        f"{REUSE_REF_BEGIN}\n"
        f"{json.dumps(ref, ensure_ascii=False, sort_keys=True)}\n"
        f"{REUSE_REF_END}"
    )


def _write_cached_envelope(envelope: dict[str, Any]) -> Path:
    path = _cache_path(str(envelope["kind"]), str(envelope["fingerprint"]))
    REUSE_ROOT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(envelope, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    return path


def _prune_reuse_cache() -> None:
    if not REUSE_ROOT.exists():
        return
    files = sorted(REUSE_ROOT.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    for path in files[MAX_REUSE_CACHE_FILES:]:
        try:
            path.unlink()
        except OSError:
            pass


def _cache_path(kind: str, fingerprint: str) -> Path:
    return REUSE_ROOT / f"{kind}_{fingerprint}.json"


def _relative_cache_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _compact_scene_config(config: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {
        "source_filename": config.get("source_filename"),
        "bounds_margin_percent": _round_value(config.get("bounds_margin_percent", 0)),
        "objects": [],
    }
    for item in config.get("objects", []):
        if not isinstance(item, dict):
            continue
        entry = {
            "component_id": item.get("component_id"),
            "semantic_label": item.get("semantic_label"),
            "material_type": item.get("material_type"),
            "thickness_m": _round_value(item.get("thickness_m")),
        }
        primitive = str(item.get("primitive", "source_mesh") or "source_mesh")
        custom = primitive != "source_mesh" or str(item.get("component_id", "")).startswith("custom_")
        if custom:
            entry["primitive"] = "cuboid"
        if item.get("center_m") is not None:
            entry["center_m"] = _round_sequence(item.get("center_m"))
        if item.get("size_m") is not None:
            entry["size_m"] = _round_sequence(item.get("size_m"))
        compact["objects"].append(entry)
    return compact


def _compact_deployment_config(config: dict[str, Any]) -> dict[str, Any]:
    modules = config.get("modules", {}) if isinstance(config.get("modules"), dict) else {}
    compact = {
        "version": config.get("version", 1),
        "task_type": config.get("task_type"),
        "scene": config.get("scene"),
        "requirement": config.get("requirement", ""),
        "modules": modules,
    }
    execution = config.get("execution")
    if isinstance(execution, dict):
        compact["execution"] = _compact_execution_config(execution)
    return compact


def _compact_execution_config(execution: dict[str, Any]) -> dict[str, Any]:
    self_check = execution.get("self_check") if isinstance(execution.get("self_check"), dict) else {}
    return {
        "self_check": {
            "enabled": bool(self_check.get("enabled", False)),
            "max_iterations": _round_value(self_check.get("max_iterations", 3)),
            "target_coverage_percent": _round_value(self_check.get("target_coverage_percent")),
            "target_mean_quality": _round_value(self_check.get("target_mean_quality")),
            "target_worst_quality": _round_value(self_check.get("target_worst_quality")),
        }
    }


def _scene_match_object(item: dict[str, Any]) -> dict[str, Any]:
    result = {
        "semantic_label": item.get("semantic_label"),
        "material_type": item.get("material_type"),
        "thickness_m": item.get("thickness_m"),
    }
    if item.get("center_m") is not None:
        result["center_m"] = item.get("center_m")
    if item.get("size_m") is not None:
        result["size_m"] = item.get("size_m")
    if item.get("primitive") == "cuboid":
        result.update({
            "primitive": "cuboid",
        })
    else:
        result["component_id"] = item.get("component_id")
    return result


def _summary_from_envelope(envelope: dict[str, Any]) -> str:
    payload = envelope.get("payload", {})
    if envelope.get("kind") == "scene":
        object_count = len(payload.get("objects", [])) if isinstance(payload.get("objects"), list) else 0
        return (
            f"Scene {envelope.get('scene_id')}, source {envelope.get('source_filename')}, "
            f"{object_count} structures."
        )
    return _deployment_summary(str(envelope.get("task_type", "")), str(envelope.get("scene_id", "")), payload)


def _usage_hint(envelope: dict[str, Any]) -> str:
    if envelope.get("kind") == "scene":
        source = envelope.get("source_filename", "the same scene file")
        return f"Usage: when re-importing {source}, paste this prompt into Scene description."
    task = str(envelope.get("task_type", "")).upper()
    return f"Usage: select the matching scene and {task} task, then paste this prompt into Deployment requirement."


def _deployment_summary(task_type: str, scene_id: str, config: dict[str, Any]) -> str:
    modules = config.get("modules", {})
    target = modules.get("target", {}).get("id", "")
    candidate = modules.get("candidate", {}).get("id", "")
    ckm_module = modules.get("ckm", {}).get("id", "")
    optimizer = modules.get("optimizer", {}).get("id", "")
    return (
        f"Scene {scene_id}, task {task_type.upper()}, module chain "
        f"{target} -> {candidate} -> {ckm_module} -> {optimizer}。"
    )


def _scene_fingerprint_for_scene(scene_id: str) -> str | None:
    if not str(scene_id).startswith("custom_"):
        return f"builtin:{scene_id}"
    path = GENERATED_ROOT / str(scene_id) / "manifest.json"
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if manifest.get("scene_fingerprint"):
        return str(manifest["scene_fingerprint"])
    return scene_config_fingerprint({
        "source_filename": manifest.get("source_filename"),
        "objects": manifest.get("source_objects", []),
    })


def _source_filename_for_scene(scene_id: str) -> str | None:
    if not str(scene_id).startswith("custom_"):
        return None
    path = GENERATED_ROOT / str(scene_id) / "manifest.json"
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    source = str(manifest.get("source_filename") or "").strip()
    return source or None


def _hash_payload(payload: Any) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _round_sequence(value: Any) -> list[float] | Any:
    if not isinstance(value, (list, tuple)):
        return value
    return [_round_value(item) for item in value]


def _round_value(value: Any) -> Any:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    if not number == number or number in {float("inf"), float("-inf")}:
        return value
    return round(number, 6)
