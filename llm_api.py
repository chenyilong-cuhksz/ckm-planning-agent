from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


class LlmApiError(Exception):
    pass


class _LlmHttpError(LlmApiError):
    def __init__(self, status: int, summary: str):
        self.status = status
        self.summary = summary
        super().__init__(f"Model API returned HTTP {status}: {summary}")


@dataclass(frozen=True)
class LlmConnection:
    base_url: str
    endpoint: str
    protocol: str
    model: str
    api_key: str
    connected_at: str


_LOCK = threading.RLock()
_CONNECTION: LlmConnection | None = None
DEFAULT_MODEL = os.environ.get("CKM_DEFAULT_LLM_MODEL", "gpt-5.5").strip()
DEFAULT_API_KEY = os.environ.get("CKM_DEFAULT_LLM_API_KEY", "").strip()


def get_llm_status() -> dict[str, Any]:
    with _LOCK:
        connection = _CONNECTION
    if connection is None:
        return {
            "configured": False,
            "protocol": "auto",
            "default_key_available": bool(DEFAULT_API_KEY),
            "default_model": DEFAULT_MODEL,
        }
    return {
        "configured": True,
        "protocol": connection.protocol,
        "base_url": connection.base_url,
        "model": connection.model,
        "connected_at": connection.connected_at,
    }


def disconnect_llm() -> dict[str, Any]:
    global _CONNECTION
    with _LOCK:
        _CONNECTION = None
    return get_llm_status()


def analyze_scene_model(
    geometry: dict[str, Any],
    preview_data_uri: str,
    user_description: str = "",
) -> dict[str, Any]:
    with _LOCK:
        connection = _CONNECTION
    if connection is None:
        raise LlmApiError("Model API is not configured")

    allowed_materials = [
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
    ]
    prompt = (
        "Analyze this triangle-mesh scene for Sionna RT. Use the rendered views and deterministic geometry "
        "statistics below. Return JSON only with keys scene_type, summary, category_materials, and objects. "
        "category_materials may contain floor, wall, furniture, and object entries, each with semantic_label, "
        "material_type, thickness_m, confidence, and reasoning. objects is optional and should contain only "
        "high-confidence overrides for representative component_ids. material_type must be one of: "
        f"{', '.join(allowed_materials)}. confidence must be 0..1. Do not invent extra components. "
        "Prefer compact category rules over repeating similar disconnected furniture components. Treat material "
        "assignments as suggestions when visual evidence is weak.\n\n"
        f"User description: {user_description or 'Not provided'}\n"
        f"Geometry JSON: {json.dumps(geometry, ensure_ascii=False)}"
    )

    if connection.protocol == "openai-responses":
        text = _scene_analysis_responses(connection, prompt, preview_data_uri)
    else:
        text = _scene_analysis_chat(connection, prompt, preview_data_uri)

    try:
        result = json.loads(_extract_json_object(text))
    except json.JSONDecodeError as exc:
        raise LlmApiError("Scene analysis did not return valid JSON") from exc
    if not isinstance(result, dict):
        raise LlmApiError("Scene analysis JSON must be an object")
    return result


def plan_scene_edits(instruction: str, scene_context: dict[str, Any]) -> dict[str, Any]:
    with _LOCK:
        connection = _CONNECTION
    if connection is None:
        raise LlmApiError("Model API is not configured")
    if not instruction.strip():
        raise LlmApiError("Scene edit instruction is required")

    prompt = (
        "Convert the user's scene-edit instruction into a short operation list for a Sionna RT scene. "
        "Return strict JSON with keys operations and explanation. Supported operations are: "
        "delete with component_ids; update with component_id or component_ids plus any of semantic_label, material_type, "
        "thickness_m, center_m=[x,y,z], size_m=[sx,sy,sz]; and add_cuboid with a unique component_id beginning with "
        "custom_, semantic_label, material_type, thickness_m, center_m, size_m, and reasoning. Do not include unaffected "
        "objects in operations. Use meters. All size values must be positive. For a ground or ceiling slab, center_z must account "
        "for half its thickness. Do not invent unsupported primitives. material_type must be one of concrete, brick, "
        "plasterboard, wood, glass, ceiling_board, chipboard, plywood, marble, metal, very_dry_ground, "
        "medium_dry_ground, wet_ground. If a spatial phrase such as upper-left is used, infer it from scene bounds and "
        "object centers. Return JSON only.\n\n"
        f"Scene context: {json.dumps(scene_context, ensure_ascii=False)}\n"
        f"User instruction: {instruction.strip()}"
    )
    if connection.protocol == "openai-responses":
        data = _post_json(
            connection.endpoint,
            {
                "model": connection.model,
                "instructions": "You edit structured 3D radio scenes. Output strict JSON only.",
                "input": prompt,
                "max_output_tokens": 8000,
            },
            connection.api_key,
            timeout_seconds=180,
            max_retries=2,
        )
        text = _responses_text(data)
    else:
        data = _post_json(
            connection.endpoint,
            {
                "model": connection.model,
                "messages": [
                    {"role": "system", "content": "You edit structured 3D radio scenes. Output strict JSON only."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0,
                "max_tokens": 8000,
            },
            connection.api_key,
            timeout_seconds=180,
            max_retries=2,
        )
        text = _chat_response_text(data, "Scene edit planning")
    try:
        result = json.loads(_extract_json_object(text))
    except json.JSONDecodeError as exc:
        raise LlmApiError("Scene edit planner did not return valid JSON") from exc
    if not isinstance(result, dict) or not isinstance(result.get("operations"), list):
        raise LlmApiError("Scene edit plan must contain an operations list")
    return result


def _scene_analysis_responses(connection: LlmConnection, prompt: str, preview_data_uri: str) -> str:
    base_payload = {
        "model": connection.model,
        "instructions": "You are a careful 3D scene and radio-material analyst. Output strict JSON only.",
        "max_output_tokens": 5000,
    }
    image_input = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": preview_data_uri},
            ],
        }
    ]
    try:
        data = _post_json(
            connection.endpoint,
            {**base_payload, "input": image_input},
            connection.api_key,
            timeout_seconds=180,
            max_retries=2,
        )
        return _responses_text(data)
    except LlmApiError:
        data = _post_json(
            connection.endpoint,
            {**base_payload, "input": prompt, "max_output_tokens": 6000},
            connection.api_key,
            timeout_seconds=180,
            max_retries=2,
        )
        return _responses_text(data)


def _scene_analysis_chat(connection: LlmConnection, prompt: str, preview_data_uri: str) -> str:
    system = "You are a careful 3D scene and radio-material analyst. Output strict JSON only."
    image_message = {
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": preview_data_uri}},
        ],
    }
    payload = {
        "model": connection.model,
        "messages": [{"role": "system", "content": system}, image_message],
        "temperature": 0,
        "max_completion_tokens": 5000,
    }
    try:
        data = _post_json(
            connection.endpoint,
            payload,
            connection.api_key,
            timeout_seconds=180,
            max_retries=2,
        )
        return _chat_response_text(data, "Scene analysis")
    except LlmApiError:
        data = _post_json(
            connection.endpoint,
            {
                "model": connection.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0,
                "max_tokens": 6000,
            },
            connection.api_key,
            timeout_seconds=180,
            max_retries=2,
        )
        return _chat_response_text(data, "Scene analysis")


def _chat_response_text(data: dict[str, Any], operation: str) -> str:
    try:
        choice = data["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LlmApiError(f"{operation} response is not compatible chat JSON") from exc
    content = message.get("content")
    if content:
        return _require_message_text(content)
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and "{" in reasoning and "}" in reasoning:
        return reasoning
    raise LlmApiError(
        f"{operation} returned no final message content "
        f"(finish_reason={choice.get('finish_reason')}, message_fields={sorted(message.keys())})"
    )


def plan_bs_deployment(requirement: str, scene_context: dict[str, Any]) -> dict[str, Any]:
    with _LOCK:
        connection = _CONNECTION
    if connection is None:
        raise LlmApiError("Model API is not configured")
    if not requirement.strip():
        raise LlmApiError("Deployment requirement is required")

    prompt = (
        "Convert the user's single-base-station deployment requirement into strict JSON. "
        "The result must contain objective, target_mode, target_region, power_region, constraints, ckm_plan, solver, and explanation. "
        "objective must be one of maximize_coverage, maximize_mean_power, maximize_worst_power. "
        "Choose maximize_mean_power for average/mean quality goals and maximize_worst_power for minimum, lowest, weakest, or cell-edge quality goals. "
        "target_mode must be specified_region. BS deployment does not run automatic blind-spot scanning. "
        "target_region must contain x_min, x_max, y_min, y_max, receiver_height_m, threshold_dbm, and optional exclude_dead_zones. "
        "power_region must contain x_min, x_max, y_min, y_max. constraints must contain bs_height_m, "
        "candidate_spacing_m, min_structure_clearance_m, max_candidates. ckm_plan must contain cell_size_m, "
        "samples_per_tx, validation_samples_per_tx, max_depth. solver.name must be exhaustive_single_bs. "
        "All regions must stay within the supplied scene bounds. If the requirement is ambiguous, use conservative "
        "defaults from scene_context and explain the assumption. Return JSON only.\n\n"
        f"Scene context: {json.dumps(scene_context, ensure_ascii=False)}\n"
        f"User requirement: {requirement.strip()}"
    )

    if connection.protocol == "openai-responses":
        data = _post_json(
            connection.endpoint,
            {
                "model": connection.model,
                "instructions": "You plan radio-network optimization tasks. Output strict JSON only.",
                "input": prompt,
                "max_output_tokens": 1800,
            },
            connection.api_key,
            timeout_seconds=120,
            max_retries=2,
        )
        text = _responses_text(data)
    else:
        data = _post_json(
            connection.endpoint,
            {
                "model": connection.model,
                "messages": [
                    {"role": "system", "content": "You plan radio-network optimization tasks. Output strict JSON only."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0,
                "max_tokens": 1800,
            },
            connection.api_key,
            timeout_seconds=120,
            max_retries=2,
        )
        try:
            text = _require_message_text(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise LlmApiError("BS deployment plan response is not compatible chat JSON") from exc

    try:
        result = json.loads(_extract_json_object(text))
    except json.JSONDecodeError as exc:
        raise LlmApiError("BS deployment planner did not return valid JSON") from exc
    if not isinstance(result, dict):
        raise LlmApiError("BS deployment plan must be a JSON object")
    return result


def plan_irs_deployment(requirement: str, scene_context: dict[str, Any]) -> dict[str, Any]:
    with _LOCK:
        connection = _CONNECTION
    if connection is None:
        raise LlmApiError("Model API is not configured")
    if not requirement.strip():
        raise LlmApiError("Deployment requirement is required")

    prompt = (
        "Convert the user's single-IRS deployment requirement into strict JSON. The BS position is known. "
        "The result must contain objective, target_mode, target_region, bs_position, mount_constraints, irs, "
        "ckm_plan, solver, and explanation. objective must be one of maximize_coverage, "
        "maximize_mean_power, maximize_worst_power. Choose maximize_mean_power for average/mean quality goals and maximize_worst_power "
        "for minimum, lowest, weakest, or cell-edge quality goals. target_mode must be specified_region. "
        "Automatic blind-spot detection is a separate IRS pre-scan workflow; after that, the user chooses a concrete target_region. "
        "target_region must contain x_min, x_max, y_min, y_max, receiver_height_m, threshold_dbm, and optional exclude_dead_zones. bs_position "
        "must contain x, y, z. mount_constraints must contain x_min, x_max, y_min, y_max, mount_height_m, "
        "wall_scope, allowed_structures, allowed_labels, candidate_spacing_m, wall_offset_m, min_bs_distance_m, max_candidates. "
        "wall_scope must be all, exterior, or interior. allowed_structures contains building/structure ids. "
        "allowed_labels should prefer wall_code values such as W012 from wall_inventory or scene_context.spatial_context.walls when the user names specific walls; "
        "otherwise use an empty list. irs must contain rows, cols, phase_levels. "
        "ckm_plan must contain cell_size_m, samples_per_tx, path_samples, validation_samples_per_tx, max_depth. "
        "solver.name must be exhaustive_single_irs. Keep all regions within scene bounds. If ambiguous, use "
        "conservative defaults and explain assumptions. Return JSON only.\n\n"
        f"Scene context: {json.dumps(scene_context, ensure_ascii=False)}\n"
        f"User requirement: {requirement.strip()}"
    )

    if connection.protocol == "openai-responses":
        data = _post_json(
            connection.endpoint,
            {
                "model": connection.model,
                "instructions": "You plan radio-network IRS optimization tasks. Output strict JSON only.",
                "input": prompt,
                "max_output_tokens": 2200,
            },
            connection.api_key,
            timeout_seconds=120,
            max_retries=2,
        )
        text = _responses_text(data)
    else:
        data = _post_json(
            connection.endpoint,
            {
                "model": connection.model,
                "messages": [
                    {"role": "system", "content": "You plan radio-network IRS optimization tasks. Output strict JSON only."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0,
                "max_tokens": 2200,
            },
            connection.api_key,
            timeout_seconds=120,
            max_retries=2,
        )
        try:
            text = _require_message_text(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise LlmApiError("IRS deployment plan response is not compatible chat JSON") from exc

    try:
        result = json.loads(_extract_json_object(text))
    except json.JSONDecodeError as exc:
        raise LlmApiError("IRS deployment planner did not return valid JSON") from exc
    if not isinstance(result, dict):
        raise LlmApiError("IRS deployment plan must be a JSON object")
    return result


def plan_deployment_workflow(
    task_type: str,
    requirement: str,
    scene_context: dict[str, Any],
    catalog: dict[str, Any],
    current_workflow: dict[str, Any] | None = None,
) -> dict[str, Any]:
    with _LOCK:
        connection = _CONNECTION
    if connection is None:
        raise LlmApiError("Model API is not configured")
    if not requirement.strip():
        raise LlmApiError("Deployment requirement is required")

    task_guidance = (
        "For UAV workflows, preserve the four supplied UAV module ids. Parse only coordinates and values explicitly "
        "provided by the user into target.start, target.goal, target.waypoints, target.flight_altitude_m, "
        "candidate.planning_region, candidate.constraints, ckm.base_stations, ckm.ckm_plan, ckm.radio, and "
        "optimizer.corridor_width_m/snap_radius_m. Waypoints must remain in user-specified order. "
        if task_type == "uav"
        else "For BS/IRS workflows, the target stage uses target.rectangular_region. "
    )
    prompt = (
        "Build a modular radio deployment workflow from the user's requirement. Return strict JSON only. "
        "The root object must contain task_type, scene, requirement, modules, and explanation. modules must be "
        "an object with exactly four stages: target, candidate, ckm, optimizer. Each stage must contain id and "
        "config. Select only module ids listed for that stage in module_catalog. Preserve the configuration shape "
        "from module_catalog.default_workflow, changing only values justified by the user requirement. Do not "
        "invent coordinates, wall labels, algorithms, or modules. For spatial language, use the semantic selectors "
        "provided by scene_context.spatial_context instead of guessing coordinates: target_selector.zone and "
        "candidate.region_selector.zone accept all/lower/upper/left/right. For exact wall mounting, prefer wall "
        "codes from scene_context.spatial_context.walls (wall_code such as W012) and put those codes in "
        "candidate.wall.allowed_labels. Put building/structure ids in candidate.wall.allowed_structures, not in "
        "allowed_labels. candidate.wall.wall_selector.side and relation_to_target are legacy coarse prefilters; keep "
        "them at all/none unless an old workflow requires them. Select candidate.wall_grid whenever the user requires wall mounting. "
        f"{task_guidance}Automatic blind-spot detection is not a deployment "
        "target module; for IRS it is a separate pre-scan that marks whole-scene blind spots before the user chooses a region. Use optimizer "
        "objective maximize_coverage for coverage-rate optimization; do not use the legacy maximize_coverage_gain name. "
        "Use optimizer objective maximize_mean_power when the user asks to maximize average/mean received power, SNR, SINR, or quality. "
        "Use optimizer objective maximize_worst_power when the user asks to maximize minimum, lowest, weakest, cell-edge, or worst-cell "
        "received power, SNR, SINR, or quality. Coverage, mean quality, and worst quality may also appear as self-check constraints; "
        "the optimizer objective still represents the primary ranking metric for the first solver run. "
        "If the user names a building by relative location, such as the upper-left building, find the unique matching entry "
        "in scene_context.spatial_context.structures and put its structure_id in candidate.wall.allowed_structures. Do not "
        "silently broaden a named wall or building request to every structure; keep the request unresolved if the "
        "match is ambiguous. "
        "target.config.target_region.exclude_dead_zones should default to true unless the user asks to include dead zones. If the "
        "requirement does not specify a value, keep the supplied default. Configure optimizer.node_count from the "
        "requested BS or IRS count. Use optimizer.auto_agent when the user specifies a deployment goal but leaves "
        "the numerical algorithm open; use optimizer.greedy_multi_node for an explicitly fast multi-node request, "
        "and optimizer.greedy_swap when the user asks for higher solution quality. optimizer.compute_budget must be "
        "fast, balanced, or quality, and optimizer.max_swap_rounds must remain between 0 and 10. Never ask the LLM "
        "to invent the final coordinates or scores: Sionna CKMs and the selected optimizer determine them. Explain "
        "assumptions briefly.\n\n"
        f"Task type: {task_type}\n"
        f"Scene context: {json.dumps(scene_context, ensure_ascii=False)}\n"
        f"Module catalog: {json.dumps(catalog, ensure_ascii=False)}\n"
        f"Current workflow: {json.dumps(current_workflow or catalog.get('default_workflow'), ensure_ascii=False)}\n"
        f"User requirement: {requirement.strip()}"
    )
    instructions = "You orchestrate modular Sionna RT deployment workflows. Output strict JSON only."
    if connection.protocol == "openai-responses":
        data = _post_json(
            connection.endpoint,
            {
                "model": connection.model,
                "instructions": instructions,
                "input": prompt,
                "max_output_tokens": 3200,
            },
            connection.api_key,
            timeout_seconds=120,
            max_retries=2,
        )
        text = _responses_text(data)
    else:
        data = _post_json(
            connection.endpoint,
            {
                "model": connection.model,
                "messages": [
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0,
                "max_tokens": 3200,
            },
            connection.api_key,
            timeout_seconds=120,
            max_retries=2,
        )
        try:
            text = _require_message_text(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise LlmApiError("Deployment workflow response is not compatible chat JSON") from exc

    try:
        result = json.loads(_extract_json_object(text))
    except json.JSONDecodeError as exc:
        raise LlmApiError("Deployment workflow planner did not return valid JSON") from exc
    if not isinstance(result, dict):
        raise LlmApiError("Deployment workflow plan must be a JSON object")
    return result


def configure_and_test_llm(payload: dict[str, Any]) -> dict[str, Any]:
    global _CONNECTION

    base_url = str(payload.get("base_url", "")).strip()
    requested_model = str(payload.get("model", "")).strip()
    model = requested_model or DEFAULT_MODEL
    api_key = str(payload.get("api_key", "")).strip()
    if not api_key:
        api_key = DEFAULT_API_KEY
    normalized_base_url = _normalize_base_url(base_url)

    if not model:
        raise LlmApiError("Model is required")
    if len(api_key) < 8:
        raise LlmApiError("API key is required")

    endpoint, protocol, response_text = _test_model_protocol(normalized_base_url, model, api_key)

    connection = LlmConnection(
        base_url=normalized_base_url,
        endpoint=endpoint,
        protocol=protocol,
        model=model,
        api_key=api_key,
        connected_at=datetime.now(timezone.utc).isoformat(),
    )
    with _LOCK:
        _CONNECTION = connection

    status = get_llm_status()
    status["test_response"] = response_text[:160]
    return status


def _test_model_protocol(base_url: str, model: str, api_key: str) -> tuple[str, str, str]:
    chat_endpoint = f"{base_url}/chat/completions"
    try:
        response_text = _test_chat_completion(chat_endpoint, model, api_key)
        return chat_endpoint, "openai-chat-completions", response_text
    except _LlmHttpError as exc:
        if not _requires_responses_api(exc):
            raise
    responses_endpoint = f"{base_url}/responses"
    response_text = _test_responses_api(responses_endpoint, model, api_key)
    return responses_endpoint, "openai-responses", response_text


def _normalize_base_url(base_url: str) -> str:
    if not base_url:
        raise LlmApiError("Base URL is required")

    parsed = urlparse(base_url)
    if parsed.username or parsed.password:
        raise LlmApiError("Base URL must not contain credentials")
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise LlmApiError("Base URL must be an absolute HTTP(S) URL")
    if parsed.scheme == "http" and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise LlmApiError("Remote API connections must use HTTPS")

    normalized = base_url.rstrip("/")
    for suffix in ("/chat/completions", "/responses"):
        if normalized.endswith(suffix):
            return normalized[: -len(suffix)]
    return normalized


def _test_chat_completion(endpoint: str, model: str, api_key: str) -> str:
    data = _post_json(
        endpoint,
        {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are testing an API connection."},
                {"role": "user", "content": "Reply with CKM_API_OK only."},
            ],
            "temperature": 0,
            "max_tokens": 128,
        },
        api_key,
    )

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LlmApiError("Model API response is not chat-completions-compatible JSON") from exc
    return _require_message_text(content)


def _test_responses_api(endpoint: str, model: str, api_key: str) -> str:
    data = _post_json(
        endpoint,
        {
            "model": model,
            "instructions": "You are testing an API connection.",
            "input": "Reply with CKM_API_OK only.",
            "max_output_tokens": 128,
        },
        api_key,
    )

    return _responses_text(data)


def _responses_text(data: dict[str, Any]) -> str:
    direct_text = data.get("output_text")
    if direct_text:
        return _require_message_text(direct_text)

    texts: list[str] = []
    for output in data.get("output", []):
        if not isinstance(output, dict) or output.get("type") != "message":
            continue
        for content in output.get("content", []):
            if isinstance(content, dict) and content.get("type") == "output_text" and content.get("text"):
                texts.append(str(content["text"]))
    if not texts:
        status = data.get("status")
        incomplete = data.get("incomplete_details")
        output_types = [item.get("type") for item in data.get("output", []) if isinstance(item, dict)]
        raise LlmApiError(
            "Responses API returned no final message "
            f"(status={status}, incomplete_details={incomplete}, output_types={output_types})"
        )
    return _require_message_text("\n".join(texts))


def _extract_json_object(text: str) -> str:
    stripped = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        stripped = fenced.group(1).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < start:
        raise LlmApiError("Scene analysis response did not contain a JSON object")
    return stripped[start : end + 1]


def _post_json(
    endpoint: str,
    payload: dict[str, Any],
    api_key: str,
    *,
    timeout_seconds: int = 30,
    max_retries: int = 0,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = Request(
        endpoint,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "CKM-Planning-Agent/0.1",
        },
    )

    raw = b""
    for attempt in range(max_retries + 1):
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                raw = response.read(1_000_000)
            break
        except HTTPError as exc:
            details = exc.read(4096).decode("utf-8", errors="replace")
            summary = _error_summary(details)
            retryable = exc.code == 429 and any(
                marker in summary.lower() for marker in ("负载已饱和", "overload", "saturated", "temporarily unavailable")
            )
            if retryable and attempt < max_retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise _LlmHttpError(exc.code, summary) from exc
        except URLError as exc:
            raise LlmApiError(f"Could not reach model API: {exc.reason}") from exc
        except TimeoutError as exc:
            raise LlmApiError("Model API connection timed out") from exc

    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LlmApiError("Model API response is not valid JSON") from exc
    if not isinstance(data, dict):
        raise LlmApiError("Model API response must be a JSON object")
    return data


def _require_message_text(content: Any) -> str:
    if isinstance(content, str):
        result = content.strip()
    else:
        result = json.dumps(content, ensure_ascii=False)
    if not result or result == "null":
        raise LlmApiError("Model API returned a valid response but no message content")
    return result


def _requires_responses_api(exc: _LlmHttpError) -> bool:
    summary = exc.summary.lower()
    return "not a chat model" in summary or "v1/completions" in summary or "responses" in summary


def _error_summary(details: str) -> str:
    try:
        payload = json.loads(details)
        error = payload.get("error", payload)
        if isinstance(error, dict):
            message = error.get("message") or error.get("code")
            if message:
                return str(message)[:500]
    except json.JSONDecodeError:
        pass
    return details.strip()[:500] or "No error details"
