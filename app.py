from __future__ import annotations

import importlib.util
import io
import math
import os
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent


def _load_local_env() -> None:
    """Load simple KEY=VALUE entries from local .env files without overriding env."""
    for path in (ROOT / ".env.local", ROOT / ".env"):
        if not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


_load_local_env()


def _configure_drjit_environment(python_exe: Path, env: dict[str, str]) -> None:
    llvm_bin = python_exe.parent / "Library" / "bin"
    llvm_dll = llvm_bin / "LLVM-C.dll"
    if not llvm_dll.exists():
        return

    env["DRJIT_LIBLLVM_PATH"] = str(llvm_dll).replace("\\", "/")
    path_entries = env.get("PATH", "").split(os.pathsep)
    if str(llvm_bin) not in path_entries:
        env["PATH"] = f"{llvm_bin}{os.pathsep}{env.get('PATH', '')}"


def _bootstrap_sionna_runtime() -> None:
    """Restart direct launches in the configured Sionna Python environment."""
    if os.environ.get("CKM_FORCE_MOCK") == "1":
        return

    current_python = Path(sys.executable).resolve()
    current_has_sionna = importlib.util.find_spec("sionna") is not None
    configured_python = os.environ.get("CKM_SIONNA_PYTHON", "").strip()
    candidates = [
        Path(configured_python) if configured_python else None,
        current_python if current_has_sionna else None,
    ]
    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    if conda_prefix:
        candidates.append(Path(conda_prefix) / "python.exe")

    selected = next((candidate.resolve() for candidate in candidates if candidate and candidate.exists()), None)
    if selected is None:
        return

    if selected == current_python:
        _configure_drjit_environment(selected, os.environ)
        return

    if os.environ.get("CKM_SIONNA_BOOTSTRAPPED") == "1":
        return

    env = os.environ.copy()
    env["CKM_SIONNA_BOOTSTRAPPED"] = "1"
    _configure_drjit_environment(selected, env)
    completed = subprocess.run(
        [str(selected), str(Path(__file__).resolve()), *sys.argv[1:]],
        cwd=ROOT,
        env=env,
        check=False,
    )
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    _bootstrap_sionna_runtime()

from flask import Flask, Response, jsonify, request, send_from_directory

from bs_deployment import (
    BsDeploymentError,
    normalize_bs_plan,
    scene_context_for_planner,
    solve_single_bs_deployment,
)
from ckm_sionna import (
    RenderError,
    clear_scene_payload_cache,
    get_backend_status,
    get_scene_payload,
    get_scene_viewer_payload,
    list_scene_ids,
    render_blind_spots,
    render_channel_gain_map,
    render_scene_structure,
    scene_exists,
)
from irs_deployment import (
    IrsDeploymentError,
    normalize_irs_plan,
    scene_context_for_irs_planner,
    solve_single_irs_deployment,
)
from uav_deployment import UavDeploymentError, scene_context_for_uav_planner, solve_uav_trajectory_deployment
from deployment_workflow import (
    DeploymentWorkflowError,
    module_catalog,
    normalize_task_type,
    normalize_workflow,
    solve_workflow,
)
from llm_api import (
    LlmApiError,
    configure_and_test_llm,
    disconnect_llm,
    get_llm_status,
    plan_deployment_workflow,
    plan_bs_deployment,
    plan_irs_deployment,
)
from planning_agent import (
    PlanningAgentError,
    create_agent_session,
    get_agent_session,
    run_agent,
    run_agent_session,
    step_agent_session,
)
from scene_importer import (
    GENERATED_ROOT,
    MAX_UPLOAD_BYTES,
    SceneImportError,
    build_scene_import,
    create_scene_import,
    get_scene_import,
    load_generated_manifest,
    plan_scene_import_edits,
)
from run_summary import ReuseConfigError, build_run_summary, parse_reuse_config, save_reuse_config, validate_deployment_reuse
from scene_agent import check_scene_import
from wall_visualization import render_wall_index


app = Flask(__name__, static_folder=str(ROOT / "static"))
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
OSM_EXPORT_ENDPOINT = "https://api.openstreetmap.org/api/0.6/map"
OSM_DOWNLOAD_LIMIT = 50 * 1024 * 1024


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/map-import")
def map_import_page():
    return send_from_directory(app.static_folder, "map_import.html")


def _normalize_osm_bbox(values: dict[str, object]) -> tuple[float, float, float, float, dict[str, float]]:
    try:
        west = float(values.get("west", ""))
        south = float(values.get("south", ""))
        east = float(values.get("east", ""))
        north = float(values.get("north", ""))
    except (TypeError, ValueError) as exc:
        raise SceneImportError("OSM bounds must contain numeric west, south, east, and north values") from exc
    if not all(math.isfinite(value) for value in (west, south, east, north)):
        raise SceneImportError("OSM bounds must be finite")
    if not (-180 <= west < east <= 180 and -85 <= south < north <= 85):
        raise SceneImportError("OSM bounds are invalid")
    latitude = (south + north) / 2.0
    width_m = (east - west) * 111_320.0 * max(math.cos(math.radians(latitude)), 0.05)
    height_m = (north - south) * 110_540.0
    area_m2 = width_m * height_m
    if width_m > 2500 or height_m > 2500 or area_m2 > 4_000_000:
        raise SceneImportError(
            "Selected OSM area is too large for one scene",
            {
                "width_m": round(width_m, 1),
                "height_m": round(height_m, 1),
                "area_km2": round(area_m2 / 1_000_000.0, 3),
                "limit": "2500 m per side and 4 km2",
            },
        )
    return west, south, east, north, {"width_m": width_m, "height_m": height_m, "area_m2": area_m2}


def _download_osm_extract(bounds: tuple[float, float, float, float]) -> bytes:
    west, south, east, north = bounds
    url = f"{OSM_EXPORT_ENDPOINT}?{urlencode({'bbox': f'{west},{south},{east},{north}'})}"
    outbound = Request(url, headers={"User-Agent": "CKM-Planning-Agent/1.0 OSM local importer"})
    try:
        with urlopen(outbound, timeout=90) as response:
            data = response.read(OSM_DOWNLOAD_LIMIT + 1)
    except HTTPError as exc:
        raise SceneImportError(f"OpenStreetMap export failed with HTTP {exc.code}") from exc
    except (URLError, TimeoutError) as exc:
        raise SceneImportError("Could not reach the OpenStreetMap export service", str(exc)) from exc
    if len(data) > OSM_DOWNLOAD_LIMIT:
        raise SceneImportError("OpenStreetMap extract is larger than 50 MB; select a smaller area")
    if not data:
        raise SceneImportError("OpenStreetMap returned an empty extract")
    return data


def _osm_filename_for_bounds(south: float, west: float, north: float, east: float) -> str:
    return f"osm_{south:.5f}_{west:.5f}_{north:.5f}_{east:.5f}.osm".replace("-", "m")


@app.get("/api/osm/download")
def osm_download():
    try:
        west, south, east, north, _ = _normalize_osm_bbox(request.args.to_dict())
        data = _download_osm_extract((west, south, east, north))
    except SceneImportError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 400
    filename = _osm_filename_for_bounds(south, west, north, east)
    return Response(
        data,
        mimetype="application/xml",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/osm/import")
def osm_import():
    try:
        payload = request.get_json(force=True)
        west, south, east, north, size = _normalize_osm_bbox(payload)
        data = _download_osm_extract((west, south, east, north))
        description = str(payload.get("description") or "OpenStreetMap building extract")[:1000]
        filename = _osm_filename_for_bounds(south, west, north, east)
        result = create_scene_import(
            filename,
            io.BytesIO(data),
            description=description,
            unit="m",
            up_axis="z",
        )
        result["osm_bounds"] = {"west": west, "south": south, "east": east, "north": north, **size}
    except SceneImportError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected OpenStreetMap import failure", "details": str(exc)}), 500
    return jsonify(result), 201


@app.get("/api/scenes")
def scenes():
    return jsonify({"scenes": [get_scene_payload(scene_id) for scene_id in list_scene_ids()]})


@app.post("/api/reuse-configs/save")
def reuse_config_save():
    try:
        payload = request.get_json(force=True)
        result = save_reuse_config(payload.get("config") if isinstance(payload, dict) else {})
    except ReuseConfigError as exc:
        return jsonify({"error": str(exc), "details": getattr(exc, "details", None)}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected reuse configuration save failure", "details": str(exc)}), 500
    return jsonify(result)


@app.post("/api/reuse-configs/deployment")
def reuse_config_deployment():
    try:
        payload = request.get_json(force=True)
        raw_workflow = payload.get("workflow") if isinstance(payload, dict) else None
        workflow = normalize_workflow(raw_workflow or {})
        result = build_run_summary(workflow["task_type"], workflow["scene"], workflow)
    except (DeploymentWorkflowError, ReuseConfigError) as exc:
        return jsonify({"error": str(exc), "details": getattr(exc, "details", None)}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected deployment reuse configuration build failure", "details": str(exc)}), 500
    return jsonify(result)


@app.get("/api/health")
def health():
    status = get_backend_status()
    return jsonify(status), 200 if status["sionna_available"] else 503


@app.post("/api/agent/sessions")
def agent_session_create():
    try:
        session = create_agent_session(request.get_json(force=True))
    except (PlanningAgentError, DeploymentWorkflowError, BsDeploymentError, IrsDeploymentError, UavDeploymentError) as exc:
        return jsonify({"error": str(exc), "details": getattr(exc, "details", None)}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected agent session failure", "details": str(exc)}), 500
    return jsonify(session), 201


@app.get("/api/agent/sessions/<session_id>")
def agent_session_detail(session_id: str):
    try:
        session = get_agent_session(session_id)
    except PlanningAgentError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 404
    return jsonify(session)


@app.post("/api/agent/sessions/<session_id>/step")
def agent_session_step(session_id: str):
    try:
        session = step_agent_session(session_id)
    except PlanningAgentError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 400
    except (DeploymentWorkflowError, BsDeploymentError, IrsDeploymentError, UavDeploymentError) as exc:
        return jsonify({"error": str(exc), "details": getattr(exc, "details", None)}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected agent step failure", "details": str(exc)}), 500
    return jsonify(session)


@app.post("/api/agent/sessions/<session_id>/run")
def agent_session_run(session_id: str):
    try:
        session = get_agent_session(session_id)
        payload = request.get_json(silent=True) or {}
        if isinstance(payload, dict) and payload.get("max_iterations") is not None:
            session["max_iterations"] = max(1, min(int(payload.get("max_iterations")), 8))
        session = run_agent_session(session_id)
    except PlanningAgentError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 400
    except (DeploymentWorkflowError, BsDeploymentError, IrsDeploymentError, UavDeploymentError) as exc:
        return jsonify({"error": str(exc), "details": getattr(exc, "details", None)}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected agent run failure", "details": str(exc)}), 500
    return jsonify(session)


@app.post("/api/agent/run")
def agent_run():
    try:
        session = run_agent(request.get_json(force=True))
    except PlanningAgentError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 400
    except (DeploymentWorkflowError, BsDeploymentError, IrsDeploymentError, UavDeploymentError) as exc:
        return jsonify({"error": str(exc), "details": getattr(exc, "details", None)}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected agent run failure", "details": str(exc)}), 500
    return jsonify(session)


@app.get("/api/llm/status")
def llm_status():
    return jsonify(get_llm_status())


@app.post("/api/llm/config")
def llm_config():
    try:
        payload = request.get_json(force=True)
        result = configure_and_test_llm(payload)
    except LlmApiError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected model API connection failure", "details": str(exc)}), 500
    return jsonify(result)


@app.delete("/api/llm/config")
def llm_disconnect():
    return jsonify(disconnect_llm())


@app.get("/api/scenes/<scene_id>")
def scene_detail(scene_id: str):
    if not scene_exists(scene_id):
        return jsonify({"error": f"Unknown scene '{scene_id}'"}), 404
    return jsonify(get_scene_payload(scene_id))


@app.get("/api/scenes/<scene_id>/viewer")
def scene_viewer(scene_id: str):
    if not scene_exists(scene_id):
        return jsonify({"error": f"Unknown scene '{scene_id}'"}), 404
    return jsonify(get_scene_viewer_payload(scene_id))


@app.get("/api/scenes/<scene_id>/meshes/<path:filename>")
def scene_mesh(scene_id: str, filename: str):
    manifest = load_generated_manifest(scene_id)
    if manifest is None:
        return jsonify({"error": f"Scene '{scene_id}' has no imported meshes"}), 404
    allowed = {
        Path(str(item.get("mesh_file", ""))).name
        for item in manifest.get("objects", [])
        if str(item.get("mesh_file", "")).lower().endswith(".ply")
    }
    safe_name = Path(filename).name
    if filename != safe_name or safe_name not in allowed:
        return jsonify({"error": "Unknown scene mesh"}), 404
    return send_from_directory(GENERATED_ROOT / scene_id / "meshes", safe_name)


@app.post("/api/scene-imports")
def scene_import_create():
    try:
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            raise SceneImportError("A scene file is required")
        result = create_scene_import(
            upload.filename,
            upload.stream,
            description=request.form.get("description", ""),
            unit=request.form.get("unit", "m"),
            up_axis=request.form.get("up_axis", "z"),
        )
    except SceneImportError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected scene import failure", "details": str(exc)}), 500
    return jsonify(result), 201


@app.get("/api/scene-imports/<import_id>")
def scene_import_detail(import_id: str):
    try:
        result = get_scene_import(import_id)
    except SceneImportError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 404
    return jsonify(result)


@app.post("/api/scene-imports/<import_id>/edit-plan")
def scene_import_edit_plan(import_id: str):
    try:
        result = plan_scene_import_edits(import_id, request.get_json(force=True))
    except SceneImportError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected scene edit planning failure", "details": str(exc)}), 500
    return jsonify(result)


@app.post("/api/scene-imports/<import_id>/agent-check")
def scene_import_agent_check(import_id: str):
    try:
        payload = request.get_json(force=True)
        current = get_scene_import(import_id)
        result = check_scene_import({
            "geometry": current.get("geometry"),
            "proposal": current.get("proposal"),
            "objects": payload.get("objects", current.get("proposal", {}).get("objects")),
            "previous_objects": payload.get("previous_objects"),
            "description": payload.get("description", current.get("geometry", {}).get("description", "")),
            "edit_instruction": payload.get("edit_instruction", ""),
            "stage": payload.get("stage", "proposal"),
            "bounds_margin_percent": payload.get("bounds_margin_percent"),
        })
    except SceneImportError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected scene self-check failure", "details": str(exc)}), 500
    return jsonify(result)


@app.post("/api/scene-imports/<import_id>/build")
def scene_import_build(import_id: str):
    try:
        result = build_scene_import(import_id, request.get_json(force=True))
        clear_scene_payload_cache()
        result["scene"] = get_scene_payload(result["scene_id"])
    except SceneImportError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected scene build failure", "details": str(exc)}), 500
    return jsonify(result)


@app.get("/api/deployment-workflows/catalog")
def deployment_workflow_catalog():
    try:
        result = module_catalog(request.args.get("task_type"), str(request.args.get("scene", "")))
    except (DeploymentWorkflowError, BsDeploymentError, IrsDeploymentError, UavDeploymentError) as exc:
        return jsonify({"error": str(exc), "details": getattr(exc, "details", None)}), 400
    return jsonify(result)


@app.post("/api/deployment-workflows/plan")
def deployment_workflow_plan():
    try:
        payload = request.get_json(force=True)
        task_type = normalize_task_type(payload.get("task_type"))
        scene_id = str(payload.get("scene", ""))
        requirement = str(payload.get("requirement", ""))
        current_workflow = payload.get("current_workflow") if isinstance(payload.get("current_workflow"), dict) else None
        reuse = parse_reuse_config(requirement)
        infer_spatial_hints = True
        if reuse is not None:
            raw = validate_deployment_reuse(reuse, scene_id, task_type)
            raw.setdefault("execution", {"self_check": {"enabled": False}})
            raw["explanation"] = f"已验证并载入复用配置 {reuse.get('fingerprint', '')}。"
            infer_spatial_hints = False
        else:
            catalog = module_catalog(task_type, scene_id)
            context = (
                scene_context_for_planner(scene_id) if task_type == "bs"
                else scene_context_for_irs_planner(scene_id) if task_type == "irs"
                else scene_context_for_uav_planner(scene_id)
            )
            raw = plan_deployment_workflow(task_type, requirement, context, catalog, current_workflow)
        raw["task_type"] = task_type
        raw["scene"] = scene_id
        raw["requirement"] = requirement
        result = normalize_workflow(raw, infer_spatial_hints=infer_spatial_hints)
    except (DeploymentWorkflowError, BsDeploymentError, IrsDeploymentError, UavDeploymentError, LlmApiError, ReuseConfigError) as exc:
        return jsonify({"error": str(exc), "details": getattr(exc, "details", None)}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected deployment workflow planning failure", "details": str(exc)}), 500
    return jsonify(result)


@app.post("/api/deployment-workflows/solve")
def deployment_workflow_solve():
    try:
        payload = request.get_json(force=True)
        raw_workflow = payload.get("workflow") if isinstance(payload.get("workflow"), dict) else payload
        result = solve_workflow(raw_workflow)
    except (DeploymentWorkflowError, BsDeploymentError, IrsDeploymentError, UavDeploymentError) as exc:
        return jsonify({"error": str(exc), "details": getattr(exc, "details", None)}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected deployment workflow failure", "details": str(exc)}), 500
    return jsonify(result)


@app.post("/api/bs-deployment/plan")
def bs_deployment_plan():
    try:
        payload = request.get_json(force=True)
        scene_id = str(payload.get("scene", ""))
        context = scene_context_for_planner(scene_id)
        raw_plan = plan_bs_deployment(str(payload.get("requirement", "")), context)
        result = normalize_bs_plan(raw_plan, scene_id)
        result["planner_explanation"] = str(raw_plan.get("explanation") or result.get("explanation") or "")
    except (BsDeploymentError, LlmApiError) as exc:
        details = getattr(exc, "details", None)
        return jsonify({"error": str(exc), "details": details}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected BS deployment planning failure", "details": str(exc)}), 500
    return jsonify(result)


@app.post("/api/bs-deployment/solve")
def bs_deployment_solve():
    try:
        result = solve_single_bs_deployment(request.get_json(force=True))
    except BsDeploymentError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected BS deployment failure", "details": str(exc)}), 500
    return jsonify(result)


@app.post("/api/irs-deployment/plan")
def irs_deployment_plan():
    try:
        payload = request.get_json(force=True)
        scene_id = str(payload.get("scene", ""))
        context = scene_context_for_irs_planner(scene_id)
        if isinstance(payload.get("bs_position"), dict):
            context["current_bs_position"] = payload["bs_position"]
        raw_plan = plan_irs_deployment(str(payload.get("requirement", "")), context)
        if isinstance(payload.get("bs_position"), dict):
            raw_plan.setdefault("bs_position", payload["bs_position"])
        result = normalize_irs_plan(raw_plan, scene_id)
        result["planner_explanation"] = str(raw_plan.get("explanation") or result.get("explanation") or "")
    except (IrsDeploymentError, LlmApiError) as exc:
        details = getattr(exc, "details", None)
        return jsonify({"error": str(exc), "details": details}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected IRS deployment planning failure", "details": str(exc)}), 500
    return jsonify(result)


@app.post("/api/irs-deployment/solve")
def irs_deployment_solve():
    try:
        result = solve_single_irs_deployment(request.get_json(force=True))
    except IrsDeploymentError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected IRS deployment failure", "details": str(exc)}), 500
    return jsonify(result)


@app.post("/api/uav-deployment/solve")
def uav_deployment_solve():
    try:
        result = solve_uav_trajectory_deployment(request.get_json(force=True))
    except UavDeploymentError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected UAV trajectory deployment failure", "details": str(exc)}), 500
    return jsonify(result)


@app.post("/api/render")
def render():
    return channel_gain()


@app.post("/api/structure")
def structure():
    try:
        payload = request.get_json(force=True)
        result = render_scene_structure(payload)
    except RenderError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected structure render failure", "details": str(exc)}), 500
    return jsonify(result)


@app.post("/api/walls")
def walls():
    try:
        payload = request.get_json(force=True)
        result = render_wall_index(payload)
    except RenderError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected wall index render failure", "details": str(exc)}), 500
    return jsonify(result)


@app.post("/api/channel-gain")
def channel_gain():
    try:
        payload = request.get_json(force=True)
        result = render_channel_gain_map(payload)
    except RenderError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected render failure", "details": str(exc)}), 500
    return jsonify(result)


@app.post("/api/blindspots")
def blindspots():
    try:
        payload = request.get_json(force=True)
        result = render_blind_spots(payload)
    except RenderError as exc:
        return jsonify({"error": str(exc), "details": exc.details}), 400
    except Exception as exc:  # pragma: no cover - final safety net for web use
        return jsonify({"error": "Unexpected blind-spot render failure", "details": str(exc)}), 500
    return jsonify(result)


if __name__ == "__main__":
    debug = os.environ.get("CKM_DEBUG", "0") == "1"
    port = int(os.environ.get("CKM_PORT", "8092"))
    app.run(host="127.0.0.1", port=port, debug=debug)
