# CKM Planning Agent

A modular CKM-assisted network planning agent using Sionna RT as its current ray-tracing kernel.

The UI first prepares a scene, then asks the user to choose one planning task: BS deployment, IRS deployment, or UAV trajectory planning. Only the modules compatible with that task are displayed. Manual module selection and ray-tracing solves do not require a model API connection.

0. Optionally connect and test a compatible model API. It is used only for natural-language planning and scene semantic/material analysis. The API key is kept only in server memory and is never returned to the browser.

1. Select or import a scene, choose shared receiver and ray-tracing settings, and optionally generate a 2D structure slice.
   The custom importer accepts STL and triangle-mesh PLY files, asks the connected model API for scene semantics and ITU material rules, then generates a validated Sionna `scene.xml` plus PLY meshes. Large disconnected meshes are summarized by geometry role instead of requiring one model-generated record per component. If model analysis fails, the import remains available with editable geometry-based material defaults. Point-cloud PLY files are detected but still require a later surface-reconstruction version.
2. Choose BS deployment or IRS deployment. The task is represented by four serial stages: target region, candidate generation, CKM construction, and optimization. The model API can select and configure modules from natural-language requirements, or the user can configure the same workflow manually.

The first module set includes rectangular and explicit-receiver targets, powered-region and explicit-point BS candidates, wall-mounted and explicit-point IRS candidates, Sionna X2X and cascaded CKMs, and single-node or multi-node optimizers. New target, candidate, CKM, or optimizer modules can be registered without adding another top-level UI flow.

## Repository Contents

This open-source package contains the application source code, browser UI,
workflow schemas, tests, and documentation needed to run or extend the agent.
Local experiment data are intentionally excluded. In particular, `test_scenes/`,
`scene_imports/`, `generated_scenes/`, `deployment_tasks/`, and
`reuse_configs/` are treated as local/private runtime data and are ignored by
Git. The app recreates the runtime directories as needed.

## Paper and Citation

This code accompanies the paper:

Y. Chen, Y. Guo, and J. Xu, "An LLM-Orchestrated Agent Framework for
CKM-Assisted Network Deployment Optimization," in Proc. IEEE ICCC 2026
Workshop, 2026.

```bibtex
@inproceedings{chen2026ckmagent,
  title = {An LLM-Orchestrated Agent Framework for CKM-Assisted Network Deployment Optimization},
  author = {Chen, Yilong and Guo, Yuan and Xu, Jie},
  booktitle = {Proc. IEEE ICCC 2026 Workshop},
  year = {2026}
}
```

## Run

Install the lightweight app dependencies:

```powershell
python -m pip install -r requirements.txt
```

Install the optional Sionna RT backend in the Python environment used for real
ray-tracing solves:

```powershell
python -m pip install -r requirements-sionna.txt
```

If Sionna RT is installed in a separate environment, point the app at that
runtime:

```powershell
$env:CKM_SIONNA_PYTHON = "<path-to-sionna-env>\python.exe"
python app.py
```

For UI-only development without Sionna RT, enable mock rendering:

```powershell
$env:CKM_ALLOW_MOCK = "1"
python app.py
```

Open:

```text
http://127.0.0.1:8092
```

The app requires Sionna RT for real BS/IRS/UAV solves and returns an explicit
API error if it cannot initialize or solve a map. Set `CKM_ALLOW_MOCK=1` to
permit fallback rendering, or `CKM_FORCE_MOCK=1` to force mock rendering for
UI-only development.

The helper script can launch a configured Python executable or Conda
environment and auto-configure Dr.Jit LLVM when the DLL exists under that
environment:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_server.ps1 -PythonExe "<path-to-sionna-env>\python.exe"
powershell -ExecutionPolicy Bypass -File .\scripts\run_server.ps1 -CondaEnv ckm-sionna-rt
```

If another server is already using port `8092`, choose another port:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_server.ps1 -Port 8093
```

## API

- `GET /api/scenes` lists supported built-in scenes and defaults.
- `GET /api/health` reports the active Python runtime, Sionna RT version, LLVM path, and backend availability.
- `GET /api/llm/status` reports whether a model API is connected without exposing its key.
- `POST /api/llm/config` tests and stores a compatible model `base_url`, `model`, and `api_key` in memory.
- `DELETE /api/llm/config` removes the in-memory model API connection.
- `POST /api/agent/run` creates an agent session and runs the plan-act-observe-revise loop until it succeeds, exhausts attempts, or needs review.
- `POST /api/agent/sessions`, `GET /api/agent/sessions/<id>`, `POST /api/agent/sessions/<id>/step`, and `POST /api/agent/sessions/<id>/run` expose the same agent loop as inspectable sessions.
- `POST /api/scene-imports` accepts a multipart STL or triangle-mesh PLY upload plus `description`, `unit`, and `up_axis`, and returns a model-generated material proposal.
- `GET /api/scene-imports/<import_id>` returns the import geometry, preview, and proposal.
- `POST /api/scene-imports/<import_id>/build` confirms component materials, writes `scene.xml` and normalized PLY meshes, validates them with Sionna RT, and registers the resulting scene.
- `GET /api/deployment-workflows/catalog?task_type=<bs|irs>&scene=<scene_id>` returns the compatible four-stage module catalog and a scene-aware default workflow.
- `POST /api/deployment-workflows/plan` asks the connected model API to select, configure, and link modules for a natural-language BS or IRS requirement.
- `POST /api/deployment-workflows/solve` validates the module combination, converts it to the solver contract, runs Sionna RT, and returns the persisted CKM result.
- `POST /api/structure` accepts `scene` and `plane_height`, then returns a receiver-plane structure footprint extracted from Sionna/Mitsuba meshes.
- `POST /api/channel-gain` accepts the scene, map area, Tx, RT, and antenna array payload, then returns a channel gain map plus a short-lived `map_id`.
- `POST /api/bs-deployment/plan` asks the connected model API to convert a natural-language single-BS requirement into a normalized deployment plan.
- `POST /api/bs-deployment/solve` generates legal BS candidates in the powered region, computes the candidate-to-target X2X CKM with Sionna RT, selects the best single BS, validates it with a separate ray-tracing run, and persists the CKM artifact under `deployment_tasks/`.
- `POST /api/blindspots` accepts `map_id` and `threshold_dbm`, then returns a blind-spot overlay without rerunning ray tracing.
- `POST /api/irs-deployment/plan` asks the connected model API to translate a natural-language single-IRS requirement into target, known-BS, wall-mount, IRS-array, CKM, and optimization parameters.
- `POST /api/irs-deployment/solve` samples legal positions along the allowed walls, computes the BS-to-IRS first hop with Sionna `PathSolver`, computes every IRS-candidate-to-target second-hop CKM with `RadioMapSolver`, applies quantized IRS phases, and selects one IRS.
- `POST /api/render` remains as a compatibility alias for `POST /api/channel-gain`.

The older `/api/bs-deployment/*` and `/api/irs-deployment/*` endpoints remain available as compatibility wrappers while the UI uses the unified workflow endpoints.

## Module Workflow

Each workflow uses this stable shape:

```json
{
  "version": 1,
  "task_type": "bs",
  "scene": "box",
  "requirement": "user requirement",
  "modules": {
    "target": {"id": "target.rectangular_region", "config": {}},
    "candidate": {"id": "candidate.region_grid", "config": {}},
    "ckm": {"id": "ckm.sionna_x2x", "config": {}},
    "optimizer": {"id": "optimizer.exhaustive_single_bs", "config": {}}
  }
}
```

`deployment_workflow.py` owns module registration, compatibility checks, scene-aware defaults, and conversion to the existing BS/IRS solver payloads. Candidate modules may generate points from constraints or accept explicit points from users and future external algorithms.

The public workflow schema lives in `schemas/workflow.schema.json`. The first
module manifest contract lives in `schemas/module-manifest.schema.json`, with
developer guidance in `docs/EXTENDING_MODULES.md`.

## Agent Loop

`planning_agent.py` adds a self-check controller for the optimization stage of the module workflow. After the target, candidate, CKM, and optimizer modules are configured, the user can run the workflow once or enable self-check planning. In self-check mode, the agent calls the existing solver, evaluates returned CKM metrics against coverage, mean-quality, and worst-quality targets, and revises optimizer-related settings across attempts when the result is insufficient. The session event log records the agent's action, observation, evaluation, and revision summaries without exposing private chain-of-thought.

## Development

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

To verify a real Sionna RT backend, run:

```powershell
$env:CKM_SIONNA_PYTHON = "<path-to-sionna-env>\python.exe"
& $env:CKM_SIONNA_PYTHON -c "import ckm_sionna as ckm; print(ckm.get_backend_status())"
```

Before publishing a fork or release, review `docs/OPEN_SOURCE_CHECKLIST.md`.
Third-party browser libraries bundled under `static/vendor/` are listed in
`THIRD_PARTY_NOTICES.md`.

## Sionna RT Notes

The real backend uses:

- `sionna.rt.load_scene(...)` for built-in scenes.
- Sionna/Mitsuba mesh vertices and faces for lightweight receiver-plane structure footprints.
- `PlanarArray` and `Transmitter` for radio devices.
- `RadioMapSolver(..., center, size, cell_size, samples_per_tx, max_depth, ...)`.
- `rm.path_gain` converted to dB with `10 * log10(path_gain)`.

For single-BS deployment, all legal candidates are evaluated in batched multi-transmitter `RadioMapSolver` runs. The selectable objectives are target coverage ratio, mean received power, and worst-cell received power. Geometry filtering removes candidates inside structures, outside closed scene shells, or closer than the configured clearance to blocking surfaces. The full candidate-to-receiver X2X CKM is saved as a compressed NumPy artifact, while the selected candidate is rerun with the requested validation sample count.

The installed local Sionna RT package does not expose a built-in RIS/IRS object model. The app therefore evaluates the final cascade as `|h2^T Phi h1|^2`, where the IRS orientation is chosen from the BS-to-IRS and IRS-to-focus directions and each element phase is quantized. Candidates are generated directly from Sionna-derived wall segments and support all walls, exterior walls, interior walls, rectangular mount regions, and explicit scene-object labels. The persisted `cascaded_ckm.npz` contains the direct baseline, BS-to-IRS first-hop gains, candidate-to-receiver second-hop maps, cascaded gains, enhanced received-power maps, candidates, and valid-cell mask. This version optimizes one IRS.

NVIDIA documents `pip install sionna-rt` as the RT-only install path. CPU-only execution may require LLVM for Dr.Jit.
