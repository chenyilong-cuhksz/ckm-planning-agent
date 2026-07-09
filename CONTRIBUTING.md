# Contributing to CKM-Agent

Thanks for helping improve CKM-Agent. The project is designed around typed,
composable deployment modules rather than one-off solver scripts.

## Development setup

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
```

Install the optional ray-tracing backend only in an environment where Sionna RT
and its native dependencies are supported:

```powershell
python -m pip install -r requirements-sionna.txt
```

Set `CKM_SIONNA_PYTHON` to that environment's Python executable before running
real solves.

## Before opening a pull request

```powershell
python -m pytest
```

Please keep generated scenes, deployment artifacts, logs, local API keys, and
large binary outputs out of commits.

## Module contributions

New modules should document their stage, task types, input/output artifacts, and
configuration schema. See `docs/EXTENDING_MODULES.md` and
`schemas/module-manifest.schema.json`.
