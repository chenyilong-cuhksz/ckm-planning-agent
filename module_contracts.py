from __future__ import annotations

from typing import Any


WORKFLOW_SCHEMA_VERSION = 1
WORKFLOW_STAGES = ("target", "candidate", "ckm", "optimizer")
TASK_TYPES = ("bs", "irs", "uav")


class ContractError(ValueError):
    """Raised when a workflow or module manifest violates the public contract."""


def validate_workflow_modules(modules: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(modules, dict):
        raise ContractError("workflow.modules must be an object")

    normalized: dict[str, dict[str, Any]] = {}
    for stage in WORKFLOW_STAGES:
        item = modules.get(stage)
        if not isinstance(item, dict):
            raise ContractError(f"workflow.modules.{stage} must be an object")
        module_id = str(item.get("id", "")).strip()
        if not module_id:
            raise ContractError(f"workflow.modules.{stage}.id is required")
        config = item.get("config", {})
        if not isinstance(config, dict):
            raise ContractError(f"workflow.modules.{stage}.config must be an object")
        normalized[stage] = {"id": module_id, "config": config}
    return normalized


def validate_module_manifest(manifest: Any) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise ContractError("module manifest must be an object")

    module_id = str(manifest.get("id", "")).strip()
    stage = str(manifest.get("stage", "")).strip()
    task_types = manifest.get("task_types")
    if not module_id:
        raise ContractError("module manifest id is required")
    if stage not in WORKFLOW_STAGES:
        raise ContractError(f"module stage must be one of {', '.join(WORKFLOW_STAGES)}")
    if not isinstance(task_types, list) or not task_types:
        raise ContractError("module task_types must be a non-empty list")
    invalid_tasks = [str(item) for item in task_types if str(item) not in TASK_TYPES]
    if invalid_tasks:
        raise ContractError(f"unsupported task_types: {', '.join(invalid_tasks)}")
    if "config_schema" in manifest and not isinstance(manifest["config_schema"], str):
        raise ContractError("module config_schema must be a string path or URI")
    return manifest
