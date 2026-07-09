from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from module_contracts import ContractError, validate_module_manifest, validate_workflow_modules


ROOT = Path(__file__).resolve().parents[1]


def test_json_schemas_are_valid() -> None:
    for path in (ROOT / "schemas").glob("*.json"):
        schema = json.loads(path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)


def test_module_manifest_contract_accepts_reference_manifest() -> None:
    manifest = {
        "id": "candidate.my_sampler",
        "version": "0.1.0",
        "stage": "candidate",
        "task_types": ["bs", "irs"],
        "label": "My sampler",
        "description": "Generates candidate points.",
        "inputs": {"scene": "SceneContext", "target": "TargetSpec"},
        "outputs": {"candidates": "CandidateSet"},
        "config_schema": "schemas/candidate-my-sampler.schema.json",
    }
    validate_module_manifest(manifest)

    schema = json.loads((ROOT / "schemas" / "module-manifest.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(manifest)


def test_module_manifest_rejects_unknown_stage() -> None:
    with pytest.raises(ContractError):
        validate_module_manifest({"id": "bad.module", "stage": "unknown", "task_types": ["bs"]})


def test_workflow_modules_require_all_public_stages() -> None:
    modules = {
        "target": {"id": "target.rectangular_region", "config": {}},
        "candidate": {"id": "candidate.region_grid", "config": {}},
        "ckm": {"id": "ckm.sionna_x2x", "config": {}},
        "optimizer": {"id": "optimizer.exhaustive_single_bs", "config": {}},
    }
    assert validate_workflow_modules(modules)["ckm"]["id"] == "ckm.sionna_x2x"

    del modules["optimizer"]
    with pytest.raises(ContractError):
        validate_workflow_modules(modules)
