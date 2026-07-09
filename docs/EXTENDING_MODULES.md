# Extending CKM Planning Agent Modules

This document defines the first public module contract for CKM Planning Agent. The built-in
modules are examples; external modules should follow the same staged dataflow.

## Module Manifest

Each module should publish a manifest compatible with
`schemas/module-manifest.schema.json`.

```json
{
  "id": "candidate.my_sampler",
  "version": "0.1.0",
  "stage": "candidate",
  "task_types": ["bs", "irs"],
  "label": "My candidate sampler",
  "description": "Generates legal candidate points from a scene and target.",
  "inputs": {
    "scene": "SceneContext",
    "target": "TargetSpec"
  },
  "outputs": {
    "candidates": "CandidateSet"
  },
  "config_schema": "schemas/candidate-my-sampler.schema.json",
  "entrypoint": "my_package.my_sampler:run"
}
```

## Artifact Expectations

Use the shared artifact names consistently:

- `SceneContext`: scene bounds, object/material metadata, walls, structure slices,
  defaults, and coordinate convention.
- `TargetSpec`: target region or trajectory controls, thresholds, receiver plane,
  masks, and objective hints.
- `CandidateSet`: candidate geometry, legal mask, source module, rejection counts,
  and sampling metadata.
- `CKMArtifact`: channel/radio-map tensors, axes, units, backend metadata, seed,
  and persisted file paths.
- `OptimizationResult`: selected candidates, objective value, metrics, validation
  metrics, and trace.
- `WorkflowTrace`: module input/output hashes, timing, cache hits, warnings, and
  errors.

## Stage Rules

Serial workflows pass outputs from one stage to the next. Parallel workflows may
fan out from a shared artifact and fan in through a merge module, but every edge
should connect typed artifact names. Nested workflows should expose one manifest
at the boundary and keep internal stages private.

## Compatibility Rules

- A module must declare exactly one stage.
- A module may support one or more task types: `bs`, `irs`, or `uav`.
- The orchestrator must reject a workflow if a module is used in the wrong stage
  or task type.
- LLM planners may select modules and fill configuration values, but physics
  outputs must come from CKM and optimizer modules.

## Minimal Implementation Checklist

- Add a manifest.
- Add a JSON Schema for config.
- Add unit tests for valid and invalid config.
- Add one reproducible example workflow.
- Report runtime metadata in the module output.
- Avoid reading secrets or machine-specific paths from code; use environment
  variables.
