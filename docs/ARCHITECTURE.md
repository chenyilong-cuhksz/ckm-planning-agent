# CKM Planning Agent Architecture

CKM Planning Agent is organized around a typed deployment workflow instead of a single
monolithic optimizer. The default workflow has four serial stages:

```text
target -> candidate -> ckm -> optimizer
```

## Runtime Boundary

The agent layer translates natural-language requirements into a workflow JSON
object. It does not invent final deployment coordinates or channel values. Those
are produced by deterministic modules and, when available, Sionna RT.

## Core Stages

- `target`: defines where service quality should be optimized.
- `candidate`: generates legal BS, IRS, UAV, or future node candidates.
- `ckm`: constructs the channel knowledge artifact used by optimization.
- `optimizer`: selects or ranks candidate sets and emits validation metrics.

The current implementation registers built-in modules in `deployment_workflow.py`
and validates stage/task compatibility before solving.

## Public Contracts

The public workflow shape is defined in `schemas/workflow.schema.json`. Shared
artifact names are defined in `schemas/artifact.schema.json`:

- `SceneContext`
- `TargetSpec`
- `CandidateSet`
- `CKMArtifact`
- `OptimizationResult`
- `WorkflowTrace`

These names are intentionally small. They are the stable vocabulary for future
parallel stages, fan-in/fan-out graphs, and nested sub-workflows.

## Optional Sionna RT Backend

Sionna RT is optional for development and CI. Real deployment solves require an
environment with `sionna-rt` installed and should set `CKM_SIONNA_PYTHON` to that
environment's Python executable. CPU execution may also require Dr.Jit LLVM; the
app will infer `DRJIT_LIBLLVM_PATH` from the selected Python environment when
possible.
