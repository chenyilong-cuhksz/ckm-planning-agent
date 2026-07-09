# Open Source Readiness Checklist

## Must complete before publishing

- Rotate any API key that was ever stored in local code or Git history.
- Rewrite public Git history if a secret was committed.
- Choose and keep a license. The repository currently uses Apache-2.0.
- Remove or intentionally release generated scenes, deployment artifacts, logs,
  and binary outputs.
- Confirm third-party vendor files under `static/vendor/` have compatible
  licenses and attribution.
- Run tests in a clean environment without Sionna RT installed.
- Run at least one real Sionna RT smoke test in the documented runtime.

## Recommended before paper artifact release

- Add example workflows for BS, IRS, and UAV tasks.
- Add a small public scene fixture with known outputs.
- Add module developer documentation for at least one external example module.
- Record runtime metadata in every persisted result.
- Add paper reproduction scripts under `experiments/`.
- Add a citation file after the IEEE paper metadata is final.

## Repository hygiene

- Keep `.env`, logs, `test_scenes/`, `scene_imports/`, `generated_scenes/`,
  `deployment_tasks/`, and `reuse_configs/` out of commits unless publishing a
  curated benchmark.
- Prefer small text fixtures over large generated artifacts.
- Keep real API keys out of screenshots, logs, notebooks, and issue reports.
