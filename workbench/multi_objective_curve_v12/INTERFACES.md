# v9 integration contract

This file describes the v9 implementation. The unmodified v7 reconstruction contract is retained at `provenance/v7_reference/INTERFACES.md`; its historical instruction not to execute benchmarks does not describe this explicitly authorized v9 campaign.

## Shared scientific entry point

`v9opt.strategy.catalog()` returns independent preset dictionaries with `id`, `name`, `model`, `policy`, `fit_steps`, `mc_samples`, `tau_pp`, `chunk_size`. `validate_strategy(settings)` resolves and validates exactly the six scientific configuration fields; callers validate their own extra metadata.

`propose_batch(train_X, train_y, tube_ids, candidate_X, X_baseline, q, settings, seed, allowed_callback=None)` is called by both `v9bench.runner` and `v9workbench.real`. It fits only revealed measured targets and returns candidate positions plus diagnostics. There is no world, truth, Goal, or candidate-label argument. The seed is the resolved per-round seed. Candidate positions refer to the complete caller-supplied remaining pool.

- `train_X`: `(observations, 7)`, five normalized controls, normalized actual time, electrode category index.
- `train_y`: one measured yield per observation, in percentage units.
- `tube_ids`: one tube identifier per observation; identity is retained, but current likelihood still assumes independent noise.
- `candidate_X`: `(remaining_recipes, 5, 7)`, nominal full-curve candidates at 40, 60, 80, 100, 120 min.
- `X_baseline`: the measured recipes' nominal five-point grids used by the acquisition, never unrevealed targets.
- `allowed_callback(prefix_positions)`: validates a complete proposed prefix, including device constraints when enabled.

Supported models are random, ordinary, signed, role_mix, role_add, role_product, joint_time, time_fusion. The historical GP kinds use the actual unchanged `curve_opt.models.CurveGP`. The two new kinds are implemented in `v9opt.models`. Electrode labels expand to one-hot inside relevant kernels; integer category indices are not treated as ordered material descriptors. No DFT features are created or inferred.

Policies are `curve_nehvi` (original custom grid MC noisy EHVI), `curve_log_softplus` (v8 custom positive-part smoothing), `endpoint` (genuine BoTorch qLogNEI at 120 min), and `pareto` (genuine BoTorch qLogNEHVI). Naming and diagnostics must not equate the custom policies with BoTorch implementations. A zero hard MC score and a positive smoothed score remain separate diagnostics.

## Space and objective

`curve_opt.space.make_space()` returns 2160 legal recipes. `FACTORS` are electrode, current_density, tempol, acn_fraction, temperature, tbaoac. `TIMES = [40, 60, 80, 100, 120]`. `validate_space()` also accepts legal subsets with unique recipe IDs. One complete curve consumes one tube.

Initialization selects conditions without using yields. Formal v9 benchmarking uses first-round coverage_maximin, 12 tubes with electrode coverage; later rounds use the complete remaining pool without electrode quotas. Real projects may select planned first-week conditions or other available initializers. Hardware constraints belong to the real/device feasibility layer, not an invented postinitial benchmark allocation.

`curve_opt.metrics.hypervolume(curves)` uses normalized yield and `(130-t)/100` with reference 0; negative contributions are bounded at 0. Ground-truth metrics and full-pool Goal are evaluator-only. HPLC feedback may use actual measured times within the supported time range, while the reference/candidate grid stays nominal.

## Real project transactions

`v9workbench.real` exposes new_project, validate_project, propose_project, feedback_template, observe_project, import_history, update_settings and migrate_legacy_project. The v9 schema is `curve-project-v9`. Transactions return revised copies and preserve histories; importing/validating a project does not fit a GP.

Feedback uses tube_id, recipe_id, nominal_time, yield_percent and optional actual_time/yield_se. Current complete-curve support requires exactly the five nominal time points per tube, with increasing actual times in the accepted range. No omitted point is silently zero-filled. Repeats retain different tube IDs. Supplied condition columns must agree with the referenced recipe. yield_se is metadata, not silently a known-noise GP likelihood.

A pending batch must be resolved before strategy settings change. Settings changes are recorded. Legacy v7 project migration is explicit, preserves original settings and provenance, and does not overwrite the old project. Files use revision-checked atomic writes with bounded Windows sharing-error retries.

## Runner and evidence

`v9bench.runner.run_one(world, spec, output_path, manifest_sha256)` retains the v8 call contract. CLI options are `--worldfile` (alias `--world`), `--spec`, `--output`, `--manifest`. `v9bench.orchestrate --root ROOT --workers N` executes only explicit frozen plans, with finite per-run timeouts and no automatic rerun.

`frozen_plan.json` has runs[].run_id/spec, world_ids, world_metadata, worlds_sha256, variants, seeds, scientific_source_sha256, manifest_sha256. The formal v9 matrix is 32 development runs and 192 heldout runs, eight variants, disjoint worlds. Terminal campaign states are completed or finished_with_failures_or_stops, with submitted/returned/completed/failures/stopped and one status record per frozen run ID.

The raw run schema stays `curve-run-v7-rebuilt` for replay compatibility, with `runner_version=v9-shared-strategy`; this does not label new results as old v7 evidence. Per-round proof schema is `curve-v9-round-proof-v1`, terminal proof schema is `curve-v9-terminal-proof-v1`. Terminal proofs are not extra trajectories. Orchestration stores outer outcomes separately from raw records. Scientific source snapshots, hashes, console logs, failures and partial evidence are retained.

The same runner additionally accepts explicit measured-curve-world-v1 complete tables for UI replay benchmarks. Such lookup experiments have no synthetic noise, can cover a legal subset, and their maximum means the maximum in that table—not an unknown global chemical optimum. Static single-time Nature endpoints must not be fabricated into five-point trajectories.

`v9bench.audit` reads records independently; `v9bench.report` builds aggregate tables and visualizations from records. Neither step fits a GP or runs a model comparison. Report CIs use the world as the inference unit after averaging paired within-world seeds.

## Product entry and paths

`workbench_v9.py` starts `v9workbench.dashboard.main()`. `START_V9_WINDOWS.bat` starts local Streamlit on port 8509. Persistent real projects live under `workbench_data/v9_projects` relative to the package. UI controls must display the selected model, acquisition, fit budget and relevant hyperparameters and preserve them through JSON round trips.

The interface supports whole-condition tables, CSV feedback, saved strategy configuration, result import/replay and evaluator-labeled Goal plots for complete offline data. Reading pages never initiates a fit or benchmark. Only plain JSON/CSV is accepted; arbitrary Python/pickle imports are not model configuration.

Final validation scope and remaining limitations belong to `V9_VALIDATION.md`. UI/API wiring tests, browser visual verification, Windows native execution, scientific audit and archive CRC are different checks and must be reported separately.
