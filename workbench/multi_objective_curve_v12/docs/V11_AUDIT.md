# V11 evidence audit: what is checked, from scratch

The audit reads saved evidence. It does not fit a model, choose experiments, regenerate noise, simulate a world, or import PyTorch/NumPy. `v11bench/audit.py` is derived from the V10 audit in a separate file; previous scientific and analysis modules remain unchanged.

## 1. Three separate questions

1. **Integrity:** do the stored configuration, choices, predictions, revealed observations and metrics agree with each other and the frozen plan?
2. **Development eligibility:** does a registered candidate meet the complete-data, improvement and compute gates?
3. **Heldout evidence:** after one candidate is selected, do both prespecified world-level contrasts support the superiority claim?

The first question is handled by the audit. Development selection is a separate pure summary plus receipt. Statistical intervals and their conjunction are in the frozen report implementation. Passing integrity does not mean a candidate is better.

## 2. Frozen experiment design

Development uses eight new parameter worlds: four existing analytic families × two world seeds, three paired repeats per world, and seven arms (168 trajectories). The arms are ordinary/tube-noise × Adam240, Adam360, and Adam240 followed by at most 120 L-BFGS objective evaluations, plus ordinary Adam240 with MC512.

Heldout, if development produces an eligible candidate, uses 24 new parameter worlds × four paired repeats. Its arms are the selected hybrid and the unique members of original ordinary240, ordinary240/MC512, the candidate's own240, and its own360 controls: four arms for the ordinary hybrid, five for the tube-noise hybrid, hence 384 or 480 trajectories.

Every trajectory retains the same experimental allocation: 12 initial tubes, then three adaptive batches of 10, five sampling times per tube. All four electrode materials appear three times initially; later rounds select from the whole remaining pool without electrode quotas. The audit checks exact arm identities, model/policy/MC count, initialization, Adam steps, refinement method/cap, worlds, seed namespace, matched starts/noise, four rounds and strict execution caps. Failed and missing runs remain in the accounting.

A world is a fresh parameter draw within a known analytic family. This is synthetic evidence; it does not establish generalization to a new mechanism or measured chemistry.

## 3. Immutable evidence chain

Each completed trajectory has four revealed-round proofs, three prospective forecast proofs and a terminal proof.

- A revealed-round proof contains the complete event/metric prefix and the SHA-256 of the preceding revealed-round proof.
- Before each adaptive reveal, a forecast proof stores the chosen recipes, candidate-pool positions, prior observed indices, a hash of the **prior** observations, model diagnostics and the five-point predictions. It links to the preceding revealed-round proof.
- The proposal event contains the forecast proof's exact path and hash. The following revealed-round proof retains the forecast registry. The terminal proof hashes the exact raw final record bytes.

The audit checks every link, prefix, index mapping and file hash. Its final input snapshot includes raw runs, outcomes, terminal files, all round proofs and all forecast proofs. Selection rechecks the audited snapshot; it does not rerun the audit or models.

A hash is evidence of consistency, not an external timestamp. A narrow AST check verifies that the forecast persistence call precedes the reveal call in the frozen runner. This is not a formal whole-program information-flow proof or protection against a malicious execution host.

## 4. Forecasts must precede their target observations

The optimizer receives only previously revealed noisy targets and the unobserved conditions. A saved forecast contains, for each selected physical tube:

- five predicted means in yield percentage points;
- a symmetric positive-semidefinite 5 × 5 latent covariance in percentage-points squared;
- a 5 × 5 future-observation covariance in the same units.

For an ordinary GP, the covariance difference must equal `total_noise_variance × I`. For a tube-noise GP it must equal

\[
\Sigma_{\rm observation}-\Sigma_{\rm latent}
=\sigma_{\rm point}^2 I_5+\sigma_{\rm tube}^2\mathbf1\mathbf1^\mathsf T.
\]

These variances are checked against the fitted model diagnostics. A future tube's shared measurement offset is new and independent of training-tube offsets; it is not latent chemical signal. The audit rejects incorrect units, shapes, indices, symmetry, materially negative covariance directions, or inconsistent noise decomposition. Five time points from one tube are correlated observations, not five independent physical experiments.

After the reveal, the audit independently recomputes RMSE, marginal 95% coverage and widths, and the joint five-dimensional Gaussian negative log predictive density. It uses handwritten standard-library Cholesky algebra rather than the evaluator's NumPy implementation. It also checks the six corresponding round-summary fields.

These are diagnostics at the policy's newly chosen points. Different policies choose different points, so the scores are **not** a shared fixed-test-set predictive benchmark. Gaussian predictive scores are interpreted cautiously because synthetic observations can be clipped at 0/100.

## 5. Adam and refinement are audited separately

The historical Adam history has exactly `fit_steps + 1` objective values: step zero and every requested step. Adam240 therefore has 241 evaluations; Adam360 has 361.

For a hybrid, the 241-value warmup history remains separate. Every attempted L-BFGS closure, including line-search trials, consumes one of the additional 120 objective calls and appears in an outcome ledger. Gradient evaluations cannot exceed objective calls. Optimizer iterations are separately capped at 60. No uncounted final objective/gradient check is permitted.

The final retained state must be the best finite, valid state across warmup and refinement. `best_step` retains its historical warmup meaning; `best_evaluation` and `best_stage` identify the final retained state. A finite objective with a nonfinite gradient cannot displace the retained state. Numerical exceptions and invalid calls remain visible; the audit permits their honestly recorded fallback but excludes the affected candidate arm from development eligibility.

Reaching a budget is a normal bounded stop. A recorded small raw-parameter gradient is local numerical evidence. Neither establishes global convergence, chemical predictive accuracy, or better BO recommendations.

## 6. Exact development selection

First require all five controls and a candidate to complete all 24 planned trajectories with valid evidence. Any hybrid numerical-failure fallback makes that candidate ineligible. Average three repeats within each world, then average the eight world means equally.

The candidate's R4 HVR must be **strictly smaller** than all unique comparison controls: original ordinary240, its own240, and its own360. Equality is insufficient. HVR is a normalized hypervolume regret, not a yield percentage-point gap.

The compute gate uses the external process `wall_seconds`, with p90 calculated by linear interpolation at `0.9 × (n−1)`:

\[
T_{\rm projected}=1.5\times96\times
\frac{\sum_{a\in\text{unique heldout arms}}\operatorname{p90}(T_a)}6+1200.
\]

Require `T_projected < 10800 s`. Deduplication matters: the ordinary candidate's own240 is already the original baseline. Among eligible candidates choose the smaller eight-world mean HVR; exact ties use lexical variant ID. If neither qualifies, save `status: no_candidate` and do not launch heldout. Failure is a result, not an invitation to change the gate.

## 7. Heldout claim and limits

The report's primary contrast is candidate minus original ordinary240 at round 4. The key training contrast is candidate minus its own Adam360 control. A stable-superiority statement requires **both** prespecified 95% interval upper bounds below zero. The intervals use world means, with the four analytic families weighted equally; repeated seeds are not additional independent worlds. A CI crossing zero does not prove equality.

The audit verifies frozen analysis/scientific hashes, retained V7/V9/V10 source identity, selection receipts and the unchanged selected specification. It does not rederive every report interval: separate frozen report-math fixtures cover that layer. It also does not provide Windows runtime validation, browser visual QA, hardware guarantees, or real-experiment conclusions.

## 8. Bounded commands and completed fixtures

Run a single bounded audit after a campaign terminates:

```powershell
python -m v11bench.audit audit --root v11_results/development --output v11_results/development/final_record_audit.json --max-seconds 180
python -m v11bench.audit select --root v11_results/development --output v11_results/development/selection_receipt.json --max-seconds 180
```

Outputs are created exclusively and cannot overwrite existing audit/selection reports. Exit code 0 means complete and valid; 1 means integrity errors; 2 means incomplete/deadline or no selected candidate. Do not loop on failures. Preserve the original output and diagnose the named issue.

Twelve focused handwritten fixtures passed in one pytest invocation (`v11_results/validation/audit_fixture_tests.log`). They cover registry mutation, strict improvement and resource gates, missing/duplicate rows, failed controls, numerical fallback, receipt tampering, Adam/refinement counters, covariance/noise shape rules, an independent closed-form Gaussian score, immutable proof-chain tampering, and a subprocess import check proving no PyTorch/NumPy import. No model or benchmark was run by these fixtures. A final admission check additionally rejects a directly supplied `numerical_failure=True` row even if its caller labels it valid; the saved production selection derives both flags from raw diagnostics.
