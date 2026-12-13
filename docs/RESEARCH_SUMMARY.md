# OmniChemBO Research Summary: Noise Robustness, Surrogate Choices & Transfer Priors in Chemical Reaction BO

This document synthesizes the theoretical and empirical benchmark findings implemented across OmniChemBO's 10 public benchmark modules (`benchmarks/01`–`10`) and two interactive workbenches (`workbench/fixed_substrate_v6`, `workbench/multi_objective_curve_v12`).

---

## 1. Benchmark Protocol & Evaluation Metrics

All public evaluations operate on fixed-substrate discrete reaction tables using strictly paired random seeds (typically 32 paired seeds per task, aggregated equally across reaction families with 5,000-resample seed-block bootstrap 95% confidence intervals):

- **EDBO Benchmark Pool** (`data/edbo_28tasks/`): 28 fixed-substrate tasks (12 Suzuki–Miyaura, 15 Buchwald–Hartwig aryl amination, 1 direct arylation; 9,379 measured conditions), evaluated over 7 rounds × 10 experiments = 70 tubes.
- **External Amide-Coupling HTE Pool** (`benchmarks/10_external_amide_hte/`): 418 held-out amine–acid pairs (9-fold strict canonical SMILES holdout excluding both target amine and acid structures from source training), 214,016 paired trajectories.
- **Core Metrics** (evaluated strictly against true noise-free table yields, in percentage points `pp`):
  - **Discovery Gap**: $\max_{x \in \mathcal{X}} y_{\text{true}}(x) - \max_{x \in \mathcal{D}_t} y_{\text{true}}(x)$ — measures whether the search trajectory *visited* high-yielding conditions.
  - **Final Selection Error (Reporting Gap)**: $\max_{x \in \mathcal{X}} y_{\text{true}}(x) - y_{\text{true}}(\hat{x}_T)$ — measures how far the *single final recommended candidate* (selected by highest observed reading or highest GP posterior mean) falls below the true optimum.

---

## 2. Five Principal Findings

### Finding A: Parsimonious GP + EI + KB vs. Complex Kernels & Multi-Objective Whole-Curve Models
- In fixed-substrate EDBO ablations (`workbench/fixed_substrate_v6`, `benchmarks/01`–`03`), role-based component-mix kernels paired with `qLogNEI` showed improvements under `K-means` initialization (`1.02` vs. `3.87 pp` at Week 4), but rankings **reversed under `Random` initialization** (`1.84` vs. `4.14 pp`), and paired noise-robustness differences against Ordinary Matérn 5/2 GP had **95% confidence intervals crossing zero**.
- Whole-curve multi-objective models (`qLogNEHVI` / `Joint-Time` GP over 5-point kinetic curves in `workbench/multi_objective_curve_v12`) suffered severe computational timeouts (`>1200 s` per trajectory on 2,160-candidate pools) and did not yield consistent hypervolume advantages (`V8 ΔHVR = −0.0041`, 95% CI crossing zero).
- **Takeaway**: When discrete factor cardinality is modest and weekly batch throughput varies, a parsimonious **Ordinary Matérn 5/2 GP + EI + Kriging Believer (KB)** offers prefix-consistent batching, fast runtime, and competitive optimization efficiency.

### Finding B: Temporal Asymmetry of Measurement Noise (763,392 Trajectories)
- Injecting Gaussian label noise $\varepsilon \sim \mathcal{N}(0, \sigma^2)$ into observed yields $y_{\text{obs}} = y_{\text{true}} + \varepsilon$ reveals a sharp early-vs-late asymmetry (`benchmarks/04_weekly_noise_gradient/`):
  - **Early noise (Week 2, $\sigma = 20\text{ pp}$)**: slows search convergence (`+1.08 pp` extra discovery gap at Week 4, tapering to `+0.40 pp` by Week 7).
  - **Late-round noise (Week 7 only, $\sigma = 20\text{ pp}$)**: leaves the discovery trajectory untouched (`+0.00 pp` discovery gap), yet triggers a severe winner's-curse failure in final candidate selection (`+8.03 pp` error when selecting by highest reading; `+6.27 pp` even when selecting by GP posterior mean).
  - Under extreme single-week stress ($\sigma = 100\text{ pp}$), Week-7 discovery gap penalties decrease monotonically from Week 1 to Week 7: `3.84 → 2.72 → 1.66 → 0.79 → 0.43 → 0.14 → 0.00 pp`.

### Finding C: Suspicious-Batch Remediation Policies (3,010,560 Trajectories)
- Once an anomalous batch is flagged (`benchmarks/05_noise_compensation/`), comparing four fixed-budget policies under Week 2 $\sigma = 20\text{ pp}$ noise shows:
  - **Retain** (`6.18 pp`) and **Defer by one round** (`5.93 pp`) leave contaminated observations inside the GP posterior and final candidate pool.
  - **Use once then exclude** (`1.53 pp`) and **Exclude immediately** (`1.59 pp`) slash final GP-mean selection error by **~4.6 pp** (with analogous gains on trained-MLP surrogates: `9.83 → 6.09 pp`, 95% CI `[2.62, 4.77] pp`).
  - Conditional on permanent downstream exclusion, keeping vs. reverting the immediately following batch differs by only **`+0.009 pp`** (95% CI `[−0.096, 0.120] pp`). The key operational lever is permanently removing corrupted labels from both model fitting and final selection, rather than discarding already-executed subsequent batches.

### Finding D: Acquisition Function Dominance & Direct Neural Surrogates
- Equal-budget ablations (`benchmarks/06_exploration_dominance/`, 89,600 trajectories) confirm that full `EI + KB` (`0.30 pp`) and posterior-mean-incumbent EI (`0.31 pp`) dramatically outperform `Mean-only` (`3.03 pp`), `Variance-only` (`4.02 pp`), and `Random` (`5.34 pp`). Conditioned on shared histories, EI's selected candidates fall in the posterior-mean top-5 in **42%–56%** of steps versus **0.3%–2.6%** for the posterior-SD top-5—demonstrating mean-guided exploitation balanced by uncertainty.
- Directly replacing GP with small-data Bayesian-head MLPs (`benchmarks/07_mlp_surrogates/`) degrades performance across both clean (`1.52` fixed / `1.68` refit vs. `0.29 pp` Matérn GP) and persistent $\sigma = 20\text{ pp}$ noise (`2.67` / `2.96` vs. `0.97 pp` Matérn GP).

### Finding E: Pretrained Cross-Substrate MLP Mean Priors — Cold-Start Gains vs. Long-Horizon Catch-Up & Negative Transfer
- Incorporating a source-pretrained MLP as a **GP mean prior** (`benchmarks/08`–`10`) accelerates short-budget cold-start search (30 tubes):
  - **EDBO 27 tasks (strict substrate holdout)**: Constant GP `2.44 pp` → Half-weight prior `1.91 pp` → First-10 GLS adaptive weight `1.68 pp` (clean), and `3.37 → 2.38 pp` under Week 2 $\sigma = 20\text{ pp}$ noise. Unshrunk full-weight prior worsens to `2.84 pp` due to severe negative transfer (`aryl_amination__s06` loss `21.10 pp`, mitigated to `0.32 pp` via adaptive shrinkage).
  - **External Amide HTE (418 held-out amine+acid pairs, 214,016 trajectories)**: Constant GP `4.18 pp` → Adaptive prior `2.18 pp` at 30 tubes (`−2.00 pp`, 95% CI `[−2.05, −1.94] pp`; 1 pp hit rate `47.7% → 74.3%`).
  - **Critical Scope Boundary**: Over longer budgets (60–70 tubes), plain constant-mean GP catches up (`0.37` vs. `0.05 pp` on Amide HTE; `0.29 pp` on EDBO), and **79 / 418** novel substrate pairs still exhibit negative transfer (worst task degrading from `1.95` to `16.43 pp`). Pretrained MLP priors are therefore best suited for **short-budget cold-start campaigns with homologous historical datasets**, whereas parsimonious **GP + EI + KB** remains the most reliable default for multi-round single-reaction optimization without large homologous source tables.
