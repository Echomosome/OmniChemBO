# Public Reaction Optimization Benchmark Suites (`benchmarks/`)

This directory contains **10 self-contained, reproducible public benchmark modules** investigating how label noise, suspicious-batch remediation, acquisition choices, direct neural surrogates, and cross-substrate pretrained priors behave in small-budget sequential Bayesian optimization (SMBO).

All modules operate exclusively on **publicly available datasets** (28 fixed-substrate EDBO reaction tasks and 418 held-out substrate pairs from the external amide-coupling HTE dataset).

## Quick Setup for Re-Running from Scratch

All curated summary CSVs and diagnostic figures are already committed inside each module's `report/` directory. If you want to re-run raw trajectory simulations from scratch:

```bash
# 1. Populate local tasks/ folders for modules 01..09 from shared data/edbo_28tasks/
python benchmarks/sync_shared_tasks.py

# 2. (Optional, for module 10) Download & SHA-1 verify the external Amide HTE dataset
python data/external_amide_hte/download_amide_hte.py
```

## Module Index

| Module | Topic | Scale & Protocol | Key Finding |
| :--- | :--- | :--- | :--- |
| `01_noise_baseline/` | Baseline single-week & persistent label noise + downweighting | 28 tasks, 10 seeds, Ordinary vs. Role-Mix GP | Ordinary vs. Role-Mix GP noise-robustness differences have 95% CIs crossing zero; single high-reading outliers strongly distort final selection. |
| `02_noise_timing/` | Weekly noise timing × acquisition comparison | 28 tasks, EI+KB / qNEI / qLogNEI | Early noise slows search convergence; late noise preserves trajectory discovery but degrades final candidate selection. |
| `03_factorial_32seeds/` | Full 32-seed factorial comparison (kernels × inits × acquisitions) | 28 tasks × 32 seeds | Under persistent σ = 20 pp noise, parsimonious Ordinary Matérn GP + K-means + EI + KB (0.95 pp) slightly outperforms Role-Mix + qLogNEI (1.04 pp). |
| `04_weekly_noise_gradient/` | 10-level single-week Gaussian noise sweep (σ = 5–100 pp) | 763,392 trajectories (7 rounds × 10 tubes) | Temporal asymmetry: W2 σ=20 adds +1.08 pp (W4) / +0.40 pp (W7) discovery gap; W7-only σ=20 adds +0.00 pp discovery gap but +8.03 pp (highest reading) / +6.27 pp (GP mean) selection error. |
| `05_noise_compensation/` | Suspicious-batch remediation policies | 3,010,560 paired trajectories | Retaining or deferring a noisy batch yields 5.93–6.18 pp final GP-mean selection error; permanent exclusion cuts it to 1.53–1.59 pp. Conditional on later exclusion, keeping vs. reverting the immediate next batch differs by only +0.009 pp (95% CI [−0.096, 0.120]). |
| `06_exploration_dominance/` | Equal-budget acquisition ablation (EI+KB vs. Mean / Variance / Random) | 89,600 trajectories | Full EI+KB (0.30 pp) and posterior-mean-incumbent EI (0.31 pp) strongly outperform Mean-only (3.03 pp), Variance-only (4.02 pp), and Random (5.34 pp). EI selects from the posterior-mean top-5 in 42%–56% of steps vs. 0.3%–2.6% for SD top-5. |
| `07_mlp_surrogates/` | Direct small-data MLP surrogates (fixed & per-round trained) vs. GP | 28 tasks × 32 seeds, clean & noisy | Direct small-data MLPs lag Matérn GP across both clean (1.52–1.68 vs. 0.29 pp) and persistent σ=20 pp noise (2.67–2.96 vs. 0.97 pp). |
| `08_pretrained_prior_edbo/` | Cross-substrate pretrained MLP as GP mean prior (EDBO leave-substrate-out) | 27 EDBO tasks (strict substrate holdout) | Half-weight prior reduces 30-tube clean gap from 2.44 to 1.91 pp, while unshrunk full-weight prior worsens to 2.84 pp due to negative transfer (up to 21.10 pp loss on `aryl_amination__s06`). |
| `09_adaptive_prior_edbo/` | First-10-tube GLS adaptive prior weight shrinkage | 27 EDBO tasks | Adaptive first-10 weight estimation lowers 30-tube gap further to 1.68 pp (clean) / 2.38 pp (W2 σ=20) and curbs `s06` negative transfer from 5.69 to 0.32 pp. |
| `10_external_amide_hte/` | External validation on Amide-Coupling HTE (strict amine+acid SMILES holdout) | 418 substrate pairs, 214,016 trajectories | Adaptive prior reduces 30-tube clean gap from 4.18 to 2.18 pp (1 pp hit rate 47.7% → 74.3%), but plain GP catches up by 70 tubes (0.37 vs. 0.05 pp) and 79/418 substrates suffer negative transfer (worst 1.95 → 16.43 pp). |
