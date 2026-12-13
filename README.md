<div align="center">

# OmniChemBO

**Interactive Bayesian Optimization Workbenches & Public Noise-Robustness Benchmarks for Chemical Reaction Optimization**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](workbench/README.md)
[![Public Datasets Only](https://img.shields.io/badge/Data-Public%20Benchmarks%20Only-0F766E.svg)](THIRD_PARTY_LICENSES.md)

[English README](README.md) | [中文说明](README_CN.md) | [Research Summary](docs/RESEARCH_SUMMARY.md) | [Benchmark Index](benchmarks/README.md)

</div>

---

## Overview

**OmniChemBO** brings together two interactive **Streamlit Bayesian optimization workbenches** and **10 reproducible public benchmark suites** designed to answer practical questions faced in real small-budget chemical reaction optimization:

1. **Interactive Visualization Workbenches (`workbench/`)**
   - **Fixed-Substrate SMBO Workbench (`workbench/fixed_substrate_v6/`)**: 6-page Streamlit web platform supporting Ordinary Matérn 5/2 GP, Role-Mix Component GP, and Signed GP; one-hot and DFT encodings; `EI + Kriging Believer` and `qLogNEI`; `K-means` / `Random` shared initialization; interactive batch replay; CSV import/export workflows; and custom model plugins (`model_plugins/`).
   - **Whole-Curve Multi-Objective GP Workbench (`workbench/multi_objective_curve_v12/`)**: Research workbench comparing Ordinary, Role-Mix, Signed, and Joint-Time GPs with whole-curve `MC-NEHVI`, BoTorch `qLogNEHVI`, and endpoint `qLogNEI` on synthetic kinetic trajectory pre-benchmarks.
2. **Large-Scale Public Robustness & Surrogate Benchmarks (`benchmarks/01`–`10`)**
   - Strictly evaluated on **openly licensed public datasets** (28 fixed-substrate EDBO tasks from Shields et al., *Nature* 2021; 418 held-out substrate pairs from the external amide-coupling HTE dataset of Zhang et al., *Chem. Sci.* 2025) — **zero proprietary wet-lab data included**.
   - Covers **> 4 million paired trajectories** spanning single-week Gaussian label-noise gradients, suspicious-batch remediation, acquisition function ablations, direct small-data MLP surrogates, and cross-substrate pretrained MLP mean priors with adaptive shrinkage.

---

## Architecture

```mermaid
flowchart LR
    D["Public Reaction Data<br/>EDBO 28 Tasks & Amide HTE"] --> W["Interactive Workbenches<br/>Streamlit v6 (Fixed-Substrate)<br/>& v12 (Multi-Objective Curve)"]
    D --> B["10 Public Benchmark Suites"]
    B --> B1["01–05: Label Noise Timing<br/>& Batch Remediation"]
    B --> B2["06–07: Acquisition Ablations<br/>& Direct MLP vs. GP"]
    B --> B3["08–10: Pretrained MLP Mean Priors<br/>& Negative-Transfer Shrinkage"]
    W --> M["Surrogate & Acquisition Library<br/>Matérn / Role-Mix / Signed / Joint-Time GP<br/>EI+KB / qLogNEI / qLogNEHVI / MLP"]
    B1 --> R["Curated CSVs, Figures & Math Docs"]
    B2 --> R
    B3 --> R
```

---

## Key Empirical Highlights

### 1. Noise Timing Asymmetry & Suspicious-Batch Remediation
![Single-week noise timing asymmetry and suspicious-batch remediation](assets/fig1_noise_timing_remediation.png)

- **Early vs. Late Noise Asymmetry (763,392 trajectories)**: Early label noise (Week 2, $\sigma = 20\text{ pp}$) slows convergence (`+1.08 pp` at Week 4, `+0.40 pp` by Week 7), whereas final-round noise (Week 7 only, $\sigma = 20\text{ pp}$) leaves the discovery trajectory untouched (`+0.00 pp`) yet causes a severe winner's-curse jump in final candidate selection error (**`+8.03 pp`** by highest reading; **`+6.27 pp`** by GP posterior mean).
- **Permanent Exclusion Dominates Remediation (3,010,560 trajectories)**: Keeping (`6.18 pp`) or deferring (`5.93 pp`) a flagged noisy batch leaves corrupted labels in the posterior; permanently excluding it reduces GP-mean selection error to **`1.53–1.59 pp`**. Conditional on later exclusion, keeping vs. reverting the immediate next batch differs by only `+0.009 pp` (95% CI `[−0.096, 0.120] pp`).

### 2. Acquisition Ablations & Pretrained MLP Mean Priors
![Acquisition ablation and cross-substrate pretrained MLP mean priors](assets/fig2_acquisition_and_priors.png)

- **EI Balances Mean Exploitation & Variance Exploration (89,600 trajectories)**: Full `EI + KB` (`0.30 pp`) and posterior-mean-incumbent EI (`0.31 pp`) outperform `Mean-only` (`3.03 pp`), `Variance-only` (`4.02 pp`), and `Random` (`5.34 pp`).
- **Direct Small-Data MLPs vs. GP**: Replacing GP directly with small-data Bayesian-head MLPs degrades 70-tube discovery gap across both clean (`1.52–1.68` vs. `0.29 pp`) and persistent $\sigma = 20\text{ pp}$ noise (`2.67–2.96` vs. `0.97 pp`).
- **Pretrained MLP Mean Priors — Cold-Start Win vs. Long-Horizon Catch-Up**: Using a source-pretrained MLP with first-10 adaptive weight shrinkage improves **30-tube cold-start** gaps from `2.44 → 1.68 pp` (EDBO 27 tasks) and `4.18 → 2.18 pp` (Amide HTE 418 held-out substrate pairs, 95% CI `[−2.05, −1.94] pp`). However, plain GP catches up over longer budgets (70 tubes: `0.37` vs. `0.05 pp`) and `79 / 418` substrate pairs still exhibit negative transfer (worst `1.95 → 16.43 pp`). For longer-cycle single-reaction campaigns without homologous source tables, parsimonious **`Matérn GP + EI + KB`** delivers the best balance of efficiency, noise robustness, and practicality.

### Summary Table of Benchmark Modules

| Study Module | Scale & Protocol | Key Quantitative Result (`pp` or `%`) | Takeaway |
| :--- | :--- | :--- | :--- |
| **Noise Timing** (`01`–`04`) | 28 EDBO tasks / 763,392 trajectories | W2 $\sigma=20$: W4 `+1.08`, W7 `+0.40`; W7-only $\sigma=20$: discovery `+0.00`, highest-reading selection `+8.03`, GP-mean `+6.27` | Early noise slows search; late noise misleads final candidate selection |
| **Batch Remediation** (`05`) | 28 tasks / 3,010,560 trajectories | W2 $\sigma=20$ GP-mean selection error: Retain `6.18`, Defer `5.93`, Use-once+Exclude `1.53`, Exclude `1.59` | Permanently exclude flagged noisy batches from posterior & final selection |
| **Acquisition Ablation** (`06`) | 28 tasks / 89,600 trajectories | 70-tube clean gap: `EI+KB 0.30`, `Post-mean EI 0.31`, `Mean 3.03`, `Variance 4.02`, `Random 5.34` | EI is mean-driven with variance safeguards; pure variance hurts yield |
| **Direct MLP Surrogates** (`07`) | 28 tasks × 32 seeds | Clean: `GP 0.29` vs. `MLP 1.52 / 1.68`; Persistent $\sigma=20$: `GP 0.97` vs. `MLP 2.67 / 2.96` | Small-data direct MLPs underperform Matérn GP under clean & noisy feedback |
| **Pretrained Mean Priors** (`08`–`10`) | EDBO 27 + Amide HTE 418 pairs (214,016 trajectories) | 30-tube clean: EDBO `2.44 → 1.68` (full-weight `2.84` neg. transfer); Amide `4.18 → 2.18` (70-tube `0.37 → 0.05`, 79/418 neg. transfer) | Useful for short-budget cold start with shrinkage; GP catches up over longer budgets |

<details>
<summary><b>Additional Diagnostic Figures (Noise Gradient Heatmap & External Amide HTE Curves)</b></summary>

![Weekly Gaussian noise gradient heatmap](assets/fig3_weekly_noise_heatmap.png)

![External Amide HTE learning curves](assets/fig4_external_amide_priors.png)

</details>

---

## Quickstart

### 1. Environment Setup
```bash
git clone https://github.com/Echomosome/OmniChemBO.git
cd OmniChemBO
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch Interactive Streamlit Workbenches
**Fixed-Substrate 6-Page Reaction Optimizer (`v6`)**:
```bash
cd workbench/fixed_substrate_v6
streamlit run workbench_app.py
```

**Whole-Curve Multi-Objective GP Workbench (`v12`)**:
```bash
cd workbench/multi_objective_curve_v12
streamlit run workbench_v12.py
```

### 3. Re-Run Public Benchmarks
Curated summary CSVs and figures are already included inside `benchmarks/*/report/`. To re-run raw simulations from scratch:
```bash
# Sync the 28 public EDBO tasks from data/edbo_28tasks/ into benchmarks/01..09
python benchmarks/sync_shared_tasks.py

# Example: re-run module 01 baseline noise benchmark
cd benchmarks/01_noise_baseline
python run_benchmark.py --workers 6 --out rerun
python analyze_benchmark.py --raw rerun --out rerun_report

# Optional: download & SHA-1 verify the external Amide HTE dataset for module 10
python data/external_amide_hte/download_amide_hte.py
```

### 4. Run Unit & Protocol Tests
```bash
pytest workbench/fixed_substrate_v6/tests_v6 workbench/fixed_substrate_v6/tests_workbench
pytest workbench/multi_objective_curve_v12/tests_v12 workbench/multi_objective_curve_v12/tests_v12_protocol
```

---

## Repository Structure

```text
OmniChemBO/
├── README.md                              # English overview & quickstart
├── README_CN.md                           # Chinese overview & quickstart
├── LICENSE                                # MIT License
├── THIRD_PARTY_LICENSES.md                # Public dataset citations & upstream licenses
├── requirements.txt / pyproject.toml
├── assets/                                # Pure-English summary figures
├── data/
│   ├── edbo_28tasks/                      # Shared 28 public EDBO tasks (9,379 conditions)
│   └── external_amide_hte/                # SHA-1 verified downloader for Amide HTE CSV
├── workbench/
│   ├── fixed_substrate_v6/                # 6-page interactive Streamlit SMBO workbench
│   └── multi_objective_curve_v12/         # Whole-curve multi-objective GP workbench
├── benchmarks/
│   ├── sync_shared_tasks.py               # Populates local tasks/ from shared data/
│   ├── 01_noise_baseline/                 # Baseline noise & covariance downweighting
│   ├── 02_noise_timing/                   # Timing × acquisition matrix
│   ├── 03_factorial_32seeds/              # 32-seed kernel × init × acquisition factorial
│   ├── 04_weekly_noise_gradient/          # 10-level single-week Gaussian noise sweep
│   ├── 05_noise_compensation/             # Suspicious-batch remediation policies
│   ├── 06_exploration_dominance/          # Equal-budget acquisition ablations
│   ├── 07_mlp_surrogates/                 # Direct small-data MLP vs. GP
│   ├── 08_pretrained_prior_edbo/          # Cross-substrate MLP prior on EDBO
│   ├── 09_adaptive_prior_edbo/            # First-10 GLS adaptive prior shrinkage
│   └── 10_external_amide_hte/             # 418-substrate Amide HTE external validation
└── docs/
    ├── MODEL_MATH.md                      # GP kernels, acquisitions & statistical protocol
    ├── V12_MATH_FINAL.md                  # Whole-curve multi-objective mathematical spec
    └── RESEARCH_SUMMARY.md                # Full benchmark synthesis
```

---

## References & Upstream Credits

- **EDBO Datasets**: Shields, B. J. et al. *Nature* **2021**, *590*, 89–96 ([b-shields/edbo](https://github.com/b-shields/edbo)).
- **Log-Expected Improvement (`qLogNEI`)**: Ament, S. et al. *Adv. Neural Inf. Process. Syst.* **2023**, *36*, 20577–20612.
- **Multi-Objective Electrochemical BO**: Liang, R. et al. *ACS Electrochem.* **2025**, *1*, 360–368.
- **Pretrained Neural Priors in Chemistry**: Zhang, L. et al. *Nat. Chem.* **2025**, *17*, 1645–1654.
- **Amide-Coupling HTE Dataset**: Zhang, C. et al. *Chem. Sci.* **2025**, *16*, 11809–11822 ([aichemeco/amide_coupling](https://github.com/aichemeco/amide_coupling)).
