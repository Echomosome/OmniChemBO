# Interactive Visualization Workbenches

OmniChemBO includes two complementary Streamlit web workbenches covering both **fixed-substrate single-objective SMBO** and **whole-curve multi-objective time-series BO**.

## 1. Fixed-Substrate Reaction Optimizer (`fixed_substrate_v6/`)
An interactive 6-page Streamlit platform for sequential chemical reaction optimization on discrete condition spaces:
- **Pages**: Batch-by-batch replay, cross-seed comparative diagnostics, new public benchmark runner, real-experiment campaign wizard (import candidate table → recommend batch → export/import feedback CSV), custom-data benchmark harness, and model plugin manager (`model_plugins/`).
- **Models & Representations**: Ordinary Matérn 5/2 GP, Role-Mix Component GP, Signed GP; one-hot and DFT descriptor encodings; `EI + Kriging Believer` and `qLogNEI`; shared `K-means` and `Random` initialization.
- **Included Demo Data**: Public EDBO reaction tables (`data/`) and format-practice templates (`examples/`, `examples_workbench/`) — zero proprietary wet-lab yields.

```bash
cd workbench/fixed_substrate_v6
streamlit run workbench_app.py
```

## 2. Whole-Curve Multi-Objective GP Workbench (`multi_objective_curve_v12/`)
A research workbench evaluating GP covariance structures and multi-objective acquisition functions over 5-point yield–time trajectories:
- **GP Structures**: Ordinary GP, Role-Mix GP, Signed GP, and Joint-Time GP (trained with Adam / MC posterior sampling).
- **Acquisitions**: Custom whole-curve MC-NEHVI, BoTorch `qLogNEHVI`, and endpoint `qLogNEI` baselines.
- **Synthetic Pre-Benchmark**: Evaluates hypervolume ratio (HVR), yield gaps, and calibration on synthetic time-curve worlds (no proprietary experimental data).

```bash
cd workbench/multi_objective_curve_v12
streamlit run workbench_v12.py
```
