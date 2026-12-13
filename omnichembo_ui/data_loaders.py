"""Cached data loaders, metadata registries, and environment probes for OmniChemBO."""

from __future__ import annotations

import importlib.util
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data" / "edbo_28tasks"
BENCHMARKS_ROOT = REPO_ROOT / "benchmarks"
DOCS_ROOT = REPO_ROOT / "docs"
ASSETS_ROOT = REPO_ROOT / "assets"
V6_ROOT = REPO_ROOT / "workbench" / "fixed_substrate_v6"
V12_ROOT = REPO_ROOT / "workbench" / "multi_objective_curve_v12"


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


@lru_cache(maxsize=1)
def env_capabilities() -> dict[str, bool]:
    """Probe installed scientific and workbench packages without side effects."""
    return {
        "numpy": has_module("numpy"),
        "scipy": has_module("scipy"),
        "pandas": has_module("pandas"),
        "sklearn": has_module("sklearn"),
        "plotly": has_module("plotly"),
        "streamlit": has_module("streamlit"),
        "torch": has_module("torch"),
        "gpytorch": has_module("gpytorch"),
        "botorch": has_module("botorch"),
        "rdkit": has_module("rdkit"),
    }


def ensure_sys_path(path: Path) -> None:
    text = str(path.resolve())
    if text not in sys.path:
        sys.path.insert(0, text)


MODEL_REGISTRY: list[dict[str, str]] = [
    {
        "id": "ordinary_gp",
        "name": "Ordinary Matérn 5/2 GP",
        "family": "Gaussian Process",
        "structure": "Isotropic / ARD Matérn 5/2 over joint reaction descriptors",
        "scope": "Fixed-substrate & 28 EDBO benchmarks",
        "live_playground": "Yes",
        "workbench": "v6 + v12",
        "takeaway": "Strong, low-variance default balancing speed, reliability, and noise resilience.",
    },
    {
        "id": "role_mix_gp",
        "name": "Role-Mix Component GP",
        "family": "Structured GP",
        "structure": "0.5 × mean(per-role Matérn 5/2) + 0.5 × product(per-role Matérn 5/2)",
        "scope": "Multi-component reaction spaces (ligand, base, solvent, electrode)",
        "live_playground": "Yes",
        "workbench": "v6 + v12",
        "takeaway": "Captures additive main effects plus cross-component interactions with explicit role structure.",
    },
    {
        "id": "signed_gp",
        "name": "Signed-Correlation GP",
        "family": "Structured GP",
        "structure": "Unconstrained low-rank categorical correlation permitting negative electrode covariance",
        "scope": "Categorical electrode / catalyst sign inversions",
        "live_playground": "Via v6 / v12 Studio",
        "workbench": "v6 + v12",
        "takeaway": "Allows contrasting selectivity regimes across discrete electrodes or catalysts.",
    },
    {
        "id": "joint_time_gp",
        "name": "Joint Condition–Time GP",
        "family": "Multi-Output Kinetic GP",
        "structure": "Non-separable covariance over 6 reaction conditions × 5 sampling times (40–120 min)",
        "scope": "Whole-curve yield–time multi-objective optimization",
        "live_playground": "Via v12 Curve Studio",
        "workbench": "v12",
        "takeaway": "Models transient degradation, induction lags, and fast-plateau kinetic trade-offs.",
    },
    {
        "id": "random_feature_mlp",
        "name": "Direct Small-Data MLP (Fixed Hidden)",
        "family": "Neural Surrogate",
        "structure": "Fixed 2-layer tanh random-feature map (32→48) + Bayesian linear readout",
        "scope": "Direct GP replacement test (Benchmark 07)",
        "live_playground": "Yes",
        "workbench": "Benchmarks 07",
        "takeaway": "Underperforms Matérn GP across clean and noisy regimes on 10–70 reaction samples.",
    },
    {
        "id": "trained_hidden_mlp",
        "name": "Direct Small-Data MLP (Refit Hidden)",
        "family": "Neural Surrogate",
        "structure": "32-step Adam hidden-layer refit (32→48) + Bayesian linear readout",
        "scope": "Direct GP replacement test (Benchmark 07)",
        "live_playground": "Yes",
        "workbench": "Benchmarks 07",
        "takeaway": "More flexible than fixed features, yet incurs larger posterior selection error in small data.",
    },
    {
        "id": "pretrained_mlp_prior",
        "name": "Pretrained Cross-Substrate MLP Prior GP",
        "family": "Transfer-Prior GP",
        "structure": "GP with constant-intercept-aligned shrunk cross-substrate MLP mean m(x) = c + α·f_MLP(x)",
        "scope": "Cross-substrate warm-start (Benchmarks 08–10: EDBO 27 + Amide HTE 418)",
        "live_playground": "Yes (α=0.5, 1.0, Adaptive α̂)",
        "workbench": "Benchmarks 08–10",
        "takeaway": "Accelerates early discovery (first 20–30 reactions); shrinkage α=0.5 / adaptive α̂ limits negative transfer.",
    },
]

ACQUISITION_REGISTRY: list[dict[str, str]] = [
    {
        "id": "ei_kb",
        "name": "EI + Kriging Believer",
        "batch_mechanism": "Sequential fantasy mean conditioning + exact covariance downdate",
        "domain": "Single-objective fixed-substrate BO",
        "takeaway": "Fast, deterministic, competitive with MC qNEI/qLogNEI across 32-seed factorials.",
    },
    {
        "id": "posterior_ei",
        "name": "Posterior-Mean-Incumbent EI",
        "batch_mechanism": "Replaces noisy max(y) incumbent with max(μ_train) + Kriging Believer",
        "domain": "Noisy single-objective BO",
        "takeaway": "Mitigates noisy incumbent over-estimation when late or persistent label noise occurs.",
    },
    {
        "id": "qnei",
        "name": "qNEI (Monte Carlo Noisy EI)",
        "batch_mechanism": "Joint q-batch MC integration over latent noiseless incumbent",
        "domain": "Single-objective BO (v6 + Benchmarks 02–04, 07)",
        "takeaway": "Strong noise-aware MC baseline; 95% CIs overlap EI+KB on many clean/pulse tasks.",
    },
    {
        "id": "qlognei",
        "name": "qLogNEI (Log-Space Noisy EI)",
        "batch_mechanism": "Numerically stabilized log-space MC Noisy EI (BoTorch)",
        "domain": "Single-objective BO (v6 + Benchmarks 03–04, 07)",
        "takeaway": "Eliminates vanishing gradients in flat EI tails while matching qNEI efficiency.",
    },
    {
        "id": "mean_var_ucb",
        "name": "Pure Mean / Pure Variance / UCB",
        "batch_mechanism": "Ablation baselines isolating exploitation vs. pure variance reduction",
        "domain": "Exploration–exploitation diagnostics (Benchmark 06)",
        "takeaway": "Reveals that early EI batches on small chemical pools are strongly posterior-mean dominated.",
    },
    {
        "id": "curve_mc_nehvi",
        "name": "Whole-Curve Grid MC-NEHVI",
        "batch_mechanism": "Expected hypervolume improvement over full 5-point yield–time curve",
        "domain": "Multi-objective kinetic BO (v12)",
        "takeaway": "Jointly optimizes high yield and short electrolysis / reaction time from one tube.",
    },
    {
        "id": "curve_qlognehvi",
        "name": "Whole-Curve BoTorch qLogNEHVI",
        "batch_mechanism": "Log-space parallel hypervolume improvement over (yield, −time) Pareto front",
        "domain": "Multi-objective kinetic BO (v12)",
        "takeaway": "Scalable parallel multi-objective baseline benchmarked against endpoint qLogNEI.",
    },
]

BENCHMARK_REGISTRY: list[dict[str, str]] = [
    {"id": "01_noise_baseline", "title": "01 · Noise Baseline & Flagged Policies", "scope": "28 EDBO tasks × 10 seeds", "focus": "Clean, pulse, persistent, outlier & batch-shift noise under keep/exclude/downweight/defer."},
    {"id": "02_noise_timing", "title": "02 · Noise Timing Asymmetry", "scope": "28 EDBO tasks × 6 acquisitions × 37 cases", "focus": "Early-round vs. late-round noise impact on discovery gap vs. reported final selection error."},
    {"id": "03_factorial_32seeds", "title": "03 · 32-Seed Full Factorial", "scope": "2 inits × 2 GPs × 3 acquisitions × 37 cases × 32 seeds", "focus": "High-precision paired CIs comparing EI+KB, qNEI, qLogNEI and Ordinary vs. Role-Mix GP."},
    {"id": "04_weekly_noise_gradient", "title": "04 · 10-Level Single-Week Noise Gradient", "scope": "71 cases (σ = 0, 5–100 pp × Weeks 1–7)", "focus": "Maps exact failure thresholds across 10 noise magnitudes and 7 injection timings."},
    {"id": "05_noise_compensation", "title": "05 · Flagged-Batch Remediation", "scope": "70 noisy cases × 4 search + 5 final-report policies", "focus": "Proves dropping flagged noisy batches slashes final selection error from ~6.18 pp to ~1.53 pp."},
    {"id": "06_exploration_dominance", "title": "06 · Exploitation–Exploration Dominance", "scope": "28 EDBO tasks × 5 policies × 5 noise cases", "focus": "Decomposes EI choices into posterior mean vs. posterior SD top-5 overlap and incumbent bias."},
    {"id": "07_mlp_surrogates", "title": "07 · Direct Small-Data MLP vs. GP", "scope": "4 surrogates × 5 acquisitions × 5–71 cases", "focus": "Demonstrates why direct fixed/trained MLPs trail Matérn GPs in 10–70 sample chemical BO."},
    {"id": "08_pretrained_prior_edbo", "title": "08 · Cross-Substrate Pretrained Priors (EDBO)", "scope": "27 cross-substrate EDBO tasks × 2 holdout splits", "focus": "Evaluates Ridge, Full MLP, Half MLP, and Shuffled MLP mean priors under task & substrate holdout."},
    {"id": "09_adaptive_prior_edbo", "title": "09 · Adaptive Shrinkage Prior Weighting (EDBO)", "scope": "27 EDBO tasks × 5 weighting strategies", "focus": "Tracks empirical-Bayes prior weight α̂ across budgets 10–70 under clean and week-2 noisy runs."},
    {"id": "10_external_amide_hte", "title": "10 · External Amide HTE Transfer (418 Pairs)", "scope": "418 substrate pairs (~35k reactions) × 64 seeds", "focus": "Large-scale out-of-benchmark validation quantifying early speedup and worst-case negative transfer."},
]


@lru_cache(maxsize=1)
def load_edbo_catalog() -> list[dict[str, Any]]:
    path = DATA_ROOT / "catalog.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=32)
def load_edbo_task(task_name: str) -> dict[str, Any]:
    """Load one EDBO task `.npz` plus its catalog metadata."""
    path = DATA_ROOT / f"{task_name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"EDBO task file not found: {path}")
    meta = next((item for item in load_edbo_catalog() if item["task"] == task_name), {})
    with np.load(path, allow_pickle=False) as raw:
        groups_raw = raw["groups"].item() if "groups" in raw.files else "[]"
        groups = json.loads(groups_raw) if isinstance(groups_raw, str) else list(groups_raw)
        family = str(raw["family"].item()) if "family" in raw.files else meta.get("family", "unknown")
        return {
            "task": task_name,
            "family": family,
            "ids": np.asarray(raw["ids"], dtype=str),
            "truth": np.asarray(raw["truth"], dtype=float),
            "dft": np.asarray(raw["dft"], dtype=float),
            "initialization": np.asarray(raw["initialization"], dtype=float),
            "groups": [list(map(int, g)) for g in groups],
            "feature_names": list(meta.get("feature_names", [])),
            "fixed_substrates": dict(meta.get("fixed_substrates", {})),
            "split": str(meta.get("split", "")),
        }


@lru_cache(maxsize=64)
def load_benchmark_csv(suite: str, filename: str) -> pd.DataFrame:
    """Load a curated CSV from `benchmarks/<suite>/report/<filename>`."""
    path = BENCHMARKS_ROOT / suite / "report" / filename
    if not path.exists():
        raise FileNotFoundError(f"Benchmark CSV not found: {path}")
    return pd.read_csv(path)


def list_benchmark_csvs(suite: str) -> list[str]:
    rdir = BENCHMARKS_ROOT / suite / "report"
    if not rdir.exists():
        return []
    return sorted(p.name for p in rdir.glob("*.csv"))


@lru_cache(maxsize=16)
def load_doc_markdown(filename: str) -> str:
    path = DOCS_ROOT / filename
    if not path.exists():
        return f"*Document `{filename}` not found.*"
    return path.read_text(encoding="utf-8")


def available_assets() -> list[Path]:
    if not ASSETS_ROOT.exists():
        return []
    return sorted(ASSETS_ROOT.glob("*.png"))
