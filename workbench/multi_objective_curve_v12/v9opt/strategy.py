"""Single observed-data-only strategy entry point for benchmark and real SMBO.

This module does not create projects, read evaluator truth, or write results.
Callers own validation of experiment provenance, remaining-pool construction,
device constraints, persistence and evaluation.
"""
from __future__ import annotations

from copy import deepcopy
import math
from numbers import Integral, Real
import time

import numpy as np

MODELS = ("random", "ordinary", "signed", "role_mix", "role_add", "role_product", "joint_time", "time_fusion")
POLICIES = ("curve_nehvi", "curve_log_softplus", "endpoint", "pareto")
DEFAULTS = dict(model="ordinary", policy="curve_nehvi", fit_steps=60,
                mc_samples=128, tau_pp=0.5, chunk_size=32)


def _preset(identifier, name, model, steps, policy="curve_nehvi"):
    return dict(id=identifier, name=name, model=model, policy=policy,
                fit_steps=steps, mc_samples=128, tau_pp=.5, chunk_size=32)


PRESETS = (
    _preset("random", "Random · 全池随机对照", "random", 60),
    _preset("ordinary_legacy60", "Ordinary · 原采集 · 60步", "ordinary", 60),
    _preset("ordinary_legacy240", "Ordinary · 原采集 · 240步", "ordinary", 240),
    _preset("joint_time240", "Joint Time · 原采集 · 240步", "joint_time", 240),
    _preset("rolemix_legacy60", "Role Mix · 原采集 · 60步", "role_mix", 60),
    _preset("rolemix_legacy240", "Role Mix · 原采集 · 240步", "role_mix", 240),
    _preset("rolemix_smooth240", "Role Mix · v8平滑采集 · 240步", "role_mix", 240, "curve_log_softplus"),
    _preset("fusion240", "Time Fusion · 原采集 · 240步", "time_fusion", 240),
)


def catalog():
    """Return independent preset dictionaries suitable for UI and job specs."""
    return deepcopy(list(PRESETS))


def _integer(value, name, low, high):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} through {high}.")
    return int(value)


def validate_strategy(settings):
    """Resolve and export exactly six scientific fields, ignoring caller metadata.

    A whole benchmark spec or project-settings dictionary may be supplied. The
    surrounding application must separately validate its own metadata keys;
    ignored fields are never passed to fitting or acquisition.
    """
    if not isinstance(settings, dict):
        raise ValueError("settings must be an object")
    result = {key: settings.get(key, default) for key, default in DEFAULTS.items()}
    if result["model"] not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    if result["policy"] not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    for field, low, high in (("fit_steps", 0, 2000), ("mc_samples", 2, 65536), ("chunk_size", 1, 2160)):
        result[field] = _integer(result[field], field, low, high)
    tau = result["tau_pp"]
    if isinstance(tau, (bool, np.bool_)) or not isinstance(tau, Real) or not math.isfinite(tau) or tau <= 0 or tau / 100. == 0:
        raise ValueError("tau_pp must be a finite positive number of percentage points")
    result["tau_pp"] = float(tau)
    return result


def propose_batch(train_X, train_y, tube_ids, candidate_X, X_baseline, q,
                  settings, seed, allowed_callback=None):
    """Fit from selected measured yields and propose whole-tube pool positions.

    ``candidate_X`` has shape (remaining recipes, 5 times, 7 columns). Candidate
    outcome labels, world objects, and truth are intentionally absent. ``seed``
    is the already resolved per-round seed; it is not transformed again here.
    The callback receives the whole prospective prefix in candidate positions.
    """
    config = validate_strategy(settings)
    q = _integer(q, "q", 0, 2160)
    seed = _integer(seed, "seed", 0, 2**31 - 1)
    if allowed_callback is not None and not callable(allowed_callback):
        raise ValueError("allowed_callback must be callable or None")
    if config["model"] == "random":
        candidates = np.asarray(candidate_X, dtype=float)
        if candidates.ndim != 3 or candidates.shape[1:] != (5, 7) or not np.isfinite(candidates).all():
            raise ValueError("candidate_X must be a finite (recipes, 5, 7) matrix")
        start = time.monotonic()
        selected = []
        if q:
            for pos in np.random.default_rng(seed).permutation(len(candidates)).tolist():
                if allowed_callback is None or bool(allowed_callback(selected + [pos])):
                    selected.append(pos)
                if len(selected) == min(q, len(candidates)):
                    break
        acquisition_seconds = time.monotonic() - start
        acquisition = dict(policy="random", implementation="seeded permutation of the complete remaining pool",
                           requested_tubes=q, selected_tubes=len(selected), selected_positions=selected.copy(),
                           candidate_pool_size=len(candidates), candidate_subsampling=False, steps=[],
                           truth_used=False, seed=seed, warnings=[])
        if len(selected) < min(q, len(candidates)):
            acquisition["warnings"].append("No further feasible candidate fits the selected batch; returning a feasible prefix.")
        return selected, dict(fit={"kind": "random", "fitted": False}, acquisition=acquisition,
                             fit_seconds=0., acquisition_seconds=acquisition_seconds, strategy=config)
    from v9opt.models import CurveGP
    start = time.monotonic()
    gp = CurveGP(kind=config["model"], steps=config["fit_steps"], seed=seed).fit(
        train_X, train_y, tube_ids=tube_ids)
    fit_seconds = time.monotonic() - start
    if config["policy"] == "curve_log_softplus":
        from v8opt.acquisition import suggest
        extra = {"tau_pp": config["tau_pp"]}
    else:
        from curve_opt.acquisition import suggest
        extra = {}
    start = time.monotonic()
    selected, acquisition = suggest(
        gp, candidate_X, q, X_baseline=X_baseline, seed=seed,
        mc_samples=config["mc_samples"], policy=config["policy"],
        allowed_callback=allowed_callback, chunk_size=config["chunk_size"], **extra)
    acquisition_seconds = time.monotonic() - start
    return selected, dict(fit=gp.diagnostics, acquisition=acquisition,
                         fit_seconds=fit_seconds, acquisition_seconds=acquisition_seconds, strategy=config)
