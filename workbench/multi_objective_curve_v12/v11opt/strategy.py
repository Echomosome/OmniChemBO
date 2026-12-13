"""V11 one-fit dispatch, preserving historical model/acquisition operations.

The only dispatch duplication exists to retain the fitted object for forecasts;
calling historical propose_batch then fitting again would violate that contract.
No candidate labels or evaluator truth are accepted here.
"""
from __future__ import annotations

from copy import deepcopy
import time
import numpy as np

from v10opt.strategy import MODELS, POLICIES, catalog as historical_catalog, validate_strategy as historical_validate
from v9opt.strategy import _integer
from .models import CurveGP, validate_fit, fit_diagnostics
from .forecast import predict_selected

DEFAULTS = dict(model="ordinary", policy="curve_nehvi", fit_steps=240,
                mc_samples=128, tau_pp=.5, chunk_size=32, fit_method="adam", polish_evals=0)


def _preset(identifier, name, model="ordinary", steps=240, method="adam", mc=128):
    return dict(id=identifier, name=name, model=model, policy="curve_nehvi", fit_steps=steps,
                mc_samples=mc, tau_pp=.5, chunk_size=32, fit_method=method,
                polish_evals=120 if method == "adam_lbfgs" else 0)


RESEARCH_PRESETS = (
    _preset("ordinary_legacy240", "Ordinary · Adam240 基线"),
    _preset("ordinary_adam360", "Ordinary · Adam360 计算量对照", steps=360),
    _preset("ordinary_hybrid240_120", "Ordinary · Adam240 + L-BFGS≤120", method="adam_lbfgs"),
    _preset("tube_noise240", "Tube Noise · Adam240", model="tube_noise"),
    _preset("tube_noise_adam360", "Tube Noise · Adam360 计算量对照", model="tube_noise", steps=360),
    _preset("tube_noise_hybrid240_120", "Tube Noise · Adam240 + L-BFGS≤120", model="tube_noise", method="adam_lbfgs"),
    _preset("ordinary_mc512_240", "Ordinary · Adam240 · MC512 对照", mc=512),
)


def catalog():
    current = {s["id"]: s for s in RESEARCH_PRESETS}
    inherited = [dict(s, fit_method="adam", polish_evals=0) for s in historical_catalog() if s["id"] not in current]
    return deepcopy(list(RESEARCH_PRESETS) + inherited)


def validate_strategy(settings):
    if not isinstance(settings, dict):
        raise ValueError("settings must be an object")
    merged = {k: settings.get(k, value) for k, value in DEFAULTS.items()}
    resolved = historical_validate(merged)
    validate_fit(resolved["model"], merged["fit_method"], merged["polish_evals"])
    if merged["fit_method"] == "adam_lbfgs" and resolved["policy"] != "curve_nehvi":
        raise ValueError("V11 refinement is restricted to curve_nehvi to isolate fitting changes.")
    resolved.update(fit_method=merged["fit_method"], polish_evals=int(merged["polish_evals"]))
    return resolved


def propose_batch(train_X, train_y, tube_ids, candidate_X, X_baseline, q,
                  settings, seed, allowed_callback=None):
    config = validate_strategy(settings)
    q = _integer(q, "q", 0, 2160)
    seed = _integer(seed, "seed", 0, 2**31-1)
    if allowed_callback is not None and not callable(allowed_callback):
        raise ValueError("allowed_callback must be callable or None")
    if config["model"] == "random":
        from v10opt.strategy import propose_batch as old_propose
        selected, diagnostics = old_propose(train_X, train_y, tube_ids, candidate_X,
            X_baseline, q, config, seed, allowed_callback=allowed_callback)
        diagnostics.update(strategy=config, selected_forecast=None, forecast_seconds=0.0)
        return selected, diagnostics
    start = time.monotonic()
    gp = CurveGP(kind=config["model"], steps=config["fit_steps"], seed=seed,
                 fit_method=config["fit_method"], polish_evals=config["polish_evals"]).fit(
                     train_X, train_y, tube_ids=tube_ids)
    fit_seconds = time.monotonic()-start
    extra = {}
    if config["model"] == "tube_noise" or config["policy"] == "curve_rb":
        from v10opt.acquisition import suggest
    elif config["policy"] == "curve_log_softplus":
        from v8opt.acquisition import suggest
        extra = {"tau_pp": config["tau_pp"]}
    else:
        from curve_opt.acquisition import suggest
    start = time.monotonic()
    selected, acquisition = suggest(gp, candidate_X, q, X_baseline=X_baseline, seed=seed,
        mc_samples=config["mc_samples"], policy=config["policy"], allowed_callback=allowed_callback,
        chunk_size=config["chunk_size"], **extra)
    acquisition_seconds = time.monotonic()-start
    start = time.monotonic()
    selected_X = np.asarray(candidate_X, dtype=float)[selected]
    forecast = predict_selected(gp, selected_X, selected_positions=selected)
    return selected, dict(fit=fit_diagnostics(gp, config), acquisition=acquisition,
        fit_seconds=fit_seconds, acquisition_seconds=acquisition_seconds,
        forecast_seconds=time.monotonic()-start, strategy=config, selected_forecast=forecast)
