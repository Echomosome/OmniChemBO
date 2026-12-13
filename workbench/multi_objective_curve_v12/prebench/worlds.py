"""Frozen analytic *synthetic* curve worlds, independent of all GP kernels.

No quantity here is inferred from electrochemistry measurements. A row is one
physical recipe and all five columns are the corresponding tube's observations.
Observation noise is keyed by world/seed/recipe, never by row or selection order.
"""
from __future__ import annotations

import hashlib
from numbers import Integral

import numpy as np
import pandas as pd

from curve_opt.space import BOUNDS, ELECTRODES, NUMERIC, TIMES, make_space, validate_space

FAMILIES = ["fast_plateau", "slow_high_yield", "transient_degradation", "induction_regime"]
SCHEMA = "synthetic-curve-world-v1"
NOISE = {"moderate": {"tube_sd_pp": 0.6, "point_sd_pp": 0.8},
         "none": {"tube_sd_pp": 0.0, "point_sd_pp": 0.0}}


def _seed(seed, name):
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")
    return int(seed)


def _rng(*parts):
    # JSON-independent stable byte encoding. No Python hash(), whose result is
    # randomized between processes. All parts used here contain no NUL bytes.
    message = "\0".join(map(str, parts)).encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(message).digest()[:16], "little")
    return np.random.default_rng(seed)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _parameters(family, world_seed):
    rng = _rng(SCHEMA, "parameters", family, world_seed)
    # Identical distributions for all labels: a label is not assigned a rank,
    # ordered physical property, or privileged kinetic behavior.
    effects = {}
    for name in ELECTRODES:
        effects[name] = {
            "quality_bias": float(rng.normal(0, 0.6)),
            "speed_bias": float(rng.normal(0, 0.45)),
            "quality_linear": rng.normal(0, 0.6, 5).tolist(),
            "speed_linear": rng.normal(0, 0.55, 5).tolist(),
            "center_shift": rng.normal(0, 0.13, (3, 5)).tolist(),
        }
    return {
        "generator_version": "analytic-v1-frozen-20261004",
        "family": family,
        "quality_centers": rng.uniform(0.1, 0.9, (3, 5)).tolist(),
        "quality_widths": rng.uniform(0.2, 0.45, (3, 5)).tolist(),
        "peak_weights": rng.uniform(1.8, 3.4, 3).tolist(),
        "quality_linear": rng.normal(0, 0.7, 5).tolist(),
        "speed_linear": rng.normal(0, 1.0, 5).tolist(),
        "phase": rng.uniform(-np.pi, np.pi, 3).tolist(),
        "electrode_effects": effects,
        "noise": NOISE,
        "fixed_coefficients": {
            "quality_intercept": -1.0,
            "quality_periodic_amplitude": 0.45,
            "quality_pair_amplitude": 1.5,
            "speed_periodic_amplitude": 0.65,
            "fast_amplitude": [12, 84], "fast_rate": [0.035, 0.085],
            "slow_amplitude": [20, 78], "slow_rate": [0.004, 0.031],
            "degradation_amplitude": [18, 80], "degradation_rate": [0.001, 0.023],
            "induction_amplitude": [15, 82], "induction_lag": [8, 72],
        },
    }


def _evaluate(frame, parameters, times=TIMES):
    """Analytic evaluator; exposed privately for formula and symmetry tests."""
    data = validate_space(frame)
    family = parameters["family"]
    if family not in FAMILIES:
        raise ValueError(f"Unknown family: {family}")
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or not np.isfinite(t).all() or (t < 0).any():
        raise ValueError("Synthetic evaluation times must be finite and nonnegative.")
    x = np.column_stack([(data[key].to_numpy() - BOUNDS[key][0]) /
                         (BOUNDS[key][1] - BOUNDS[key][0]) for key in NUMERIC])
    z = x - 0.5
    e = [parameters["electrode_effects"][name] for name in data.electrode]
    centers = np.asarray(parameters["quality_centers"])[None] + np.asarray([v["center_shift"] for v in e])
    widths = np.asarray(parameters["quality_widths"])
    bumps = np.exp(-0.5 * (((x[:, None, :] - centers) / widths) ** 2).sum(axis=-1))
    phase = np.asarray(parameters["phase"])
    qraw = (-1.0 + (bumps * np.asarray(parameters["peak_weights"])).sum(axis=1)
            + z @ np.asarray(parameters["quality_linear"])
            + np.asarray([v["quality_bias"] for v in e])
            + (z * np.asarray([v["quality_linear"] for v in e])).sum(axis=1)
            + 0.45 * np.sin(2 * np.pi * (x[:, 0] + 0.7 * x[:, 2]) + phase[0])
            + 1.5 * z[:, 1] * z[:, 4])
    sraw = (z @ np.asarray(parameters["speed_linear"])
            + np.asarray([v["speed_bias"] for v in e])
            + (z * np.asarray([v["speed_linear"] for v in e])).sum(axis=1)
            + 0.65 * np.sin(2 * np.pi * (x[:, 3] - x[:, 1]) + phase[1]))
    quality, speed = _sigmoid(qraw), _sigmoid(sraw)
    if family == "fast_plateau":
        amplitude = 12 + 84 * quality
        rate = 0.035 + 0.085 * speed
        y = amplitude[:, None] * (-np.expm1(-rate[:, None] * t))
    elif family == "slow_high_yield":
        amplitude = 20 + 78 * quality
        # Partial yield/speed conflict; neither dominates every condition.
        rate = 0.004 + 0.031 * _sigmoid(sraw - 1.5 * qraw)
        y = amplitude[:, None] * (-np.expm1(-rate[:, None] * t))
    elif family == "transient_degradation":
        amplitude = 18 + 80 * quality
        formation = 0.015 + 0.055 * speed
        onset = 25 + 45 * _sigmoid(1.1 * z[:, 4] - 1.8 * z[:, 0] + phase[2])
        loss = 0.001 + 0.023 * _sigmoid(2 * z[:, 0] + 1.5 * z[:, 3] + 0.6 * sraw)
        y = amplitude[:, None] * (-np.expm1(-formation[:, None] * t))
        y *= np.exp(-loss[:, None] * np.maximum(t - onset[:, None], 0))
    else:
        amplitude = 15 + 82 * quality
        # Smooth but strong regime change, avoiding a one-size constant time
        # scale or the separable covariance of a GP-generated test function.
        switch = _sigmoid(8 * (x[:, 2] + 0.55 * x[:, 4] - 0.75) + 0.6 * qraw)
        lag = 8 + 72 * switch
        rate = 0.020 + 0.075 * speed
        elapsed = np.maximum(t - lag[:, None], 0)
        y = amplitude[:, None] * (-np.expm1(-rate[:, None] * elapsed))
    return y


def make_world(family, world_seed, frame=None):
    """Return JSON-serializable full latent world; never writes files or trains.

    Default space contains 2160 recipes. A validated subset/reordered frame can
    be supplied for correctness checks; parameters never depend on its rows.
    """
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}.")
    world_seed = _seed(world_seed, "world_seed")
    data = validate_space(make_space() if frame is None else frame)
    parameters = _parameters(family, world_seed)
    truth = _evaluate(data, parameters)
    if not np.isfinite(truth).all() or np.any((truth < 0) | (truth > 100)):
        raise ArithmeticError("Synthetic formula violated its bounded-yield contract.")
    return {
        "schema": SCHEMA,
        "world_id": f"{family}_w{world_seed}",
        "family": family, "world_seed": world_seed,
        "conditions": data.to_dict(orient="records"),
        "times": TIMES.tolist(), "truth": truth.tolist(),
        "parameters": parameters,
        "provenance": {
            "kind": "synthetic_analytic_phenomenological",
            "measured_chemistry": False,
            "label": "合成解析时间曲线；非实测、非 Nature 数据、非化学预测。",
            "calibration": "Uncalibrated analytic stress test, independent of GP kernel draws.",
            "normalization": "No rescaling of the best yield to 100%; natural formula bounds.",
            "noise_assumption": "Before clipping: tube SD 0.6 pp, point SD 0.8 pp; marginal SD 1 pp, within-tube correlation 0.36.",
        },
    }


def noise_table(world, observation_seed, mode="moderate"):
    """Return the complete OBSERVED yield table (not the noise residual).

    Recipe/time observations are pre-drawn and shared across competing models.
    Noise is a transparent assumed stress level, not an HPLC error estimate.
    """
    observation_seed = _seed(observation_seed, "observation_seed")
    if mode not in NOISE:
        raise ValueError(f"mode must be one of {list(NOISE)}.")
    truth = np.asarray(world["truth"], dtype=float)
    times = np.asarray(world["times"], dtype=float)
    conditions = world["conditions"]
    if truth.shape != (len(conditions), len(times)) or not np.isfinite(truth).all():
        raise ValueError("World truth does not match its recipe/time table.")
    ids = [str(row["recipe_id"]) for row in conditions]
    if len(set(ids)) != len(ids):
        raise ValueError("World recipe IDs must be unique.")
    if mode == "none":
        return truth.copy()
    sd = NOISE[mode]
    observed = np.empty_like(truth)
    for row, rid in enumerate(ids):
        tube = _rng(SCHEMA, "tube_noise", world["world_id"], observation_seed, rid).normal(0, sd["tube_sd_pp"])
        for col, time in enumerate(times):
            point = _rng(SCHEMA, "point_noise", world["world_id"], observation_seed, rid, f"{time:.12g}").normal(0, sd["point_sd_pp"])
            observed[row, col] = truth[row, col] + tube + point
    return np.clip(observed, 0, 100)
