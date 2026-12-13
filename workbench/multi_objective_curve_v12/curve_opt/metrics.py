"""Transparent yield/time evaluation, separate from optimizer inputs.

The fixed objective is maximize (yield_percent/100, (130-time_min)/100)
against reference (0,0).  Time is therefore a benefit axis, not an acquisition
cost divisor.  Only evaluator functions receive the full truth table.
"""
from __future__ import annotations

import numpy as np

from .space import TIMES


def _curves(values, name="curves") -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return np.empty((0, len(TIMES)), dtype=float)
    if array.ndim != 2 or array.shape[1] != len(TIMES) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite (n_tubes, 5) array.")
    return array


def pareto_points(yields, times) -> np.ndarray:
    """Return nondominated [time,yield] rows, sorted by increasing time.

    A point is dominated if another is no later and no lower-yielding, with
    at least one strict inequality.  At each time only the highest yield can
    survive.  Tied-yield later points are removed; exact duplicates collapse.
    Raw yields (including negative values) are retained here; only HV truncates
    negative yield to the zero-reference boundary.
    """
    y = np.asarray(yields, dtype=float).reshape(-1)
    t = np.asarray(times, dtype=float).reshape(-1)
    if y.size != t.size or not np.isfinite(y).all() or not np.isfinite(t).all():
        raise ValueError("yields and times must have equal length and finite values.")
    if not len(y):
        return np.empty((0, 2), dtype=float)
    ordered = np.lexsort((-y, t))
    result = []
    best = -np.inf
    for index in ordered:
        if y[index] > best:
            result.append((float(t[index]), float(y[index])))
            best = y[index]
    return np.asarray(result, dtype=float).reshape(-1, 2)


def hypervolume(curves) -> float:
    """Exact dominated area for whole curves measured on the five-time grid.

    Let b_j=max(0, yields of all observed points at time<=t_j)/100.
    Then HV=.2*b_40+.2*b_60+.2*b_80+.2*b_100+.1*b_120.
    This is the union of objective-space rectangles, not an average of the
    five yields.  Upper yields are deliberately not clipped: posterior MC
    samples may exceed100 even when accepted measured yields are0..100.
    """
    array = _curves(curves)
    if len(array) == 0:
        return 0.0
    best_at_times = np.maximum(array.max(axis=0), 0.0) / 100.0
    best_up_to_times = np.maximum.accumulate(best_at_times)
    return float(np.dot(best_up_to_times, [0.2, 0.2, 0.2, 0.2, 0.1]))


def curve_metrics(observed_curves, truth_curves=None) -> dict:
    """JSON-safe evaluator summaries; no truth is consumed by a proposal.

    Goal curves are best yields at EACH time over the complete measured pool;
    they need not all belong to a single recipe.  Regret is goal HV minus
    observed HV, normalized by goal HV when positive.  Negative regret is not
    silently clipped: it identifies data mismatch/noisy observations exceeding
    the reference.  With no observations, best_yield/gap are undefined (None).
    """
    observed = _curves(observed_curves, "observed_curves")
    hv = hypervolume(observed)
    result = {
        "n_tubes": int(len(observed)),
        "hypervolume": hv,
        "hv": hv,
        "best_yield": float(observed.max()) if len(observed) else None,
        "best_by_time": [float(v) for v in observed.max(axis=0)] if len(observed) else [None] * len(TIMES),
    }
    if truth_curves is not None:
        truth = _curves(truth_curves, "truth_curves")
        if len(truth) == 0:
            raise ValueError("truth_curves must contain at least one complete curve.")
        goal_hv = hypervolume(truth)
        regret = float(goal_hv - hv)
        if abs(regret) < 1e-14:
            regret = 0.0
        normalized = regret / goal_hv if goal_hv > 0 else None
        result.update({
            "goal_hypervolume": goal_hv,
            "goal_best_yield": float(truth.max()),
            "goal_by_time": [float(v) for v in truth.max(axis=0)],
            "hypervolume_regret": regret,
            "normalized_hv_regret": normalized,
            "hvr": normalized,
            "yield_gap": float(truth.max() - observed.max()) if len(observed) else None,
        })
        # Absolute percentage-point thresholds agreed for the benchmark. These
        # use the best yield anywhere in this reference table, not a model's
        # predicted optimum and not the chemical system's unknown true limit.
        result["goal_tolerances_pp"] = {}
        for tolerance in (1, 2, 5):
            target = float(truth.max()) - tolerance
            hits = np.any(observed >= target, axis=0) if len(observed) else np.zeros(5, dtype=bool)
            result["goal_tolerances_pp"][str(tolerance)] = {
                "target_yield": target,
                "reached": bool(hits.any()),
                "earliest_time_min": float(TIMES[np.flatnonzero(hits)[0]]) if hits.any() else None,
            }
    return result
