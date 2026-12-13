"""Candidate recipes, condition-only initial designs, and physical tube scheduling.

A recipe is a *whole tube*: the five HPLC times are observations of that tube,
not five independently selectable experiments.  Category balancing in this module
is used only by explicitly named ``coverage_*`` INITIALIZATION methods.  It is
not an acquisition rule and must not be reapplied after the initial batch.
"""
from __future__ import annotations

from collections import Counter
from itertools import product
import math
from numbers import Integral

import numpy as np
import pandas as pd

TIMES = np.array([40.0, 60.0, 80.0, 100.0, 120.0])
ELECTRODES = ["Graphite", "Ni", "Sn", "Mg"]
FACTORS = ["electrode", "current_density", "tempol", "acn_fraction", "temperature", "tbaoac"]
NUMERIC = FACTORS[1:]
LEVELS = {
    "electrode": ELECTRODES,
    "current_density": [8, 11, 14, 17, 20],
    "tempol": [10, 20, 30],
    "acn_fraction": [20, 30, 40],
    "temperature": [30, 40, 50, 60],
    "tbaoac": [1.0, 1.5, 2.0],
}
BOUNDS = {k: (float(min(LEVELS[k])), float(max(LEVELS[k]))) for k in NUMERIC}


def make_space() -> pd.DataFrame:
    """Return the deterministic 4×5×3×3×4×3 = 2160-recipe candidate table.

    IDs remain stable while LEVELS and the factor order remain unchanged.  Never
    recover conditions from an ID's digits; retain/export the actual columns.
    """
    rows = list(product(*(LEVELS[k] for k in FACTORS)))
    frame = pd.DataFrame(rows, columns=FACTORS)
    frame.insert(0, "recipe_id", [f"curve_{i:04d}" for i in range(len(frame))])
    return frame


def validate_space(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and return an independent, position-indexed condition table.

    Custom subsets and intermediate numeric values are accepted within the
    stated physical bounds.  This does not certify chemical/device safety.
    Unknown electrodes, duplicate IDs/conditions, NaNs, and out-of-range values
    are rejected.  Extra user columns are preserved but are not GP inputs.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Conditions must be a pandas DataFrame.")
    required = ["recipe_id", *FACTORS]
    missing = [k for k in required if k not in frame.columns]
    if missing:
        raise ValueError(f"Missing condition columns: {missing}")
    if not frame.columns.is_unique:
        raise ValueError("Condition column names must be unique.")
    out = frame.copy(deep=True).reset_index(drop=True)
    if out["recipe_id"].isna().any():
        raise ValueError("recipe_id cannot be missing.")
    out["recipe_id"] = out["recipe_id"].astype(str)
    if out["recipe_id"].str.strip().eq("").any() or out["recipe_id"].duplicated().any():
        raise ValueError("recipe_id must be nonempty and unique.")
    if not out["electrode"].isin(ELECTRODES).all():
        raise ValueError(f"electrode must be one of {ELECTRODES}.")
    for factor, (lo, hi) in BOUNDS.items():
        try:
            values = pd.to_numeric(out[factor], errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{factor} must be numeric.") from exc
        if not np.isfinite(values.to_numpy()).all():
            raise ValueError(f"{factor} must be finite.")
        if ((values < lo) | (values > hi)).any():
            raise ValueError(f"{factor} must lie within [{lo}, {hi}].")
        out[factor] = values
    if out.duplicated(subset=FACTORS).any():
        raise ValueError("Candidate conditions are duplicated; use unique recipes (replicate tubes belong in observations).")
    return out


def encode(frame: pd.DataFrame, times=TIMES) -> np.ndarray:
    """Encode recipes as ``(n_recipes, n_times, 7)`` float64 values.

    Columns 0–4: x'=(x−lower)/(upper−lower), in NUMERIC order.
    Column 5: t'=(t−40)/80.  Column 6: electrode index 0/1/2/3.
    The last column is a categorical lookup key, NOT a continuous descriptor;
    GP kernels must explicitly handle it as a category.  No DFT is generated.
    Actual sampling times within [40,120] may be supplied for training.
    """
    data = validate_space(frame)
    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1 or len(t) == 0 or not np.isfinite(t).all() or ((t < 40) | (t > 120)).any():
        raise ValueError("times must be a nonempty finite 1D array within 40–120 minutes.")
    out = np.empty((len(data), len(t), 7), dtype=np.float64)
    for j, factor in enumerate(NUMERIC):
        lo, hi = BOUNDS[factor]
        out[:, :, j] = ((data[factor].to_numpy() - lo) / (hi - lo))[:, None]
    out[:, :, 5] = (t - 40.0)[None, :] / 80.0
    out[:, :, 6] = data["electrode"].map({e: i for i, e in enumerate(ELECTRODES)}).to_numpy()[:, None]
    return out


def _design_features(frame: pd.DataFrame) -> np.ndarray:
    """Scale-free Euclidean design features; categorical mismatch has d²=1."""
    encoded = encode(frame, [40])[:, 0, :]
    return np.column_stack((encoded[:, :5], np.eye(len(ELECTRODES))[encoded[:, 6].astype(int)] / np.sqrt(2.0)))


def _positive_int(value, name: str, *, zero=False) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < (0 if zero else 1):
        raise ValueError(f"{name} must be an integer {'>= 0' if zero else '> 0'}.")
    return int(value)


def _kmeans_representatives(x: np.ndarray, k: int, rng: np.random.Generator) -> list[int]:
    """Bounded deterministic Lloyd clustering with distinct observed medoids.

    Farthest-point seeds are followed by at most 40 Lloyd steps; each centroid
    maps to its closest unused observed point.  These are ordinary k-means
    representatives, not a model fit or a performance benchmark.
    """
    if k == 0:
        return []
    seeds = [int(rng.integers(len(x)))]
    d2 = ((x - x[seeds[0]]) ** 2).sum(axis=1)
    while len(seeds) < k:
        d2[seeds] = -1
        seeds.append(int(np.argmax(d2)))
        d2 = np.minimum(d2, ((x - x[seeds[-1]]) ** 2).sum(axis=1))
    centers = x[seeds].copy()
    for _ in range(40):
        distances = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(distances, axis=1)
        updated = np.stack([x[labels == j].mean(axis=0) if (labels == j).any() else centers[j] for j in range(k)])
        if np.allclose(updated, centers, rtol=0, atol=1e-10):
            centers = updated
            break
        centers = updated
    selected = []
    for c in centers:
        distances = ((x - c) ** 2).sum(axis=1)
        distances[selected] = np.inf
        selected.append(int(np.argmin(distances)))
    return selected


def initial_indices(frame: pd.DataFrame, n: int, seed=0, method="coverage_maximin") -> list[int]:
    """Choose n unique positional indices without looking at any yields.

    ``free_random`` samples without replacement; ``free_maximin`` starts from
    a seeded random point, then maximizes distance to the nearest selected
    point. ``free_kmeans`` uses cluster representatives over the global pool.
    ``coverage_*`` first ensure every electrode PRESENT in the candidate table
    appears, then keep category counts as even as availability permits.  For
    ``coverage_kmeans``, clustering is separate within each electrode.  These
    alternatives should be distinguished when comparing initialization.
    """
    data = validate_space(frame)
    n = _positive_int(n, "n", zero=True)
    if n > len(data):
        raise ValueError("n exceeds the number of candidate recipes.")
    aliases = {"random": "free_random", "maximin": "free_maximin", "kmeans": "free_kmeans"}
    method = aliases.get(method, method)
    choices = {f"{prefix}_{algorithm}" for prefix in ("free", "coverage") for algorithm in ("random", "maximin", "kmeans")}
    if method not in choices:
        raise ValueError(f"Unknown initialization method: {method}; choose {sorted(choices)}")
    if n == 0:
        return []
    coverage = method.startswith("coverage_")
    algorithm = method.split("_", 1)[1]
    categories = data["electrode"].to_numpy()
    present = [e for e in ELECTRODES if (categories == e).any()]
    if coverage and n < len(present):
        raise ValueError(f"Covering all {len(present)} electrodes requires n >= {len(present)}.")
    rng = np.random.default_rng(seed)
    features = _design_features(data)
    if not coverage and algorithm == "random":
        return [int(i) for i in rng.choice(len(data), n, replace=False)]
    if not coverage and algorithm == "kmeans":
        return _kmeans_representatives(features, n, rng)
    order = [present[i] for i in rng.permutation(len(present))]
    if coverage and algorithm == "kmeans":
        quotas = Counter()
        allocation = []
        available = Counter(categories)
        while len(allocation) < n:
            for category in order:
                if len(allocation) == n:
                    break
                if quotas[category] < available[category]:
                    quotas[category] += 1
                    allocation.append(category)
        representatives = {}
        for category in order:
            pool = np.flatnonzero(categories == category)
            representatives[category] = [int(pool[i]) for i in _kmeans_representatives(features[pool], quotas[category], rng)]
        cursors = Counter()
        result = []
        for category in allocation:
            result.append(representatives[category][cursors[category]])
            cursors[category] += 1
        return result
    selected = []
    counts = Counter()
    unused = np.ones(len(data), dtype=bool)
    nearest = np.full(len(data), np.inf)
    while len(selected) < n:
        eligible = unused.copy()
        if coverage:
            nonempty = [e for e in order if np.any(unused & (categories == e))]
            minimum = min(counts[e] for e in nonempty)
            eligible &= np.isin(categories, [e for e in nonempty if counts[e] == minimum])
        pool = np.flatnonzero(eligible)
        if algorithm == "random" or not selected:
            chosen = int(rng.choice(pool))
        else:
            # Stable positional tie breaking; candidate IDs/conditions remain
            # attached to positions throughout an optimization run.
            chosen = int(pool[np.argmax(nearest[pool])])
        selected.append(chosen)
        unused[chosen] = False
        counts[categories[chosen]] += 1
        nearest = np.minimum(nearest, ((features - features[chosen]) ** 2).sum(axis=1))
    return selected


def planned_week1_indices(frame: pd.DataFrame) -> list[int]:
    """Return the planned 12 tubes: J=11/14/17 crossed with four electrodes.

    Other factors: TEMPOL20 mol%, ACN30 vol%, 50°C, TBAOAc1equiv.  Raise if
    any planned point is missing; do not silently substitute another recipe.
    """
    data = validate_space(frame)
    result = []
    for current in [11.0, 14.0, 17.0]:
        for electrode in ELECTRODES:
            mask = data["electrode"].eq(electrode).to_numpy()
            for key, value in {"current_density": current, "tempol": 20, "acn_fraction": 30, "temperature": 50, "tbaoac": 1}.items():
                mask &= np.isclose(data[key].to_numpy(), value, rtol=0, atol=1e-12)
            matches = np.flatnonzero(mask)
            if len(matches) != 1:
                raise ValueError(f"Planned week-one recipe is missing or ambiguous: {electrode}, J={current}.")
            result.append(int(matches[0]))
    return result


def _device_settings(settings):
    settings = {} if settings is None else settings
    devices = _positive_int(settings.get("devices", 3), "devices")
    slots = _positive_int(settings.get("slots_per_device", 5), "slots_per_device")
    inventory = settings.get("inventory", {e: 3 for e in ELECTRODES})
    if not isinstance(inventory, dict) or set(inventory) - set(ELECTRODES):
        raise ValueError("inventory must map recognized electrode names to available counts.")
    counts = {e: _positive_int(inventory.get(e, 0), f"inventory[{e}]", zero=True) for e in ELECTRODES}
    return devices, slots, counts


def maximum_tubes(settings) -> int:
    """Upper bound on concurrent tube count; grouping may lower feasibility.

    In device mode: min(devices×slots, sum of cathode inventory).  In free-pool
    mode: configured batch_size (default devices×slots), without hardware
    restrictions.  This is capacity, not a guarantee that an arbitrary batch
    with that size can share the devices' settings.
    """
    settings = {} if settings is None else settings
    devices, slots, inventory = _device_settings(settings)
    if not settings.get("device_mode", True):
        return _positive_int(settings.get("batch_size", devices * slots), "batch_size")
    return min(devices * slots, sum(inventory.values()))


def feasible_schedule(frame: pd.DataFrame, settings) -> pd.DataFrame:
    """Exactly test and assign a proposed batch to shared-setting devices.

    A device holds at most ``slots_per_device`` tubes and shares J, and shares
    temperature when ``share_temperature=True``.  Equal J means equal current
    ONLY if effective immersed areas have been confirmed equal.  Without that
    confirmation this simplified device model refuses to schedule; it does
    not pretend J is the instrument's current.  Cathode inventory is counted
    across the simultaneous batch.  A group of g tubes needs ceil(g/slots)
    devices; summing over distinct settings gives the exact feasibility test.

    In free-pool mode no device/inventory constraints apply: device=0 marks
    unassigned hardware.  Input row order and all condition columns survive.
    """
    data = validate_space(frame)
    settings = {} if settings is None else settings
    devices, slots, inventory = _device_settings(settings)
    if not settings.get("device_mode", True):
        data["device"] = 0
        data["slot"] = np.arange(1, len(data) + 1, dtype=int)
        return data
    if not settings.get("equal_area_confirmed", False):
        raise ValueError("Shared-current scheduling requires explicit equal_area_confirmed=True; otherwise equal current density does not ensure equal current.")
    counts = Counter(data["electrode"])
    shortages = {e: (counts[e], inventory[e]) for e in ELECTRODES if counts[e] > inventory[e]}
    if shortages:
        raise ValueError(f"Electrode inventory exceeded (requested, available): {shortages}")
    keys = ["current_density"]
    if settings.get("share_temperature", True):
        keys.append("temperature")
    groups = {}
    for index, row in data.iterrows():
        key = tuple(float(row[k]) for k in keys)
        groups.setdefault(key, []).append(index)
    required_devices = sum(math.ceil(len(indices) / slots) for indices in groups.values())
    if required_devices > devices:
        raise ValueError(f"Batch needs {required_devices} shared-setting devices; only {devices} available (groups={len(groups)}).")
    assigned_device = np.empty(len(data), dtype=int)
    assigned_slot = np.empty(len(data), dtype=int)
    next_device = 1
    for indices in groups.values():
        for offset, index in enumerate(indices):
            assigned_device[index] = next_device + offset // slots
            assigned_slot[index] = offset % slots + 1
        next_device += math.ceil(len(indices) / slots)
    data["device"] = assigned_device
    data["slot"] = assigned_slot
    return data
