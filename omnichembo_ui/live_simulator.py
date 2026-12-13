"""Fast pure-NumPy/SciPy live Bayesian optimization & noise-remediation simulator.

Reuses the exact surrogate kernels, Kriging Believer batching, direct MLP
embeddings, cross-substrate pretrained mean priors, and remediation rules studied
in OmniChemBO benchmarks (01-09), running interactively on any of the 28 public
EDBO reaction optimization tasks without requiring BoTorch.
"""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from omnichembo_ui.data_loaders import load_edbo_catalog, load_edbo_task

SCALE = 25.0
OBS_SD = 4.0
LENGTH = 0.5

SURROGATE_OPTIONS = {
    "ordinary_gp": "Ordinary Matérn 5/2 GP",
    "role_mix_gp": "Role-Mix Component GP",
    "mlp_prior_half": "GP + 0.5× Cross-Substrate MLP Prior",
    "mlp_prior_adaptive": "GP + Adaptive α̂ Cross-Substrate MLP Prior",
    "mlp_prior_full": "GP + 1.0× Cross-Substrate MLP Prior",
    "ridge_prior": "GP + 0.5× Cross-Substrate Ridge Prior",
    "random_feature_mlp": "Direct MLP (Fixed Hidden)",
    "trained_hidden_mlp": "Direct MLP (Refit Hidden)",
    "random": "Random Baseline",
}

ACQUISITION_OPTIONS = {
    "ei": "EI + Kriging Believer",
    "posterior_ei": "Post-Mean-Incumbent EI + KB",
    "ucb": "UCB (β=2.0) + Kriging Believer",
    "mean": "Pure Posterior Mean",
    "variance": "Pure Posterior Variance",
    "random": "Uniform Random",
}

NOISE_MODES = {
    "clean": "Clean (σ = 0 pp)",
    "single_pulse": "Single-Round Gaussian Pulse",
    "persistent": "Persistent Gaussian Noise (Rounds ≥ 2)",
    "batch_bias": "Systematic Single-Round Batch Shift",
    "single_outlier": "Single Corrupted Tube Outlier",
}

REMEDIATION_OPTIONS = {
    "keep": "Retain flagged batch (keep)",
    "keep_once": "Use once, then exclude (keep_once)",
    "defer": "Defer 1 round, then re-include (defer)",
    "exclude": "Exclude immediately (exclude)",
    "downweight": "Downweight flagged variance (σ_flag=25)",
}


def _hashed_seed(label: str) -> int:
    return int(hashlib.sha256(label.encode("utf-8")).hexdigest()[:8], 16)


def _matern52(distance: np.ndarray) -> np.ndarray:
    r = np.sqrt(5.0) * distance / LENGTH
    return (1.0 + r + (r * r) / 3.0) * np.exp(-r)


@lru_cache(maxsize=32)
def compute_gp_kernels(task_name: str) -> dict[str, np.ndarray]:
    """Compute and cache Ordinary and Role-Mix Matérn 5/2 covariance matrices."""
    task = load_edbo_task(task_name)
    dft = task["dft"]
    groups = task["groups"]
    ordinary = _matern52(cdist(dft, dft) / np.sqrt(max(dft.shape[1], 1)))
    if not groups:
        role_mix = ordinary.copy()
    else:
        additive = np.zeros_like(ordinary)
        interaction = np.ones_like(ordinary)
        for group in groups:
            sub = dft[:, group]
            part = _matern52(cdist(sub, sub) / np.sqrt(max(sub.shape[1], 1)))
            additive += part
            interaction *= part
        role_mix = 0.5 * (additive / len(groups)) + 0.5 * interaction
    return {
        "ordinary_gp": (SCALE**2) * ordinary,
        "role_mix_gp": (SCALE**2) * role_mix,
    }


@lru_cache(maxsize=64)
def compute_cross_substrate_prior(task_name: str, kind: str = "mlp") -> tuple[np.ndarray, str]:
    """Train a leave-one-task-out cross-substrate prior within the same EDBO family."""
    catalog = load_edbo_catalog()
    target_meta = next((item for item in catalog if item["task"] == task_name), None)
    target = load_edbo_task(task_name)
    n = len(target["truth"])
    if target_meta is None:
        return np.zeros(n, dtype=float), "Metadata unavailable; fell back to constant prior."

    siblings = [
        item for item in catalog
        if item["family"] == target["family"] and item["task"] != task_name
    ]
    if not siblings:
        return (
            np.zeros(n, dtype=float),
            f"Single-task family ({target['family']}); no sibling substrates for transfer prior (used constant 0).",
        )

    common_cols = set(target_meta.get("feature_names", []))
    for src in siblings:
        common_cols &= set(src.get("feature_names", []))
    cols = [c for c in target_meta.get("feature_names", []) if c in common_cols]
    if not cols:
        return np.zeros(n, dtype=float), "No shared descriptors across sibling tasks; used constant 0."

    def aligned(meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        data = load_edbo_task(meta["task"])
        lookup = {name: i for i, name in enumerate(meta["feature_names"])}
        idx = [lookup[c] for c in cols]
        return data["dft"][:, idx], data["truth"]

    x_list, y_list = [], []
    for src in siblings:
        sx, sy = aligned(src)
        x_list.append(sx)
        y_list.append(sy)
    x_train = np.concatenate(x_list, axis=0)
    y_train = np.concatenate(y_list, axis=0)
    x_target, _ = aligned(target_meta)

    scaler = StandardScaler().fit(x_train)
    x_train_s = scaler.transform(x_train)
    x_target_s = scaler.transform(x_target)
    center = float(y_train.mean())
    scale = float(max(y_train.std(), 1.0))
    y_norm = (y_train - center) / scale

    if kind == "ridge":
        pred = Ridge(alpha=30.0).fit(x_train_s, y_norm).predict(x_target_s) * scale + center
        note = f"Leave-one-task-out Ridge prior trained on {len(siblings)} sibling {target['family']} tasks ({len(x_train)} reactions)."
        return np.asarray(pred, dtype=float), note

    preds = []
    for mseed in (23, 101):
        model = MLPRegressor(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            alpha=0.03,
            batch_size=128,
            learning_rate_init=0.002,
            max_iter=160,
            tol=1e-4,
            n_iter_no_change=14,
            random_state=mseed,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(x_train_s, y_norm)
        preds.append(model.predict(x_target_s))
    pred = np.mean(preds, axis=0) * scale + center
    note = f"Leave-one-task-out MLP ensemble prior trained on {len(siblings)} sibling {target['family']} tasks ({len(x_train)} reactions)."
    return np.asarray(pred, dtype=float), note


def select_initial_batch(
    task_name: str,
    ids: np.ndarray,
    init_features: np.ndarray,
    mode: str,
    batch_size: int,
    seed: int,
) -> np.ndarray:
    """Deterministic initial batch matching OmniChemBO's frozen protocol."""
    actual_seed = _hashed_seed(f"init/{task_name}/{seed}")
    n = len(ids)
    q = min(batch_size, n)
    if mode == "random":
        return np.random.default_rng(actual_seed).permutation(n)[:q].astype(int)
    clusters = KMeans(
        n_clusters=q,
        init="k-means++",
        n_init=10,
        max_iter=200,
        algorithm="lloyd",
        random_state=actual_seed,
    ).fit(init_features)
    selected = []
    for cluster, center in enumerate(clusters.cluster_centers_):
        members = np.flatnonzero(clusters.labels_ == cluster)
        best = min(members, key=lambda i: (float(np.sum((init_features[i] - center) ** 2)), str(ids[i])))
        selected.append(int(best))
    return np.asarray(sorted(selected, key=lambda i: str(ids[i])), dtype=int)


def _mlp_embedding(
    x: np.ndarray,
    weights: tuple[np.ndarray, np.ndarray],
    idx: np.ndarray | None = None,
    labels: np.ndarray | None = None,
) -> np.ndarray:
    """Fixed random-feature MLP or 32-step Adam refit hidden MLP (from Benchmark 07)."""
    first, second = weights
    if idx is not None and labels is not None and len(idx) > 0:
        train = x[idx]
        center = float(labels.mean())
        targets = (labels - center) / SCALE
        params = [first.copy(), second.copy(), np.zeros(48, dtype=float)]
        momentum = [np.zeros_like(p) for p in params]
        square = [np.zeros_like(p) for p in params]
        a, b, head = params
        for step in range(1, 33):
            hidden = np.tanh(train @ a)
            h = np.tanh(hidden @ b)
            error = (h @ head - targets) / len(train)
            layer2 = error[:, None] * head[None, :] * (1.0 - h * h)
            layer1 = (layer2 @ b.T) * (1.0 - hidden * hidden)
            grads = [
                train.T @ layer1 + 0.002 * (a - first),
                hidden.T @ layer2 + 0.002 * (b - second),
                h.T @ error + 0.02 * head,
            ]
            for j, g in enumerate(grads):
                momentum[j] = 0.9 * momentum[j] + 0.1 * g
                square[j] = 0.999 * square[j] + 0.001 * g * g
                params[j] -= 0.012 * (momentum[j] / (1.0 - 0.9**step)) / (
                    np.sqrt(square[j] / (1.0 - 0.999**step)) + 1e-8
                )
        first, second, _ = params
    vectors = np.tanh(np.tanh(x @ first) @ second)
    norms = np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    return SCALE * vectors / norms


def _expected_improvement(mean: np.ndarray, sd: np.ndarray, incumbent: float) -> np.ndarray:
    sd = np.maximum(sd, 1e-8)
    adv = mean - incumbent
    z = adv / sd
    return adv * ndtr(z) + sd * np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)


def _gp_posterior(
    kernel: np.ndarray,
    points: np.ndarray,
    labels: np.ndarray,
    prior_mean: np.ndarray,
    flagged_mask: np.ndarray | None = None,
    downweight_sd: float = 25.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train = kernel[np.ix_(points, points)].copy()
    train[np.diag_indices_from(train)] += OBS_SD**2
    if flagged_mask is not None and np.any(flagged_mask):
        idx = np.flatnonzero(flagged_mask)
        train[idx, idx] += downweight_sd**2
    chol = cholesky(train, lower=True, check_finite=False)
    proj = solve_triangular(chol, kernel[points, :], lower=True, check_finite=False)
    residual = labels - prior_mean[points]
    alpha = solve_triangular(chol, residual, lower=True, check_finite=False)
    mean = prior_mean + proj.T @ alpha
    variance = np.maximum(np.diag(kernel) - np.einsum("ij,ij->j", proj, proj), 0.0)
    return mean, variance, proj


def _fit_adaptive_alpha(
    kernel: np.ndarray,
    points: np.ndarray,
    labels: np.ndarray,
    raw_prior: np.ndarray,
) -> float:
    """Empirical-Bayes GLS shrinkage weight alpha in [0, 1] on first batch."""
    if len(points) < 2 or float(np.std(raw_prior[points])) < 1e-6:
        return 0.0
    train = kernel[np.ix_(points, points)].copy()
    train[np.diag_indices_from(train)] += OBS_SD**2
    chol = cholesky(train, lower=True, check_finite=False)
    p = raw_prior[points] - float(raw_prior[points].mean())
    r = labels - float(labels.mean())
    kp = solve_triangular(chol, p, lower=True, check_finite=False)
    kr = solve_triangular(chol, r, lower=True, check_finite=False)
    denom = float(np.dot(kp, kp))
    if denom <= 1e-8:
        return 0.0
    return float(np.clip(np.dot(kp, kr) / denom, 0.0, 1.0))


def _select_batch_kb(
    kernel: np.ndarray,
    mean: np.ndarray,
    variance: np.ndarray,
    proj: np.ndarray,
    incumbent: float,
    blocked: np.ndarray,
    tie_order: np.ndarray,
    acquisition: str,
    batch_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    available = np.flatnonzero(~blocked)
    q = min(batch_size, len(available))
    if q == 0:
        return np.array([], dtype=int)
    if acquisition == "random":
        return rng.choice(available, size=q, replace=False).astype(int)

    var = variance.copy()
    mask = blocked.copy()
    picks: list[int] = []
    updates: list[np.ndarray] = []

    for step in range(q):
        sd = np.sqrt(np.maximum(var, 0.0))
        if acquisition in ("ei", "posterior_ei"):
            scores = _expected_improvement(mean, sd, incumbent)
        elif acquisition == "ucb":
            scores = mean + 2.0 * sd
        elif acquisition == "mean":
            scores = mean.copy()
        elif acquisition == "variance":
            scores = var.copy()
        else:
            scores = _expected_improvement(mean, sd, incumbent)

        scores = np.where(mask, -np.inf, scores)
        chosen = int(tie_order[int(np.argmax(scores[tie_order]))])
        mask[chosen] = True
        picks.append(chosen)
        if step + 1 == q:
            break
        update = kernel[chosen, :] - proj[:, chosen] @ proj
        for prev in updates:
            update -= prev[chosen] * prev
        update /= np.sqrt(max(float(var[chosen]), 0.0) + OBS_SD**2)
        updates.append(update)
        var = np.maximum(var - update * update, 0.0)
    return np.asarray(picks, dtype=int)


@dataclass
class SimulationConfig:
    task_name: str
    surrogate: str = "ordinary_gp"
    acquisition: str = "ei"
    initialization: str = "kmeans"
    batch_size: int = 10
    rounds: int = 7
    seed: int = 6200
    noise_mode: str = "clean"
    noise_sigma: float = 20.0
    noise_round: int = 2
    remediation: str = "keep"
    label: str = ""


@dataclass
class SimulationResult:
    config: SimulationConfig
    history: pd.DataFrame
    final_mean: np.ndarray
    final_sd: np.ndarray
    visited_indices: np.ndarray
    observed_yields: np.ndarray
    true_yields: np.ndarray
    alpha_used: float | None = None
    notes: list[str] = field(default_factory=list)


def run_live_simulation(cfg: SimulationConfig) -> SimulationResult:
    """Execute one full multi-round closed-loop simulation on an EDBO task."""
    task = load_edbo_task(cfg.task_name)
    ids = task["ids"]
    truth = task["truth"]
    dft = task["dft"]
    init_feat = task["initialization"]
    n_total = len(truth)
    goal = float(truth.max())
    tie_order = np.argsort(ids).astype(int)
    notes: list[str] = []

    # Pre-generate candidate-keyed standard normal noise for paired comparison fairness.
    z_noise = np.random.default_rng(_hashed_seed(f"noise/{cfg.task_name}/{cfg.seed}")).standard_normal(n_total)
    outlier_slot = int(
        np.random.default_rng(_hashed_seed(f"outlier/{cfg.task_name}/{cfg.seed}")).integers(0, max(cfg.batch_size, 1))
    )

    # Surrogate setup
    kernels = compute_gp_kernels(cfg.task_name)
    raw_prior = np.zeros(n_total, dtype=float)
    prior_alpha: float | None = None
    mlp_weights: tuple[np.ndarray, np.ndarray] | None = None

    if cfg.surrogate == "role_mix_gp":
        base_kernel = kernels["role_mix_gp"]
    elif cfg.surrogate in ("mlp_prior_half", "mlp_prior_full", "mlp_prior_adaptive"):
        base_kernel = kernels["ordinary_gp"]
        raw_prior, note = compute_cross_substrate_prior(cfg.task_name, kind="mlp")
        notes.append(note)
    elif cfg.surrogate == "ridge_prior":
        base_kernel = kernels["ordinary_gp"]
        raw_prior, note = compute_cross_substrate_prior(cfg.task_name, kind="ridge")
        notes.append(note)
    elif cfg.surrogate in ("random_feature_mlp", "trained_hidden_mlp"):
        rng_w = np.random.default_rng(_hashed_seed(f"mlp/{cfg.task_name}/{cfg.seed}"))
        mlp_weights = (
            rng_w.normal(size=(dft.shape[1], 32)) / np.sqrt(max(dft.shape[1], 1)),
            rng_w.normal(size=(32, 48)) / np.sqrt(32.0),
        )
        phi0 = _mlp_embedding(dft, mlp_weights)
        base_kernel = phi0 @ phi0.T
    else:
        base_kernel = kernels["ordinary_gp"]

    # Round 1 initial batch
    first_batch = select_initial_batch(
        cfg.task_name, ids, init_feat, cfg.initialization, cfg.batch_size, cfg.seed
    )

    batches: list[np.ndarray] = []
    batch_obs: list[np.ndarray] = []
    blocked = np.zeros(n_total, dtype=bool)
    rows: list[dict[str, Any]] = []

    def apply_noise(batch_idx: np.ndarray, round_num: int) -> np.ndarray:
        y = truth[batch_idx].copy()
        if cfg.noise_mode == "clean" or cfg.noise_sigma == 0:
            return y
        if cfg.noise_mode == "single_pulse" and round_num == cfg.noise_round:
            y = y + cfg.noise_sigma * z_noise[batch_idx]
        elif cfg.noise_mode == "persistent" and round_num >= 2:
            y = y + cfg.noise_sigma * z_noise[batch_idx]
        elif cfg.noise_mode == "batch_bias" and round_num == cfg.noise_round:
            y = y + cfg.noise_sigma
        elif cfg.noise_mode == "single_outlier" and round_num == cfg.noise_round and len(y) > 0:
            slot = min(outlier_slot, len(y) - 1)
            y[slot] = y[slot] + cfg.noise_sigma
        return y

    def active_training_data(current_round: int, for_final: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (train_indices, train_labels, flagged_mask) according to remediation policy."""
        pts_list: list[np.ndarray] = []
        lbl_list: list[np.ndarray] = []
        flg_list: list[np.ndarray] = []
        has_flag = cfg.noise_mode in ("single_pulse", "batch_bias", "single_outlier")
        for r_idx, (b_idx, b_y) in enumerate(zip(batches, batch_obs), start=1):
            is_flagged_round = has_flag and (r_idx == cfg.noise_round)
            keep_this = True
            if is_flagged_round:
                if cfg.remediation == "exclude":
                    keep_this = False
                elif cfg.remediation == "keep_once":
                    # Used only to propose round (noise_round + 1); excluded afterwards and at final reporting
                    if for_final or current_round > cfg.noise_round:
                        keep_this = False
                elif cfg.remediation == "defer":
                    # Skipped on the immediately following proposal round, re-included later
                    if not for_final and current_round == cfg.noise_round:
                        keep_this = False
            if keep_this:
                pts_list.append(b_idx)
                lbl_list.append(b_y)
                if is_flagged_round and cfg.remediation == "downweight":
                    flg_list.append(np.ones(len(b_idx), dtype=bool))
                else:
                    flg_list.append(np.zeros(len(b_idx), dtype=bool))
        if not pts_list:
            # Fallback if round 1 itself was excluded before round 2 exists
            return batches[0], batch_obs[0], np.zeros(len(batches[0]), dtype=bool)
        return (
            np.concatenate(pts_list),
            np.concatenate(lbl_list),
            np.concatenate(flg_list),
        )

    def build_prior_vector(train_pts: np.ndarray, train_lbl: np.ndarray) -> np.ndarray:
        nonlocal prior_alpha
        intercept = float(train_lbl.mean())
        if cfg.surrogate == "mlp_prior_half":
            prior_alpha = 0.5
        elif cfg.surrogate == "mlp_prior_full":
            prior_alpha = 1.0
        elif cfg.surrogate == "ridge_prior":
            prior_alpha = 0.5
        elif cfg.surrogate == "mlp_prior_adaptive":
            if prior_alpha is None:
                prior_alpha = _fit_adaptive_alpha(base_kernel, batches[0], batch_obs[0], raw_prior)
        else:
            return np.full(n_total, intercept, dtype=float)
        scaled = prior_alpha * raw_prior
        shift = float((train_lbl - scaled[train_pts]).mean())
        return scaled + shift

    last_mean = np.full(n_total, float(truth.mean()), dtype=float)
    last_sd = np.full(n_total, SCALE, dtype=float)

    for round_num in range(1, cfg.rounds + 1):
        if round_num == 1:
            batch = first_batch
        elif cfg.surrogate == "random" or cfg.acquisition == "random":
            rng = np.random.default_rng(_hashed_seed(f"rand/{cfg.task_name}/{cfg.seed}/{round_num}"))
            avail = np.flatnonzero(~blocked)
            batch = rng.choice(avail, size=min(cfg.batch_size, len(avail)), replace=False).astype(int)
        else:
            train_pts, train_lbl, flagged = active_training_data(round_num - 1, for_final=False)
            if cfg.surrogate == "trained_hidden_mlp" and mlp_weights is not None:
                phi = _mlp_embedding(dft, mlp_weights, idx=train_pts, labels=train_lbl)
                active_kernel = phi @ phi.T
            else:
                active_kernel = base_kernel
            prior_vec = build_prior_vector(train_pts, train_lbl)
            mean, variance, proj = _gp_posterior(active_kernel, train_pts, train_lbl, prior_vec, flagged)
            incumbent = (
                float(mean[train_pts].max())
                if cfg.acquisition == "posterior_ei"
                else float(train_lbl.max())
            )
            rng = np.random.default_rng(_hashed_seed(f"acq/{cfg.task_name}/{cfg.seed}/{round_num}"))
            batch = _select_batch_kb(
                active_kernel,
                mean,
                variance,
                proj,
                incumbent,
                blocked,
                tie_order,
                cfg.acquisition,
                cfg.batch_size,
                rng,
            )

        if len(batch) == 0:
            break
        blocked[batch] = True
        obs_y = apply_noise(batch, round_num)
        batches.append(batch)
        batch_obs.append(obs_y)

        all_visited = np.concatenate(batches)
        all_obs = np.concatenate(batch_obs)

        # Compute posterior & selection diagnostics after observing this round
        t_pts, t_lbl, t_flg = active_training_data(round_num, for_final=True)
        if cfg.surrogate == "trained_hidden_mlp" and mlp_weights is not None:
            phi = _mlp_embedding(dft, mlp_weights, idx=t_pts, labels=t_lbl)
            eval_kernel = phi @ phi.T
        else:
            eval_kernel = base_kernel
        prior_vec = build_prior_vector(t_pts, t_lbl)
        mean_now, var_now, _ = _gp_posterior(eval_kernel, t_pts, t_lbl, prior_vec, t_flg)
        last_mean = mean_now
        last_sd = np.sqrt(np.maximum(var_now, 0.0))

        true_best_visited = float(truth[all_visited].max())
        discovery_gap = goal - true_best_visited
        raw_pick = int(t_pts[int(np.argmax(t_lbl))])
        raw_sel_err = goal - float(truth[raw_pick])
        gp_pick = int(all_visited[int(np.argmax(mean_now[all_visited]))])
        gp_sel_err = goal - float(truth[gp_pick])

        rows.append(
            {
                "round": round_num,
                "n_observed": int(len(all_visited)),
                "true_best_visited": true_best_visited,
                "discovery_gap_pp": discovery_gap,
                "hit_1pp": float(discovery_gap <= 1.0),
                "raw_selection_error_pp": raw_sel_err,
                "gp_selection_error_pp": gp_sel_err,
                "batch_mean_true_yield": float(truth[batch].mean()),
                "batch_mean_observed_yield": float(obs_y.mean()),
                "batch_ids": ", ".join(ids[batch].tolist()),
                "alpha_prior": prior_alpha if prior_alpha is not None else np.nan,
            }
        )

    all_visited = np.concatenate(batches) if batches else np.array([], dtype=int)
    all_obs = np.concatenate(batch_obs) if batch_obs else np.array([], dtype=float)

    return SimulationResult(
        config=cfg,
        history=pd.DataFrame(rows),
        final_mean=last_mean,
        final_sd=last_sd,
        visited_indices=all_visited,
        observed_yields=all_obs,
        true_yields=truth,
        alpha_used=prior_alpha,
        notes=notes,
    )
