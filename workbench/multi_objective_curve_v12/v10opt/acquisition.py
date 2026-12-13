"""V10: conditional analytic integration of the unchanged whole-curve HV gain.

``curve_rb`` averages five coordinate-wise Rao--Blackwell conditional
expectations. It is not a new utility and is not BoTorch qLogNEHVI. ``curve_nehvi``
here supports full training measurement-noise covariance with the original hard
MC estimator; ordinary legacy calls may continue through the unchanged module.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from botorch.acquisition.analytic import _log_ei_helper

from curve_opt.acquisition import (
    _PosteriorCache as _LegacyPosteriorCache,
    _check_curve_grid, _cholesky, _envelope, _normal_samples,
)
from curve_opt.models import validate_X

POLICIES = ("curve_nehvi", "curve_rb")


def _log_nonnegative(value):
    """Exact log of a nonnegative quantity, including log(0)=-infinity."""
    if bool((value < 0).any()):
        raise ValueError("Expected a nonnegative quantity")
    return value.log()


def coordinate_rb_log_gain(base_env, candidate_draws, conditional_mean, conditional_root):
    """Return (log MC Rao--Blackwell gain, original hard MC gain), length B.

    All values are in yield/100 units. ``base_env`` is (M,5), fixed conditional
    on the jointly sampled latent baseline and pending curves. Candidate draws
    and their Gaussian mean conditional on that baseline are (M,B,5), while
    ``conditional_root`` is the (B,5,5) lower Cholesky root of their conditional
    covariance. One draw supplies five conditional expectations; no additional
    random numbers or artificial positive-part smoothing are introduced.
    """
    base_env = torch.as_tensor(base_env, dtype=torch.double, device="cpu")
    draws = torch.as_tensor(candidate_draws, dtype=torch.double, device="cpu")
    means = torch.as_tensor(conditional_mean, dtype=torch.double, device="cpu")
    root = torch.as_tensor(conditional_root, dtype=torch.double, device="cpu")
    if (base_env.ndim != 2 or base_env.shape[-1] != 5 or len(base_env) == 0 or
            draws.ndim != 3 or draws.shape[0] != len(base_env) or draws.shape[-1] != 5 or
            means.shape != draws.shape or root.shape != (draws.shape[1], 5, 5)):
        raise ValueError("Expected baseline (M,5), draws/mean (M,B,5), root (B,5,5).")
    if any(not bool(torch.isfinite(value).all()) for value in (base_env, draws, means, root)):
        raise ValueError("Conditional Gaussian inputs must be finite")
    if bool((base_env < 0).any()) or bool((base_env.diff(dim=-1) < -1e-12).any()):
        raise ValueError("Baseline envelope must be nonnegative and cumulative")
    if bool((root.diagonal(dim1=-2, dim2=-1) <= 0).any()) or bool((root.triu(1).abs() > 1e-12).any()):
        raise ValueError("conditional_root must be a lower Cholesky factor with positive diagonal")
    precision = torch.cholesky_inverse(root)
    diagonal = precision.diagonal(dim1=-2, dim2=-1)
    if not bool(torch.isfinite(precision).all()) or bool((diagonal <= 0).any()):
        raise ArithmeticError("Conditional precision must be finite with positive diagonal")
    off_diagonal = precision - torch.diag_embed(diagonal)
    # Conditioning F_j on F_-j. Using only off-diagonal entries avoids the
    # cancellation in F_j - (Q @ (F-m))_j / Q_jj and makes the exclusion explicit.
    coordinate_mean = means - torch.einsum("bij,mbj->mbi", off_diagonal, draws - means) / diagonal
    coordinate_sd = diagonal.rsqrt()
    baseline = base_env[:, None, :]
    weights = draws.new_tensor([.2, .2, .2, .2, .1])
    hard_env = draws.clamp_min(0.).cummax(-1).values
    hard_mean = ((hard_env - baseline).clamp_min(0.) * weights).sum(-1).mean(0)
    conditional_log_gains = []
    deadlines = torch.arange(5, device=draws.device)
    for coordinate in range(5):
        others = draws.clamp_min(0.).clone()
        others[..., coordinate] = 0.
        # At each deadline, best remaining candidate value with coordinate j
        # excluded; future coordinates have not yet entered this envelope.
        a = others.cummax(-1).values
        fixed_gain = (a - baseline).clamp_min(0.)
        threshold = torch.maximum(a, baseline)
        sd = coordinate_sd[None, :, coordinate, None]
        standardized = (coordinate_mean[..., coordinate, None] - threshold) / sd
        if not bool(torch.isfinite(standardized).all()):
            raise ArithmeticError("Nonfinite conditional standardized EI argument")
        # Pinned BoTorch 0.15.1 helper supplies stable Gaussian tail algebra.
        # Exact one-dimensional Gaussian EI, not softplus and not an EI floor.
        log_ei = sd.log() + _log_ei_helper(standardized)
        log_ei = log_ei.masked_fill(deadlines < coordinate, -torch.inf)
        terms = torch.logaddexp(_log_nonnegative(fixed_gain), log_ei)
        conditional_log_gains.append(torch.logsumexp(terms + weights.log(), dim=-1))
    per_draw = torch.logsumexp(torch.stack(conditional_log_gains), dim=0) - math.log(5.)
    return torch.logsumexp(per_draw, dim=0) - math.log(len(base_env)), hard_mean


class _PosteriorCache(_LegacyPosteriorCache):
    """Original latent posterior algebra with an explicit full training R.

    ``model.training_noise_covariance()`` must return the standardized n-by-n
    measurement covariance. It affects training conditioning only. Candidate
    and baseline latent covariances are always computed with the signal kernel.
    """

    def __init__(self, model, candidates, chunk_size=32):
        full_noise = getattr(model, "training_noise_covariance", None)
        if not callable(full_noise):
            super().__init__(model, candidates, chunk_size)
            self.noise_covariance_kind = "legacy_scalar_independent"
            return
        self.model, self.candidates, self.chunk_size = model, candidates, chunk_size
        if hasattr(model, "input_transform"):
            raise ValueError("The cached acquisition requires pre-normalized inputs without input_transform.")
        self.train = model.train_inputs[0]
        self.mean_shift = model.outcome_transform.means.reshape(())
        self.std = model.outcome_transform.stdvs.reshape(())
        self.jitter_max = 0.
        k = model.covar_module(self.train).to_dense()
        noise = full_noise()
        if hasattr(noise, "to_dense"):
            noise = noise.to_dense()
        noise = torch.as_tensor(noise, dtype=k.dtype, device=k.device)
        if noise.shape != k.shape or not bool(torch.isfinite(noise).all()):
            raise ValueError("training_noise_covariance must be a finite n-by-n matrix")
        if not bool(torch.allclose(noise, noise.transpose(-1, -2), atol=1e-12, rtol=1e-10)):
            raise ValueError("training_noise_covariance must be symmetric")
        self.train_root, jitter = _cholesky(k + noise)
        self.jitter_max = max(self.jitter_max, jitter)
        residual = model.train_targets - model.mean_module(self.train)
        self.alpha = torch.cholesky_solve(residual[:, None], self.train_root)
        means, solves, covs = [], [], []
        for start in range(0, len(candidates), chunk_size):
            x = candidates[start:start + chunk_size]
            cross = model.covar_module(self.train, x).to_dense()
            v = torch.linalg.solve_triangular(self.train_root, cross, upper=False)
            means.append(model.mean_module(x) + (cross.transpose(-1, -2) @ self.alpha).squeeze(-1))
            solves.append(v)
            covs.append(model.covar_module(x).to_dense() - v.transpose(-1, -2) @ v)
        self.means = torch.cat(means)
        self.solves = torch.cat(solves)
        self.covs = torch.cat(covs)
        self.noise_covariance_kind = "full_training_covariance"

    def score_rb(self, indices, baseline, selected, mc_samples, seed):
        base_X = torch.cat([baseline, self.candidates[selected].reshape(-1, 7)], dim=0) if selected else baseline
        base_mean, base_solve, base_root = self.base(base_X)
        z = _normal_samples(mc_samples, len(base_X) + 5, seed)
        z_base, z_cand = z[:, :len(base_X)], z[:, len(base_X):]
        base_samples = (base_mean + z_base @ base_root.T) * self.std + self.mean_shift
        base_env = _envelope(base_samples.reshape(mc_samples, -1, 5))
        values, zeros = [], 0
        for start in range(0, len(indices), self.chunk_size):
            ii = indices[start:start + self.chunk_size]
            cross = self.model.covar_module(base_X, self.candidates[ii]).to_dense()
            cross = cross - base_solve.T @ self.solves[ii]
            a = torch.linalg.solve_triangular(base_root, cross, upper=False)
            conditional_cov = self.covs[ii] - a.transpose(-1, -2) @ a
            root, jitter = _cholesky(conditional_cov)
            self.jitter_max = max(self.jitter_max, jitter)
            mean = self.means[ii].unsqueeze(0) + torch.einsum("sm,bmk->sbk", z_base, a)
            draws = mean + torch.einsum("sk,bjk->sbj", z_cand, root)
            log_gain, hard_gain = coordinate_rb_log_gain(
                base_env,
                (draws * self.std + self.mean_shift) / 100.,
                (mean * self.std + self.mean_shift) / 100.,
                root * self.std / 100.)
            values.extend(log_gain.tolist())
            zeros += int((hard_gain == 0).sum())
        return values, zeros


@torch.no_grad()
def suggest(gp, candidate_X, q, X_baseline, seed=0, mc_samples=128,
            policy="curve_rb", allowed_callback=None, chunk_size=32):
    """Greedy full-pool whole-tube recommendations with joint pending samples."""
    model = getattr(gp, "model", gp)
    if model is None:
        raise ValueError("Fit the GP before requesting suggestions.")
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}.")
    for name, value, minimum in (("q", q, 0), ("mc_samples", mc_samples, 2), ("chunk_size", chunk_size, 1)):
        if isinstance(value, bool) or int(value) != value or int(value) < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    q, mc_samples, chunk_size = int(q), int(mc_samples), int(chunk_size)
    candidates = torch.as_tensor(candidate_X, dtype=torch.double, device="cpu")
    baseline = validate_X(X_baseline)
    if len(baseline) % 5:
        raise ValueError("X_baseline must contain complete nominal five-point curves.")
    _check_curve_grid(candidates, "candidate_X")
    _check_curve_grid(baseline.reshape(-1, 5, 7), "X_baseline")
    requested, q = q, min(q, len(candidates))
    diagnostics = {
        "policy": policy,
        "implementation": ("coordinate-averaged analytic Gaussian EI integration of hard grid HV; NOT BoTorch qLogNEHVI"
                           if policy == "curve_rb" else "custom exact-grid MC NEHVI with full training measurement covariance"),
        "estimator": "coordinate_averaged_rao_blackwell" if policy == "curve_rb" else "hard_joint_mc",
        "objective_smoothing": False, "rb_coordinate_count": 5 if policy == "curve_rb" else 0,
        "requested_tubes": requested, "mc_samples": mc_samples, "seed": int(seed),
        "candidate_pool_size": len(candidates), "candidate_subsampling": False,
        "selected_tubes": 0, "steps": [], "warnings": [], "scored_candidates": 0,
        "all_mc_zero_count": 0, "raw_hard_mc_zero_count": 0,
        "zero_count_definition": "original unintegrated hard MC candidate gain is zero in every draw; RB estimator is separate",
        "tie_break": "first candidate position; preserve stable recipe order", "selected_positions": [],
    }
    if not q:
        return [], diagnostics
    model.eval()
    cache = _PosteriorCache(model, candidates, chunk_size)
    diagnostics["training_noise_covariance"] = cache.noise_covariance_kind
    selected, remaining = [], list(range(len(candidates)))
    for step in range(q):
        eligible = [i for i in remaining if allowed_callback is None or bool(allowed_callback(selected + [i]))]
        if not eligible:
            diagnostics["warnings"].append("No further feasible candidate fits the selected batch; returning a feasible prefix.")
            break
        step_seed = (int(seed) + 104729 * step) % (2**31 - 1)
        score = cache.score_rb if policy == "curve_rb" else cache.score
        values, zeros = score(eligible, baseline, selected, mc_samples, step_seed)
        scores = np.asarray(values, dtype=float)
        if not np.isfinite(scores).all():
            raise RuntimeError("Nonfinite acquisition scores; no recommendations have been committed.")
        best = int(np.argmax(scores))
        chosen, maximum = eligible[best], float(scores[best])
        exact_ties = int((scores == maximum).sum())
        near_ties = int(np.isclose(scores, maximum, atol=1e-12, rtol=0).sum())
        second = float(np.partition(scores, -2)[-2]) if len(scores) > 1 else None
        diagnostics["steps"].append({
            "step": step + 1, "eligible_candidates": len(eligible), "position": chosen,
            "log_acquisition": maximum, "min_log_acquisition": float(scores.min()),
            "log_score_spread": float(maximum - scores.min()),
            "top_two_log_score_gap": None if second is None else maximum - second,
            "max_score_ties": near_ties, "exact_max_score_ties": exact_ties,
            "all_mc_zero_count": zeros, "raw_hard_mc_zero_count": zeros,
            "raw_hard_all_candidates_zero": zeros == len(eligible),
        })
        diagnostics["all_mc_zero_count"] += zeros
        diagnostics["raw_hard_mc_zero_count"] += zeros
        diagnostics["scored_candidates"] += len(eligible)
        if zeros == len(eligible):
            diagnostics["warnings"].append(
                f"Step {step + 1}: original hard MC gains all zero; "
                + ("ranking integrates Gaussian conditional tails without changing the HV objective."
                   if policy == "curve_rb" else "stable order can break a tied hard-MC score."))
        if exact_ties == len(eligible) and len(eligible) > 1:
            diagnostics["warnings"].append(f"Step {step + 1}: all final scores tied; stable recipe order breaks the tie.")
        selected.append(chosen)
        remaining.remove(chosen)
    diagnostics["selected_tubes"] = len(selected)
    diagnostics["selected_positions"] = selected.copy()
    diagnostics["maximum_cholesky_jitter"] = cache.jitter_max
    diagnostics["all_mc_zero_fraction"] = diagnostics["all_mc_zero_count"] / max(1, diagnostics["scored_candidates"])
    diagnostics["raw_hard_mc_zero_fraction"] = diagnostics["all_mc_zero_fraction"]
    return selected, diagnostics
