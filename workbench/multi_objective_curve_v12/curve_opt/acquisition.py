"""Whole-tube selection: a recipe is five correlated observations, not five runs.

``curve_nehvi`` is custom grid MC NEHVI, NOT BoTorch qLogNEHVI. ``pareto``
and ``endpoint`` call the actual BoTorch 0.15.1 log acquisitions.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
from botorch.acquisition.multi_objective.objective import GenericMCMultiOutputObjective
from botorch.sampling.normal import SobolQMCNormalSampler
from .models import validate_X

POLICIES = ("curve_nehvi", "pareto", "endpoint")
_GRID = torch.tensor([0., .25, .5, .75, 1.], dtype=torch.double)


def _cholesky(matrix):
    """Bounded numerical recovery, never unbounded retry."""
    matrix = (matrix + matrix.transpose(-1, -2)) * .5
    eye = torch.eye(matrix.shape[-1], dtype=matrix.dtype, device=matrix.device)
    for jitter in (0., 1e-10, 1e-8, 1e-6, 1e-4):
        root, info = torch.linalg.cholesky_ex(matrix + jitter * eye)
        if not bool(info.any()):
            return root, jitter
    raise RuntimeError("Cholesky failed after five bounded attempts (maximum jitter 1e-4).")


def _normal_samples(count, dim, seed):
    u = torch.quasirandom.SobolEngine(dim, scramble=True, seed=int(seed)).draw(count, dtype=torch.double)
    return math.sqrt(2.) * torch.erfinv(2. * u.clamp(1e-12, 1 - 1e-12) - 1.)


def _envelope(samples):
    """samples (..., recipes, 5), returns best feasible yield by each deadline."""
    if samples.shape[-2] == 0:
        return torch.zeros(samples.shape[:-2] + (5,), dtype=samples.dtype, device=samples.device)
    return samples.clamp_min(0.).amax(-2).cummax(-1).values / 100.


def _grid_hv(samples):
    weights = samples.new_tensor([.2, .2, .2, .2, .1])
    return (_envelope(samples) * weights).sum(-1)


class _PosteriorCache:
    """Exact SingleTaskGP posterior blocks without a 10,800-square covariance.

    Algebra operates in standardized outcome units; acquisition gains convert to
    yield %. All conditioning is on observed training targets only.
    """

    def __init__(self, model, candidates, chunk_size=32):
        self.model, self.candidates, self.chunk_size = model, candidates, chunk_size
        if hasattr(model, "input_transform"):
            raise ValueError("The cached acquisition requires inputs already normalized, without an input_transform.")
        self.train = model.train_inputs[0]
        self.mean_shift = model.outcome_transform.means.reshape(())
        self.std = model.outcome_transform.stdvs.reshape(())
        self.jitter_max = 0.
        k = model.covar_module(self.train).to_dense()
        k = k + model.likelihood.noise.reshape(()) * torch.eye(len(self.train), dtype=k.dtype)
        self.train_root, jitter = _cholesky(k)
        self.jitter_max = max(self.jitter_max, jitter)
        residual = model.train_targets - model.mean_module(self.train)
        self.alpha = torch.cholesky_solve(residual[:, None], self.train_root)
        means, solves, covs = [], [], []
        for start in range(0, len(candidates), chunk_size):
            x = candidates[start:start + chunk_size]
            cross = model.covar_module(self.train, x).to_dense()  # batch x train x 5
            v = torch.linalg.solve_triangular(self.train_root, cross, upper=False)
            means.append(model.mean_module(x) + (cross.transpose(-1, -2) @ self.alpha).squeeze(-1))
            solves.append(v)
            covs.append(model.covar_module(x).to_dense() - v.transpose(-1, -2) @ v)
        self.means = torch.cat(means)
        self.solves = torch.cat(solves)
        self.covs = torch.cat(covs)

    def base(self, X):
        cross = self.model.covar_module(self.train, X).to_dense()
        v = torch.linalg.solve_triangular(self.train_root, cross, upper=False)
        mean = self.model.mean_module(X) + (cross.transpose(-1, -2) @ self.alpha).squeeze(-1)
        cov = self.model.covar_module(X).to_dense() - v.transpose(-1, -2) @ v
        root, jitter = _cholesky(cov)
        self.jitter_max = max(self.jitter_max, jitter)
        return mean, v, root

    def score(self, indices, baseline, selected, mc_samples, seed):
        base_X = torch.cat([baseline, self.candidates[selected].reshape(-1, 7)], dim=0) if selected else baseline
        base_mean, base_solve, base_root = self.base(base_X)
        z = _normal_samples(mc_samples, len(base_X) + 5, seed)
        z_base, z_cand = z[:, :len(base_X)], z[:, len(base_X):]
        base_samples = (base_mean + z_base @ base_root.T) * self.std + self.mean_shift
        base_env = _envelope(base_samples.reshape(mc_samples, -1, 5))
        weights = base_env.new_tensor([.2, .2, .2, .2, .1])
        values, zeros = [], 0
        for start in range(0, len(indices), self.chunk_size):
            ii = indices[start:start + self.chunk_size]
            x = self.candidates[ii]
            cross = self.model.covar_module(base_X, x).to_dense()
            cross = cross - base_solve.T @ self.solves[ii]
            a = torch.linalg.solve_triangular(base_root, cross, upper=False)
            conditional_cov = self.covs[ii] - a.transpose(-1, -2) @ a
            root, jitter = _cholesky(conditional_cov)
            self.jitter_max = max(self.jitter_max, jitter)
            # Each candidate's five draws are jointly correlated with all baseline
            # and pending points. Common base samples make chunk size immaterial.
            draws = self.means[ii].unsqueeze(0) + torch.einsum("sm,bmk->sbk", z_base, a)
            draws = draws + torch.einsum("sk,bjk->sbj", z_cand, root)
            draws = draws * self.std + self.mean_shift
            candidate_env = draws.clamp_min(0.).cummax(-1).values / 100.
            improvement = ((torch.maximum(base_env[:, None, :], candidate_env) - base_env[:, None, :]) * weights).sum(-1)
            means = improvement.mean(0)
            zeros += int((means == 0).sum())
            values.extend(means.clamp_min(torch.finfo(means.dtype).tiny).log().tolist())
        return values, zeros


def _time_objective(samples, X=None):
    if X is None:
        raise ValueError("The time objective requires X.")
    yields = samples[..., 0] / 100.
    time_value = (90. - 80. * X[..., 5]) / 100.
    return torch.stack([yields, time_value.expand_as(yields)], dim=-1)


def _botorch_scores(model, candidates, baseline, selected, indices, policy, mc_samples, seed, chunk_size):
    sampler = SobolQMCNormalSampler(torch.Size([mc_samples]), seed=seed)
    if policy == "endpoint":
        baseline = baseline[torch.isclose(baseline[:, 5], baseline.new_tensor(1.))]
        pending = candidates[selected, -1, :] if selected else None
        acq = qLogNoisyExpectedImprovement(model=model, X_baseline=baseline, sampler=sampler,
                                          X_pending=pending, prune_baseline=False, cache_root=True)
    else:
        pending = candidates[selected].reshape(-1, 7) if selected else None
        acq = qLogNoisyExpectedHypervolumeImprovement(
            model=model, ref_point=[0., 0.], X_baseline=baseline, sampler=sampler,
            objective=GenericMCMultiOutputObjective(_time_objective), X_pending=pending,
            prune_baseline=False, cache_root=True, cache_pending=True, max_iep=0,
            incremental_nehvi=True)
    values = []
    for start in range(0, len(indices), chunk_size):
        x = candidates[indices[start:start + chunk_size]]
        if policy == "endpoint":
            x = x[:, -1:, :]
        values.extend(acq(x).reshape(-1).tolist())
    return values


def _check_curve_grid(x, name):
    if len(x) == 0 or x.ndim != 3 or x.shape[1:] != (5, 7):
        raise ValueError(f"{name} must have shape (nonempty recipes, 5, 7).")
    validate_X(x.reshape(-1, 7))
    if not bool(torch.allclose(x[..., 5], _GRID.expand(len(x), -1), atol=1e-8, rtol=0)):
        raise ValueError(f"{name} must contain the ordered nominal grid 40,60,80,100,120.")
    conditions = torch.cat([x[..., :5], x[..., 6:]], dim=-1)
    if not bool(torch.allclose(conditions, conditions[:, :1, :].expand_as(conditions), atol=1e-8, rtol=0)):
        raise ValueError(f"Each {name} curve must retain identical reaction conditions at every time.")


@torch.no_grad()
def suggest(gp, candidate_X, q, X_baseline, seed=0, mc_samples=128,
            policy="curve_nehvi", allowed_callback=None, chunk_size=32):
    """Greedy all-pool selection of q physical recipes, returning pool positions.

    Feasibility is checked before scoring each step. The callback must consider
    the entire proposed set. There are no post-initialization electrode quotas.
    A feasible prefix can be returned when devices/inventory block further tubes.
    """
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
    requested = q
    q = min(q, len(candidates))
    diagnostics = {"policy": policy, "implementation": {
        "curve_nehvi": "custom exact-grid MC NEHVI; log after sample averaging (not qLogNEHVI)",
        "endpoint": "BoTorch qLogNoisyExpectedImprovement at 120 min",
        "pareto": "BoTorch qLogNoisyExpectedHypervolumeImprovement over complete five-point curves",
    }[policy], "requested_tubes": requested, "mc_samples": mc_samples, "seed": int(seed),
        "candidate_pool_size": len(candidates), "candidate_subsampling": False,
        "selected_tubes": 0, "steps": [], "warnings": [], "scored_candidates": 0,
        "all_mc_zero_count": 0 if policy == "curve_nehvi" else None,
        "tie_break": "first candidate position; preserve stable recipe order",
        "selected_positions": []}
    if not q:
        return [], diagnostics
    model.eval()
    cache = _PosteriorCache(model, candidates, chunk_size) if policy == "curve_nehvi" else None
    selected, remaining = [], list(range(len(candidates)))
    for step in range(q):
        eligible = [i for i in remaining if allowed_callback is None or bool(allowed_callback(selected + [i]))]
        if not eligible:
            diagnostics["warnings"].append("No further feasible candidate fits the selected batch; returning a feasible prefix.")
            break
        step_seed = (int(seed) + 104729 * step) % (2**31 - 1)
        if cache is not None:
            values, zero_count = cache.score(eligible, baseline, selected, mc_samples, step_seed)
            diagnostics["all_mc_zero_count"] += zero_count
        else:
            values = _botorch_scores(model, candidates, baseline, selected, eligible,
                                     policy, mc_samples, step_seed, chunk_size)
            zero_count = None
        scores = np.asarray(values)
        if not np.isfinite(scores).all():
            raise RuntimeError("Nonfinite acquisition scores; no recommendations have been committed.")
        best = int(np.argmax(scores))
        chosen, max_score = eligible[best], float(scores[best])
        tied = int(np.isclose(scores, max_score, atol=1e-12, rtol=0).sum())
        diagnostics["steps"].append({"step": step + 1, "eligible_candidates": len(eligible),
                                      "position": chosen, "log_acquisition": max_score,
                                      "max_score_ties": tied, "all_mc_zero_count": zero_count})
        diagnostics["scored_candidates"] += len(eligible)
        if zero_count == len(eligible):
            diagnostics["warnings"].append(f"Step {step + 1}: every sampled gain is zero; selection follows stable order, not a demonstrated gain.")
        selected.append(chosen)
        remaining.remove(chosen)
    diagnostics["selected_tubes"] = len(selected)
    diagnostics["selected_positions"] = selected.copy()
    if cache is not None:
        diagnostics["maximum_cholesky_jitter"] = cache.jitter_max
        diagnostics["all_mc_zero_fraction"] = diagnostics["all_mc_zero_count"] / max(1, diagnostics["scored_candidates"])
    return selected, diagnostics
