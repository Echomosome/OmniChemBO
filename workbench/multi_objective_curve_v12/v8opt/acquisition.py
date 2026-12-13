"""v8 candidate: stable log-softplus improvement on the exact five-time grid.

Only the positive part of each deadline improvement is smoothed.  This is a
custom grid Monte Carlo acquisition, NOT BoTorch qLogNEHVI.  The v7 posterior
cache, joint baseline/pending draws, and complete remaining candidate pool are
retained.  No unrevealed outcome or evaluator truth is an argument.
"""
from __future__ import annotations

import math
import numpy as np
import torch

from curve_opt.acquisition import (
    _PosteriorCache, _check_curve_grid, _cholesky, _envelope, _normal_samples,
)
from curve_opt.models import validate_X

POLICIES = ("curve_log_softplus",)


def _temperature(tau_pp):
    if isinstance(tau_pp, bool):
        raise ValueError("tau_pp must be a finite, strictly positive number of percentage points.")
    value = float(tau_pp)
    if not math.isfinite(value) or value <= 0 or value / 100. == 0:
        raise ValueError("tau_pp must be a finite, strictly positive number of percentage points.")
    return value / 100.


def log_softplus_positive(margins, tau_pp=0.5):
    """Return log(tau * log(1 + exp(margin / tau))), with normalized margins.

    Below z=-35, log(log(1+exp(z))) is evaluated as z; its absolute log error
    is at most exp(-35)/2 < 3.2e-16.  This avoids exponentiating tiny gains.
    No clipping to the floating-point minimum is used to rank negative tails.
    """
    tau = _temperature(tau_pp)
    margins = torch.as_tensor(margins, dtype=torch.double, device="cpu")
    if not bool(torch.isfinite(margins).all()):
        raise ValueError("Improvement margins must be finite.")
    z = margins / tau
    if not bool(torch.isfinite(z).all()):
        raise ValueError("tau_pp is too small for the supplied finite margins.")
    result = torch.empty_like(z)
    tail = z < -35.
    result[tail] = z[tail]
    middle = z[~tail]
    result[~tail] = torch.log(torch.logaddexp(torch.zeros_like(middle), middle))
    return result + math.log(tau)


def score_envelopes(base_env, candidate_env, tau_pp=0.5):
    """Score paired posterior envelopes; shape Mx5 and MxBx5, respectively.

    Returns (log smooth MC gain, hard MC mean gain), both length B.  The hard
    score is retained only for diagnostic comparison with the v7 estimator.
    """
    if (base_env.ndim != 2 or base_env.shape[-1] != 5 or
            candidate_env.ndim != 3 or candidate_env.shape[-1] != 5 or
            candidate_env.shape[0] != base_env.shape[0] or len(base_env) == 0):
        raise ValueError("Envelopes must have matching shapes (MC, 5) and (MC, candidates, 5).")
    if not bool(torch.isfinite(base_env).all()) or not bool(torch.isfinite(candidate_env).all()):
        raise ValueError("Envelopes must be finite.")
    margins = candidate_env - base_env[:, None, :]
    weights = margins.new_tensor([.2, .2, .2, .2, .1])
    log_terms = log_softplus_positive(margins, tau_pp) + weights.log()
    # First aggregate the five deadline contributions, then average MC draws.
    log_per_draw = torch.logsumexp(log_terms, dim=-1)
    log_mc_mean = torch.logsumexp(log_per_draw, dim=0) - math.log(len(base_env))
    hard_mc_mean = (margins.clamp_min(0.) * weights).sum(-1).mean(0)
    return log_mc_mean, hard_mc_mean


class _SmoothPosteriorCache(_PosteriorCache):
    """v7 exact posterior factors, with only the final gain aggregation changed."""

    def score(self, indices, baseline, selected, mc_samples, seed, tau_pp=0.5):
        base_X = torch.cat([baseline, self.candidates[selected].reshape(-1, 7)], dim=0) if selected else baseline
        base_mean, base_solve, base_root = self.base(base_X)
        # One MC table per greedy step, shared by every candidate and chunk.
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
            draws = self.means[ii].unsqueeze(0) + torch.einsum("sm,bmk->sbk", z_base, a)
            draws = draws + torch.einsum("sk,bjk->sbj", z_cand, root)
            draws = draws * self.std + self.mean_shift
            candidate_env = draws.clamp_min(0.).cummax(-1).values / 100.
            log_gain, hard_gain = score_envelopes(base_env, candidate_env, tau_pp)
            values.extend(log_gain.tolist())
            zeros += int((hard_gain == 0).sum())
        return values, zeros


@torch.no_grad()
def suggest(gp, candidate_X, q, X_baseline, seed=0, mc_samples=128,
            policy="curve_log_softplus", allowed_callback=None, chunk_size=32, tau_pp=0.5):
    """Greedily select complete five-point recipes from all feasible candidates.

    Pending recipes contribute five jointly sampled latent values.  Feasibility
    is checked before scoring and may return a shorter prefix.  There are no
    post-initialization electrode quotas and no candidate subsampling.
    """
    model = getattr(gp, "model", gp)
    if model is None:
        raise ValueError("Fit the GP before requesting suggestions.")
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}.")
    tau = _temperature(tau_pp)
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
        "implementation": "custom exact-envelope grid MC with log-softplus positive part; NOT BoTorch qLogNEHVI",
        "tau_pp": float(tau_pp), "tau_normalized": tau,
        "pointwise_hv_smoothing_error_bound": .9 * tau * math.log(2.),
        "requested_tubes": requested, "mc_samples": mc_samples, "seed": int(seed),
        "candidate_pool_size": len(candidates), "candidate_subsampling": False,
        "selected_tubes": 0, "steps": [], "warnings": [], "scored_candidates": 0,
        # Preserve the v7 key for report compatibility, but label its semantics.
        "all_mc_zero_count": 0, "raw_hard_mc_zero_count": 0,
        "zero_count_definition": "candidate has zero HARD grid gain in every MC draw; smooth gain is not zero",
        "tie_break": "first candidate position; preserve stable recipe order",
        "selected_positions": [],
    }
    if not q:
        return [], diagnostics
    model.eval()
    cache = _SmoothPosteriorCache(model, candidates, chunk_size)
    selected, remaining = [], list(range(len(candidates)))
    for step in range(q):
        eligible = [i for i in remaining if allowed_callback is None or bool(allowed_callback(selected + [i]))]
        if not eligible:
            diagnostics["warnings"].append("No further feasible candidate fits the selected batch; returning a feasible prefix.")
            break
        step_seed = (int(seed) + 104729 * step) % (2**31 - 1)
        values, zeros = cache.score(eligible, baseline, selected, mc_samples, step_seed, tau_pp)
        scores = np.asarray(values, dtype=float)
        if not np.isfinite(scores).all():
            raise RuntimeError("Nonfinite acquisition scores; no recommendations have been committed.")
        best = int(np.argmax(scores))
        chosen, max_score = eligible[best], float(scores[best])
        # Exact equality controls argmax. Near ties are a diagnostic, not a new
        # epsilon-based selection rule which could depend on pool ordering.
        exact_ties = int((scores == max_score).sum())
        near_ties = int(np.isclose(scores, max_score, atol=1e-12, rtol=0).sum())
        second = float(np.partition(scores, -2)[-2]) if len(scores) > 1 else None
        diagnostics["steps"].append({
            "step": step + 1, "eligible_candidates": len(eligible), "position": chosen,
            "log_acquisition": max_score, "min_log_acquisition": float(scores.min()),
            "log_score_spread": float(max_score - scores.min()),
            "top_two_log_score_gap": None if second is None else max_score - second,
            "max_score_ties": near_ties, "exact_max_score_ties": exact_ties,
            "all_mc_zero_count": zeros, "raw_hard_mc_zero_count": zeros,
            "raw_hard_all_candidates_zero": zeros == len(eligible),
        })
        diagnostics["scored_candidates"] += len(eligible)
        diagnostics["all_mc_zero_count"] += zeros
        diagnostics["raw_hard_mc_zero_count"] += zeros
        if zeros == len(eligible):
            diagnostics["warnings"].append(
                f"Step {step + 1}: every candidate has zero sampled HARD gain; ranking uses the smooth approximation and is not evidence of a sampled positive hard gain.")
        if exact_ties == len(eligible) and len(eligible) > 1:
            diagnostics["warnings"].append(f"Step {step + 1}: smooth scores are exactly tied; stable recipe order breaks the tie.")
        selected.append(chosen)
        remaining.remove(chosen)
    diagnostics["selected_tubes"] = len(selected)
    diagnostics["selected_positions"] = selected.copy()
    diagnostics["maximum_cholesky_jitter"] = cache.jitter_max
    diagnostics["all_mc_zero_fraction"] = diagnostics["all_mc_zero_count"] / max(1, diagnostics["scored_candidates"])
    diagnostics["raw_hard_mc_zero_fraction"] = diagnostics["all_mc_zero_fraction"]
    return selected, diagnostics
