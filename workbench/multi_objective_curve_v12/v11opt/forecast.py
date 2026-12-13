"""Observed-data-only forecasts for the already selected physical tubes."""
from __future__ import annotations

from numbers import Integral
import numpy as np
import torch

from curve_opt.acquisition import _check_curve_grid
from v10opt.acquisition import _PosteriorCache


def predict_selected(gp, selected_X, selected_positions=None):
    """Return five-time latent and future-measurement covariance, in yield units.

Each row is a NEW physical tube. Its measurement intercept is independent of
every training tube, even if conditions coincide. Correlations across different
new tubes' latent signals are not included in this per-tube reporting object.
"""
    x = torch.as_tensor(selected_X, dtype=torch.double, device="cpu")
    if x.ndim != 3 or x.shape[1:] != (5, 7) or not bool(torch.isfinite(x).all()):
        raise ValueError("selected_X must be finite (selected tubes, 5, 7).")
    if selected_positions is None:
        positions = list(range(len(x)))
    else:
        positions = list(selected_positions)
        if len(positions) != len(x) or any(isinstance(p, (bool, np.bool_)) or not isinstance(p, Integral) or p < 0 for p in positions):
            raise ValueError("selected_positions must be aligned nonnegative integer positions.")
        positions = [int(p) for p in positions]
        if len(set(positions)) != len(positions):
            raise ValueError("selected_positions must not repeat.")
    if gp.model is None:
        raise RuntimeError("Fit the model before predicting selected tubes.")
    if len(x):
        _check_curve_grid(x, "selected_X")
    model = gp.model
    with torch.no_grad():
        std = model.outcome_transform.stdvs.reshape(())
        total = model.likelihood.noise.reshape(()) * std.square()
        rho = getattr(model.likelihood, "rho", torch.zeros((), dtype=torch.double))
        rho = torch.as_tensor(rho, dtype=torch.double).reshape(())
        point, tube = total * (1-rho), total * rho
        noise = point * torch.eye(5, dtype=torch.double) + tube * torch.ones((5, 5), dtype=torch.double)
        if not bool(torch.isfinite(noise).all()) or bool((noise.diagonal() <= 0).any()):
            raise ArithmeticError("Invalid future measurement-noise covariance.")
        result = dict(schema="v11_selected_forecast_v1", units="yield_percentage_points",
            covariance_units="percentage_points_squared", time_min=[40, 60, 80, 100, 120],
            selected_positions=positions, tubes=[], truth_used=False, new_physical_tubes=True,
            noise_variance_pp2=float(total), point_noise_variance_pp2=float(point),
            tube_noise_variance_pp2=float(tube), jitter_max=0.0,
            jitter_units="standardized_yield_variance; training solve only",
            cross_tube_latent_covariance_included=False)
        if not len(x):
            return result
        cache = _PosteriorCache(model, x)
        means = cache.means * cache.std + cache.mean_shift
        latent = cache.covs * cache.std.square()
        latent = (latent + latent.transpose(-1, -2)) * 0.5
        observed = latent + noise
        if means.shape != (len(x), 5) or latent.shape != (len(x), 5, 5):
            raise RuntimeError("Unexpected forecast shape.")
        if any(not bool(torch.isfinite(value).all()) for value in (means, latent, observed)):
            raise ArithmeticError("Nonfinite selected-tube forecast.")
        tolerance = 1e-8 * max(1., float(latent.diagonal(dim1=-2, dim2=-1).abs().max()))
        if bool((torch.linalg.eigvalsh(latent) < -tolerance).any()) or bool((torch.linalg.eigvalsh(observed) <= 0).any()):
            raise ArithmeticError("Selected-tube covariance is not positive semidefinite.")
        result["jitter_max"] = float(cache.jitter_max)
        result["tubes"] = [dict(selected_position=position, mean=means[i].tolist(),
            latent_covariance=latent[i].tolist(), observation_covariance=observed[i].tolist())
            for i, position in enumerate(positions)]
        return result
