"""Evaluator-only prospective scores for forecasts saved before batch reveal.

No model is fitted here. Different policies choose different points, so these
are on-policy predictive diagnostics, not a common fixed-test-set comparison.
The five time points form one correlated tube for the joint Gaussian score.
"""
from __future__ import annotations

import math
import numpy as np

TIMES = [40, 60, 80, 100, 120]
Z95 = 1.959963984540054


def _covariance(value, name):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (5, 5) or not np.isfinite(matrix).all():
        raise ValueError(f'{name} must be a finite 5 by 5 covariance')
    scale = max(1.0, float(np.abs(matrix).max()))
    if not np.allclose(matrix, matrix.T, rtol=0, atol=1e-9 * scale):
        raise ValueError(f'{name} must be symmetric')
    matrix = (matrix + matrix.T) / 2
    if float(np.linalg.eigvalsh(matrix).min()) < -1e-9 * scale:
        raise ValueError(f'{name} is not positive semidefinite')
    return matrix


def evaluate_forecast(forecast, observations, recipe_indices, latent=None):
    """Compare pre-reveal predictions with an exactly aligned newly seen batch.

    ``latent`` is evaluator-only synthetic truth. Omit it for measured replay;
    a measured lookup table is not noiseless chemical truth.
    """
    if not isinstance(forecast, dict) or forecast.get('schema') != 'v11_selected_forecast_v1':
        raise ValueError('Explicit v11 selected-forecast schema required')
    if forecast.get('truth_used') is not False or forecast.get('new_physical_tubes') is not True:
        raise ValueError('Forecast must be based on past data and new physical tubes')
    if forecast.get('units') != 'yield_percentage_points' or forecast.get('covariance_units') != 'percentage_points_squared':
        raise ValueError('Forecast mean/covariance units must be percentage points')
    if forecast.get('time_min') != TIMES:
        raise ValueError('Forecast times must be the five nominal sample times')
    tubes = forecast.get('tubes', [])
    indices = list(recipe_indices)
    y = np.asarray(observations, dtype=float)
    if not tubes or len(indices) != len(tubes) or y.shape != (len(tubes), 5) or not np.isfinite(y).all():
        raise ValueError('New observations, indices and forecasts must align exactly')
    if len(set(indices)) != len(indices):
        raise ValueError('New physical recipe indices must be distinct')
    positions = forecast.get('selected_positions')
    if not isinstance(positions, list) or len(positions) != len(tubes) or len(set(positions)) != len(positions):
        raise ValueError('Selected positions must align and be distinct')
    truth = None if latent is None else np.asarray(latent, dtype=float)
    if truth is not None and (truth.shape != y.shape or not np.isfinite(truth).all()):
        raise ValueError('Latent evaluation table must align with the new batch')
    rows = []
    for i, tube in enumerate(tubes):
        if tube.get('selected_position') != positions[i]:
            raise ValueError('Forecast tube order differs from selected positions')
        mean = np.asarray(tube.get('mean'), dtype=float)
        if mean.shape != (5,) or not np.isfinite(mean).all():
            raise ValueError('A finite five-point mean is required')
        signal = _covariance(tube.get('latent_covariance'), 'latent covariance')
        observed = _covariance(tube.get('observation_covariance'), 'observation covariance')
        _covariance(observed - signal, 'new tube measurement noise')
        latent_sd = np.sqrt(np.maximum(np.diag(signal), 0))
        observation_sd = np.sqrt(np.maximum(np.diag(observed), 0))
        jitter = 0.0
        try:
            chol = np.linalg.cholesky(observed)
        except np.linalg.LinAlgError:
            # One explicit numerical stabilizer, never a silent repeated loop.
            jitter = 1e-10 * max(1.0, float(np.diag(observed).max()))
            chol = np.linalg.cholesky(observed + jitter * np.eye(5))
        whitened = np.linalg.solve(chol, y[i] - mean)
        nlpd = float(.5 * (5 * math.log(2 * math.pi) + 2 * np.log(np.diag(chol)).sum() + whitened @ whitened))
        latent_mse = float(np.mean((truth[i] - mean) ** 2)) if truth is not None else None
        rows.append(dict(
            recipe_index=int(indices[i]),
            latent_coverage95=(float(np.mean(np.abs(truth[i] - mean) <= Z95 * latent_sd)) if truth is not None else None),
            observation_coverage95=float(np.mean(np.abs(y[i] - mean) <= Z95 * observation_sd)),
            latent_mse_pp2=latent_mse,
            latent_rmse_pp=(math.sqrt(latent_mse) if latent_mse is not None else None),
            observation_joint_nlpd=nlpd,
            observation_joint_nlpd_per_point=nlpd / 5,
            latent_width95_pp=float(2 * Z95 * latent_sd.mean()),
            observation_width95_pp=float(2 * Z95 * observation_sd.mean()),
            nlpd_jitter_pp2=jitter,
        ))
    summary = {key: (float(np.mean([row[key] for row in rows])) if rows[0][key] is not None else None)
               for key in rows[0] if key != 'recipe_index'}
    summary['latent_rmse_pp'] = math.sqrt(summary['latent_mse_pp2']) if truth is not None else None
    summary.update(schema='v11_forward_calibration_v1',
                   evaluation_scope='policy_selected_new_tubes',
                   tube_count=len(tubes), point_count=5 * len(tubes),
                   latent_available=truth is not None, per_tube=rows,
                   interpretation='Adaptive policy-selected points; not a common fixed test set. Gaussian predictive score; synthetic observations may be clipped.')
    return summary
