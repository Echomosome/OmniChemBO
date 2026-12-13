"""Shared observed-data-only dispatch for v10 benchmark and real SMBO.

The six scientific fields and returned diagnostics preserve the v9 contract.
Historical model/policy combinations call the original v9 strategy directly,
with explicit settings. New noise models never enter an iid-only cache.
"""
from __future__ import annotations

from copy import deepcopy
from numbers import Integral
import time

import numpy as np

from v9opt.strategy import (MODELS as LEGACY_MODELS, POLICIES as LEGACY_POLICIES,
                           catalog as legacy_catalog, validate_strategy as legacy_validate)

MODELS = (*LEGACY_MODELS, 'tube_noise')
POLICIES = (*LEGACY_POLICIES, 'curve_rb')
DEFAULTS = dict(model='ordinary', policy='curve_nehvi', fit_steps=240,
                mc_samples=128, tau_pp=.5, chunk_size=32)


def _preset(identifier, name, model, policy, mc_samples=128):
    return dict(id=identifier, name=name, model=model, policy=policy,
                fit_steps=240, mc_samples=mc_samples, tau_pp=.5, chunk_size=32)


PRESETS = tuple(legacy_catalog()) + (
    _preset('ordinary_rb240', 'Ordinary · 条件解析积分 · 240步', 'ordinary', 'curve_rb'),
    _preset('tube_noise240', 'Tube Noise · 原整曲线采集 · 240步', 'tube_noise', 'curve_nehvi'),
    _preset('tube_noise_rb240', 'Tube Noise · 条件解析积分 · 240步', 'tube_noise', 'curve_rb'),
    _preset('ordinary_mc512_240', 'Ordinary · 原采集 · MC512 · 240步', 'ordinary', 'curve_nehvi', 512),
)


def catalog():
    return deepcopy(list(PRESETS))


def validate_strategy(settings):
    if not isinstance(settings, dict):
        raise ValueError('settings must be an object')
    result = {key: settings.get(key, value) for key, value in DEFAULTS.items()}
    if result['model'] not in MODELS or result['policy'] not in POLICIES:
        raise ValueError('Unsupported v10 model or acquisition policy')
    if result['model'] == 'tube_noise' and result['policy'] not in {'curve_nehvi', 'curve_rb'}:
        raise ValueError('tube_noise supports curve_nehvi and curve_rb only; other acquisitions do not support its correlated training noise')
    if result['model'] == 'random' and result['policy'] == 'curve_rb':
        raise ValueError('curve_rb requires a fitted GP; random is a separate control')
    # Reuse established numeric validation without introducing new fields or
    # changing the underlying legacy choices sent to the delegated strategy.
    compatible = dict(result)
    if compatible['model'] == 'tube_noise':
        compatible['model'] = 'ordinary'
    if compatible['policy'] == 'curve_rb':
        compatible['policy'] = 'curve_nehvi'
    validated = legacy_validate(compatible)
    validated.update(model=result['model'], policy=result['policy'])
    return validated


def _integer(value, name, low, high):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or not low <= value <= high:
        raise ValueError(f'{name} must be an integer from {low} through {high}')
    return int(value)


def propose_batch(train_X, train_y, tube_ids, candidate_X, X_baseline, q,
                  settings, seed, allowed_callback=None):
    """Fit only supplied observations and select whole unobserved tubes.

    No evaluator object or unobserved target table is accepted. The candidate
    and nominal baseline grids, constraints and resolved seed are caller-owned.
    """
    config = validate_strategy(settings)
    if config['model'] in LEGACY_MODELS and config['policy'] in LEGACY_POLICIES:
        from v9opt.strategy import propose_batch as legacy_propose
        return legacy_propose(train_X, train_y, tube_ids, candidate_X, X_baseline, q,
                              config, seed, allowed_callback=allowed_callback)
    q = _integer(q, 'q', 0, 2160)
    seed = _integer(seed, 'seed', 0, 2**31-1)
    if allowed_callback is not None and not callable(allowed_callback):
        raise ValueError('allowed_callback must be callable or None')
    if config['model'] == 'tube_noise':
        from v10opt.models import CurveGP
    else:
        from v9opt.models import CurveGP
    start = time.monotonic()
    gp = CurveGP(kind=config['model'], steps=config['fit_steps'], seed=seed).fit(
        train_X, train_y, tube_ids=tube_ids)
    fit_seconds = time.monotonic() - start
    from v10opt.acquisition import suggest
    start = time.monotonic()
    positions, acquisition = suggest(
        gp, candidate_X, q, X_baseline=X_baseline, seed=seed,
        mc_samples=config['mc_samples'], policy=config['policy'],
        allowed_callback=allowed_callback, chunk_size=config['chunk_size'])
    return positions, dict(fit=gp.diagnostics, acquisition=acquisition,
                           fit_seconds=fit_seconds,
                           acquisition_seconds=time.monotonic()-start,
                           strategy=config)
