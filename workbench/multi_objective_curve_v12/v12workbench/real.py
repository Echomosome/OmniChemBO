"""Validated, immutable real-experiment transactions for v12.

A tube is one recipe measured at five nominal times. No missing time point is
imputed. Measurement errors are retained as provenance, not silently treated as
known GP noise. Heavy model dependencies are loaded only for adaptive proposals.
"""
from __future__ import annotations

from copy import deepcopy
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
import math
import uuid

import numpy as np
import pandas as pd

from curve_opt.space import (ELECTRODES, FACTORS, TIMES, encode, feasible_schedule,
                    initial_indices, make_space, maximum_tubes,
                    planned_week1_indices, validate_space)

SCHEMA = 'curve-project-v12'
DEFAULT_SETTINGS = {
    'batch_size': 10, 'model': 'ordinary', 'policy': 'curve_nehvi',
    'initial_method': 'planned_week1', 'initial_n': 12,
    'fit_steps': 240, 'fit_method': 'adam', 'polish_evals': 0, 'mc_samples': 128, 'tau_pp': 0.5, 'chunk_size': 32,
    'device_mode': True, 'equal_area_confirmed': False,
    'devices': 3, 'slots_per_device': 5, 'share_temperature': True,
    'inventory': {e: 3 for e in ELECTRODES},
}
_MODELS = {'ordinary', 'signed', 'role_mix', 'role_add', 'role_product', 'joint_time', 'time_fusion', 'tube_noise'}
_POLICIES = {'curve_nehvi', 'endpoint', 'pareto', 'curve_log_softplus', 'curve_rb'}
_INITIAL = {'planned_week1', 'coverage_maximin', 'coverage_random',
            'coverage_kmeans', 'free_random', 'free_maximin'}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _positive_int(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}.')
    return int(value)


def _validate_settings(settings):
    if not isinstance(settings, dict):
        raise ValueError('settings must be an object.')
    missing = set(DEFAULT_SETTINGS) - set(settings)
    unknown = set(settings) - set(DEFAULT_SETTINGS)
    if missing or unknown:
        raise ValueError(f'Invalid settings keys: missing={sorted(missing)}, unknown={sorted(unknown)}')
    for key in ('batch_size', 'initial_n', 'fit_steps', 'mc_samples', 'devices', 'slots_per_device'):
        _positive_int(settings[key], key)
    _positive_int(settings['mc_samples'], 'mc_samples', minimum=2)
    if settings['fit_steps'] > 2000:
        raise ValueError('fit_steps must be <= 2000.')
    for key in ('device_mode', 'equal_area_confirmed', 'share_temperature'):
        if not isinstance(settings[key], bool):
            raise ValueError(f'{key} must be true or false.')
    if settings['model'] not in _MODELS or settings['policy'] not in _POLICIES:
        raise ValueError('Unknown model or acquisition policy.')
    from v12opt.strategy import validate_strategy
    validate_strategy({key: settings[key] for key in ('model','policy','fit_steps','mc_samples','tau_pp','chunk_size','fit_method','polish_evals')})
    if settings['initial_method'] not in _INITIAL:
        raise ValueError('Unknown initialization method.')
    if not isinstance(settings['inventory'], dict) or set(settings['inventory']) != set(ELECTRODES):
        raise ValueError('inventory must give a count for every electrode.')
    for electrode, count in settings['inventory'].items():
        _positive_int(count, f'inventory[{electrode}]', minimum=0)
    if settings['device_mode'] and sum(settings['inventory'].values()) == 0:
        raise ValueError('Device mode requires at least one available cathode.')


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a nonempty string.')
    return value


def _missing(value):
    return value is None or (isinstance(value, str) and not value.strip()) or bool(pd.isna(value))


def _number(value, name, low=None, high=None):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a finite number.')
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a finite number.') from None
    if not math.isfinite(result) or (low is not None and result < low) or (high is not None and result > high):
        raise ValueError(f'{name} must be finite and within [{low}, {high}].')
    return result


def _condition_frame(project):
    return validate_space(pd.DataFrame(project['conditions'])).reset_index(drop=True)


def _normalise_curves(frame, conditions, expected=None):
    """Validate complete curves, return canonical rows without transaction metadata."""
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    if frame.empty:
        raise ValueError('No measurement rows were supplied.')
    required = {'tube_id', 'recipe_id', 'nominal_time', 'yield_percent'}
    if not required.issubset(frame.columns):
        raise ValueError(f'Missing measurement columns: {sorted(required - set(frame.columns))}')
    lookup = conditions.set_index('recipe_id').to_dict('index')
    records = []
    seen = set()
    by_tube = {}
    grid = set(float(t) for t in TIMES)
    for position, raw in enumerate(frame.to_dict('records'), start=1):
        tube = _text(raw['tube_id'], f'row {position}: tube_id')
        recipe = _text(raw['recipe_id'], f'row {position}: recipe_id')
        if recipe not in lookup:
            raise ValueError(f'Unknown recipe_id {recipe!r}.')
        if expected is not None and (tube not in expected or expected[tube] != recipe):
            raise ValueError(f'Tube {tube!r} is not pending with recipe {recipe!r}.')
        nominal = _number(raw['nominal_time'], f'{tube}: nominal_time')
        if nominal not in grid:
            raise ValueError(f'{tube}: nominal_time must be one of {sorted(grid)}.')
        key = (tube, nominal)
        if key in seen:
            raise ValueError(f'Duplicate measurement for tube {tube!r} at {nominal:g} min.')
        seen.add(key)
        actual_raw = raw.get('actual_time')
        actual = nominal if _missing(actual_raw) else _number(actual_raw, f'{tube}: actual_time', 40, 120)
        yield_value = _number(raw['yield_percent'], f'{tube}: yield_percent', 0, 100)
        se_raw = raw.get('yield_se')
        se = None if _missing(se_raw) else _number(se_raw, f'{tube}: yield_se', 0)
        if tube in by_tube and by_tube[tube] != recipe:
            raise ValueError(f'Tube {tube!r} refers to more than one recipe.')
        by_tube[tube] = recipe
        # A full-condition CSV is accepted, but any supplied factor must agree
        # with its recipe ID; mismatched IDs must never silently relabel data.
        for factor in FACTORS:
            if factor not in raw or _missing(raw[factor]):
                continue
            expected_value = lookup[recipe][factor]
            if factor == 'electrode':
                matches = str(raw[factor]) == str(expected_value)
            else:
                matches = math.isclose(_number(raw[factor], factor), float(expected_value), rel_tol=0, abs_tol=1e-10)
            if not matches:
                raise ValueError(f'{tube}: supplied {factor} disagrees with recipe {recipe!r}.')
        records.append({'tube_id': tube, 'recipe_id': recipe, 'nominal_time': nominal,
                        'actual_time': actual, 'yield_percent': yield_value, 'yield_se': se})
    for tube in by_tube:
        curve = sorted((r for r in records if r['tube_id'] == tube), key=lambda r: r['nominal_time'])
        if {r['nominal_time'] for r in curve} != grid or len(curve) != len(TIMES):
            raise ValueError(f'Tube {tube!r} needs exactly all five nominal time points; no values are imputed.')
        if any(a['actual_time'] >= b['actual_time'] for a, b in zip(curve, curve[1:])):
            raise ValueError(f'Tube {tube!r}: actual sampling times must increase strictly.')
    if expected is not None and set(by_tube) != set(expected):
        raise ValueError(f'Full pending batch required. Missing tubes: {sorted(set(expected) - set(by_tube))}')
    return sorted(records, key=lambda r: (r['tube_id'], r['nominal_time']))


def new_project(name, settings=None, seed=0, frame=None):
    """Create a project without proposing experiments or fitting a model."""
    _text(name, 'name')
    _positive_int(seed, 'seed', minimum=0)
    merged = deepcopy(DEFAULT_SETTINGS)
    if settings is not None:
        if not isinstance(settings, dict):
            raise ValueError('settings must be an object.')
        overrides = deepcopy(settings)
        if 'inventory' in overrides and isinstance(overrides['inventory'], dict):
            merged['inventory'].update(overrides.pop('inventory'))
        merged.update(overrides)
    _validate_settings(merged)
    conditions = validate_space(make_space() if frame is None else frame).reset_index(drop=True)
    now = _now()
    project = {'schema': SCHEMA, 'project_id': uuid.uuid4().hex, 'name': name.strip(),
               'revision': 0, 'seed': int(seed), 'created_at': now, 'updated_at': now,
               'conditions': conditions.to_dict('records'), 'settings': merged,
               'pending': [], 'observations': [], 'batches': [],
               'settings_history': [],
               'provenance': {'version': 'v12', 'data_kind': 'real_experiment_project'}}
    validate_project(project)
    return project


def validate_project(project):
    """Validate an exported state; this never changes the input or fits a GP."""
    if not isinstance(project, dict) or project.get('schema') != SCHEMA:
        raise ValueError(f'Expected project schema {SCHEMA!r}.')
    identifier = project.get('project_id')
    if not isinstance(identifier, str) or len(identifier) != 32:
        raise ValueError('project_id must be a UUID hex string.')
    try:
        uuid.UUID(hex=identifier)
    except (ValueError, AttributeError):
        raise ValueError('project_id must be a UUID hex string.') from None
    _text(project.get('name'), 'name')
    _positive_int(project.get('revision'), 'revision', minimum=0)
    _positive_int(project.get('seed'), 'seed', minimum=0)
    _validate_settings(project.get('settings', {}))
    if not isinstance(project.get('settings_history', []), list):
        raise ValueError('settings_history must be a list.')
    for change in project.get('settings_history', []):
        if not isinstance(change, dict):
            raise ValueError('Each settings change must be an object.')
        _validate_settings(change.get('before', {}))
        _validate_settings(change.get('after', {}))
    for key in ('conditions', 'pending', 'observations', 'batches'):
        if not isinstance(project.get(key), list):
            raise ValueError(f'{key} must be a list.')
    conditions = _condition_frame(project)
    lookup = conditions.set_index('recipe_id').to_dict('index')
    pending = project['pending']
    if not all(isinstance(r, dict) for r in pending):
        raise ValueError('Every pending tube must be an object.')
    pending_ids, pending_recipes, pending_batch_ids = set(), set(), set()
    for record in pending:
        tube = _text(record.get('tube_id'), 'pending tube_id')
        recipe = _text(record.get('recipe_id'), 'pending recipe_id')
        if tube in pending_ids or recipe in pending_recipes:
            raise ValueError('Pending tube IDs and recipe IDs must be unique.')
        if recipe not in lookup:
            raise ValueError('Pending tube references an unknown recipe.')
        pending_ids.add(tube)
        pending_recipes.add(recipe)
        pending_batch_ids.add(_text(record.get('batch_id'), 'pending batch_id'))
        for factor in FACTORS:
            if record.get(factor) != lookup[recipe][factor]:
                raise ValueError(f'Pending {factor} does not match its recipe.')
        _positive_int(record.get('device'), 'pending device', minimum=1 if project['settings']['device_mode'] else 0)
        _positive_int(record.get('slot'), 'pending slot')
    if len(pending_batch_ids) > 1:
        raise ValueError('Only one pending batch is supported.')
    if pending:
        settings = project['settings']
        feasible_schedule(pd.DataFrame(pending), settings)
        occupied = set()
        device_groups = {}
        for record in pending:
            position = (record['device'], record['slot'])
            if position in occupied:
                raise ValueError('Two pending tubes occupy the same device slot.')
            occupied.add(position)
            if settings['device_mode']:
                if record['device'] > settings['devices'] or record['slot'] > settings['slots_per_device']:
                    raise ValueError('Pending device/slot exceeds hardware capacity.')
                group = (record['current_density'], record['temperature'] if settings['share_temperature'] else None)
                if record['device'] in device_groups and device_groups[record['device']] != group:
                    raise ValueError('A pending device contains incompatible shared operating settings.')
                device_groups[record['device']] = group
            elif record['device'] != 0:
                raise ValueError('Free-pool pending tubes must use unassigned device=0.')
    observations = project['observations']
    if not all(isinstance(r, dict) for r in observations):
        raise ValueError('Every observation must be an object.')
    normalised = _normalise_curves(pd.DataFrame(observations), conditions) if observations else []
    observed_ids = {r['tube_id'] for r in normalised}
    if pending_ids & observed_ids:
        raise ValueError('A tube cannot be both measured and pending.')
    if pending_recipes & {r['recipe_id'] for r in normalised}:
        raise ValueError('Automatically proposed pending recipes cannot already be measured.')
    batch_lookup = {}
    for batch in project['batches']:
        if not isinstance(batch, dict):
            raise ValueError('Every batch must be an object.')
        bid = _text(batch.get('batch_id'), 'batch_id')
        if bid in batch_lookup or batch.get('status') not in {'pending', 'completed'}:
            raise ValueError('Batch IDs must be unique, with pending/completed status.')
        tube_ids = batch.get('tube_ids')
        if not isinstance(tube_ids, list) or not tube_ids or not all(isinstance(t, str) and t for t in tube_ids) or len(set(tube_ids)) != len(tube_ids):
            raise ValueError('Batch tube_ids must be a list of unique nonempty strings.')
        batch_lookup[bid] = batch
    by_batch = {}
    tube_batch = {}
    for record in observations + pending:
        bid = record.get('batch_id')
        if bid not in batch_lookup:
            raise ValueError('Every tube must reference a known batch.')
        if record['tube_id'] in tube_batch and tube_batch[record['tube_id']] != bid:
            raise ValueError('Each physical tube must belong to exactly one batch.')
        tube_batch[record['tube_id']] = bid
        by_batch.setdefault(bid, set()).add(record['tube_id'])
    for bid, batch in batch_lookup.items():
        if set(batch['tube_ids']) != by_batch.get(bid, set()):
            raise ValueError('Batch tube list and stored tube records disagree.')
        is_pending = bid in pending_batch_ids
        if (batch['status'] == 'pending') != is_pending:
            raise ValueError('Batch status disagrees with pending tubes.')
    # Scheduling is checked at proposal time. Existing recorded batches are not
    # retroactively invalidated when a user imports historic device arrangements.
    return None


def update_settings(project, overrides):
    """Change validated settings between batches, keeping an immutable audit trail."""
    validate_project(project)
    if project['pending']:
        raise ValueError('Complete the pending batch before changing its experiment settings.')
    if not isinstance(overrides, dict):
        raise ValueError('Settings overrides must be an object.')
    updated = deepcopy(project['settings'])
    overrides = deepcopy(overrides)
    if 'inventory' in overrides and isinstance(overrides['inventory'], dict):
        updated['inventory'].update(overrides.pop('inventory'))
    updated.update(overrides)
    _validate_settings(updated)
    result = deepcopy(project)
    result['settings'] = updated
    result['revision'] += 1
    result['updated_at'] = _now()
    result.setdefault('settings_history', []).append({
        'before': deepcopy(project['settings']), 'after': deepcopy(updated),
        'revision': result['revision'], 'updated_at': result['updated_at'],
    })
    validate_project(result)
    return result


def _feasibility_callback(conditions, settings):
    """Exact scheduler predicate without building DataFrames per candidate.

    Each operating group needs ceil(group size / slots) devices. Counts and
    setting signatures are precomputed, and at most 4096 subset checks cached.
    """
    categories = conditions['electrode'].tolist()
    keys = ['current_density'] + (['temperature'] if settings['share_temperature'] else [])
    groups = list(map(tuple, conditions[keys].to_numpy(dtype=float)))
    slots, devices = settings['slots_per_device'], settings['devices']
    inventory = settings['inventory']

    @lru_cache(maxsize=4096)
    def check(indices):
        if len(set(indices)) != len(indices) or any(i < 0 or i >= len(categories) for i in indices):
            return False
        if not settings['device_mode']:
            return True
        if not settings['equal_area_confirmed']:
            return False
        counts = Counter(categories[i] for i in indices)
        if any(counts[e] > inventory[e] for e in counts):
            return False
        sizes = Counter(groups[i] for i in indices)
        return sum((size + slots - 1) // slots for size in sizes.values()) <= devices

    return lambda indices: check(tuple(sorted(int(i) for i in indices)))


def _initial_selection(conditions, q, settings, seed):
    method = settings['initial_method']
    # Exact shared initializer in the unconstrained pool, and for the complete
    # first-week device plan. Capacity-limited real hardware keeps v7's explicit
    # feasible adaptation below and records the reduced size.
    if not settings['device_mode'] or (method == 'planned_week1' and q == 12):
        from curve_opt.runner import initial_selection
        return initial_selection(conditions, {'initial_n': q, 'initialization': method,
            'domain': 'device' if settings['device_mode'] else 'free', 'settings': settings}, seed)
    if method == 'planned_week1':
        preferred = list(planned_week1_indices(conditions))
        coverage = True
    else:
        preferred = list(initial_indices(conditions, min(q, len(conditions)), seed=seed, method=method))
        coverage = method.startswith('coverage_')
    rng = np.random.default_rng(seed)
    preferred_set = set(preferred)
    ordering = preferred + [int(i) for i in rng.permutation(len(conditions)) if int(i) not in preferred_set]
    active = [e for e in ELECTRODES if e in set(conditions.electrode)]
    if coverage and q < len(active):
        raise ValueError('The requested initial batch is too small to cover every electrode.')
    selected = []
    allowed = _feasibility_callback(conditions, settings)
    if coverage:
        # Preserve each method's preferred order but cover every electrode before
        # filling extras. Shared-device constraints may require a common group.
        for electrode in active:
            for index in ordering:
                if conditions.iloc[index]['electrode'] == electrode and allowed(selected + [index]):
                    selected.append(index)
                    break
            else:
                # A common operating group provides a deterministic feasible
                # fallback in the full factorial space, without changing any
                # future batch's allocation rule.
                selected = []
                group_cols = ['current_density'] + (['temperature'] if settings['share_temperature'] else [])
                for anchor in ordering:
                    row = conditions.iloc[anchor]
                    group = conditions
                    for column in group_cols:
                        group = group[group[column] == row[column]]
                    core = []
                    for e in active:
                        candidates = [i for i in ordering if i in group.index and conditions.iloc[i]['electrode'] == e]
                        if not candidates:
                            break
                        core.append(candidates[0])
                    if len(core) == len(active) and allowed(core):
                        selected = core
                        break
                if not selected:
                    raise ValueError('No electrode-covering initialization was found under the device constraints; adjust settings or supply a feasible space.')
                break
    for index in ordering:
        if len(selected) == q:
            break
        if index not in selected and allowed(selected + [index]):
            selected.append(index)
    if not selected:
        raise ValueError('No feasible initial tube was found.')
    if coverage and {conditions.iloc[i]['electrode'] for i in selected} != set(active):
        raise ValueError('Initialization failed electrode coverage; no project changes were made.')
    return selected


def propose_project(project):
    """Return a new state with one full pending batch; never reveal any truth."""
    validate_project(project)
    if project['pending']:
        raise ValueError('Complete the pending batch before requesting another proposal.')
    settings = project['settings']
    if settings['device_mode'] and not settings['equal_area_confirmed']:
        raise ValueError('Confirm equal effective immersed areas before sharing a current-density setting across a device. Shared current is not automatically shared current density.')
    conditions = _condition_frame(project)
    observed_recipes = {r['recipe_id'] for r in project['observations']}
    remaining = conditions[~conditions.recipe_id.isin(observed_recipes)].reset_index(drop=True)
    if remaining.empty:
        raise ValueError('All recipes have already been measured.')
    initial = not project['observations']
    requested = settings['initial_n'] if initial else settings['batch_size']
    capacity = maximum_tubes(settings) if settings['device_mode'] else len(remaining)
    q = min(requested, capacity, len(remaining))
    if q < 1:
        raise ValueError('No available tube capacity remains.')
    round_number = len(project['batches']) + 1
    seed = int((project['seed'] + 100003 * round_number) % (2**31 - 1))
    diagnostics = {'requested_tubes': requested, 'capacity': capacity, 'candidate_count': len(remaining),
                   'requested_model': settings['model'], 'policy': settings['policy'],
                   'first_batch': initial, 'post_initial_electrode_quotas': False,
                   'yield_se_used_as_likelihood_noise': False}
    if initial:
        selected = _initial_selection(remaining, q, settings, int(project['seed']))
        diagnostics['initial_method'] = settings['initial_method']
        diagnostics['selection_note'] = 'Initialization may be adjusted for shared-device settings and inventory.'
    else:
        from v12opt.strategy import propose_batch
        observations = _normalise_curves(pd.DataFrame(project['observations']), conditions)
        # Canonical physical order is batches then their selected tube order,
        # not random UUID lexical order. This matches fixed-table runner arrays.
        tube_order = {tube: i for i, tube in enumerate(t for batch in project['batches'] for t in batch['tube_ids'])}
        observations.sort(key=lambda r: (tube_order[r['tube_id']], r['nominal_time']))
        lookup = conditions.set_index('recipe_id')
        # Each observation uses its actual sampling time. Prediction/selection
        # still targets the nominal five-point grid.
        train_X = np.stack([encode(lookup.loc[[r['recipe_id']]].reset_index(), times=np.array([r['actual_time']]))[0, 0]
                            for r in observations])
        train_y = np.array([r['yield_percent'] for r in observations], dtype=float)
        baseline_ids = list(dict.fromkeys(r['recipe_id'] for r in observations))
        baseline_frame = conditions.set_index('recipe_id').loc[baseline_ids].reset_index()
        callback = _feasibility_callback(remaining, settings) if settings['device_mode'] else None
        selected, strategy_diagnostics = propose_batch(
            train_X=train_X, train_y=train_y, tube_ids=[r['tube_id'] for r in observations],
            candidate_X=encode(remaining), X_baseline=encode(baseline_frame).reshape(-1, 7),
            q=q, settings={key: settings[key] for key in ('model','policy','fit_steps','mc_samples','tau_pp','chunk_size','fit_method','polish_evals')},
            seed=seed, allowed_callback=callback)
        diagnostics['model'] = deepcopy(strategy_diagnostics['fit'])
        diagnostics['acquisition'] = deepcopy(strategy_diagnostics['acquisition'])
        diagnostics['strategy'] = deepcopy(strategy_diagnostics['strategy'])
        if 'strategy_components' in strategy_diagnostics:
            diagnostics['strategy_components'] = deepcopy(strategy_diagnostics['strategy_components'])
        diagnostics['fit_seconds'] = strategy_diagnostics['fit_seconds']
        diagnostics['acquisition_seconds'] = strategy_diagnostics['acquisition_seconds']
        if 'selected_forecast' in strategy_diagnostics:
            diagnostics['selected_forecast'] = deepcopy(strategy_diagnostics['selected_forecast'])
            diagnostics['forecast_seconds'] = strategy_diagnostics.get('forecast_seconds')
    selected = [int(i) for i in selected]
    if not selected or len(set(selected)) != len(selected) or len(selected) > q or min(selected) < 0 or max(selected) >= len(remaining):
        raise ValueError('Proposal returned invalid recipe indices; no project changes were made.')
    chosen = remaining.iloc[selected].reset_index(drop=True)
    schedule = feasible_schedule(chosen.copy(), settings)
    if len(schedule) != len(chosen):
        raise ValueError('Scheduler returned an incomplete batch.')
    if 'recipe_id' in schedule and list(schedule.recipe_id) != list(chosen.recipe_id):
        raise ValueError('Scheduler changed recipe ordering; proposal was rejected.')
    diagnostics['selected_tubes'] = len(selected)
    diagnostics['capacity_capped'] = q < requested
    diagnostics['feasibility_reduced_batch'] = len(selected) < q
    result = deepcopy(project)
    batch_id = uuid.uuid4().hex
    pending = []
    for i, row in enumerate(chosen.to_dict('records')):
        record = dict(row)
        record.update({'tube_id': uuid.uuid4().hex, 'batch_id': batch_id,
                       'device': int(schedule.iloc[i]['device']), 'slot': int(schedule.iloc[i]['slot'])})
        pending.append(record)
    result['pending'] = pending
    result['batches'].append({'batch_id': batch_id, 'status': 'pending',
                              'tube_ids': [r['tube_id'] for r in pending],
                              'created_at': _now(), 'diagnostics': diagnostics,
                              'settings': deepcopy(settings), 'proposal_seed': seed})
    result['last_diagnostics'] = diagnostics
    result['revision'] += 1
    result['updated_at'] = _now()
    validate_project(result)
    return result


def feedback_template(project):
    """Return five blank measurement rows for every pending physical tube."""
    validate_project(project)
    columns = ['tube_id', 'recipe_id', 'nominal_time', 'actual_time', 'yield_percent', 'yield_se']
    return pd.DataFrame([{'tube_id': r['tube_id'], 'recipe_id': r['recipe_id'], 'nominal_time': float(t),
                          'actual_time': float(t), 'yield_percent': None, 'yield_se': None}
                         for r in project['pending'] for t in TIMES], columns=columns)


def observe_project(project, frame):
    """Commit the entire pending batch or reject it without changing the input."""
    validate_project(project)
    if not project['pending']:
        raise ValueError('There is no pending batch.')
    expected = {r['tube_id']: r['recipe_id'] for r in project['pending']}
    records = _normalise_curves(frame, _condition_frame(project), expected=expected)
    batch_id = project['pending'][0]['batch_id']
    for record in records:
        record.update({'batch_id': batch_id, 'source': 'feedback'})
    result = deepcopy(project)
    result['observations'].extend(records)
    result['pending'] = []
    for batch in result['batches']:
        if batch['batch_id'] == batch_id:
            batch['status'] = 'completed'
            batch['completed_at'] = _now()
    result['revision'] += 1
    result['updated_at'] = _now()
    validate_project(result)
    return result


def import_history(project, frame):
    """Import complete historical curves, including independently identified replicates."""
    validate_project(project)
    if project['pending']:
        raise ValueError('Complete the pending batch before importing historical measurements.')
    records = _normalise_curves(frame, _condition_frame(project))
    old_tubes = {r['tube_id'] for r in project['observations']}
    new_tubes = {r['tube_id'] for r in records}
    if old_tubes & new_tubes:
        raise ValueError(f'Historical tube IDs already exist: {sorted(old_tubes & new_tubes)}')
    batch_id = uuid.uuid4().hex
    for record in records:
        record.update({'batch_id': batch_id, 'source': 'history'})
    result = deepcopy(project)
    result['observations'].extend(records)
    result['batches'].append({'batch_id': batch_id, 'status': 'completed', 'source': 'history',
                              'tube_ids': list(dict.fromkeys(frame['tube_id'].astype(str).tolist())), 'created_at': _now(), 'completed_at': _now()})
    result['revision'] += 1
    result['updated_at'] = _now()
    validate_project(result)
    return result


def migrate_legacy_project(project):
    """Validate v7/v9/v10/v11, then create a v12 identity without altering source data."""
    source_schema = project.get('schema') if isinstance(project, dict) else None
    if source_schema == 'curve-project-v7-rebuilt':
        from curve_opt.real import validate_project as validate_old
    elif source_schema == 'curve-project-v9':
        from v9workbench.real import validate_project as validate_old
    elif source_schema == 'curve-project-v10':
        from v10workbench.real import validate_project as validate_old
    elif source_schema == 'curve-project-v11':
        from v11workbench.real import validate_project as validate_old
    else:
        raise ValueError('Only explicit v7, v9, v10 or v11 projects can be migrated.')
    validate_old(project)
    result = deepcopy(project)
    result['schema'] = SCHEMA
    result['migrated_from'] = {'schema': source_schema, 'project_id': project['project_id'],
                               'revision': project['revision']}
    result['project_id'] = uuid.uuid4().hex
    result['revision'] = 0
    result['name'] += ' (v12 copy)'
    result['settings'].setdefault('tau_pp', 0.5)
    result['settings'].setdefault('chunk_size', 32)
    result['settings'].setdefault('fit_method', 'adam')
    result['settings'].setdefault('polish_evals', 0)
    for change in result.get('settings_history', []):
        for side in ('before', 'after'):
            change[side].setdefault('tau_pp', 0.5)
            change[side].setdefault('chunk_size', 32)
            change[side].setdefault('fit_method', 'adam')
            change[side].setdefault('polish_evals', 0)
    result['created_at'] = result['updated_at'] = _now()
    result['provenance'] = {**result.get('provenance', {}), 'migrated_to': 'v12',
                            'legacy_batch_diagnostics_preserved': True}
    validate_project(result)
    return result
