"""Build encodings on identical candidates, without accessing outcomes.

The structure GP sees the same chemical feature matrix as the ordinary GP,
plus the group index used ONLY as covariance metadata, never ordinal distance.
"""
import hashlib
import json
import numpy as np
import pandas as pd
from lab_opt.space import Space
from lab_opt.datasets import public_cube, ROOT
from reaction_opt.data import nature_descriptors, encode_frame, ROLE_FILES


def encode_conditions(frame, schema, encoding, descriptor_rows=None, family=None):
    space = Space(frame, schema)
    if encoding == 'onehot':
        original = encode_frame(frame, {c: {'type': 'categorical' if c in schema['categorical'] else 'numeric'}
                                       for c in schema['factors']})
        x, roles, names = original.x, original.groups, original.feature_names
    elif encoding == 'dft':
        if descriptor_rows is None or family not in ROLE_FILES:
            raise ValueError('DFT requires explicit condition-only molecular lookup rows and family')
        if len(descriptor_rows) != len(frame):
            raise ValueError('Descriptor rows must align with candidate IDs')
        # No yields or ID metadata may enter the legacy descriptor constructor.
        if set(descriptor_rows.columns) != {r for r, _ in ROLE_FILES[family]} | (
                {'Concentration', 'Temp_C'} if family == 'direct_arylation' else set()):
            raise ValueError('Unexpected/missing descriptor columns, including possible labels')
        x, roles, names = nature_descriptors(descriptor_rows, family)
    else:
        raise ValueError('encoding must be onehot or dft')
    if not np.isfinite(x).all() or x.shape[1] == 0:
        raise ValueError('No finite varying features')
    if len({tuple(row) for row in x}) != len(x):
        raise ValueError('Encoding collapses distinct conditions; cannot silently compare')
    # Important: no implicit one-hot append to DFT. Both architectures get X.
    space.z = np.asarray(x, dtype=float)
    space.onehot = space.z.copy()  # legacy GP interface name, not encoding claim
    space.mixed = np.column_stack([space.z, space.codes])
    space.encoding, space.feature_names, space.role_dims = encoding, names, roles
    payload = json.dumps({'base': space.fingerprint, 'encoding': encoding,
                          'names': names, 'roles': roles}, sort_keys=True).encode()
    space.fingerprint = hashlib.sha256(payload + space.z.tobytes()).hexdigest()
    return space


def load_window(task, encoding):
    original, truth, meta = public_cube(task)
    family = meta['family']
    raw = pd.read_csv(ROOT / 'data' / 'raw' / family / 'experiment_index.csv')
    # Drop labels before selecting descriptor lookup rows; alignment uses IDs.
    raw = raw.drop(columns='yield')
    raw['experiment_id'] = family + '_' + raw['entry'].astype(str)
    raw = raw.set_index('experiment_id').loc[original.ids]
    cols = [r for r, _ in ROLE_FILES[family]]
    if family == 'direct_arylation': cols += ['Concentration', 'Temp_C']
    space = encode_conditions(original.frame, original.schema, encoding,
                              raw[cols].reset_index(drop=True), family)
    meta = {**meta, 'encoding': encoding, 'feature_count': space.z.shape[1],
            'feature_names': space.feature_names, 'role_dims': space.role_dims,
            'encoding_hash': space.fingerprint,
            'group_identity_is_covariance_metadata': True}
    return space, truth, meta


def from_descriptor_table(frame, schema, features, roles):
    """Real-project adapter for externally computed descriptors, not a DFT solver.

roles is {role_name: [feature_column, ...]}. All inputs are condition-only.
Constant features are removed and remaining values min-max scaled over known
candidates. Unlike the historical adapter, no correlation filtering is done.
"""
    space = Space(frame, schema)
    forbidden = {'yield', 'true_yield', 'reference_yield', 'response', 'target'}
    if forbidden & {str(c).lower() for c in features.columns}:
        raise ValueError('Outcome columns forbidden in descriptor table')
    f = features.copy()
    if 'experiment_id' not in f: raise ValueError('Descriptor IDs required')
    f.experiment_id = f.experiment_id.astype(str)
    if f.experiment_id.duplicated().any() or set(f.experiment_id) != set(space.ids):
        raise ValueError('Descriptors must cover exactly the unique candidate IDs')
    names = [c for c in f if c != 'experiment_id']
    declared = sum(roles.values(), [])
    if len(declared) != len(set(declared)) or set(declared) != set(names):
        raise ValueError('Each feature must belong to exactly one declared role')
    f = f.set_index('experiment_id').loc[space.ids, names].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(f.to_numpy(float)).all(): raise ValueError('Nonfinite descriptor')
    f = f.loc[:, f.max() > f.min()]
    if f.empty: raise ValueError('All descriptors constant')
    lo, hi = f.min(), f.max()
    x = ((f - lo) / (hi - lo)).to_numpy(float)
    if len({tuple(r) for r in x}) != len(x): raise ValueError('Descriptors collapse distinct candidates')
    space.z, space.onehot = x, x.copy()
    space.mixed = np.column_stack([x, space.codes])
    space.encoding = 'supplied_descriptors'
    space.feature_names = list(f.columns)
    space.role_dims = [[space.feature_names.index(c) for c in cols if c in f] for cols in roles.values()]
    space.role_dims = [g for g in space.role_dims if g]
    space.transforms['descriptors'] = {'min': lo.to_dict(), 'max': hi.to_dict(), 'roles': roles}
    payload = json.dumps({'base': space.fingerprint, 'names': space.feature_names,
                          'roles': space.role_dims, 'encoding': space.encoding}, sort_keys=True).encode()
    space.fingerprint = hashlib.sha256(payload + x.tobytes()).hexdigest()
    return space
