"""Condition-only optimizer inputs and separately loaded benchmark outcomes."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import inspect
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
BH_GROUPS = [
    ['FC(F)(F)c1ccc(Cl)cc1', 'FC(F)(F)c1ccc(Br)cc1', 'FC(F)(F)c1ccc(I)cc1'],
    ['COc1ccc(Cl)cc1', 'COc1ccc(Br)cc1', 'COc1ccc(I)cc1'],
    ['CCc1ccc(Cl)cc1', 'CCc1ccc(Br)cc1', 'CCc1ccc(I)cc1'],
    ['Clc1ccccn1', 'Brc1ccccn1', 'Ic1ccccn1'],
    ['Clc1cccnc1', 'Brc1cccnc1', 'Ic1cccnc1'],
]
ROLE_FILES = {
    'suzuki': [('Electrophile_SMILES','electrophile_dft'), ('Nucleophile_SMILES','nucleophile_dft'),
               ('Base_SMILES','base_dft'), ('Ligand_SMILES','ligand-boltzmann_dft'), ('Solvent_SMILES','solvent_dft')],
    'aryl_amination': [('Aryl_halide_SMILES','aryl_halide_dft'), ('Additive_SMILES','additive_dft'),
                      ('Base_SMILES','base_dft'), ('Ligand_SMILES','ligand-Pd(0)_dft')],
    'direct_arylation': [('Base_SMILES','base_dft'), ('Ligand_SMILES','ligand-boltzmann_dft'), ('Solvent_SMILES','solvent_dft')],
}
DROP_SUBSTRINGS = ['entry','vibration','correlation','Rydberg','correction','atom_number','E-M_angle','MEAN','STDEV']

@dataclass
class Space:
    frame: pd.DataFrame
    x: np.ndarray
    groups: list[list[int]]
    feature_names: list[str]
    raw_x: np.ndarray
    categorical_indices: list[int]
    encoding: str = 'onehot'

    def __post_init__(self):
        if 'yield' in self.frame.columns:
            raise ValueError('Space must not contain hidden yields')
        self.frame = self.frame.copy()
        self.frame['experiment_id'] = self.frame['experiment_id'].astype(str)
        if self.frame.experiment_id.duplicated().any():
            raise ValueError('Duplicate experiment_id')
        if not np.isfinite(self.x).all():
            raise ValueError('Nonfinite condition features')
        self.id_to_index = {v: i for i, v in enumerate(self.frame.experiment_id)}

    @property
    def fingerprint(self):
        info=json.dumps({'ids':self.frame.experiment_id.tolist(),'names':self.feature_names,
                         'groups':self.groups,'encoding':self.encoding},sort_keys=True).encode()
        return hashlib.sha256(info+np.ascontiguousarray(self.x,dtype=np.float64).tobytes()
                              +np.ascontiguousarray(self.raw_x,dtype=np.float64).tobytes()).hexdigest()

    def subset(self, indices):
        indices = np.asarray(indices, dtype=int)
        return Space(self.frame.iloc[indices].reset_index(drop=True), self.x[indices], self.groups,
                     self.feature_names, self.raw_x[indices], self.categorical_indices, self.encoding)

def encode_frame(frame: pd.DataFrame, schema: dict | None = None) -> Space:
    frame = frame.copy().reset_index(drop=True)
    if 'experiment_id' not in frame or 'yield' in frame:
        raise ValueError('Condition table requires experiment_id and must exclude yield')
    if frame.isna().any().any():
        raise ValueError('Missing condition values are not supported in this protocol')
    arrays, raw, names, groups, categorical = [], [], [], [], []
    cursor = 0
    schema = schema or {}
    factors = [c for c in frame if c != 'experiment_id']
    if not factors:
        raise ValueError('At least one condition column is required')
    if frame.duplicated(factors).any():
        raise ValueError('Duplicate condition combinations: use measurement_id for replicate measurements')
    for j, col in enumerate(factors):
        spec = schema.get(col, {})
        kind = spec.get('type') if isinstance(spec, dict) else spec
        is_num = kind == 'numeric' or (kind is None and pd.api.types.is_numeric_dtype(frame[col]))
        if is_num:
            a = pd.to_numeric(frame[col], errors='raise').to_numpy(float)
            width = a.max() - a.min()
            z = ((a - a.min()) / width if width else np.zeros_like(a))[:, None]
            raw.append(a)
            fn = [col]
        else:
            values = frame[col].astype(str)
            levels = sorted(values.unique())
            codes = pd.Categorical(values, categories=levels).codes
            z = np.eye(len(levels), dtype=float)[codes]
            raw.append(codes.astype(float))
            categorical.append(j)
            fn = [f'{col}={v}' for v in levels]
        arrays.append(z)
        groups.append(list(range(cursor, cursor + z.shape[1])))
        cursor += z.shape[1]
        names.extend(fn)
    return Space(frame, np.concatenate(arrays, axis=1), groups, names,
                 np.stack(raw, axis=1), categorical)

def nature_descriptors(raw: pd.DataFrame, family: str):
    """Match the author's notebook order, minmax scaling and greedy |r|<.95 filter.

    Uses condition features only. No yield column is accepted here.
    """
    if 'yield' in raw:
        raise ValueError('Descriptor construction cannot access yields')
    blocks = []
    for role, filename in ROLE_FILES[family]:
        table = pd.read_csv(ROOT / 'data' / 'raw' / family / f'{filename}.csv')
        key = next(c for c in table if c.lower() == role.lower())
        if table[key].duplicated().any():
            raise ValueError(f'Ambiguous descriptor lookup {filename}')
        indexed = table.set_index(key)
        block = indexed.loc[raw[role]].reset_index(drop=True)
        block.columns = [f'{role}__{c}' for c in block]
        blocks.append(block)
    if family == 'direct_arylation':
        blocks.append(raw[['Concentration','Temp_C']].reset_index(drop=True))
    df = pd.concat(blocks, axis=1)
    df = df.select_dtypes(include=[np.number])
    df = df.loc[:, (df.nunique(dropna=False) > 1)]
    df = df[[c for c in df if not any(s in c for s in DROP_SUBSTRINGS)]]
    if not np.isfinite(df.to_numpy(float)).all():
        raise ValueError('Nonfinite DFT descriptor; no silent imputation permitted')
    # sklearn's handling of numerically near-constant columns is part of the
    # reference preprocessing; algebraic (x-min)/(max-min) is not equivalent.
    df = pd.DataFrame(MinMaxScaler().fit_transform(df),columns=df.columns)
    corr = df.corr().abs().to_numpy()
    keep = []
    for i in range(len(df.columns)):
        if np.all(corr[keep, i] < .95):
            keep.append(i)
    df = df.iloc[:, keep]
    groups = []
    for role, _ in ROLE_FILES[family]:
        g = [j for j,c in enumerate(df) if c.startswith(role+'__')]
        if g: groups.append(g)
    for c in ['Concentration','Temp_C']:
        if c in df: groups.append([list(df.columns).index(c)])
    return df.to_numpy(float), groups, list(df.columns)

def load_task(task: str, encoding: str = 'onehot') -> tuple[Space, np.ndarray]:
    family = 'aryl_amination' if task.startswith('bh_') else {'suzuki':'suzuki','arylation':'direct_arylation'}[task]
    df = pd.read_csv(ROOT / 'data' / 'raw' / family / 'experiment_index.csv')
    if task.startswith('bh_'):
        group = BH_GROUPS[ord(task[-1]) - ord('a')]
        df = pd.concat([df[df.Aryl_halide_SMILES == smi] for smi in group], ignore_index=True)
    y = df.pop('yield').to_numpy(float)
    if not np.isfinite(y).all():
        raise ValueError('Missing or nonfinite measured yields')
    df = df.rename(columns={'entry':'experiment_id'}).reset_index(drop=True)
    df.experiment_id = task + '_' + df.experiment_id.astype(str)
    space = encode_frame(df)
    if encoding == 'dft':
        cache=ROOT/'data'/'encoded'/f'{task}_dft.npz'
        loaded=False
        if cache.exists():
            with np.load(cache,allow_pickle=False) as a:
                version=hashlib.sha256(inspect.getsource(nature_descriptors).encode()).hexdigest()
                if str(a['space_fingerprint'])==space.fingerprint and str(a['preprocessor_hash'])==version:
                    space.x=a['x'].copy();space.groups=json.loads(str(a['groups']))
                    space.feature_names=a['feature_names'].tolist();loaded=True
        if not loaded:space.x, space.groups, space.feature_names = nature_descriptors(df, family)
        space.encoding = 'dft'
    elif encoding != 'onehot':
        raise ValueError(f'Unknown encoding: {encoding}')
    return space, y

def verify_manifest():
    manifest = json.loads((ROOT / 'data' / 'manifest.json').read_text())
    for record in manifest['files']:
        actual = hashlib.sha256((ROOT / record['file']).read_bytes()).hexdigest()
        if actual != record['sha256']:
            raise ValueError(f'Changed source file: {record["file"]}')
    return manifest
