"""Candidate construction is outcome-blind; outcomes live in a separate return value."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from unified_opt.data import encode_conditions
from reaction_opt.data import ROLE_FILES

ROOT = Path(__file__).resolve().parents[1]
FIXED = {'direct_arylation': [], 'suzuki': ['Electrophile_SMILES', 'Nucleophile_SMILES'],
         'aryl_amination': ['Aryl_halide_SMILES']}
FACTORS = {'direct_arylation': ['Ligand_SMILES','Base_SMILES','Solvent_SMILES','Concentration','Temp_C'],
           'suzuki': ['Ligand_SMILES','Base_SMILES','Solvent_SMILES'],
           'aryl_amination': ['Ligand_SMILES','Base_SMILES','Additive_SMILES']}

@lru_cache(None)
def raw(family):
    return pd.read_csv(ROOT/'data'/'raw'/family/'experiment_index.csv')

@lru_cache(None)
def task_catalog():
    tasks=[]
    for family, fixed in FIXED.items():
        df=raw(family)
        keys=[()] if not fixed else list(df[fixed].drop_duplicates().sort_values(fixed).itertuples(index=False,name=None))
        for j,key in enumerate(keys):
            selected=df
            for col,val in zip(fixed,key): selected=selected[selected[col]==val]
            task=f'{family}__s{j:02d}'
            # Fixed task split, chosen without yield information. No tuning across this split.
            stage='development' if (family=='suzuki' and j<3) or (family=='aryl_amination' and j<4) else 'validation'
            tasks.append(dict(task=task,family=family,fixed_substrates=dict(zip(fixed,key)),n=len(selected),split=stage))
    return tasks

@lru_cache(None)
def load_task(task, encoding='onehot'):
    meta=next((m for m in task_catalog() if m['task']==task),None)
    if meta is None: raise ValueError('Unknown fixed-substrate task')
    family=meta['family']; df=raw(family).copy()
    for col,val in meta['fixed_substrates'].items(): df=df[df[col]==val]
    factors=FACTORS[family]
    df=df.sort_values(factors).reset_index(drop=True)
    y=df['yield'].to_numpy(float).copy()
    if not np.isfinite(y).all() or np.ptp(y)<=0: raise ValueError('Invalid reference outcomes')
    cond=df[['entry']+factors].rename(columns={'entry':'experiment_id'})
    cond['experiment_id']=family+'_'+cond.experiment_id.astype(str)
    schema=dict(factors=factors,group_col='Ligand_SMILES',block_col=None,
                categorical=[c for c in factors if not pd.api.types.is_numeric_dtype(df[c])])
    cols=[r for r,_ in ROLE_FILES[family]]
    if family=='direct_arylation': cols+=['Concentration','Temp_C']
    space=encode_conditions(cond,schema,encoding,df[cols].copy(),family)
    meta={**meta,'encoding':encoding,'feature_count':space.z.shape[1],
          'feature_names':space.feature_names,'role_dims':space.role_dims,
          'encoding_hash':space.fingerprint,'source_sha256':hashlib.sha256((ROOT/'data'/'raw'/family/'experiment_index.csv').read_bytes()).hexdigest(),
          'constant_substrate_descriptors_removed':True,'electrode_equivalence':False}
    return space,y,meta


def initialization_features(task):
    """Same OHE+minmax physical-condition representation for every model."""
    space,_,_=load_task(task,'onehot')
    return space.ids,space.z.copy()
