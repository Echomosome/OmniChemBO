from dataclasses import dataclass
import hashlib, json
import numpy as np
import pandas as pd

@dataclass
class Space:
    frame: pd.DataFrame
    schema: dict
    def __post_init__(self):
        self.frame = self.frame.copy().reset_index(drop=True)
        self.group_col = self.schema['group_col']
        self.block_col = self.schema.get('block_col')
        factors = self.schema['factors']
        required = ['experiment_id'] + factors
        if {'yield','true_yield','reference_yield','response','target'} & set(self.frame.columns):
            raise ValueError('Outcome columns are forbidden in condition input')
        if set(self.frame.columns) != set(required):
            raise ValueError('Condition table must contain only experiment_id and declared factors; labels/metadata belong elsewhere')
        if self.frame.isna().any().any(): raise ValueError('Missing conditions')
        self.frame.experiment_id = self.frame.experiment_id.astype(str)
        if self.frame.experiment_id.duplicated().any() or self.frame.duplicated(factors).any():
            raise ValueError('Duplicate condition: use distinct measurement_id for replicate observations')
        self.levels = sorted(self.frame[self.group_col].astype(str).unique())
        self.codes = pd.Categorical(self.frame[self.group_col].astype(str), categories=self.levels).codes
        arrays, self.transforms = [], {}
        for c in factors:
            if c == self.group_col: continue
            if c in self.schema.get('categorical', []):
                vals = sorted(self.frame[c].astype(str).unique())
                a = np.eye(len(vals))[pd.Categorical(self.frame[c].astype(str), categories=vals).codes]
                self.transforms[c] = {'levels': vals}
            else:
                v = pd.to_numeric(self.frame[c], errors='raise').to_numpy(float)
                if not np.isfinite(v).all(): raise ValueError('Nonfinite feature')
                lo, hi = float(v.min()), float(v.max())
                self.transforms[c] = {'min': lo, 'max': hi}
                a = ((v-lo)/(hi-lo))[:, None] if hi > lo else np.empty((len(v),0))
            arrays.append(a)
        self.z = np.concatenate(arrays, axis=1)
        if self.z.shape[1] == 0: raise ValueError('Need at least one varying condition besides material')
        self.onehot = np.column_stack([self.z, np.eye(len(self.levels))[self.codes]])
        self.mixed = np.column_stack([self.z, self.codes])
        self.ids = self.frame.experiment_id.tolist()
        self.index = {s:i for i,s in enumerate(self.ids)}
        self.blocks = self.frame[self.block_col].astype(str).to_numpy() if self.block_col else np.full(len(self.ids),'all')
        self.groups = self.frame[self.group_col].astype(str).to_numpy()
        self.fingerprint = hashlib.sha256((self.frame.to_csv(index=False)+json.dumps(self.schema,sort_keys=True)).encode()).hexdigest()
