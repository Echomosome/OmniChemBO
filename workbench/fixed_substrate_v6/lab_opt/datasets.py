from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from .space import Space
ROOT=Path(__file__).resolve().parents[1]

def electro_space(include_pb=False):
    mats=['graphite','Ni','Sn']+(['Pb'] if include_pb else [])
    d=pd.DataFrame(product(mats,[20,25,30],[10,20,30],[20,30,40]),columns=['cathode','current_mA','tempol_molpct','MeCN_volpct'])
    d.insert(0,'experiment_id',[f'E{i:03d}' for i in range(len(d))])
    schema={'group_col':'cathode','block_col':'current_mA','factors':list(d.columns[1:]),'categorical':['cathode']}
    return Space(d,schema)

def synthetic(kind='shared',include_pb=False):
    s=electro_space(include_pb);x=s.z;g=s.codes
    rng=np.random.default_rng(721)
    if kind=='shared':
        base=62+18*np.sin(2.4*x[:,0])+10*x[:,1]-22*(x[:,2]-.5)**2
        y=base+np.array([0.,-8.,6.,2.])[:len(s.levels)][g]
    elif kind=='opposed':
        opt=np.array([[0.,0.,1.],[1.,1.,0.],[.5,0.,.5],[0.,1.,0.]])
        y=88-26*np.sum((x-opt[g])**2,axis=1)
    elif kind=='independent':
        y=np.zeros(len(g))
        for k in range(len(s.levels)):
            freq=rng.uniform(.8,5,(3,));phase=rng.uniform(-2,2,3)
            y[g==k]=55+20*np.sin(x[g==k]@freq+phase[0])+12*np.cos(x[g==k]@(freq[::-1])+phase[1])
    elif kind=='cliff':
        y=40+25*(x[:,0]>=.5)-20*(x[:,2]>.5)+8*x[:,1]-12*(g==1)+15*(g==2)*(x[:,0]==0)
    else:raise ValueError(kind)
    return s,np.clip(y,0,100),{'kind':'synthetic','scenario':kind,'not_chemical_measurements':True}

def public_cube(family):
    """Complete measured 3x3x3x3 cube, chosen by features only, no label ranking.
    Category blocking is a generic scheduling stress test, not electrode physics.
    """
    family,sep,window=family.partition('@');window=int(window) if sep else 0
    if window not in [0,1,2]:raise ValueError('Window must be 0, 1 or 2')
    d=pd.read_csv(ROOT/'data'/'raw'/family/'experiment_index.csv')
    choices={
      'direct_arylation':(['Ligand_SMILES','Base_SMILES','Concentration','Temp_C'],['Solvent_SMILES']),
      'suzuki':(['Ligand_SMILES','Base_SMILES','Solvent_SMILES','Nucleophile_SMILES'],['Electrophile_SMILES']),
      'aryl_amination':(['Ligand_SMILES','Base_SMILES','Additive_SMILES','Aryl_halide_SMILES'],[])}
    factors,fixed=choices[family]
    for c in fixed:d=d[d[c]==sorted(d[c].unique())[window%len(d[c].unique())]]
    for c in factors:
        levels=sorted(d[c].unique());start=(3*window)%len(levels)
        chosen=[levels[(start+i)%len(levels)] for i in range(3)]
        d=d[d[c].isin(chosen)]
    d=d.sort_values(factors).reset_index(drop=True)
    if len(d)!=81 or d.duplicated(factors).any() or any(d[c].nunique()!=3 for c in factors):
        raise ValueError('Selected cube is incomplete; cannot impute hidden yields')
    y=d['yield'].to_numpy(float)
    f=d[['entry']+factors].rename(columns={'entry':'experiment_id'})
    f.experiment_id=family+'_'+f.experiment_id.astype(str)
    schema={'factors':factors,'group_col':factors[0],'block_col':factors[1],
        'categorical':[c for c in factors if not pd.api.types.is_numeric_dtype(f[c])]}
    return Space(f,schema),y,{'kind':'measured_public_subset','family':family,'window':window,'fixed_rule':'sorted cyclic windows of 3 levels; no yield selection',
        'historically_seen_family':True,'electrode_equivalence':False}
