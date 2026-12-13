"""Join by identity, preserve recommendation order, never reveal unmeasured labels."""
import html
import pandas as pd
LABELS={'experiment_id':'实验编号','Ligand_SMILES':'配体（SMILES）','Base_SMILES':'碱（SMILES）','Solvent_SMILES':'溶剂（SMILES）','Additive_SMILES':'添加剂（SMILES）','Electrophile_SMILES':'固定亲电体（SMILES）','Nucleophile_SMILES':'固定亲核体（SMILES）','Aryl_halide_SMILES':'固定芳基卤化物（SMILES）','Concentration':'浓度 / M','Temp_C':'温度 / °C','yield':'实测产率 / %','measurement_id':'测量编号'}

def detail(frame,ids,observations=(),fixed=None):
    f=frame.copy();f.experiment_id=f.experiment_id.astype(str);ids=list(map(str,ids))
    if f.experiment_id.duplicated().any() or not set(ids)<=set(f.experiment_id):raise ValueError('条件编号无法唯一对应原始条件表。')
    out=f.set_index('experiment_id').loc[ids].reset_index()
    for key,value in (fixed or {}).items():
        if key not in out:out[key]=value
    if observations:
        obs=pd.DataFrame(observations);obs.experiment_id=obs.experiment_id.astype(str)
        cols=[c for c in ['experiment_id','measurement_id','yield','yield_se'] if c in obs]
        out=out.merge(obs[cols],on='experiment_id',how='left',validate='one_to_one',sort=False)
    return out

def hover(frame):
    return {str(r['experiment_id']):'<br>'.join(f'{html.escape(LABELS.get(k,k))}：{html.escape(str(v))}' for k,v in r.items()) for r in frame.to_dict('records')}

def fixed_of(dataset):return next(iter(dataset['spaces'].values()))['schema'].get('fixed_conditions',{})
