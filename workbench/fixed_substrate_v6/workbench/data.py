import hashlib
import json
import numpy as np
import pandas as pd
from lab_opt.space import Space
from unified_opt.data import load_window,encode_conditions,from_descriptor_table


def pack_space(space):
    return {'conditions':space.frame.to_dict('records'),'schema':space.schema,'x':space.z.tolist(),
            'roles':space.role_dims,'feature_names':space.feature_names,'encoding':space.encoding}


def unpack_space(d):
    s=Space(pd.DataFrame(d['conditions']),d['schema'])
    x=np.asarray(d['x'],dtype=float)
    if x.ndim!=2 or x.shape[0]!=len(s.ids) or not np.isfinite(x).all() or x.shape[1]<1:raise ValueError('无效特征矩阵。')
    names=d['feature_names'];roles=d['roles']
    if len(names)!=x.shape[1] or sorted(sum(roles,[]))!=list(range(x.shape[1])):raise ValueError('特征与组分映射不一致。')
    if {'yield','target','true_yield','response','reference_yield'} & {str(c).lower() for c in names}:raise ValueError('描述符不能包含产率。')
    s.z=s.onehot=x;s.mixed=np.column_stack([x,s.codes]);s.role_dims=roles;s.feature_names=names;s.encoding=d['encoding']
    s.fingerprint=hashlib.sha256(json.dumps(d,sort_keys=True,allow_nan=False).encode()).hexdigest()
    return s


def public_dataset(task):
    spaces={};truth=None
    for encoding in ['onehot','dft']:
        s,y,_=load_window(task,encoding);spaces[encoding]=pack_space(s)
        truth=dict(zip(s.ids,y.tolist()))
    return {'name':task,'spaces':spaces},truth


def custom_dataset(frame,schema,features=None,roles=None,name='自定义条件空间'):
    spaces={'onehot':pack_space(encode_conditions(frame,schema,'onehot'))}
    if features is not None:
        if roles is None:raise ValueError('提供描述符时必须同时提供 roles.json。')
        spaces['dft']=pack_space(from_descriptor_table(frame,schema,features,roles))
    return {'name':name,'spaces':spaces}


def validate_dataset(d):
    if set(d)!={'name','spaces'}:raise ValueError('条件数据不能混入真值或项目状态。')
    if not d['spaces'] or set(d['spaces'])-{'onehot','dft'}:raise ValueError('无效编码集合。')
    spaces={e:unpack_space(v) for e,v in d['spaces'].items()}
    first=next(iter(spaces.values()))
    for s in spaces.values():
        if s.ids!=first.ids or not s.frame.equals(first.frame):raise ValueError('不同编码必须使用完全相同的候选条件与顺序。')
    return spaces


def validate_truth(table,space):
    if set(table.columns)!={'experiment_id','yield'}:raise ValueError('benchmark 答案表只能包含 experiment_id 和 yield。')
    d=table.copy();d.experiment_id=d.experiment_id.astype(str)
    if d.experiment_id.duplicated().any() or set(d.experiment_id)!=set(space.ids):
        raise ValueError('benchmark 需要候选空间每个条件都有答案；不能用少量真实实验结果冒充完整答案表。')
    y=pd.to_numeric(d['yield'],errors='raise').to_numpy(float)
    if not np.isfinite(y).all() or np.ptp(y)<=0:raise ValueError('答案必须有限且不能全部相同。')
    return dict(zip(d.experiment_id,y.tolist()))


def clean_observations(frame,space,existing=()):
    required={'experiment_id','measurement_id','yield'}
    if not required<=set(frame.columns):raise ValueError('结果需包含 experiment_id、measurement_id、yield。')
    d=frame.copy()
    if d[['experiment_id','measurement_id']].isna().any().any():raise ValueError('实验编号和测量编号不能为空。')
    d.experiment_id=d.experiment_id.astype(str);d.measurement_id=d.measurement_id.astype(str)
    if not set(d.experiment_id)<=set(space.ids):raise ValueError('结果含不在候选空间中的实验编号。')
    if d.measurement_id.duplicated().any() or set(d.measurement_id)&set(existing) or d.measurement_id.str.strip().eq('').any():
        raise ValueError('measurement_id 必须唯一且非空。')
    d['yield']=pd.to_numeric(d['yield'],errors='raise')
    if not np.isfinite(d['yield']).all():raise ValueError('产率为空或无效；检测失败不能按零产率回填。')
    cols=['experiment_id','measurement_id','yield']
    if 'yield_se' in d and d.yield_se.notna().any():
        d['yield_se']=pd.to_numeric(d['yield_se'],errors='raise')
        if not np.isfinite(d.yield_se).all() or (d.yield_se<=0).any():raise ValueError('标准误需要全部提供且大于零。')
        cols.append('yield_se')
    return d[cols].to_dict('records')
