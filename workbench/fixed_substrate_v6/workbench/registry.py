import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
METHODS={'onehot_qlog':'普通 GP · qLogNEI','signed_qlog':'Signed GP · qLogNEI',
         'role_mix_qlog':'组分混合核 · qLogNEI','role_product_qlog':'组分交互核 · qLogNEI',
         'onehot_eikb':'普通 GP · EI＋KB','shared_qlog':'共享 GP · qLogNEI','random':'随机选择'}


def validate_spec(spec):
    s=copy.deepcopy(spec)
    if set(s)-{'id','name','backend','method','encoding','settings','version'}:
        raise ValueError('模型配置含未知字段；请使用示例 JSON。')
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,60}',str(s.get('id',''))):raise ValueError('模型 ID 仅支持字母数字、下划线、短横线。')
    if not isinstance(s.get('name'),str) or not 1<=len(s['name'])<=100:raise ValueError('模型需要显示名称。')
    if s.get('encoding') not in ['onehot','dft']:raise ValueError('encoding 应为 onehot 或 dft。')
    backend=s.setdefault('backend','unified')
    if backend!='unified' and not re.fullmatch(r'plugin:[a-zA-Z][a-zA-Z0-9_]*',backend):raise ValueError('无效模型后端。')
    if backend=='unified' and s.get('method') not in METHODS:raise ValueError('未知内置模型。')
    if not isinstance(s.get('method'),str):raise ValueError('method 必须为字符串。')
    settings=s.setdefault('settings',{})
    if not isinstance(settings,dict) or set(settings)-{'fit_steps','mc_samples','length_profile','role_length_profile'}:
        raise ValueError('模型设置只允许拟合步数、采样数和长度尺度选项；预算由实验协议统一设置。')
    for key,lo,hi in [('fit_steps',1,2000),('mc_samples',8,2048)]:
        if key in settings and (type(settings[key]) is not int or not lo<=settings[key]<=hi):raise ValueError(f'{key} 超出范围。')
    if settings.get('length_profile','legacy') not in ['legacy','local']:raise ValueError('length_profile 无效。')
    if settings.get('role_length_profile','local') not in ['local','smooth']:raise ValueError('role_length_profile 无效。')
    s.setdefault('version',1)
    return s


def defaults():
    return [validate_spec({'id':f'{e}_{m}','name':f'{"DFT / 描述符" if e=="dft" else "One-hot"} · {name}',
                         'backend':'unified','method':m,'encoding':e,'settings':{}})
            for e in ['dft','onehot'] for m,name in METHODS.items()]


def fingerprint(spec):
    return hashlib.sha256(json.dumps(validate_spec(spec),sort_keys=True).encode()).hexdigest()


def build(space,spec,config,seed):
    s=validate_spec(spec); cfg={**config,**s['settings']}
    if s['backend']=='unified':
        if cfg.get('protocol')=='weekly-v2':
            from bench_v2.optimizer import WeeklyOptimizer
            from .weekly import choose_initial
            initial=choose_initial(space,cfg.get('initialization','kmeans'),cfg['batch_size'],int(seed),cfg.get('initial_coverage'))
            return WeeklyOptimizer(space,s['method'],cfg,int(seed),initial)
        from unified_opt.optimizer import UnifiedOptimizer
        return UnifiedOptimizer(space,s['method'],cfg,int(seed))
    name=s['backend'].split(':')[1]
    path=ROOT/'model_plugins'/f'{name}.py'
    if not path.is_file():raise ValueError(f'请先在 model_plugins 安装本地适配器 {name}.py。')
    module_spec=importlib.util.spec_from_file_location(f'workbench_plugin_{name}',path)
    module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
    opt=module.build_optimizer(space=space,method=s['method'],config=cfg,seed=int(seed))
    for attr in ['suggest','observe','recommend','observations','pending','round']:
        if not hasattr(opt,attr):raise ValueError(f'适配器缺少接口 {attr}。')
    return opt
