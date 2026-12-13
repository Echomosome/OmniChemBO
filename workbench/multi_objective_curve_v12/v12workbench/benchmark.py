"""Pure configuration / measured-table contract for GUI benchmark jobs."""
from copy import deepcopy
import hashlib
import json

from curve_opt.runner import _digest, _integer, initial_selection, load_inputs
from curve_opt.space import TIMES


def validate_config(config):
    from v12opt.strategy import validate_strategy
    if not isinstance(config, dict):
        raise ValueError('Benchmark config must be an object.')
    keys = {'mode','strategies','initialization','initializations','initial_n','batch_size',
            'batch_sizes','rounds','seeds','domain','settings','max_seconds_per_run'}
    if set(config) - keys:
        raise ValueError(f'Unknown benchmark keys: {sorted(set(config)-keys)}')
    mode = config.get('mode', 'strategies')
    if mode not in {'strategies','initialization','throughput'}:
        raise ValueError('Unsupported comparison mode.')
    initial = config.get('initialization', 'coverage_maximin')
    allowed_initial = {'planned_week1', *(f'{p}_{m}' for p in ('free','coverage') for m in ('random','maximin','kmeans'))}
    if initial not in allowed_initial:
        raise ValueError('Unsupported initialization.')
    result = {'mode':mode, 'initialization':initial, 'domain':config.get('domain','free'),
              'settings':deepcopy(config.get('settings',{}))}
    if result['domain'] not in {'free','device'} or not isinstance(result['settings'],dict):
        raise ValueError('Invalid device domain/settings.')
    for key, default, low, high in [('initial_n',12,1,10000),('batch_size',10,1,100),
        ('rounds',4,1,100),('max_seconds_per_run',600,5,86400)]:
        result[key] = _integer(config.get(key,default),key,low,high)
    seeds = config.get('seeds',[6100,6101,6102])
    if not isinstance(seeds,list) or not seeds or len(seeds)>1000:
        raise ValueError('Use 1–1000 seeds.')
    result['seeds'] = [_integer(s,'seed',0,2**31-1) for s in seeds]
    if len(set(result['seeds'])) != len(seeds):
        raise ValueError('Seeds must be distinct.')
    strategies = config.get('strategies',[])
    if not isinstance(strategies,list) or not strategies:
        raise ValueError('Select at least one strategy.')
    result['strategies'] = []
    for row in strategies:
        if not isinstance(row,dict) or not isinstance(row.get('id'),str) or not row['id'].replace('_','').isalnum():
            raise ValueError('Strategy id must contain only letters, digits, underscores.')
        unknown = set(row) - {'id','name','model','policy','fit_steps','mc_samples','tau_pp','chunk_size','fit_method','polish_evals'}
        if unknown:
            raise ValueError(f'Unknown strategy fields: {sorted(unknown)}')
        settings = validate_strategy(row)
        result['strategies'].append({'id':row['id'],'name':str(row.get('name',row['id'])),**settings})
    if len({s['id'] for s in result['strategies']}) != len(strategies):
        raise ValueError('Duplicate strategy ids.')
    if mode != 'strategies' and len(strategies) != 1:
        raise ValueError('Initialization/batch comparison holds one strategy fixed.')
    if mode == 'initialization':
        choices = config.get('initializations',['coverage_random','coverage_kmeans'])
        if not isinstance(choices,list) or not choices or any(x not in allowed_initial for x in choices) or len(set(choices))!=len(choices):
            raise ValueError('Select unique valid initializers.')
        result['initializations'] = choices
    elif 'initializations' in config:
        raise ValueError('Cannot vary initialization in this comparison.')
    if mode == 'throughput':
        choices = config.get('batch_sizes',[5,10,15])
        if not isinstance(choices,list) or not choices:
            raise ValueError('Select batch sizes.')
        result['batch_sizes'] = [_integer(q,'batch_size',1,100) for q in choices]
        if len(set(result['batch_sizes'])) != len(choices):
            raise ValueError('Duplicate batch sizes.')
    elif 'batch_sizes' in config:
        raise ValueError('Cannot vary batch size in this comparison.')
    if result['domain']=='device':
        if not result['settings'].get('equal_area_confirmed',False):
            raise ValueError('Device mode requires confirmation of equal effective electrode areas.')
        if mode=='initialization' or initial!='planned_week1' or result['initial_n']!=12:
            raise ValueError('Device benchmark requires the feasible planned_week1 12-tube initialization.')
    if result['initialization']=='planned_week1' and result['initial_n']!=12:
        raise ValueError('planned_week1 requires exactly 12 initial tubes.')
    return result


def build_plan(config):
    c = validate_config(config)
    choices = c['strategies'] if c['mode']=='strategies' else c['initializations'] if c['mode']=='initialization' else c['batch_sizes']
    result=[]
    for choice in choices:
        strategy = choice if c['mode']=='strategies' else c['strategies'][0]
        for seed in c['seeds']:
            spec = {k:v for k,v in strategy.items() if k not in {'id','name'}}
            spec.update(mode=c['mode'], variant=strategy['id'], model=spec['model'],
                initialization=choice if c['mode']=='initialization' else c['initialization'],
                batch_size=choice if c['mode']=='throughput' else c['batch_size'], initial_n=c['initial_n'],
                rounds=c['rounds'],seed=seed,domain=c['domain'],settings=deepcopy(c['settings']),
                noise='none', max_seconds_per_run=c['max_seconds_per_run'])
            label = strategy['id'] if c['mode']=='strategies' else str(choice)
            result.append({'run_id':f'{c["mode"]}_{label}_s{seed}','spec':spec,'label':strategy['name'] if c['mode']=='strategies' else label})
    if len(result)>1000:
        raise ValueError('A GUI job is limited to 1000 runs. Split this plan.')
    return result


def world_from_tables(conditions, curves, source_label='Uploaded measured curves'):
    frame, truth = load_inputs(conditions,curves)
    world = {'schema':'measured-curve-world-v1', 'family':'measured_lookup','world_seed':None,
        'conditions':frame.to_dict('records'), 'times':TIMES.tolist(), 'truth':truth.tolist(),
        'provenance':{'source_label':str(source_label),'kind':'user_supplied_complete_measured_table',
                      'interpolation':False,'added_synthetic_noise':False}}
    world['world_id']='measured_'+_digest(world)[:16]
    return world


def validate_plan(world, config):
    import pandas as pd
    c=validate_config(config); plan=build_plan(c)
    frame=pd.DataFrame(world['conditions'])
    for item in plan:
        initial_selection(frame,item['spec'],item['spec']['seed'])
        if item['spec']['initial_n'] + (item['spec']['rounds']-1)*item['spec']['batch_size'] > len(frame):
            raise ValueError('The requested budget exceeds the measured candidate pool; reduce rounds/batch size.')
    return c,plan
