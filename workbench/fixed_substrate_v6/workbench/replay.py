import json
from .store import ROOT

TASKS=[f'{f}@{w}' for f in ['direct_arylation','suzuki','aryl_amination'] for w in range(3)]


def historical(task,spec,seed):
    path=ROOT/'results'/'unified_v4'/'validation'/f'run_{task}_{spec["encoding"]}_{spec["method"]}_{seed}.json'
    d=json.loads(path.read_text(encoding='utf-8'));events=[];observations=[]
    for i,b in enumerate(d['batches']):
        events.append({'kind':'propose','round':i,'ids':b['ids'],'visible_n':len(observations),'prediction':None})
        observations+=b['observations'];t=d['trajectory'][i]
        events.append({'kind':'reveal','round':i,'ids':b['ids'],'observations':b['observations'],
                       **t,'best_observed':max(r['yield'] for r in observations)})
    return events,d


def visible(events,step):
    shown=events[:step];obs=[];pending=[]
    for e in shown:
        if e['kind']=='propose':pending=e['ids']
        else:obs+=e['observations'];pending=[]
    return shown,obs,pending
