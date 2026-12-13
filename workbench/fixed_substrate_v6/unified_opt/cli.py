"""Descriptor-capable project I/O. New project directories, immutable inputs,
and timestamped state backups avoid silent overwrites. No quantum calculations.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import pandas as pd
from .data import encode_conditions, from_descriptor_table
from .optimizer import UnifiedOptimizer


def load_project(project):
    frame = pd.read_csv(project/'conditions.csv',dtype={'experiment_id':str},float_precision='round_trip')
    schema = json.loads((project/'schema.json').read_text())
    if (project/'features.csv').exists():
        features = pd.read_csv(project/'features.csv',dtype={'experiment_id':str},float_precision='round_trip')
        roles = json.loads((project/'roles.json').read_text())
        space = from_descriptor_table(frame,schema,features,roles)
    else:
        space = encode_conditions(frame,schema,'onehot')
    return space, UnifiedOptimizer.load_state(space,project/'state.json')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['init','suggest','observe','recommend'])
    ap.add_argument('--project',required=True)
    ap.add_argument('--conditions');ap.add_argument('--schema');ap.add_argument('--features');ap.add_argument('--roles')
    ap.add_argument('--config');ap.add_argument('--method',default='onehot_qlog');ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--observations');ap.add_argument('--q',type=int);ap.add_argument('--rule',choices=['model','observed_best','signed'],default='observed_best')
    a=ap.parse_args();p=Path(a.project)
    if a.action=='init':
        if p.exists():raise FileExistsError('Choose a new project path')
        if not a.conditions or not a.schema or bool(a.features)!=bool(a.roles):
            raise ValueError('conditions/schema required; features and roles supplied together')
        frame=pd.read_csv(a.conditions,dtype={'experiment_id':str},float_precision='round_trip')
        schema=json.loads(Path(a.schema).read_text())
        space=(from_descriptor_table(frame,schema,pd.read_csv(a.features,dtype={'experiment_id':str},float_precision='round_trip'),
                                     json.loads(Path(a.roles).read_text())) if a.features else encode_conditions(frame,schema,'onehot'))
        config=json.loads(Path(a.config).read_text()) if a.config else {'initial_n':15,'batch_size':15,'allocation':'equal','fit_steps':100,'mc_samples':64}
        opt=UnifiedOptimizer(space,a.method,config,a.seed)
        p.mkdir(parents=True)
        for src,name in [(a.conditions,'conditions.csv'),(a.schema,'schema.json'),(a.features,'features.csv'),(a.roles,'roles.json')]:
            if src:shutil.copyfile(src,p/name)
        opt.save_state(p/'state.json');print('Project created:',p);return
    space,opt=load_project(p)
    if a.action=='recommend':
        print(json.dumps({'experiment_id':opt.recommend(a.rule),'rule':a.rule}));return
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if a.action=='suggest':
        q=a.q or (opt.config.get('initial_n',15) if not opt.observations else opt.config.get('batch_size',15))
        ids=opt.suggest(q)
        output=p/f'batch_{opt.round:03d}_{stamp}.csv'
        space.frame.set_index('experiment_id').loc[ids].reset_index().to_csv(output,index=False)
        print(output)
    else:
        if not a.observations:raise ValueError('observations CSV required')
        opt.observe(pd.read_csv(a.observations,dtype={'experiment_id':str,'measurement_id':str}).to_dict('records'))
        print('Accepted full batch:',len(opt.observations),'total observations')
    (p/'history').mkdir(exist_ok=True)
    shutil.copyfile(p/'state.json',p/'history'/f'state_{stamp}.json')
    opt.save_state(p/'state.json')


if __name__=='__main__':main()
