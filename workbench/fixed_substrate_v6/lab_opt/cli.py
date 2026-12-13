"""New lab workflow; legacy Streamlit app intentionally not repurposed."""
import argparse,json
from pathlib import Path
import pandas as pd
from .space import Space
from .optimizer import Optimizer,METHODS
from .datasets import electro_space

def main():
    import torch
    torch.set_num_threads(1)
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='action',required=True)
    p=sub.add_parser('init');p.add_argument('--project',required=True);p.add_argument('--config',required=True)
    p.add_argument('--method',choices=list(METHODS),default='onehot_qlog')
    p.add_argument('--seed',type=int,default=0);p.add_argument('--conditions');p.add_argument('--schema')
    for action in ['suggest','observe','recommend']:
        p=sub.add_parser(action);p.add_argument('--project',required=True)
        if action=='observe':p.add_argument('--csv',required=True);p.add_argument('--replicates',action='store_true')
        if action=='recommend':p.add_argument('--rule',choices=['model','observed_best','signed'])
    a=ap.parse_args();root=Path(a.project)
    if a.action=='init':
        if root.exists():raise FileExistsError('Create a new project directory')
        cfg=json.loads(Path(a.config).read_text())
        if bool(a.conditions)!=bool(a.schema):raise ValueError('Provide conditions and schema together')
        s=Space(pd.read_csv(a.conditions),json.loads(Path(a.schema).read_text())) if a.conditions else electro_space(cfg.get('include_pb',False))
        root.mkdir(parents=True);s.frame.to_csv(root/'conditions.csv',index=False)
        (root/'schema.json').write_text(json.dumps(s.schema,indent=2));obj=Optimizer(s,a.method,cfg,a.seed)
    else:
        s=Space(pd.read_csv(root/'conditions.csv'),json.loads((root/'schema.json').read_text()));obj=Optimizer.load_state(s,root/'state.json')
    if a.action in ['init','suggest']:
        q=obj.config['initial_n'] if not obj.observations else obj.config['batch_size']
        if len(set(obj.observed_indices))+q>obj.config['budget']:raise ValueError('Configured unique-condition budget reached')
        ids=obj.suggest(q);d=s.frame.set_index('experiment_id').loc[ids].reset_index()
        d['measurement_id']=[f'round{obj.round}_{i}' for i in ids];d['yield']=''
        if obj.config.get('block_capacity'):
            # One planned module per block. This is a scheduling assumption, not hardware certification.
            levels=sorted(d[s.block_col].unique());mapping={v:i+1 for i,v in enumerate(levels)}
            d['planned_module']=d[s.block_col].map(mapping);d['planned_slot']=d.groupby(s.block_col).cumcount()+1
        path=root/f'batch_{obj.round:02d}.csv'
        if path.exists():raise FileExistsError('Batch file exists')
        d.to_csv(path,index=False);print(path)
    elif a.action=='observe':
        rows=pd.read_csv(a.csv,dtype={'experiment_id':str,'measurement_id':str})
        if rows[['experiment_id','measurement_id','yield']].isna().any().any():raise ValueError('Complete all results before upload; no missing labels or IDs')
        cols=['experiment_id','measurement_id','yield']+(['yield_se'] if 'yield_se' in rows else [])
        obj.observe(rows[cols].to_dict('records'),a.replicates)
        print('Saved observations:',len(obj.observations))
    else:print('Candidate for independent confirmation:',obj.recommend(a.rule))
    if (root/'state.json').exists():
        import shutil,time
        backup=root/'history';backup.mkdir(exist_ok=True)
        shutil.copyfile(root/'state.json',backup/f'state_{time.time_ns()}.json')
    obj.save_state(root/'state.json')
if __name__=='__main__':main()
