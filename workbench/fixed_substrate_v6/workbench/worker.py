import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch
from .store import read_json,atomic_json,ROOT
from .engine import benchmark_events


def main(path):
    p=Path(path);request=read_json(p/'request.json');truth=read_json(p/'evaluator_truth.json')
    torch.set_num_threads(1);done=0;bad=0;total=len(request['specs'])*len(request['seeds'])
    def status(state,**extra):atomic_json(p/'status.json',{'state':state,'completed':done,'total':total,'failures':bad,**extra})
    sha=hashlib.sha256()
    for folder in ['workbench','unified_opt','lab_opt']:
        for f in sorted((ROOT/folder).glob('*.py')):sha.update(f.read_bytes())
    atomic_json(p/'provenance.json',{'source_hash':sha.hexdigest(),'torch':torch.__version__,'new_run_not_historical_v4':True})
    status('running')
    for seed in request['seeds']:
        for spec in request['specs']:
            if (p/'cancel.flag').exists():status('cancelled');return
            events=[];started=time.perf_counter();torch.manual_seed(seed)
            run={'seed':seed,'spec':spec,'config':request['config'],'dataset_name':request['dataset']['name']}
            try:
                for event in benchmark_events(request['dataset'],truth,spec,request['config'],seed,
                                              request['noise_sd'],request['drift_sd'],lambda:(p/'cancel.flag').exists()):
                    events.append(event)
                    with open(p/'events.jsonl','a',encoding='utf-8') as fp:
                        fp.write(json.dumps({'model_id':spec['id'],'model_name':spec['name'],'seed':seed,**event},ensure_ascii=False,allow_nan=False)+'\n')
                    status('running',current_model=spec['name'],current_seed=seed,phase=event['kind'],round=event['round'])
                revealed=[e for e in events if e['kind']=='reveal']
                complete=bool(revealed and revealed[-1]['n']==request['config']['budget'])
                run.update(status='ok' if complete else 'cancelled',events=events,seconds=time.perf_counter()-started)
                if complete:
                    run['metrics']={'R':float(np.mean([e['normalized_gap'] for e in revealed])),
                                    'final_gap_pp':revealed[-1]['gap_pp'],'recommendation_gap_pp':revealed[-1]['recommendation_gap_pp']}
            except OSError:
                # Storage/environment failures must not be scored as failures
                # of the model currently being evaluated.
                raise
            except Exception as exc:
                bad+=1;run.update(status='failed',error=str(exc),traceback=traceback.format_exc(),events=events)
            atomic_json(p/f'run_{seed}_{spec["id"]}.json',run);done+=1
    status('cancelled' if (p/'cancel.flag').exists() else ('completed' if bad==0 else 'completed_with_failures'))


if __name__=='__main__':
    try:main(sys.argv[1])
    except Exception as exc:
        path = Path(sys.argv[1]) / 'status.json'
        try:
            previous = read_json(path)
        except Exception:
            previous = {'completed': 0, 'total': 0, 'failures': 0}
        failure = {**previous, 'state': 'failed', 'error': str(exc),
                   'error_type': 'io' if isinstance(exc, OSError) else 'worker',
                   'traceback': traceback.format_exc()}
        try:
            atomic_json(path, failure)
        except OSError:
            # If storage remains unavailable, worker.log retains the traceback.
            print('Could not persist worker failure status; see traceback below.', file=sys.stderr)
        raise
