"""Literal supervisor fixtures; children are stubs and do not fit any model."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from curve_opt.space import make_space,TIMES
from v9workbench import benchmark,jobs,worker
from v9workbench.store import atomic_json


def prepared(tmp_path,monkeypatch):
    frame=make_space().iloc[[0,1,540,541,1080,1081,1620,1621]].reset_index(drop=True)
    table=pd.DataFrame([dict(recipe_id=r.recipe_id,nominal_time=float(t),yield_percent=42.) for r in frame.itertuples() for t in TIMES])
    world=benchmark.world_from_tables(frame,table,'literal integrity fixture')
    config={'mode':'strategies','strategies':[{'id':'fixture','model':'ordinary'}],
            'initial_n':4,'batch_size':1,'rounds':2,'seeds':[41],'initialization':'coverage_random'}
    class Launcher:
        pid=123
        def __init__(self,*a,**kw):pass
    monkeypatch.setattr(jobs.subprocess,'Popen',Launcher)
    jid=jobs.launch(world,config,tmp_path)
    return tmp_path/jid


@pytest.mark.parametrize('target',['manifest','world','spec'])
def test_worker_rejects_mutated_plan_data_before_child(tmp_path,monkeypatch,target):
    p=prepared(tmp_path,monkeypatch)
    file=p/'manifest.json' if target=='manifest' else p/'world.json' if target=='world' else next((p/'specs').glob('*.json'))
    data=json.loads(file.read_text());data['tampered']=True;atomic_json(file,data)
    def forbidden(*a,**kw):raise AssertionError('Must not launch a model child')
    monkeypatch.setattr(worker.subprocess,'Popen',forbidden)
    worker.work(p)
    state=json.loads((p/'status.json').read_text())
    assert state['state']=='failed' and ('changed' in state['error'] or 'mismatch' in state['error'])
    assert not list((p/'runs').glob('*.json'))


@pytest.mark.parametrize('returncode,wrong_proof,expected',[(0,False,'completed'),(4,False,'stopped_with_failure'),(0,True,'stopped_with_failure')])
def test_terminal_identity_and_exit_required(tmp_path,monkeypatch,returncode,wrong_proof,expected):
    p=prepared(tmp_path,monkeypatch)
    class Child:
        def __init__(self,args,**kwargs):
            self.returncode=returncode
            out=Path(args[args.index('--output')+1]);manifest=args[args.index('--manifest')+1]
            record={'run_id':out.stem,'manifest_sha256':manifest,'status':'completed','metrics':[]}
            atomic_json(out,record);raw=out.read_bytes()
            proof={'run_id':'wrong' if wrong_proof else out.stem,'manifest_sha256':manifest,'status':'completed','record_bytes':len(raw),'record_sha256':hashlib.sha256(raw).hexdigest()}
            atomic_json(out.with_name(out.stem+'.terminal.json'),proof)
        def poll(self):return self.returncode
    monkeypatch.setattr(worker.subprocess,'Popen',Child)
    worker.work(p)
    state=json.loads((p/'status.json').read_text());assert state['state']==expected
    outcome=json.loads(next((p/'outcomes').glob('*.json')).read_text())
    assert outcome['run_id'] and outcome['manifest_sha256']
    assert (outcome['status']=='completed')==(expected=='completed')


def test_corrupt_run_is_visible_not_silently_dropped(tmp_path):
    jid='a'*32;p=tmp_path/jid/'runs';p.mkdir(parents=True)
    (p/'broken.json').write_text('{broken')
    rows=jobs.read_runs(jid,tmp_path)
    assert rows[0]['run_id']=='broken' and rows[0]['status']=='unreadable' and rows[0]['error']
