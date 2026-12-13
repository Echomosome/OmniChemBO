import json,os,subprocess,sys
from pathlib import Path
from bench_v2.run import make_plan
from workbench import store

def test_weekly_process_cancel_resume_and_immutable_records(tmp_path):
    plan=make_plan(seeds=[7100,7101],tasks=['suzuki__s00'],steps=3,mc=8)
    plan.update(arms=[dict(encoding='onehot',method='random',batch_size=3)],initializations=['kmeans'],rounds=2,primary_round=2)
    def run(resume=False):
        store.atomic_json(tmp_path/'request.json',dict(plan=plan,workers=1,resume=resume))
        subprocess.run([sys.executable,'-m','workbench.week_runner',str(tmp_path)],check=True,timeout=60,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
        return store.read_json(tmp_path/'status.json')
    (tmp_path/'cancel.flag').touch()
    assert run()['state']=='cancelled'
    (tmp_path/'cancel.flag').unlink()
    status=run(True)
    assert status==dict(state='completed',completed=2,total=2,failures=0)
    records=list(tmp_path.glob('run_*.json'));before={p.name:p.read_bytes() for p in records}
    for p in records:
        r=store.read_json(p)
        assert len(r['trajectory'])==2 and r['batches'][1]['visible_n_before']==3
        assert all(len(b['ids'])==3 for b in r['batches'])
    assert run(True)==status
    assert all(p.read_bytes()==before[p.name] for p in records)
