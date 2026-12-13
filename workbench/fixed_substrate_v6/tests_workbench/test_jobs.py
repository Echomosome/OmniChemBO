import time
from workbench import store,jobs
from workbench.data import public_dataset
from workbench.registry import defaults

def wait_for(jid):
    deadline=time.monotonic()+45
    while time.monotonic()<deadline:
        state=store.read_json(jobs.job_dir(jid)/'status.json')
        if state['state'] not in ['running','queued']:return state
        time.sleep(.15)
    raise AssertionError('worker timeout')

def test_process_benchmark_and_cancel(tmp_path,monkeypatch):
    monkeypatch.setattr(store,'HOME',tmp_path)
    d,t=public_dataset('direct_arylation@0')
    specs=[s for s in defaults() if s['id'] in ['dft_signed_qlog','dft_role_mix_qlog']]
    cfg=dict(initial_n=3,batch_size=3,budget=9,allocation='equal',fit_steps=3,mc_samples=8)
    jid=jobs.launch(d,t,specs,cfg,[4000,4001]);status=wait_for(jid)
    assert status['state']=='completed' and status['completed']==4 and status['failures']==0
    events=jobs.read_events(jid);assert len(events)==24
    for seed in [4000,4001]:
        initial=[e['ids'] for e in events if e['seed']==seed and e['round']==0 and e['kind']=='propose']
        assert len(initial)==2 and initial[0]==initial[1]
    request=store.read_json(jobs.job_dir(jid)/'request.json')
    assert 'truth' not in request and 'truth' not in request['dataset']
    jid2=jobs.launch(d,t,specs,cfg,[4000,4001]);jobs.request_stop(jid2)
    assert wait_for(jid2)['state']=='cancelled'
