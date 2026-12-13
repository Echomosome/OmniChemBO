import numpy as np
import pytest
from bench_v2.data import task_catalog,load_task
from bench_v2.initialization import initial_ids
from bench_v2.optimizer import WeeklyOptimizer
from bench_v2.run import evaluate,make_plan,jobs_for

TASK='suzuki__s00'

def test_fixed_substrates_and_complete_pools():
    c=task_catalog();assert len(c)==28
    assert [m['n'] for m in c if m['family']=='direct_arylation']==[1728]
    assert {m['n'] for m in c if m['family']=='suzuki'}=={308}
    for item in c:
        s,y,m=load_task(item['task'],'onehot')
        assert len(s.ids)==item['n'] and len(set(s.ids))==len(y)
        assert not set(item['fixed_substrates'])&set(s.schema['factors'])
        assert 'yield' not in s.frame and np.isfinite(s.z).all()

def test_random_nested_and_kmeans_unique_reproducible():
    for strategy in ['random','kmeans']:
        ids=[initial_ids(TASK,strategy,q,6100) for q in [5,10,15]]
        for q,v in zip([5,10,15],ids):
            assert len(set(v))==q and v==initial_ids(TASK,strategy,q,6100)
        if strategy=='random':assert ids[0]==ids[1][:5] and ids[1]==ids[2][:10]

def test_encoding_shares_initial_ids_without_label_access():
    one,y,_=load_task(TASK,'onehot');dft,y2,_=load_task(TASK,'dft')
    assert one.ids==dft.ids and np.array_equal(y,y2)
    init=initial_ids(TASK,'kmeans',5,6100)
    for s in [one,dft]:
        opt=WeeklyOptimizer(s,'onehot_qlog',dict(batch_size=5),6100,init)
        assert opt.suggest()==list(init)
        with pytest.raises(ValueError):opt.suggest()

def test_global_pool_allows_all_points_in_one_group(monkeypatch):
    s,y,_=load_task(TASK,'onehot');init=initial_ids(TASK,'random',5,6100)
    opt=WeeklyOptimizer(s,'random',dict(batch_size=5),6100,init)
    ids=opt.suggest();opt.observe([dict(experiment_id=i,measurement_id=i,**{'yield':float(y[s.index[i]])}) for i in ids])
    wanted=[i for i in opt.available if s.groups[i]==s.levels[0]][:5]
    class Dummy:
        def choice(self,a,size,replace):return np.array(wanted)
    monkeypatch.setattr(np.random,'default_rng',lambda *a:Dummy())
    proposed=opt.suggest();assert {s.groups[s.index[i]] for i in proposed}=={s.levels[0]}

def test_weekly_rounds_goal_thresholds_and_full_batch_feedback():
    job=dict(task=TASK,encoding='onehot',method='random',batch_size=5,seed=6100,initialization='random',rounds=7,fit_steps=3,mc_samples=8)
    r=evaluate(job);assert len(r['trajectory'])==7
    seen=set();_,truth,_=load_task(TASK,'onehot')
    for week,(batch,t) in enumerate(zip(r['batches'],r['trajectory']),1):
        assert batch['visible_n_before']==(week-1)*5 and t['n']==week*5
        assert t['goal']==float(truth.max()) and not seen&set(batch['ids'])
        seen.update(batch['ids'])
        for threshold in [1,2,5]:assert t[f'hit_{threshold}pp']==(t['gap_pp']<=threshold+1e-10)
    assert r['metrics']['gap_w4']==r['trajectory'][3]['gap_pp']

def test_plan_contains_only_one_algorithm_in_batch_comparison():
    jobs=jobs_for(make_plan(seeds=[6100],tasks=[TASK]));assert len(jobs)==20
    large=[j for j in jobs if j['batch_size']!=5]
    assert {(j['encoding'],j['method']) for j in large}=={('dft','onehot_qlog')}

@pytest.mark.parametrize('method',['onehot_qlog','signed_qlog','role_mix_qlog','onehot_eikb'])
def test_gp_end_to_end(method):
    r=evaluate(dict(task=TASK,encoding='dft',method=method,batch_size=5,seed=6100,initialization='kmeans',rounds=2,fit_steps=3,mc_samples=8))
    assert len(r['batches'])==2 and len(set(i for b in r['batches'] for i in b['ids']))==10

def test_acquisition_chunking_preserves_proposals():
    s,y,_=load_task(TASK,'dft');init=initial_ids(TASK,'random',5,6100)
    proposals=[]
    for chunk in [17,1000]:
        opt=WeeklyOptimizer(s,'onehot_qlog',dict(batch_size=5,fit_steps=3,mc_samples=8,acq_chunk_size=chunk),6100,init)
        ids=opt.suggest();opt.observe([dict(experiment_id=i,measurement_id=i,**{'yield':float(y[s.index[i]])}) for i in ids])
        proposals.append(opt.suggest())
    assert proposals[0]==proposals[1]

def test_windows_atomic_retry_and_cleanup(tmp_path,monkeypatch):
    from bench_v2 import io
    real=io.os.replace;calls=[]
    def flaky(a,b):
        calls.append(1)
        if len(calls)<3:
            exc=PermissionError('temporarily locked');exc.winerror=5;raise exc
        return real(a,b)
    monkeypatch.setattr(io.os,'replace',flaky);monkeypatch.setattr(io.time,'sleep',lambda t:None)
    io.atomic_json(tmp_path/'result.json',{'ok':True})
    assert len(calls)==3 and not list(tmp_path.glob('*.tmp'))

@pytest.mark.parametrize('method',['onehot_qlog','signed_qlog','role_mix_qlog'])
def test_exact_pool_cache_matches_original_posterior_and_selection(method):
    import torch
    from bench_v2.finite_pool import FinitePoolPosterior
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from botorch.sampling.normal import SobolQMCNormalSampler
    s,y,_=load_task(TASK,'dft');init=initial_ids(TASK,'random',5,6100)
    opt=WeeklyOptimizer(s,method,dict(batch_size=5,fit_steps=3,mc_samples=8),6100,init)
    ids=opt.suggest();opt.observe([dict(experiment_id=i,measurement_id=i,**{'yield':float(y[s.index[i]])}) for i in ids])
    gp=opt.fit();cached=FinitePoolPosterior(gp)
    indices=torch.tensor([[1,7,13],[4,8,22]])
    with torch.no_grad():
        original=gp.model.posterior(gp.x[indices]);fast=cached.posterior(cached.x[indices])
    assert torch.allclose(original.mean,fast.mean,atol=1e-8,rtol=1e-8)
    assert torch.allclose(original.mvn.covariance_matrix,fast.mvn.covariance_matrix,atol=1e-8,rtol=1e-8)
    scores=[]
    for model,x in [(gp.model,gp.x),(cached,cached.x)]:
        acq=qLogNoisyExpectedImprovement(model,X_baseline=x[gp.indices],X_pending=x[opt.available[:3]],
                sampler=SobolQMCNormalSampler(torch.Size([16]),seed=713),prune_baseline=False,cache_root=True)
        with torch.no_grad():scores.append(acq(x[opt.available[3:23]].unsqueeze(-2)))
    assert torch.allclose(scores[0],scores[1],atol=1e-6,rtol=1e-6)
    proposals=[]
    for enabled in [False,True]:
        opt.pending=[];opt.config['finite_pool_cache']=enabled;proposals.append(opt.suggest())
    assert proposals[0]==proposals[1]
