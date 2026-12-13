import copy,json
import numpy as np
import pandas as pd
import pytest
from workbench.data import public_dataset,validate_dataset,clean_observations,validate_truth
from workbench.registry import defaults,validate_spec
from workbench.engine import new_project,propose_project,observe_project,benchmark_events,validate_project
from workbench import store
from workbench.replay import historical,visible

@pytest.fixture(scope='module')
def dataset():return public_dataset('direct_arylation@0')

def spec(method='random',encoding='dft'):
    return next(s for s in defaults() if s['id']==f'{encoding}_{method}')

def config():return dict(initial_n=3,batch_size=3,budget=9,allocation='equal',block_capacity=None,fit_steps=3,mc_samples=8)

def feedback(p):return pd.DataFrame([dict(experiment_id=i,measurement_id=f'{p["round"]}:{i}',yield_=float(n)) for n,i in enumerate(p['pending'])]).rename(columns={'yield_':'yield'})

def test_full_batch_transaction_and_budget(dataset):
    d,_=dataset;p=new_project(d,spec(),config(),4)
    for _ in range(3):
        p=propose_project(p);old=copy.deepcopy(p)
        with pytest.raises(ValueError):observe_project(p,feedback(p).iloc[:1])
        assert p==old
        with pytest.raises(ValueError):propose_project(p)
        p=observe_project(p,feedback(p))
    assert len(p['observations'])==9 and not p['pending']
    with pytest.raises(ValueError):propose_project(p)

def test_same_initial_across_encodings_models(dataset):
    d,_=dataset;ids=[]
    for s in defaults():ids.append(propose_project(new_project(d,s,config(),12))['pending'])
    assert all(v==ids[0] for v in ids)

def test_truth_hidden_until_reveal(dataset):
    d,t=dataset;events=list(benchmark_events(d,t,spec(),config(),1))
    assert len(events)==6
    for e in events[::2]:assert 'observations' not in e and 'truth' not in e
    _,obs,pending=visible(events,3)
    assert len(obs)==3 and len(pending)==3
    assert not set(pending)&{r['experiment_id'] for r in obs}
    bad=copy.deepcopy(d);bad['truth']=t
    with pytest.raises(ValueError):validate_dataset(bad)

def test_state_persistence_and_stale_write(dataset,tmp_path,monkeypatch):
    monkeypatch.setattr(store,'HOME',tmp_path)
    p=new_project(dataset[0],spec(),config(),3);pid=store.create_project(p,'demo');q=propose_project(p)
    store.save_project(pid,q,0)
    assert store.read_json(store.project_path(pid))==q
    with pytest.raises(ValueError):store.save_project(pid,q,0)
    restored=store.read_json(store.project_path(pid))
    assert observe_project(restored,feedback(restored))==observe_project(q,feedback(q))
    assert len(list((store.project_path(pid).parent/'history').glob('*.json')))==1

def test_malformed_observations_and_truth(dataset):
    d,t=dataset;s=next(iter(validate_dataset(d).values()));p=propose_project(new_project(d,spec(),config(),1));f=feedback(p)
    for col,value in [('measurement_id',None),('yield',np.nan),('experiment_id','unknown')]:
        bad=f.copy();bad.loc[0,col]=value
        with pytest.raises(ValueError):clean_observations(bad,s)
    with pytest.raises(ValueError):validate_truth(pd.DataFrame({'experiment_id':s.ids[:3],'yield':[1,2,3]}),s)
    with pytest.raises(ValueError):validate_spec({**spec(),'settings':{'budget':1000}})

@pytest.mark.skip(reason='v6 ships frozen weekly v2 history; v4 history fixture is not distributed.')
def test_historical_replay_has_exact_batches(dataset):
    events,run=historical('direct_arylation@0',spec('signed_qlog'),4000)
    assert len(events)==6
    assert visible(events,1)[1]==[]
    assert len(visible(events,6)[1])==45
    assert events[-1]['normalized_gap']==run['trajectory'][-1]['normalized_gap']

def test_descriptor_roles_and_ids(dataset):
    d,_=dataset;s=validate_dataset(d)
    assert s['dft'].ids==s['onehot'].ids
    bad=copy.deepcopy(d);bad['spaces']['dft']['x'][0]=[]
    with pytest.raises(ValueError):validate_dataset(bad)

def test_signed_and_role_live_bench(dataset):
    d,t=dataset;result=[]
    for m in ['signed_qlog','role_mix_qlog']:
        events=list(benchmark_events(d,t,spec(m),config(),77))
        assert events[-1]['n']==9 and len(events)==6
        assert len(events[2]['prediction']['ids'])==81
        result.append(events[0]['ids'])
    assert result[0]==result[1]

def test_descriptor_import_aligns_ids_and_adapter(dataset):
    from workbench.data import custom_dataset
    from workbench.registry import build
    d,_=dataset;s=validate_dataset(d)['dft']
    features=pd.DataFrame(s.z,columns=s.feature_names);features.insert(0,'experiment_id',s.ids)
    roles={str(i):[s.feature_names[j] for j in dims] for i,dims in enumerate(s.role_dims)}
    imported=custom_dataset(s.frame,s.schema,features.iloc[::-1],roles)
    assert np.allclose(validate_dataset(imported)['dft'].z,s.z)
    adapted={**spec(),'backend':'plugin:example','id':'adapter_demo'}
    p=propose_project(new_project(d,adapted,config(),19))
    assert p['pending']==propose_project(new_project(d,spec(),config(),19))['pending']
    p=observe_project(p,feedback(p));assert len(p['observations'])==3
