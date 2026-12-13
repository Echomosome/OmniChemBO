import copy
import pandas as pd
import pytest
from workbench.weekly import public_fixed,choose_initial
from workbench.data import validate_dataset
from workbench.conditions import detail,fixed_of
from workbench.registry import defaults
from workbench.engine import new_project,propose_project,observe_project,benchmark_events
from bench_v2.initialization import initial_ids
from workbench import charts

def cfg(q=5):return dict(protocol='weekly-v2',initialization='kmeans',initial_n=q,batch_size=q,rounds=2,budget=2*q,allocation='global',fit_steps=3,mc_samples=8)

def spec(m='random',e='onehot'):return next(s for s in defaults() if s['id']==e+'_'+m)

@pytest.fixture(scope='module')
def data():return public_fixed('suzuki__s00')

def test_complete_conditions_order_and_no_leak(data):
 d,t=data;s=validate_dataset(d)['onehot'];ids=s.ids[8:11][::-1];obs=[{'experiment_id':ids[0],'measurement_id':'x','yield':12.}]
 f=detail(s.frame,ids,obs,fixed_of(d))
 assert f.experiment_id.tolist()==ids and f['yield'].isna().sum()==2
 assert {'Ligand_SMILES','Base_SMILES','Solvent_SMILES','Electrophile_SMILES','Nucleophile_SMILES'}<=set(f)
 assert all('yield' not in v['conditions'][0] for v in d['spaces'].values())
 with pytest.raises(ValueError):detail(s.frame,['bad'])

def test_weekly_matches_frozen_initial_and_no_quotas(data):
 d,_=data
 for e in ['onehot','dft']:
  for init in ['random','kmeans']:
   c=cfg();c['initialization']=init;p=new_project(d,spec(e=e),c,6100);p=propose_project(p)
   assert p['pending']==list(initial_ids('suzuki__s00',init,5,6100))
 # Real coverage applies to first batch only.
 sp=validate_dataset(d)['onehot'];c=cfg(10);c['initial_coverage']='Base_SMILES'
 p=propose_project(new_project(d,spec(),c,6100))
 assert set(sp.frame.set_index('experiment_id').loc[p['pending'],'Base_SMILES'])==set(sp.frame.Base_SMILES)

def test_full_batch_feedback_and_goal_curve(data):
 d,t=data;events=list(benchmark_events(d,t,spec(),cfg(),6100))
 assert len(events)==4 and events[-1]['n']==10
 assert events[0]['visible_n']==0 and 'observations' not in events[0]
 assert events[-1]['goal']==max(t.values())
 figure=charts.convergence({'random':events},goal=max(t.values()),weekly=True)
 assert list(figure.data[0].x)==[1,2] and any(abs(x.y0-max(t.values()))<1e-10 for x in figure.layout.shapes)
 assert len(charts.convergence({'real':events},weekly=True).layout.shapes)==0

def test_weekly_gp_and_pending_transactions(data):
 d,t=data
 for m in ['onehot_qlog','role_mix_qlog','signed_qlog','onehot_eikb']:
  p=new_project(d,spec(m,'dft'),cfg(3),6100);p=propose_project(p);f=pd.DataFrame([{'experiment_id':i,'measurement_id':i,'yield':t[i]} for i in p['pending']])
  with pytest.raises(ValueError):observe_project(p,f.iloc[:1])
  p=observe_project(p,f);p=propose_project(p)
  assert len(p['pending'])==3 and not set(p['pending'])&set(f.experiment_id)
