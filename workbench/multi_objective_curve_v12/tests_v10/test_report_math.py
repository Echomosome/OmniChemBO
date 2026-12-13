"""Handwritten statistical arithmetic and metadata fixtures; no GP/benchmark."""
import copy
import math
import sys

import pandas as pd
import pytest

from v10bench.report import (stratified_world_interval,fixed_world_interval,
    registry,complete_coverage,summarize_pairs,STRATIFIED_SCOPE,CONDITIONAL_SCOPE,
    BASELINE,MC_CONTROL)


def handwritten():
    rows=[]
    for family,world,mean in [('a','a1',1.),('a','a2',3.),('b','b1',2.),('b','b2',6.)]:
        for rep,offset in enumerate([-.1,.1],1):
            rows.append(dict(family=family,world_id=world,replicate=rep,delta=mean+offset))
    return pd.DataFrame(rows)


def test_stratified_world_means_not_replicate_pseudoreplication():
    # Family means2,4 => grand3; within-family world variances2,8;
    # variance-of-family-mean terms1,4 => SEsqrt5/2 and df25/17.
    r=stratified_world_interval(handwritten())
    assert r['mean']==pytest.approx(3.)
    assert r['se']==pytest.approx(math.sqrt(5)/2)
    assert r['df']==pytest.approx(25/17)
    assert (r['n_families'],r['n_worlds'],r['n_pairs'])==(2,4,8)
    assert r['scope']==STRATIFIED_SCOPE


def test_fixed_world_interval_is_separate_exploratory_scope():
    # Every fixed world has sample variance.02 from its two offsets,
    # mean variance.01. Fourworld mean variance=.04/16=.0025.
    r=fixed_world_interval(handwritten())
    assert r['mean']==pytest.approx(3.)
    assert r['se']==pytest.approx(.05)
    assert r['df']==pytest.approx(4.)
    assert r['scope']==CONDITIONAL_SCOPE


def test_equal_family_weight_is_not_naive_world_pooling():
    d=handwritten()
    d=pd.concat([d,pd.DataFrame([dict(family='a',world_id='a3',replicate=i,delta=20.) for i in [1,2]])],ignore_index=True)
    r=stratified_world_interval(d)
    assert r['mean']==pytest.approx(((1+3+20)/3+(2+6)/2)/2)
    assert r['mean']!=pytest.approx(d.delta.mean())


def test_zero_world_mean_variance_is_explicit_not_future_certainty():
    d=handwritten();d['delta']=d.replicate.map({1:.9,2:1.1})
    r=stratified_world_interval(d)
    assert r['zero_estimated_variance'] and r['lo']==r['hi']==1.
    assert fixed_world_interval(d)['se']>0


def test_world_specific_registry_pair_counts_and_missing_block():
    plan=dict(worlds=['a1','b1'],world_metadata={'a1':{'family':'a'},'b1':{'family':'b'}},replicates=[1,2],seeds_by_world={'a1':[11,12],'b1':[21,22]},seeds=[11,12,21,22],variants={BASELINE:{},MC_CONTROL:{}},runs=[])
    for world,seeds in plan['seeds_by_world'].items():
        for rep,seed in enumerate(seeds,1):
            for variant in plan['variants']:
                plan['runs'].append(dict(run_id=f'{world}_{rep}_{variant}',world_id=world,replicate=rep,spec=dict(seed=seed,variant=variant)))
    meta=registry(plan)
    assert len(meta)==8 and meta.seed.nunique()==4
    rows=pd.DataFrame([dict(run_id=rid,round=4) for rid in meta.run_id])
    assert complete_coverage(rows,meta)['complete']
    coverage=complete_coverage(rows.iloc[1:],meta)
    assert not coverage['complete'] and len(coverage['missing_runs'])==1
    assert summarize_pairs(pd.DataFrame(),False)[1].empty
    bad=copy.deepcopy(plan);bad['seeds_by_world']['b1'][0]=11
    with pytest.raises(ValueError):registry(bad)


def test_no_model_imports():
    assert 'torch' not in sys.modules and 'v10opt.strategy' not in sys.modules
