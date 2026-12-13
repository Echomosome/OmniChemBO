"""Handwritten registry/statistics fixtures only; no worlds or model runs."""
from copy import deepcopy
import math
from pathlib import Path
import subprocess
import sys

import pytest
from v10bench.audit import (ARMS, BASELINE, COMPUTE_CONTROL, CANDIDATES, FAMILIES,
                           V10Audit, p90, seed_for, selection_summary, validate_selection_receipt)


def registry():
    worlds=[f'{f}_w{211001+1000*i+j}' for i,f in enumerate(FAMILIES) for j in range(2)]
    common=dict(initial_n=12,initialization='coverage_maximin',batch_size=10,rounds=4,fit_steps=240,
                domain='free',noise='moderate',tau_pp=.5,chunk_size=32,settings={})
    variants={a:dict(common,variant=a,model=m,policy=p,mc_samples=mc,seed=1) for a,(m,p,mc) in ARMS.items()}
    seeds={w:[seed_for('development',w,r) for r in range(1,5)] for w in worlds}
    jobs=[dict(run_id=f'{w}__{a}__r{r}',world_id=w,replicate=r,spec=dict(variants[a],seed=seeds[w][r-1]),timeout_seconds=600)
          for w in worlds for r in range(1,5) for a in ARMS]
    return dict(schema='v10-paired-campaign-v1',split='development',world_ids=worlds,
                world_metadata={w:dict(family=w.rsplit('_w',1)[0],world_seed=int(w.rsplit('_w',1)[1]),split='development') for w in worlds},
                variants=variants,seeds_by_world=seeds,seeds=[s for w in worlds for s in seeds[w]],replicates=[1,2,3,4],
                seed_namespace='v10-20261004',excluded_old_seeds=[9400,9401,9402],runs=jobs,
                primary=dict(metric='hvr',round=4,candidate='selected_after_development',baseline=BASELINE),
                stage_max_seconds=5400,max_workers=6,hard_timeout_seconds=600,
                shared_optimizer='v10opt.strategy.propose_batch')


def rows_for(plan, scores=None, runtimes=None):
    scores=scores or {BASELINE:.05,COMPUTE_CONTROL:.04,'ordinary_rb240':.03,'tube_noise240':.02,'tube_noise_rb240':.025}
    runtimes=runtimes or {a:40. for a in ARMS}
    return [dict(world_id=j['world_id'],seed=j['spec']['seed'],variant=j['spec']['variant'],status='completed',
                 valid=True,hvr_r4=scores[j['spec']['variant']],wall_seconds=runtimes[j['spec']['variant']]) for j in plan['runs']]


def test_registry_accepts_exact_matrix_rejects_changed_fit(tmp_path):
    plan=registry();a=V10Audit(tmp_path,tmp_path,10);a.design_checks(plan)
    assert a.error_count==0
    bad=deepcopy(plan);bad['runs'][0]['spec']['fit_steps']=60
    a=V10Audit(tmp_path,tmp_path,10);a.design_checks(bad)
    assert a.error_count>0


def test_selection_uses_world_mean_and_complete_candidates():
    p=registry();rows=rows_for(p);result=selection_summary(p,rows)
    assert result['selected_variant']=='tube_noise240'
    first=next(r for r in rows if r['variant']=='tube_noise240');first.update(status='failed',valid=False)
    result=selection_summary(p,rows)
    assert result['selected_variant']=='tube_noise_rb240'
    assert result['candidates']['tube_noise240']['runs_completed']==31


def test_selection_need_not_beat_baseline_and_tie_is_lexical():
    p=registry();scores={a:.08 for a in ARMS};scores[BASELINE]=.01;scores[COMPUTE_CONTROL]=.02
    result=selection_summary(p,rows_for(p,scores))
    assert result['selected_variant']=='ordinary_rb240'
    assert result['tied_minimum_ids']==sorted(CANDIDATES)


def test_control_failure_blocks_holdout():
    p=registry();rows=rows_for(p)
    next(r for r in rows if r['variant']==COMPUTE_CONTROL).update(status='timed_out',valid=False)
    result=selection_summary(p,rows)
    assert result['status']=='no_eligible' and result['selected_variant'] is None
    assert not result['controls_valid']


def test_linear_p90_and_strict_resource_gate():
    assert math.isclose(p90([1.,2.,3.,4.]),3.7)
    p=registry();times={a:100. for a in ARMS};times[BASELINE]=40.;times[COMPUTE_CONTROL]=60.
    result=selection_summary(p,rows_for(p,runtimes=times))
    assert result['status']=='no_eligible'
    assert all(x['projected_heldout_seconds']==10800. for x in result['candidates'].values())


def test_receipt_rejects_wrong_winner_and_missing_row():
    p=registry();rows=rows_for(p);receipt=dict(selection_summary(p,rows),schema='v10-selection-v1')
    assert validate_selection_receipt(receipt)
    receipt['selected_variant']='ordinary_rb240'
    with pytest.raises(ValueError):validate_selection_receipt(receipt)
    with pytest.raises(ValueError):selection_summary(p,rows[:-1])


def test_import_is_stdlib_and_does_not_import_torch():
    root=Path(__file__).resolve().parents[1]
    code="import v10bench.audit,sys;assert 'torch' not in sys.modules"
    subprocess.run([sys.executable,'-c',code],cwd=root,check=True,timeout=10)
