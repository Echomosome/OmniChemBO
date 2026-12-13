"""Pure statistics, metadata, fixed saved-record fixtures; no fitting or campaign."""
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from v12bench.freeze import build_design
from v12bench import report as r


def test_holm_preserves_order_monotonicity_and_bounds():
    p=[.04,.001,.02,.9,.003,.049,.8]
    assert r.holm_adjust(p)==pytest.approx([.16,.007,.1,1,.018,.16,1])
    assert r.holm_adjust([0,0,1]).tolist()==[0,0,1]
    with pytest.raises(ValueError):r.holm_adjust([.1,float('nan')])


def test_worlds_not_repeated_starts_are_sampling_units():
    values=[]
    for family,world,mean in [('a','a1',1),('a','a2',3),('b','b1',2),('b','b2',6)]:
        for i,offset in enumerate([-.1,.1]):values.append(dict(family=family,world_id=world,seed=i,delta_hvr=mean+offset))
    result=r.paired_test(pd.DataFrame(values))
    assert result['mean']==pytest.approx(3)
    assert result['se']==pytest.approx(math.sqrt(5)/2)
    assert result['df']==pytest.approx(25/17)
    assert result['n_worlds']==4 and result['n_pairs']==8
    assert not result['ci_adjusted_for_multiplicity']
    assert 0<result['p_two_sided']<1


def test_zero_estimated_variance_is_explicit():
    rows=[dict(family=f,world_id=f+str(w),delta_hvr=0.) for f in 'ab' for w in range(2)]
    out=r.paired_test(pd.DataFrame(rows))
    assert out['p_two_sided']==1 and out['zero_estimated_variance']
    for row in rows:row['delta_hvr']=-.1
    out=r.paired_test(pd.DataFrame(rows))
    assert out['p_two_sided']==0 and out['hi']==pytest.approx(-.1)


def test_full_matrix_shapes_and_layer_labels():
    for split,count in [('development',44),('heldout',528)]:
        plan=build_design(split);plan.update(schema='v12-paired-campaign-v1',split=split)
        meta=r.registry(plan);r.check_official_shape(plan,meta)
        assert len(meta)==count
    table=r.layers_table().set_index('variant')
    assert len(table)==11 and table.primary_grid.sum()==8
    assert table.loc['role_mix_qlognehvi240','acquisition']=='整曲线 qLogNEHVI'
    assert table.loc['ordinary_endpoint240','objective']=='120 min终点产率'
    assert table.loc['random','training']=='无'
    assert len(r.PRIMARY_COMPARISONS)==7 and len(r.SECONDARY_COMPARISONS)==6
    assert all('endpoint' not in v and v!='random' for pair in r.PRIMARY_COMPARISONS for v in pair)


def paired_fixture(comparisons):
    rows=[]
    for j,(candidate,baseline) in enumerate(comparisons):
        for family in 'abcd':
            for w in range(4):
                for seed in range(3):
                    # Literal arithmetic fixture; not observations or a simulation.
                    rows.append(dict(candidate=candidate,baseline=baseline,round=4,family=family,
                                     world_id=family+str(w),seed=seed,delta_hvr=-.01*(j+1)+.001*(w-1.5)))
    return pd.DataFrame(rows)


def test_family_inference_never_uses_development_as_confirmation():
    pairs=paired_fixture(r.PRIMARY_COMPARISONS)
    frame=r.contrast_family(pairs,r.PRIMARY_COMPARISONS,'primary',False)
    assert frame.p_two_sided.isna().all() and not frame.better_after_holm.any()
    frame=r.contrast_family(pairs,r.PRIMARY_COMPARISONS,'primary',True)
    assert len(frame)==7 and frame.better_after_holm.all()
    assert (frame.family_size==7).all() and (frame.n_worlds==16).all() and (frame.n_pairs==48).all()
    with pytest.raises(ValueError):r.contrast_family(pairs[pairs.candidate!=r.PRIMARY_COMPARISONS[0][0]],r.PRIMARY_COMPARISONS,'primary',True)


def test_default_only_changes_for_primary_holm_qualified_arms():
    frame=r.contrast_family(paired_fixture(r.PRIMARY_COMPARISONS),r.PRIMARY_COMPARISONS,'primary',True)
    frame['better_after_holm']=False
    means={c:1+j for j,(c,b) in enumerate(r.PRIMARY_COMPARISONS)}
    out=r.default_decision(frame,means,True)
    assert out['selected_default']==r.BASELINE and not out['default_changed']
    qualified=[r.PRIMARY_COMPARISONS[2][0],r.PRIMARY_COMPARISONS[3][0]]
    frame.loc[frame.candidate.isin(qualified),'better_after_holm']=True
    out=r.default_decision(frame,means,True)
    assert out['selected_default']==qualified[0] and out['stable_lead_claim']
    assert not out['global_best_claim'] and not out['development_performance_used']
    assert r.default_decision(frame,means,False)['selected_default']==r.BASELINE


def test_random_has_no_expected_fit_or_forecast():
    records={'random-fixture':dict(config={'variant':'random'},events=[dict(kind='reveal',round=2)])}
    meta=pd.DataFrame([dict(run_id='random-fixture',variant='random',world_id='w',family='f',seed=1,replicate=1)])
    data=r.calibration_tables(records,meta)
    assert data[-1]['expected_adaptive_reveals']==0 and data[-1]['complete']
    assert data[-1]['random_runs_excluded']==1
    assert all(table.empty for table in r.training_diagnostics(records))


def test_audit_reference_requires_exact_pass_and_unchanged_input(tmp_path):
    plan=dict(manifest_sha256='m')
    p=tmp_path/'record.json';p.write_text('{}')
    receipt=dict(schema='v12-readonly-audit-v1',result='pass',exit_code=0,complete_campaign=True,
                 manifest_sha256='m',error_count=0,input_file_sha256={'record.json':hashlib.sha256(p.read_bytes()).hexdigest()})
    (tmp_path/'final_record_audit.json').write_text(json.dumps(receipt))
    assert r.audit_reference(tmp_path,plan)['pass_for_inference']
    p.write_text('{"modified":true}')
    out=r.audit_reference(tmp_path,plan)
    assert not out['pass_for_inference'] and out['changed_since_audit']==['record.json']


def test_factorial_heatmap_includes_all_eight_cells():
    final=pd.DataFrame({'hvr':np.arange(8)/100},index=list(r.CORE_VARIANTS))
    fig=r.factorial_figure(final)
    assert np.asarray(fig.data[0].z).shape==(4,2)
    assert 'Role-mix GP' in fig.data[0].y
    assert fig.data[0].z[1][0]==pytest.approx(.02)


def test_static_replay_retains_goal_condition_table_and_truth_scope():
    source=Path(r.__file__).read_text()
    assert 'replay-condition-table' in source and 'goal_by_time=truth.max(0)' in source
    assert 'observed_' in source and '完整池Goal仅用于评估，不输入模型' in source
    assert 'not a global-best claim' in source
    assert 'torch' not in sys.modules and 'v12opt.strategy' not in sys.modules


def test_initial_diversity_uses_v12_baseline_not_inherited_v11_id():
    records={'a':{'initial_indices':[1,2]},'b':{'initial_indices':[2,1]},'c':{'initial_indices':[3,4]}}
    metadata=pd.DataFrame([dict(run_id=k,variant=r.BASELINE,world_id='w') for k in records])
    table=r.initial_diversity(records,metadata)
    assert table.iloc[0].observed_pairs==3
    assert table.iloc[0].unique_initial_sets==2 and table.iloc[0].duplicate_occurrences==1
