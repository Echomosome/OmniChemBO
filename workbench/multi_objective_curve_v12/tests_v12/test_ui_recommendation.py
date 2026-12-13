"""Read-only formal report recommendation; no fitting or model comparison."""
from copy import deepcopy
import json
import pytest
from v12workbench import dashboard,real


def test_formal_recommendation_requires_heldout_and_never_changes_defaults(tmp_path):
    defaults=deepcopy(real.DEFAULT_SETTINGS)
    dev=tmp_path/'v12_results/development/report/default_decision.json';dev.parent.mkdir(parents=True)
    valid=dict(schema='v12-report-default-decision-v1',formal_inference=True,
        selected_default='role_mix_qlognehvi240',qualified_arms=['role_mix_qlognehvi240'],stable_lead_claim=True)
    dev.write_text(json.dumps(valid))
    assert dashboard.read_formal_recommendation(tmp_path) is None
    held=tmp_path/'v12_results/heldout/report/default_decision.json';held.parent.mkdir(parents=True)
    held.write_text(json.dumps(dict(valid,formal_inference=False)))
    assert dashboard.read_formal_recommendation(tmp_path) is None
    held.write_text(json.dumps(valid))
    assert dashboard.read_formal_recommendation(tmp_path)==valid
    held.write_text(json.dumps(dict(valid,selected_default='role_mix_endpoint240')))
    with pytest.raises(ValueError):dashboard.read_formal_recommendation(tmp_path)
    held.write_text(json.dumps(dict(valid,qualified_arms=[])))
    with pytest.raises(ValueError):dashboard.read_formal_recommendation(tmp_path)
    held.write_text(json.dumps(dict(valid,selected_default='ordinary_curve240',qualified_arms=[],stable_lead_claim=False)))
    assert dashboard.read_formal_recommendation(tmp_path)['selected_default']=='ordinary_curve240'
    assert real.DEFAULT_SETTINGS==defaults
