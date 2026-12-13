"""Bounded protocol fixtures only: no model-performance benchmark."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from curve_opt.space import make_space, planned_week1_indices, feasible_schedule
from prebench.runner import device_callback, run_one


@pytest.fixture
def world():
    frame = make_space()
    # Deliberately simple fixture, not a benchmark world generator.
    truth = np.tile(np.array([10., 20., 30., 40., 50.]), (len(frame), 1))
    truth[0, :] = 80
    return dict(schema="synthetic-curve-world-v1", world_id="fixture", family="fixture", world_seed=0,
                conditions=frame.to_dict("records"), times=[40,60,80,100,120], truth=truth.tolist())


def _mock_noise(monkeypatch, world):
    observed = np.asarray(world["truth"]) + 2.0
    monkeypatch.setitem(sys.modules, "prebench.worlds", SimpleNamespace(noise_table=lambda *args, **kwargs: observed.copy()))
    return observed


def test_latent_observed_are_separate(monkeypatch, tmp_path, world):
    observed = _mock_noise(monkeypatch, world)
    result = run_one(world, dict(model="random", rounds=2, batch_size=5, seed=7), tmp_path/"run.json", "a"*64)
    assert result["status"] == "completed"
    assert [m["tubes"] for m in result["metrics"]] == [12,17]
    assert len(result["selected_indices"]) == len(set(result["selected_indices"]))
    chosen = result["selected_indices"]
    assert result["metrics"][-1]["best_yield"] == np.asarray(world["truth"])[chosen].max()
    assert result["metrics"][-1]["observed_best_yield"] == observed[chosen].max()
    reveal = result["events"][1]
    assert np.allclose(reveal["yields"], observed[reveal["indices"]])
    assert result["reference_kind"] == "synthetic_latent"
    assert json.loads((tmp_path/"run.json").read_text())["status"] == "completed"


def test_model_never_receives_unobserved_or_latent_truth(monkeypatch, tmp_path, world):
    observed = _mock_noise(monkeypatch, world)
    captured = {}
    class MockGP:
        def __init__(self, **kwargs):
            self.diagnostics = {"mock": True}
        def fit(self, x, y, tube_ids=None):
            captured.update(x=x.copy(), y=y.copy(), tubes=tube_ids)
            return self
    def suggest(gp, candidate_X, q, X_baseline, **kwargs):
        captured.update(candidate_count=len(candidate_X), baseline=X_baseline.copy())
        return list(range(q)), {"steps": [], "all_mc_zero_count": 0, "all_mc_zero_fraction": 0., "scored_candidates": len(candidate_X)}
    monkeypatch.setitem(sys.modules, "curve_opt.models", SimpleNamespace(CurveGP=MockGP))
    monkeypatch.setitem(sys.modules, "curve_opt.acquisition", SimpleNamespace(suggest=suggest))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None))
    result = run_one(world, dict(model="ordinary", rounds=2, batch_size=5, seed=7), tmp_path/"gp.json", "b"*64)
    assert result["status"] == "completed", result.get("traceback")
    assert np.array_equal(captured["y"], observed[result["initial_indices"]].reshape(-1))
    assert captured["candidate_count"] == 2160-12
    assert captured["x"].shape == (60,7)
    assert len(captured["tubes"]) == 60


def test_fast_device_check_matches_scheduler():
    frame = make_space()
    settings = dict(equal_area_confirmed=True, devices=3, slots_per_device=5,
                    share_temperature=True, inventory={e:3 for e in ["Graphite","Ni","Sn","Mg"]})
    callback = device_callback(frame, settings)
    planned = planned_week1_indices(frame)
    assert callback(planned)
    for indices in [planned[:5], planned + [0], [0,1,2,3], [0,0], [0,100,200,300]]:
        try:
            feasible_schedule(frame.iloc[indices], dict(settings, device_mode=True))
            expected = True
        except ValueError:
            expected = False
        assert callback(indices) == expected


def test_cancel_preserves_record_and_existing_output_not_overwritten(monkeypatch, tmp_path, world):
    _mock_noise(monkeypatch, world)
    (tmp_path/"STOP").touch()
    path = tmp_path/"cancel.json"
    record = run_one(world, dict(model="random", rounds=2), path, "c"*64)
    assert record["status"] == "cancelled"
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        run_one(world, dict(model="random"), path, "c"*64)
    assert path.read_bytes() == original


def test_failure_traceback_is_evidence(tmp_path, world):
    result = run_one(world, dict(model="unknown"), tmp_path/"bad.json", "d"*64)
    assert result["status"] == "failed"
    assert "Unsupported model" in result["traceback"]
