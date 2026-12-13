"""Generator correctness tests only: no GP fitting or optimizer runs."""
from copy import deepcopy
import json

import numpy as np
import pytest

from curve_opt.space import ELECTRODES, make_space
from prebench.worlds import FAMILIES, _evaluate, make_world, noise_table


@pytest.mark.parametrize("family", FAMILIES)
def test_world_shape_bounds_and_serialization(family):
    world = make_world(family, 101)
    y = np.asarray(world["truth"])
    assert y.shape == (2160, 5)
    assert np.isfinite(y).all() and (y >= 0).all() and (y <= 100).all()
    assert y.max() < 100  # Never normalize the maximum to 100 percent.
    assert np.ptp(y[:, -1]) > 10
    assert world["provenance"]["measured_chemistry"] is False
    assert json.loads(json.dumps(world, allow_nan=False))["world_id"] == world["world_id"]


@pytest.mark.parametrize("family", FAMILIES)
def test_analytic_family_behaviors(family):
    world = make_world(family, 101)
    y = np.asarray(world["truth"])
    if family == "transient_degradation":
        assert np.any(np.diff(y, axis=1) < -1)
        assert np.any(np.argmax(y, axis=1) < 4)
    else:
        assert (np.diff(y, axis=1) >= -1e-12).all()
    if family == "fast_plateau":
        assert ((y[:, 0] / y[:, -1]) > 0.75).all()
    if family == "slow_high_yield":
        assert np.median(y[:, -1] - y[:, 0]) > 10
    if family == "induction_regime":
        assert np.any(y[:, 0] == 0) and np.any(y[:, 0] > 0)
        assert (y[:, -1] > 0).all()


def test_same_parameters_and_noise_after_recipe_reorder_and_subset():
    frame = make_space()
    full = make_world("induction_regime", 101, frame)
    selected = [1500, 7, 2100, 500, 57]
    subset = make_world("induction_regime", 101, frame.iloc[selected])
    assert full["parameters"] == subset["parameters"]
    np.testing.assert_allclose(np.asarray(full["truth"])[selected], subset["truth"], rtol=0, atol=1e-13)
    np.testing.assert_allclose(noise_table(full, 10)[selected], noise_table(subset, 10), rtol=0, atol=1e-13)
    np.testing.assert_array_equal(noise_table(full, 10), noise_table(full, 10))
    assert not np.array_equal(noise_table(full, 10), noise_table(full, 11))


def test_category_exchangeability_under_consistent_relabeling():
    frame = make_space().iloc[[0, 600, 1200, 2000]].copy()
    world = make_world("fast_plateau", 101, frame)
    parameters = deepcopy(world["parameters"])
    mapping = dict(zip(ELECTRODES, ELECTRODES[1:] + ELECTRODES[:1]))
    parameters["electrode_effects"] = {
        mapping[key]: value for key, value in parameters["electrode_effects"].items()
    }
    frame["electrode"] = frame["electrode"].map(mapping)
    np.testing.assert_allclose(_evaluate(frame, parameters), world["truth"], rtol=0, atol=1e-13)


def test_noise_none_copy_and_inputs_unchanged():
    world = make_world("fast_plateau", 101, make_space().iloc[:3])
    before = deepcopy(world)
    observations = noise_table(world, 1, "none")
    np.testing.assert_array_equal(observations, world["truth"])
    observations[0, 0] = -100
    assert world == before


def test_independent_world_parameters_and_seed_validation():
    frame = make_space().iloc[:3]
    a = make_world("fast_plateau", 101, frame)
    b = make_world("fast_plateau", 102, frame)
    assert a["parameters"] != b["parameters"] and a["truth"] != b["truth"]
    for seed in [-1, True, 1.5]:
        with pytest.raises(ValueError):
            make_world("fast_plateau", seed, frame)
        with pytest.raises(ValueError):
            noise_table(a, seed)
    with pytest.raises(ValueError):
        make_world("unknown", 1, frame)
    with pytest.raises(ValueError):
        noise_table(a, 1, "unknown")
