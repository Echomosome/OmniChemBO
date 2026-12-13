"""Bounded algebra and API correctness fixtures; no performance benchmark."""
import inspect
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from curve_opt.models import CurveGP as LegacyCurveGP, KINDS as LEGACY_KINDS
from curve_opt.acquisition import _PosteriorCache, _grid_hv, _normal_samples
from v9opt.models import CurveGP, JointTimeKernel, TimeFusionKernel
from v9opt import strategy


def curves():
    x = np.zeros((6, 5, 7))
    for i in range(6):
        x[i, :, :5] = [i / 5., .1 + i / 8., .6, .3, .2 + i / 10.]
        x[i, :, 5] = np.linspace(0, 1, 5)
        x[i, :, 6] = i % 4
    return x


Y = [10., 25., 35., 37., 36., 15., 30., 33., 40., 38.]


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    torch.set_num_threads(1)


def test_historical_factory_returns_unchanged_class_and_fit():
    for kind in LEGACY_KINDS:
        assert type(CurveGP(kind=kind, steps=0)) is LegacyCurveGP
    x = curves()[:2].reshape(-1, 7)
    old = LegacyCurveGP(kind="ordinary", steps=2, seed=41).fit(x, Y)
    new = CurveGP(kind="ordinary", steps=2, seed=41).fit(x, Y)
    assert old.diagnostics == new.diagnostics
    assert old.model.state_dict().keys() == new.model.state_dict().keys()
    for key, value in old.model.state_dict().items():
        assert torch.equal(value, new.model.state_dict()[key]), key


@pytest.mark.parametrize("kernel_class", [JointTimeKernel, TimeFusionKernel])
def test_psd_diag_batch_and_unordered_category(kernel_class):
    x = torch.tensor(curves(), dtype=torch.double)
    flat = x.reshape(-1, 7)
    kernel = kernel_class().double()
    dense = kernel(flat).to_dense()
    assert torch.allclose(dense, dense.T, atol=1e-13)
    assert float(torch.linalg.eigvalsh(dense).min()) >= -1e-10
    assert torch.allclose(kernel(flat, diag=True), dense.diag(), atol=1e-13)
    assert torch.allclose(dense.diag(), torch.ones(len(flat), dtype=torch.double), atol=1e-13)
    batched = kernel(x).to_dense()
    assert batched.shape == (6, 5, 5)
    for i in range(6):
        assert torch.allclose(batched[i], kernel(x[i]).to_dense(), atol=1e-13)
    labels = flat[:1].repeat(4, 1)
    labels[:, 6] = torch.arange(4, dtype=torch.double)
    categories = kernel(labels).to_dense()
    # Initial equal category lengthscales give the same mismatch covariance for
    # labels 0 vs 1 and 0 vs 3. No ordinal distance |0-3| enters the kernel.
    assert categories[0, 1].item() == pytest.approx(categories[0, 3].item(), abs=1e-13)
    permutation = labels.clone()
    permutation[:, 6] = torch.tensor([3, 0, 2, 1], dtype=torch.double)
    assert torch.allclose(categories, kernel(permutation).to_dense(), atol=1e-13)


def test_matched_parameter_count_and_fusion_initialization():
    x = curves()[:2].reshape(-1, 7)
    ordinary = LegacyCurveGP(steps=0).fit(x, Y)
    joint = CurveGP("joint_time", steps=0).fit(x, Y)
    fusion = CurveGP("time_fusion", steps=0).fit(x, Y)
    count = lambda gp: sum(p.numel() for p in gp.model.parameters() if p.requires_grad)
    assert count(ordinary) == count(joint) == 13
    assert count(fusion) == 25
    assert joint.diagnostics["lengthscale_count"] == 10
    assert fusion.diagnostics["lengthscale_count"] == 20
    assert fusion.diagnostics["separable_weight"] == .5
    assert fusion.diagnostics["additive_weight"] == .5
    assert fusion.diagnostics["kernel_scale_layers"] == 1


@pytest.mark.parametrize("kind", ["joint_time", "time_fusion"])
def test_finite_fitting_gradients_and_rng_isolation(kind):
    x = curves()[:2].reshape(-1, 7)
    state = torch.random.get_rng_state().clone()
    gp = CurveGP(kind, steps=3, seed=72).fit(x, Y, tube_ids=["a"] * 5 + ["b"] * 5)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert len(gp.diagnostics["loss_history"]) == 4
    assert np.isfinite(gp.diagnostics["loss_history"]).all()
    assert gp.diagnostics["unique_tubes"] == 2
    assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in gp.model.parameters())


@pytest.mark.parametrize("kind", ["joint_time", "time_fusion"])
def test_cached_joint_posterior_and_acquisition_match_botorch(kind):
    x = torch.tensor(curves(), dtype=torch.double)
    base = x[:2].reshape(-1, 7)
    candidate = x[2:]
    gp = CurveGP(kind, steps=0).fit(base, Y)
    with torch.no_grad():
        cache = _PosteriorCache(gp.model, candidate, chunk_size=2)
        direct = gp.model.posterior(candidate)
        assert torch.allclose(cache.means * cache.std + cache.mean_shift,
                              direct.mean.squeeze(-1), atol=1e-8, rtol=1e-8)
        assert torch.allclose(cache.covs * cache.std.square(),
                              direct.mvn.covariance_matrix, atol=1e-8, rtol=1e-8)
        score, zero_count = cache.score([1], base, [0], 32, 341)
        joint_x = torch.cat([base, candidate[0], candidate[1]], 0)
        posterior = gp.model.posterior(joint_x)
        root = torch.linalg.cholesky(posterior.mvn.covariance_matrix)
        draws = posterior.mean.squeeze(-1) + _normal_samples(32, len(joint_x), 341) @ root.T
        hard = (_grid_hv(draws.reshape(32, -1, 5))
                - _grid_hv(draws[:, :-5].reshape(32, -1, 5))).mean()
        assert score[0] == pytest.approx(hard.clamp_min(torch.finfo(torch.double).tiny).log().item(), abs=1e-7)
        assert zero_count == int(hard == 0)


def test_old_strategy_dispatch_matches_direct_legacy_calls():
    from curve_opt.acquisition import suggest
    x = curves()
    base = x[:2].reshape(-1, 7)
    gp = LegacyCurveGP("ordinary", steps=0, seed=61).fit(base, Y, tube_ids=["a"] * 5 + ["b"] * 5)
    expected, expected_diag = suggest(gp, x[2:], 2, base, seed=61, mc_samples=8, chunk_size=2)
    actual, diag = strategy.propose_batch(base, Y, ["a"] * 5 + ["b"] * 5, x[2:], base,
                                        2, dict(fit_steps=0, mc_samples=8, chunk_size=2), 61)
    assert actual == expected
    assert diag["fit"] == gp.diagnostics
    assert diag["acquisition"] == expected_diag
    assert set(diag) == {"fit", "acquisition", "fit_seconds", "acquisition_seconds", "strategy"}


@pytest.mark.parametrize("policy", strategy.POLICIES)
def test_policy_dispatch_passes_only_observed_inputs(monkeypatch, policy):
    calls = {}
    class StubGP:
        def __init__(self, **kwargs):
            calls["gp_config"] = kwargs
            self.diagnostics = {"stub": True}
        def fit(self, X, y, tube_ids):
            calls.update(X=X, y=y, tube_ids=tube_ids)
            return self
    def suggest(gp, X, q, **kwargs):
        calls.update(candidate=X, q=q, acquisition=kwargs)
        return [1], {"stub": True}
    monkeypatch.setitem(sys.modules, "v9opt.models", SimpleNamespace(CurveGP=StubGP))
    target_module = "v8opt.acquisition" if policy == "curve_log_softplus" else "curve_opt.acquisition"
    monkeypatch.setitem(sys.modules, target_module, SimpleNamespace(suggest=suggest))
    x = curves()
    base = x[:2].reshape(-1, 7)
    positions, diag = strategy.propose_batch(base, Y, ["a"] * 10, x[2:], base, 1,
        dict(model="joint_time", policy=policy, fit_steps=240, mc_samples=16, chunk_size=3, tau_pp=.25,
             irrelevant_metadata="not passed"), 31)
    assert positions == [1]
    assert calls["y"] is Y and calls["X"] is base
    assert calls["gp_config"] == {"kind": "joint_time", "steps": 240, "seed": 31}
    assert calls["acquisition"]["chunk_size"] == 3
    assert calls["acquisition"]["policy"] == policy
    assert ("tau_pp" in calls["acquisition"]) == (policy == "curve_log_softplus")
    assert set(diag["strategy"]) == set(strategy.DEFAULTS)
    assert "truth" not in inspect.signature(strategy.propose_batch).parameters


def test_random_matches_seeded_legacy_permutation_and_full_prefix_callback():
    x = curves()
    callback_calls = []
    def allowed(indices):
        callback_calls.append(indices.copy())
        return 2 not in indices
    expected = [i for i in np.random.default_rng(31).permutation(6).tolist() if i != 2][:3]
    positions, diag = strategy.propose_batch(None, None, None, x, None, 3, {"model": "random"}, 31, allowed)
    assert positions == expected
    assert any(len(call) == 3 for call in callback_calls)
    assert diag["fit_seconds"] == 0 and diag["fit"]["fitted"] is False
    assert diag["acquisition"]["candidate_subsampling"] is False
    none, _ = strategy.propose_batch(None, None, None, x, None, 0, {"model": "random"}, 31)
    assert none == []


def test_catalog_validation_and_independent_presets():
    entries = strategy.catalog()
    assert [item["id"] for item in entries] == ["random", "ordinary_legacy60", "ordinary_legacy240",
        "joint_time240", "rolemix_legacy60", "rolemix_legacy240", "rolemix_smooth240", "fusion240"]
    for item in entries:
        assert set(strategy.validate_strategy(item)) == set(strategy.DEFAULTS)
    entries[0]["model"] = "corrupted"
    assert strategy.catalog()[0]["model"] == "random"
    for bad in ({"model": "DFT"}, {"policy": "made_up"}, {"fit_steps": True}, {"mc_samples": 1},
                {"chunk_size": 0}, {"tau_pp": float("nan")}, {"tau_pp": 0}, {"fit_steps": 2.5}):
        with pytest.raises(ValueError):
            strategy.validate_strategy(bad)
