"""Bounded algebra/contract fixtures only. No benchmark or simulated experiment."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("botorch")
from curve_opt.models import CurveGP, ConditionKernel, TrajectoryKernel, KINDS
from curve_opt.acquisition import _grid_hv, _PosteriorCache, _check_curve_grid, suggest


def fixture_curves():
    x = np.zeros((4, 5, 7))
    for i in range(4):
        x[i, :, :5] = np.array([i / 3., .5, .5, .5, .25])
        x[i, :, 5] = np.linspace(0., 1., 5)
        x[i, :, 6] = i
    return x


@pytest.fixture(scope="module")
def tiny_gp():
    torch.set_num_threads(1)
    x = fixture_curves()
    # Handwritten mathematical fixture, not a kinetic simulation.
    y = np.array([10., 25., 35., 37., 36.])
    return CurveGP(steps=2).fit(x[0], y, ["fixture_tube"] * 5)


@pytest.mark.parametrize("kind", KINDS)
def test_kernels_psd_and_diagonal(kind):
    x = torch.tensor(fixture_curves().reshape(-1, 7), dtype=torch.double)
    kernel = TrajectoryKernel(kind).double()
    covariance = kernel(x).to_dense()
    assert torch.allclose(covariance, covariance.T, atol=1e-12)
    assert float(torch.linalg.eigvalsh(covariance).min()) > -1e-8
    assert torch.allclose(kernel(x, diag=True), covariance.diag(), atol=1e-10)


def test_signed_can_represent_negative_category_correlation():
    kernel = ConditionKernel("signed")
    with torch.no_grad():
        kernel.embedding.copy_(torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]], dtype=torch.double))
    correlation = kernel.electrode_correlation()
    assert correlation[0, 1] < 0
    assert torch.linalg.eigvalsh(correlation).min() > 0


def test_onehot_has_no_ordinal_distance():
    x = torch.tensor(fixture_curves()[:, 0, :], dtype=torch.double)
    x[:, :5] = .5
    c = ConditionKernel("ordinary").double()(x).to_dense()
    off_diagonal = c[~torch.eye(4, dtype=torch.bool)]
    assert torch.allclose(off_diagonal, off_diagonal[0].expand_as(off_diagonal))


def test_grid_hv_deadline_envelope():
    samples = torch.tensor([[[10., 20., 30., 40., 50.]], [[50., 1., 1., 1., 1.]]], dtype=torch.double)
    assert torch.allclose(_grid_hv(samples), torch.tensor([.25, .45], dtype=torch.double))


def test_cache_matches_botorch_posterior(tiny_gp):
    x = torch.tensor(fixture_curves(), dtype=torch.double)
    with torch.no_grad():
        cache = _PosteriorCache(tiny_gp.model, x[1:], chunk_size=2)
        posterior = tiny_gp.model.posterior(x[1:])
        means = cache.means * cache.std + cache.mean_shift
        covs = cache.covs * cache.std**2
        assert torch.allclose(means, posterior.mean.squeeze(-1), atol=1e-7, rtol=1e-7)
        assert torch.allclose(covs, posterior.mvn.covariance_matrix, atol=1e-7, rtol=1e-7)


def test_cache_scores_invariant_to_chunking(tiny_gp):
    x = torch.tensor(fixture_curves(), dtype=torch.double)
    with torch.no_grad():
        a = _PosteriorCache(tiny_gp.model, x[1:], chunk_size=1)
        b = _PosteriorCache(tiny_gp.model, x[1:], chunk_size=3)
        sa, za = a.score([1, 2], x[0], [0], 8, 901)
        sb, zb = b.score([1, 2], x[0], [0], 8, 901)
        assert np.allclose(sa, sb, atol=1e-8, rtol=1e-8)
        assert za == zb


@pytest.mark.parametrize("policy", ["curve_nehvi", "endpoint", "pareto"])
def test_whole_curve_and_feasible_pending(tiny_gp, policy):
    x = fixture_curves()
    calls = []
    def allowed(indices):
        calls.append(indices.copy())
        return 1 not in indices
    indices, diagnostic = suggest(tiny_gp, x[1:], 2, x[0], seed=7, mc_samples=8,
                                  policy=policy, allowed_callback=allowed, chunk_size=2)
    assert set(indices) == {0, 2}
    assert diagnostic["selected_tubes"] == 2
    assert diagnostic["candidate_subsampling"] is False
    assert any(len(call) == 2 for call in calls)


def test_grid_validation_and_missing_values(tiny_gp):
    x = fixture_curves()
    wrong = x.copy()
    wrong[1, 2, 5] = .3
    with pytest.raises(ValueError, match="ordered nominal grid"):
        suggest(tiny_gp, wrong[1:], 1, x[0], mc_samples=8)
    with pytest.raises(ValueError, match="finite"):
        CurveGP(steps=0).fit(x[0], [1., 2., np.nan, 4., 5.])
