"""validate_args rejects what would not run as asked; the randomized knobs reach sklearn."""

from types import SimpleNamespace

import numpy as np
import pytest

from pca import run_pca, validate_args


def _args(solver, seed=None, dense="true", **kw):
    base = dict(solver=solver, random_seed=seed, dense=dense, n_components=5, blas_threads=0,
                n_iter="auto", n_oversamples=10, power_iteration_normalizer="auto", tol=0.0)
    return SimpleNamespace(**(base | kw))


@pytest.mark.parametrize("args", [
    _args("arpack", 0, "false"), _args("arpack", 0), _args("arpack", 0, tol=1e-4),
    _args("randomized", 0), _args("randomized", 0, n_iter="2", n_oversamples=20),
    _args("full"),
    _args("covariance_eigh", dense="false"), _args("covariance_eigh"),
])
def test_valid_combinations_pass(args):
    validate_args(args)


@pytest.mark.parametrize("args, message", [
    (_args("randomized", 0, "false"), "needs --dense true"),
    (_args("full", dense="false"), "needs --dense true"),
    (_args("full", 0), "takes no --random_seed"),
    (_args("covariance_eigh", 0), "takes no --random_seed"),
    (_args("arpack"), "pass --random_seed"),
    (_args("randomized"), "pass --random_seed"),
    (_args("randomized", 0, n_iter="two"), "--n_iter must be"),
    (_args("arpack", 0, n_iter="2"), "randomized only"),
    (_args("full", n_oversamples=20), "randomized only"),
    (_args("randomized", 0, tol=1e-4), "arpack only"),
])
def test_invalid_combinations_exit(args, message):
    with pytest.raises(SystemExit, match=message):
        validate_args(args)


def test_randomized_knobs_reach_sklearn():
    """More power iterations bring the subspace closer to the exact one (a flat-spectrum
    matrix, where it shows): if the knobs were dropped on the way, the three would be equal."""
    X = np.random.default_rng(0).poisson(0.3, (400, 120)).astype(float)
    q_exact, _ = np.linalg.qr(run_pca(X, _args("full"))[0])

    def dist(**kw):  # 1 - cos of the largest principal angle to the exact subspace
        q, _ = np.linalg.qr(run_pca(X, _args("randomized", 0, **kw))[0])
        return 1 - np.linalg.svd(q.T @ q_exact, compute_uv=False).min()

    assert dist(n_iter="0", n_oversamples=1) > 2 * dist() > 4 * dist(n_iter="20")


def test_shapes():
    X = np.random.default_rng(0).poisson(0.3, (60, 30)).astype(float)
    emb, load = run_pca(X, _args("covariance_eigh"))
    assert emb.shape == (60, 5) and load.shape == (30, 5)
