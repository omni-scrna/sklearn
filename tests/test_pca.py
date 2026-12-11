"""Each solver's entrypoint takes exactly its own knobs; the knobs reach sklearn."""

import numpy as np
import pytest
import scipy.sparse as sp

from pca import SOLVERS, parser, run_pca

KNOBS = {
    "arpack": dict(random_seed=0, tol=0.0),
    "randomized": dict(random_seed=0, n_iter=7, n_oversamples=10, power_iteration_normalizer="auto"),
    "full": {},
    "covariance_eigh": {},
}
FOREIGN = {  # a knob from another solver
    "arpack": dict(n_iter=7),
    "randomized": dict(tol=0.0),
    "full": dict(random_seed=0),
    "covariance_eigh": dict(random_seed=0),
}


def flags(knobs):
    return [x for k, v in knobs.items() for x in (f"--{k}", str(v))]


@pytest.fixture
def base(tmp_path):
    h5 = tmp_path / "x.h5"
    h5.touch()
    return ["--normalized_selected_h5", str(h5), "--n_components", "5", "--dtype", "input",
            "--output", f"embedding_tsv={tmp_path / 'e.tsv'}",
            "--output", f"loadings_tsv={tmp_path / 'l.tsv'}"]


@pytest.mark.parametrize("solver", SOLVERS)
def test_parses_its_own_knobs(solver, base):
    args = parser(solver).parse(base + flags(KNOBS[solver]))
    assert {k: getattr(args, k) for k in KNOBS[solver]} == KNOBS[solver]


@pytest.mark.parametrize("solver", [s for s in SOLVERS if KNOBS[s]])
def test_every_knob_is_required(solver, base, capsys):
    *kept, (dropped, _) = KNOBS[solver].items()
    with pytest.raises(SystemExit):
        parser(solver).parse(base + flags(dict(kept)))
    assert f"--{dropped}" in capsys.readouterr().err


@pytest.mark.parametrize("solver", SOLVERS)
def test_rejects_another_solvers_knob(solver, base, capsys):
    with pytest.raises(SystemExit):
        parser(solver).parse(base + flags(KNOBS[solver] | FOREIGN[solver]))
    assert "unrecognized arguments" in capsys.readouterr().err


def test_randomized_knobs_reach_sklearn():
    """More power iterations bring the subspace closer to the exact one (a flat-spectrum
    matrix, where it shows): if the knobs were dropped on the way, the three would be equal."""
    X = np.random.default_rng(0).poisson(0.3, (400, 120)).astype(float)
    q_exact, _ = np.linalg.qr(run_pca(X, "full", 5)[0])

    def dist(n_iter, n_oversamples):  # 1 - cos of the largest principal angle to the exact subspace
        knobs = KNOBS["randomized"] | dict(n_iter=n_iter, n_oversamples=n_oversamples)
        q, _ = np.linalg.qr(run_pca(X, "randomized", 5, **knobs)[0])
        return 1 - np.linalg.svd(q.T @ q_exact, compute_uv=False).min()

    assert dist(0, 1) > 2 * dist(7, 10) > 4 * dist(20, 10)


@pytest.mark.parametrize("solver", SOLVERS)
def test_shapes_on_the_input_each_solver_gets(solver):
    dense, _ = SOLVERS[solver]
    X = sp.random(60, 30, density=0.3, format="csr", random_state=0)
    emb, load = run_pca(X.toarray() if dense else X, solver, 5, **KNOBS[solver])
    assert emb.shape == (60, 5) and load.shape == (30, 5)
