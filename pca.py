#!/usr/bin/env python3
"""
PCA module (scikit-learn) for omnibenchmark: sklearn.decomposition.PCA with its
solver knobs exposed.

Why this module exists
----------------------
omni-scrna/scanpy runs every solver through sc.pp.pca, which passes on the
solver name and the seed and nothing else. The knobs that make solvers
comparable (power iterations, oversampling, the arpack tolerance) live one layer
down, in sklearn. This module calls that layer directly; it is the same
estimator scanpy dispatches to, so with the knobs at their defaults the two
agree.

Genes are mean-centred only (sklearn's PCA does that itself), no variance
scaling, as in the sibling PCA modules.

What runs and what is rejected (validate_args)
----------------------------------------------
A combination that would not run as asked is an error:

  --solver randomized / full, sparse input   sklearn refuses it: pass --dense true
  --solver full / covariance_eigh            deterministic: --random_seed is rejected
  --solver arpack / randomized               seeded: --random_seed is required
  --n_iter, --n_oversamples,
  --power_iteration_normalizer               randomized only
  --tol                                      arpack only

Sparse randomized PCA (implicit centring around a range finder) is not here:
sklearn does not have it, and scrapper and rapids-singlecell already provide
that arm.

Output
------
embedding_tsv   cell_id  PC1 .. PC{n_components}, one row per cell
loadings_tsv    gene_id  PC1 .. PC{n_components}, one row per gene
"""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from obkit import cli
from obkit.logger import init_logger

sys.path.insert(0, str(Path(__file__).parent / "src"))  # module-local writers, phases
from writers import Embedding, write_embeddings, write_loadings  # noqa: E402
from phases import phase  # noqa: E402

SEEDED = {"arpack", "randomized"}            # random start vector / test matrix
DETERMINISTIC = {"full", "covariance_eigh"}  # no RNG
DENSE_ONLY = {"randomized", "full"}          # sklearn refuses sparse input for these

# sklearn's own defaults. A knob left here is "not set", which is how validate_args
# tells a knob passed to a solver that ignores it.
RANDOMIZED_DEFAULTS = {"n_iter": "auto", "n_oversamples": 10, "power_iteration_normalizer": "auto"}
TOL_DEFAULT = 0.0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return (
        cli.schema("src/common/schema/PCA.json")
        .params(
            solver=cli.param(str, choices=sorted(SEEDED | DETERMINISTIC)),
            dense=cli.param(str, default="false", choices=["true", "false"]),
            # "input" leaves the matrix as read (float64 from the FEAT stage).
            dtype=cli.param(str, default="input", choices=["input", "float32", "float64"]),
            # Snakemake exports OMP_NUM_THREADS = <rule threads>. 0 = inherit.
            blas_threads=cli.param(int, default=0),
            n_components=int,
            random_seed=cli.param(int, default=None),
            # randomized: power iterations (sklearn iterated_power; "auto" is 7 when
            # n_components < 0.1 * min(shape), else 4), oversampling, and the
            # normaliser between power iterations.
            n_iter=cli.param(str, default=RANDOMIZED_DEFAULTS["n_iter"]),
            n_oversamples=cli.param(int, default=RANDOMIZED_DEFAULTS["n_oversamples"]),
            power_iteration_normalizer=cli.param(
                str, default=RANDOMIZED_DEFAULTS["power_iteration_normalizer"],
                choices=["auto", "QR", "LU", "none"]),
            # arpack: convergence tolerance (0 = machine precision).
            tol=cli.param(float, default=TOL_DEFAULT),
        )
        .outputs("embedding_tsv", "loadings_tsv")
        .parse(argv)
    )


def validate_args(args):
    """Exit on a solver, input, seed or knob combination that would not run as asked."""
    s = args.solver
    if s in DENSE_ONLY and args.dense != "true":
        sys.exit(f"error: --solver {s} needs --dense true: on sparse input sklearn's PCA "
                 "accepts only arpack and covariance_eigh")
    if s in DETERMINISTIC and args.random_seed is not None:
        sys.exit(f"error: --solver {s} is deterministic and takes no --random_seed")
    if s in SEEDED and args.random_seed is None:
        sys.exit(f"error: --solver {s} is seeded: pass --random_seed")
    if args.n_iter != "auto" and not args.n_iter.isdigit():
        sys.exit(f"error: --n_iter must be 'auto' or a non-negative integer, got {args.n_iter!r}")
    if s != "randomized":
        for k, default in RANDOMIZED_DEFAULTS.items():
            if getattr(args, k) != default:
                sys.exit(f"error: --{k} applies to --solver randomized only, not {s}")
    if s != "arpack" and args.tol != TOL_DEFAULT:
        sys.exit(f"error: --tol applies to --solver arpack only, not {s}")


def load_matrix(h5_path, dense=False):
    with h5py.File(h5_path, "r") as h5:
        g = h5["matrix"]
        data = g["data"][:]
        indices = g["indices"][:]
        indptr = g["indptr"][:]
        shape = tuple(g["shape"][:])
        gene_ids = g["genes"][:].astype(str)
        cell_ids = g["barcodes"][:].astype(str)

    X = sp.csc_matrix((data, indices, indptr), shape=shape).T.tocsr()  # cells x genes
    if dense:
        X = X.toarray()
        print(f"  dense matrix: {X.nbytes / 1e6:.0f} MB")
    return X, cell_ids, gene_ids


def run_pca(X, args):
    pca = PCA(
        n_components=args.n_components,
        svd_solver=args.solver,
        random_state=args.random_seed,
        iterated_power="auto" if args.n_iter == "auto" else int(args.n_iter),
        n_oversamples=args.n_oversamples,
        power_iteration_normalizer=args.power_iteration_normalizer,
        tol=args.tol,
    )
    limits = args.blas_threads if args.blas_threads > 0 else None
    if limits:
        print(f"  blas threads limited to {limits} "
              f"(OMP_NUM_THREADS was {os.environ.get('OMP_NUM_THREADS', 'unset')})")
    with threadpool_limits(limits=limits):
        embedding = pca.fit_transform(X)
    return np.asarray(embedding, dtype=np.float64), np.asarray(pca.components_.T, dtype=np.float64)


def main():
    args = parse_args()
    validate_args(args)
    print(f"Full command: {' '.join(sys.argv)}")
    for k, v in vars(args).items():
        if k not in ("outputs", "from_files"):
            print(f"  {k}: {v}")
    for oid, path in args.outputs.items():
        print(f"  output {oid}: {path}")

    embedding_out = args.outputs["embedding_tsv"]
    loadings_out = args.outputs["loadings_tsv"]
    init_logger(str(embedding_out.parent))   # obkit-events.jsonl next to the outputs

    with phase("load") as attrs:
        X, cell_ids, gene_ids = load_matrix(args.normalized_selected_h5, dense=args.dense == "true")
        if args.dtype != "input":
            X = X.astype(args.dtype)
        print(f"  compute dtype: {X.dtype}")
        attrs["n_cells"], attrs["n_genes"] = X.shape
    print(f"  matrix (cells x genes): {X.shape}")

    with phase("pca") as attrs:
        embedding, loadings = run_pca(X, args)
        attrs["solver"] = args.solver
        attrs["n_components"] = args.n_components
    assert embedding.shape == (len(cell_ids), args.n_components), embedding.shape
    assert loadings.shape == (len(gene_ids), args.n_components), loadings.shape
    print(f"  embedding: {embedding.shape}, loadings: {loadings.shape}")

    with phase("write"):
        col_names = [f"PC{i + 1}" for i in range(embedding.shape[1])]
        write_embeddings(Embedding(embedding, list(cell_ids), col_names), embedding_out)
        write_loadings(Embedding(loadings, list(gene_ids), col_names), loadings_out)
    print(f"  wrote: {embedding_out}")
    print(f"  wrote: {loadings_out}")


if __name__ == "__main__":
    main()
