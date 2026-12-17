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
estimator scanpy dispatches to.

Parameters
----------
Every parameter is required (no defaults); --solver decides which ones the
command line takes, so a knob another solver ignores is an unrecognized argument:

  solver            input    parameters (besides --n_components, --dtype)
  arpack            sparse   --random_seed --tol
  randomized-halko  dense    --random_seed --n_iter --n_oversamples --power_iteration_normalizer
  full              dense
  covariance-eigh   sparse

Input is densified only for the two solvers sklearn runs on dense input alone.
BLAS threads follow OMP_NUM_THREADS (snakemake sets it to the rule's threads).

Genes are mean-centred only (sklearn's PCA does that itself), no variance
scaling, as in the sibling PCA modules. Sparse randomized PCA (implicit
centring around a range finder) is not here: sklearn does not have it, and
scrapper and rapids-singlecell already provide that arm.

Output
------
embedding_tsv   cell_id  PC1 .. PC{n_components}, one row per cell
loadings_tsv    gene_id  PC1 .. PC{n_components}, one row per gene
"""

import argparse
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA
from obkit import cli
from obkit.logger import init_logger, phase

sys.path.insert(0, str(Path(__file__).parent / "src"))  # module-local writers
from writers import Embedding, write_embeddings, write_loadings  # noqa: E402


# solver -> (sklearn svd_solver, input density it is run on)
SOLVERS = {
    "arpack":           ("arpack",          "sparse"),
    "randomized-halko": ("randomized",      "dense"),
    "full":             ("full",            "dense"),
    "covariance-eigh":  ("covariance_eigh", "sparse"),
}

ARGS_BY_SOLVER = {
    "arpack": {"random_seed": int, "tol": float},
    "randomized-halko": {"random_seed": int, "n_iter": int, "n_oversamples": int,
                         "power_iteration_normalizer": cli.param(str, choices=["auto", "QR", "LU", "none"])},
    "full": {},
    "covariance-eigh": {},
}
# our parameter name -> sklearn's
SKLEARN_NAME = {"random_seed": "random_state", "n_iter": "iterated_power"}


def parse_args(argv=None):
    peek = argparse.ArgumentParser(add_help=False)
    peek.add_argument("--solver", choices=SOLVERS, required=True)
    solver = peek.parse_known_args(argv)[0].solver
    return (
        cli.schema("src/common/schema/PCA.json")
        .params(
            solver=cli.param(str, choices=list(SOLVERS)),
            n_components=int,
            # "input" leaves the matrix as read (float64 from the FEAT stage).
            dtype=cli.param(str, choices=["input", "float32", "float64"]),
            **ARGS_BY_SOLVER[solver],
        )
        .outputs("embedding_tsv", "loadings_tsv")
        .parse(argv)
    )


def load_matrix(h5_path, dense):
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


def run_pca(X, solver, n_components, **knobs):
    pca = PCA(n_components=n_components, svd_solver=SOLVERS[solver][0],
              **{SKLEARN_NAME.get(k, k): v for k, v in knobs.items()})
    embedding = pca.fit_transform(X)
    return np.asarray(embedding, dtype=np.float64), np.asarray(pca.components_.T, dtype=np.float64)


def main():
    args = parse_args()
    solver = args.solver
    knobs = {k: getattr(args, k) for k in ARGS_BY_SOLVER[solver]}
    print(f"Full command: {' '.join(sys.argv)}")
    print(f"  OMP_NUM_THREADS: {os.environ.get('OMP_NUM_THREADS', 'unset')}")
    for k, v in vars(args).items():
        if k not in ("outputs", "from_files"):
            print(f"  {k}: {v}")
    for oid, path in args.outputs.items():
        print(f"  output {oid}: {path}")

    embedding_out = args.outputs["embedding_tsv"]
    loadings_out = args.outputs["loadings_tsv"]
    init_logger(dir=str(embedding_out.parent))   # obkit-events.jsonl next to the outputs

    with phase("load") as attrs:
        X, cell_ids, gene_ids = load_matrix(args.normalized_selected_h5, SOLVERS[solver][1] == "dense")
        if args.dtype != "input":
            X = X.astype(args.dtype)
        print(f"  compute dtype: {X.dtype}")
        attrs["n_cells"], attrs["n_genes"] = X.shape
    print(f"  matrix (cells x genes): {X.shape}")

    with phase("pca") as attrs:
        embedding, loadings = run_pca(X, solver, args.n_components, **knobs)
        attrs["solver"] = solver
        attrs["n_components"] = args.n_components
        attrs.update(knobs)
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
