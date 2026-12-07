# sklearn

scikit-learn modules for the omni-scrna split-stages benchmark (api 0.8.0).

| entrypoint | stage | script |
| --- | --- | --- |
| `isomap` | ISOMAP | `isomap.py` (see its docstring) |
| `pca` | PCA | `pca.py` |

## Setup

```sh
pixi install
pixi run -e test test
```

## PCA

`sklearn.decomposition.PCA` with the solver knobs exposed. It is the estimator
`sc.pp.pca` dispatches to, called directly, because scanpy passes on only the
solver name and the seed. With the knobs at their defaults it agrees with
`omni-scrna/scanpy` (be1, arpack, 50 PCs: 1e-6, scanpy's float32 output
rounding).

```sh
pixi run python pca.py \
  --output_dir <dir> --name <module id> \
  --normalized_selected_h5 <FEAT output> \
  --output embedding_tsv=<path> --output loadings_tsv=<path> \
  --solver <arpack|randomized|full|covariance_eigh> \
  --n_components <int> \
  [--random_seed <int>] [--dense true|false] [--dtype input|float32|float64] \
  [--blas_threads <int>] \
  [--n_iter auto|<int>] [--n_oversamples <int>] [--power_iteration_normalizer auto|QR|LU|none] \
  [--tol <float>]
```

| solver | input | `--random_seed` | knobs |
| --- | --- | --- | --- |
| `arpack` | sparse or dense | required | `--tol` |
| `randomized` | `--dense true` only | required | `--n_iter`, `--n_oversamples`, `--power_iteration_normalizer` |
| `full` | `--dense true` only | rejected | |
| `covariance_eigh` | sparse or dense | rejected | |

Any other combination exits with an error before the matrix is read. `--n_iter`
is sklearn's `iterated_power`; `auto` is 7 when `n_components < 0.1 * min(shape)`,
else 4.

In a plan:

```yaml
      - id: pc_sklearn
        software_environment: "sklearn"
        repository:
          url: https://github.com/omni-scrna/sklearn
          commit: api-0.8.0
          entrypoint: pca
        parameters:
          - solver: [randomized]
            dense: "true"
            n_components: 50
            random_seed: 42
            n_iter: [2, 7]
            n_oversamples: 10
```

## Conda environment export

```sh
pixi run export-env     # writes envs/sklearn.yml; do not edit it by hand
```
