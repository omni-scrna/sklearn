# sklearn

scikit-learn modules for the omni-scrna split-stages benchmark (api 0.8.0).

| entrypoint | stage | script |
| --- | --- | --- |
| `isomap` | ISOMAP | `isomap.py` (see its docstring) |
| `pca-arpack`, `pca-randomized`, `pca-full`, `pca-covariance-eigh` | PCA | `pca_<solver>.py`, shared code in `pca.py` |

## Setup

```sh
pixi install
pixi run -e test test
```

## PCA

`sklearn.decomposition.PCA` with the solver knobs exposed. It is the estimator
`sc.pp.pca` dispatches to, called directly, because scanpy passes on only the
solver name and the seed.

One entrypoint per solver. Every parameter is required, and each entrypoint
takes only the parameters its solver uses, so there is nothing to cross-check:
a knob from another solver is an unrecognized argument.

| entrypoint | input | parameters (besides `--n_components`, `--dtype input\|float32\|float64`) |
| --- | --- | --- |
| `pca-arpack` | sparse | `--random_seed`, `--tol` |
| `pca-randomized` | dense | `--random_seed`, `--n_iter`, `--n_oversamples`, `--power_iteration_normalizer auto\|QR\|LU\|none` |
| `pca-full` | dense | |
| `pca-covariance-eigh` | sparse | |

`--n_iter` is sklearn's `iterated_power`, as an integer (sklearn's `auto` is 7
when `n_components < 0.1 * min(shape)`, else 4). BLAS threads follow
`OMP_NUM_THREADS`. Each entrypoint also has a `-prof` variant run under `denet`.

```sh
pixi run ./pca_randomized.py \
  --normalized_selected_h5 <FEAT output> \
  --output embedding_tsv=<path> --output loadings_tsv=<path> \
  --n_components 50 --dtype input \
  --random_seed 42 --n_iter 7 --n_oversamples 10 --power_iteration_normalizer auto
```

In a plan:

```yaml
      - id: pc_sklearn_randomized
        software_environment: "sklearn"
        repository:
          url: https://github.com/omni-scrna/sklearn
          commit: api-0.8.0
          entrypoint: pca-randomized
        parameters:
          - n_components: 50
            dtype: input
            random_seed: 42
            n_iter: [2, 7]
            n_oversamples: 10
            power_iteration_normalizer: auto
```

## Conda environment export

```sh
pixi run export-env     # writes envs/sklearn.yml; do not edit it by hand
```
