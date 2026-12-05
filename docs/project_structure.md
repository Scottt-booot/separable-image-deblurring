# Project structure

The package defines the numerical operations, the experiment selects a configuration and records observations, and the result files preserve the measurements for a specific run.

```text
src/separable_deblurring/model.py    synthetic scenes, kernels, perturbations and condition numbers
src/separable_deblurring/solvers.py  LU, QR, Householder reflections and augmented least squares
experiments/configs/benchmark.json   scene sizes, kernel radius, noise amplitudes, seed and lambda grid
experiments/run_benchmark.py        calibration, validation, metrics and figures
tests/test_deblurring.py            numerical regression tests
results/                           checked-in evidence from the documented benchmark
data/README.md                      image generation and provenance
```

## Data flow

1. The experiment reads the JSON configuration and generates a calibration scene and a validation scene.
2. `model.py` forms the left and right blur matrices and applies them to the image. It computes singular vectors for the sensitive direction.
3. On the calibration scene, the experiment selects a regularization parameter using the worst forward error across the configured conditions.
4. The validation scene is used with two blur kernels. `solvers.py` solves both axes, and the experiment measures forward error and data residual on each observed image.
5. The experiment writes CSV tables, spectral diagnostics, and two figures to the requested output directory.

## Common changes

| Change | Start here |
|---|---|
| Test different noise levels or scene sizes | Copy the JSON configuration and pass it through `--config`. |
| Add a blur family | Implement its matrices in `model.py` and add it to the experiment's validation set. |
| Add a direct solver | Implement a callable accepting `(matrix, rhs)` and include it in `DIRECT_METHODS`. |
| Validate right-side orientation | Run `test_bilateral_transpose_with_two_nonsymmetric_kernels`. |
| Rebuild the figures | Run the benchmark with a fresh output directory and review its diagnostics before selecting figures for `results/`. |

[Home](../README.md) · [Reproducibility](reproducibility.md)
