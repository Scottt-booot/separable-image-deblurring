# Direct Solvers and Regularization for Separable Image Deblurring

[中文 README](README.zh-CN.md)

Tiny changes in a blurred image can leave the data residual near machine precision while substantially changing the recovered image. This project studies when that happens in separable deblurring and how sequential regularized least squares changes the result.

The model is $A_\ell X A_r = B$. The implementation compares library LU, library QR, and a custom Householder QR that stores reflectors and applies them to multiple right-hand sides. A matched experiment holds the synthetic image fixed, changes the blur, and compares perturbation directions at the same Frobenius norm.

## Results

On the $96\times96$ synthetic fruit scene with symmetric blur, an observation perturbation of relative magnitude $10^{-8}$ gives the following relative Frobenius forward errors.

| Perturbation | Direct solve | Two-stage regularized solve |
|---|---:|---:|
| Clean observation | $3.09\times10^{-10}$ | 5.46% |
| Seeded random direction | 0.76% | 5.46% |
| Most sensitive direction | 21.27% | 5.46% |

For the sensitive-direction direct solve, the relative data residual is $2.24\times10^{-16}$. The regularization parameter is selected on a separate facade scene and reused on the fruit scene. It reduces error in the sensitive case and introduces bias on the clean case. The motion-blur control uses the same fruit scene and has a two-sided condition number of about 35, compared with $2.20\times10^7$ for the symmetric case.

![Relative forward error for equal-norm perturbations under symmetric and motion blur](results/perturbations.png)

The reconstruction comparison is available alongside the full benchmark tables. [Reconstruction figure](results/reconstructions.png) · [Perturbation metrics](results/perturbations.csv) · [Clean solver comparison](results/noise_free.csv) · [Parameter selection](results/calibration.csv) · [Spectral diagnostics](results/diagnostics.json)

## Run the benchmark

Use Python 3.11 or later. From the repository root, run these commands in the same Python environment.

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python experiments/run_benchmark.py --output outputs/benchmark
```

All pixels are generated analytically. The run writes tables, figures, and environment details to the chosen output directory. Use a new path for subsequent runs. See the reproduction notes for parameter changes and comparison tolerances. [Reproducibility guide](docs/reproducibility.md)

## Repository guide

| Path | Role |
|---|---|
| `src/separable_deblurring/` | Synthetic scenes, blur operators, sensitivity diagnostics, and solvers |
| `experiments/` | Benchmark entry point and experiment configuration |
| `tests/` | Factorization, transpose, regularization, and directional-gain checks |
| `results/` | A recorded benchmark run with plots, tables, and environment details |
| `data/` | Synthetic data provenance |
| `docs/` | Mathematical methods, file responsibilities, and reproduction instructions |

[Project structure and data flow](docs/project_structure.md) · [Numerical methods](docs/methods.md) · [Data provenance](data/README.md)
