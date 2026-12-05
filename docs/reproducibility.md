# Reproducibility

Run the default benchmark from the repository root after installing the package in a Python 3.11+ environment.

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python experiments/run_benchmark.py --config experiments/configs/benchmark.json --output outputs/benchmark
```

The run produces six clean-solve rows, 28 perturbation rows, the calibration grid, spectral diagnostics, and two PNG figures. The default configuration fixes the seed and uses a `64 × 64` calibration image and `96 × 96` validation image. `results/diagnostics.json` records the exact environment of the checked-in run.

| Output | Meaning |
|---|---|
| `noise_free.csv` | Forward error, data residual, and median elapsed time across five warmed solves |
| `perturbations.csv` | Assigned and realized amplitudes, forward error, data residual, and change relative to each method's clean output |
| `calibration.csv` | Largest forward error on the calibration conditions for each parameter |
| `diagnostics.json` | Configuration, chosen parameter, Python and library versions, and sensitive-gain comparison |
| `perturbations.png` | Equal-norm perturbation results on shared logarithmic error axes |
| `reconstructions.png` | Images at the configured display amplitude |

Use tolerances for comparisons across BLAS implementations. Substantial changes in the perturbation trends, the selected parameter, or the analytical gain check warrant investigation. The last digits of forward errors near machine precision and the median wall-clock times depend on the environment. Local timing includes two factorizations and solves and is recorded as a diagnostic.

Run new configurations into new directories so comparisons remain traceable. The checked-in benchmark artifacts are small enough to review directly. Local output folders and Python caches are covered by `.gitignore`.

[Home](../README.md) · [Project structure](project_structure.md)
