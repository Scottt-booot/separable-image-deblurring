# Data provenance

The benchmark generates both grayscale reference images with NumPy. The calibration scene uses a facade with periodic window edges. The validation scene uses overlapping smooth objects and a low-amplitude textured background. The source code for both is in [`model.py`](../src/separable_deblurring/model.py), and the input dimensions and seed are in [`benchmark.json`](../experiments/configs/benchmark.json).

The images use unit-interval intensities. Two Toeplitz kernel families act on the same validation image to form matched observations. The source images and perturbed observations are generated locally during the run.
