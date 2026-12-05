# Numerical methods

## Separable linear model

For a clean image $X$, the data satisfy $B=A_\ell X A_r$. The implementation solves $A_\ell Y=B$ and $A_r^{\mathsf T}X^{\mathsf T}=Y^{\mathsf T}$ using blocks of right-hand sides. A nonsymmetric test case exercises the transpose in the second solve. The kernels are finite Toeplitz matrices with zero extension at the boundary. The symmetric kernel uses normalized triangular weights along its diagonals. The motion kernels use finite, one-sided triangular weights on opposite sides.

The LU and QR baselines use SciPy. Custom Householder QR scales the active vector before choosing a cancellation-avoiding sign, applies the reflectors in elimination order, and solves the triangular system by back substitution. The stored reflector vectors allow direct application of $Q^{\mathsf T}$ to every right-hand side.

## Perturbation directions

Vectorization gives $A_r^{\mathsf T}\otimes A_\ell$. Its singular values are the pairwise products of the singular values of the kernels. The two-sided condition number is therefore $\kappa_2(A_\ell)\kappa_2(A_r)$. For invertible kernels the worst absolute inverse gain is $1/(\sigma_{\min}(A_\ell)\sigma_{\min}(A_r))$.

The sensitive direction in observation space is $u_{\ell,\min} v_{r,\min}^{\mathsf T}$, where the factors are a left singular vector of $A_\ell$ and a right singular vector of $A_r$. The random direction is a seeded Gaussian matrix. Each direction is normalized before scaling to the same relative observation amplitude. The tests and recorded diagnostics compare the measured solution change on the sensitive direction with the analytical gain.

## Two-stage regularization

The one-sided regularized subproblem for an observation block $C$ minimizes $\|AZ-C\|_F^2+\lambda\|Z\|_F^2$. The implementation applies Householder QR to the vertically stacked matrix $[A;\sqrt{\lambda}I]$ and the stacked right-hand side $[C;0]$. This is used in succession for the left and transposed right solves with a common $\lambda$. Each stage replaces its inverse singular factor $1/\sigma$ by $\sigma/(\sigma^2+\lambda)$.

The grid search minimizes the maximum forward error over the clean and perturbed calibration observations. The selected parameter is reused as-is on both validation kernels. Evaluating a clean observation alongside noisy ones exposes the bias from damping small singular values.

The forward-error metric is $\|\widehat X-X\|_F/\|X\|_F$. The data residual is $\|A_\ell\widehat X A_r-B_{\mathrm{obs}}\|_F/\|B_{\mathrm{obs}}\|_F$. Both use the full numerical arrays. Images are rendered on a common $[0,1]$ intensity scale.

## References and provenance

- The original numerical study grew out of numerical methods coursework at CUHK-Shenzhen. The benchmark published here generates its own synthetic scenes and records their results.
- Householder, A. S. (1958). *Unitary Triangularization of a Nonsymmetric Matrix*. [DOI](https://doi.org/10.1145/320941.320947)
- Hansen, P. C., Nagy, J. G., and O'Leary, D. P. (2006). *Deblurring Images: Matrices, Spectra, and Filtering*. [SIAM](https://doi.org/10.1137/1.9780898718874)
- Boyd, S. and Vandenberghe, L. (2018). *Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares*. [Open textbook](https://web.stanford.edu/~boyd/vmls/vmls.pdf)

[Home](../README.md) · [Project structure](project_structure.md)
