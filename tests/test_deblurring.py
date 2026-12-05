import unittest

import numpy as np

from separable_deblurring.model import blur_kernels, observation_grid, sensitivity, synthetic_image
from separable_deblurring.solvers import apply_householder, householder_factor, householder_solve, library_lu, library_qr, regularized_qr, solve_image


class SolverTests(unittest.TestCase):
    def test_economy_qr_factorization_and_rectangular_solve(self):
        matrix = np.array([[3., 1.], [2., 3.], [1., 0.], [2., -1.]])
        rhs = np.array([[0., 2.], [1., 0.], [2., 1.], [-1., 3.]])
        upper, reflectors = householder_factor(matrix)
        thin_orthogonal = apply_householder(reflectors, np.eye(4, 2), transpose=False)
        np.testing.assert_allclose(thin_orthogonal @ upper, matrix, atol=1e-13)
        np.testing.assert_allclose(thin_orthogonal.T @ thin_orthogonal, np.eye(2), atol=1e-13)
        np.testing.assert_allclose(householder_solve(matrix, rhs), np.linalg.lstsq(matrix, rhs, rcond=None)[0], atol=1e-13)

    def test_bilateral_transpose_with_two_nonsymmetric_kernels(self):
        left = np.array([[4., 1., 0.], [2., 5., 1.], [0., 1., 4.]])
        right = np.array([[3., 1., 2.], [0., 4., -1.], [1., 0., 5.]])
        truth = np.arange(9, dtype=float).reshape(3, 3) / 8
        observation = left @ truth @ right
        for solver in (library_lu, library_qr, householder_solve):
            with self.subTest(solver=solver.__name__):
                np.testing.assert_allclose(solve_image(solver, observation, left, right)[1], truth, atol=1e-13)

    def test_augmented_qr_with_rank_deficiency(self):
        matrix = np.array([[1., 2.], [2., 4.], [0., 0.]])
        rhs = np.array([[1., 2.], [0., 1.], [1., 0.]])
        parameter = .01
        augmented = np.vstack((matrix, np.sqrt(parameter) * np.eye(2)))
        target = np.vstack((rhs, np.zeros((2, 2))))
        np.testing.assert_allclose(regularized_qr(matrix, rhs, parameter), np.linalg.lstsq(augmented, target, rcond=None)[0], atol=1e-13)

    def test_equal_norm_perturbations_and_sensitive_gain(self):
        truth = synthetic_image(20, "fruit")
        left, right = blur_kernels(len(truth), "symmetric", 4)
        blurry = left @ truth @ right
        diagnostics, mode = sensitivity(left, right)
        observations = list(observation_grid(blurry, mode, (1e-6,), 25))
        for label, amplitude, observed in observations[1:]:
            with self.subTest(direction=label):
                realized = np.linalg.norm(observed - blurry) / np.linalg.norm(blurry)
                self.assertAlmostEqual(realized, amplitude, places=14)
        _, estimate = solve_image(householder_solve, observations[-1][2], left, right)
        measured = np.linalg.norm(estimate - truth) / np.linalg.norm(observations[-1][2] - blurry)
        self.assertAlmostEqual(measured / diagnostics["maximum_absolute_gain"], 1., places=7)


if __name__ == "__main__":
    unittest.main()
