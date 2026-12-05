import numpy as np
from scipy.linalg import lu_factor, lu_solve, qr, solve_triangular


def library_lu(matrix, rhs):
    factors = lu_factor(matrix, check_finite=False)
    return lu_solve(factors, rhs, check_finite=False)


def library_qr(matrix, rhs):
    orthogonal, upper = qr(matrix, mode="economic", check_finite=False)
    return solve_triangular(upper, orthogonal.T @ rhs, check_finite=False)


def householder_factor(matrix):
    work = np.array(matrix, dtype=np.float64, copy=True, order="C")
    rows, columns = work.shape
    if rows < columns:
        raise ValueError("Householder QR requires at least as many rows as columns")
    reflectors = []
    for column in range(columns):
        vector = work[column:, column].copy()
        if not np.any(vector[1:]):
            continue
        scale = np.max(np.abs(vector))
        vector /= scale
        diagonal = -np.copysign(np.linalg.norm(vector), vector[0])
        vector[0] -= diagonal
        vector /= np.linalg.norm(vector)
        block = work[column:, column:]
        block -= 2 * np.outer(vector, vector @ block)
        work[column, column] = scale * diagonal
        work[column + 1:, column] = 0
        reflectors.append((column, vector))
    return work[:columns].copy(), reflectors


def apply_householder(reflectors, rhs, transpose=True):
    result = np.array(rhs, dtype=np.float64, copy=True, order="C")
    matrix = result.reshape(len(result), -1)
    sequence = reflectors if transpose else reversed(reflectors)
    for column, vector in sequence:
        block = matrix[column:]
        block -= 2 * np.outer(vector, vector @ block)
    return result


def back_substitute(upper, rhs):
    if np.any(np.diag(upper) == 0):
        raise np.linalg.LinAlgError("Singular triangular system")
    result = rhs.copy()
    for row in range(len(upper) - 1, -1, -1):
        result[row] -= upper[row, row + 1:] @ result[row + 1:]
        result[row] /= upper[row, row]
    return result


def householder_solve(matrix, rhs):
    upper, reflectors = householder_factor(matrix)
    transformed = apply_householder(reflectors, rhs)
    return back_substitute(upper, transformed[:len(upper)])


def regularized_qr(matrix, rhs, parameter):
    if not np.isfinite(parameter) or parameter < 0:
        raise ValueError("The regularization parameter must be finite and nonnegative.")
    if parameter == 0:
        return householder_solve(matrix, rhs)
    columns = matrix.shape[1]
    augmented = np.vstack((matrix, np.sqrt(parameter) * np.eye(columns)))
    padding = ((0, columns),) + ((0, 0),) * (rhs.ndim - 1)
    return householder_solve(augmented, np.pad(rhs, padding))


def solve_image(solve, blurry, left, right):
    intermediate = solve(left, blurry)
    reconstructed = solve(right.T, intermediate.T).T
    return intermediate, reconstructed
