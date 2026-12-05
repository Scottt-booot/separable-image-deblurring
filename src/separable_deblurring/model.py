import numpy as np
from scipy.linalg import svd


def synthetic_image(size, scene):
    coordinates = np.linspace(0, 1, size)
    x, y = np.meshgrid(coordinates, coordinates)
    if scene == "facade":
        facade = (x > 0.16) & (x < 0.84) & (y > 0.20) & (y < 0.88)
        windows = (np.mod(x * 10, 1) < 0.48) & (np.mod(y * 10, 1) < 0.55) & facade
        roof = (y < 0.22) & (y > 0.07 + 0.46 * np.abs(x - 0.5)) & (np.abs(x - 0.5) < 0.34)
        return np.clip(0.16 + 0.29 * y + 0.27 * facade - 0.34 * windows + 0.36 * roof, 0, 1)
    if scene == "fruit":
        image = 0.12 + 0.17 * (1 - y) + 0.04 * np.cos(32 * x) * np.cos(21 * y)
        for cx, cy, radius, shade in ((.32, .35, .22, .33), (.67, .38, .21, .45), (.50, .66, .19, .5)):
            distance = (x - cx) ** 2 + (y - cy) ** 2
            highlight = np.exp(-((x - cx + .07) ** 2 + (y - cy + .08) ** 2) / .013)
            image += (distance < radius**2) * (shade + 0.26 * highlight - 2.2 * distance)
        return np.clip(image, 0, 1)
    raise ValueError(f"Unknown synthetic scene: {scene}")


def diagonal_kernel(size, weights, first_offset):
    kernel = np.zeros((size, size))
    weights = np.asarray(weights, dtype=float)
    for offset, weight in enumerate(weights / weights.sum(), first_offset):
        rows = np.arange(max(0, -offset), min(size, size - offset))
        kernel[rows, rows + offset] = weight
    return kernel


def blur_kernels(size, family, radius):
    if family == "symmetric":
        weights = radius + 1 - np.abs(np.arange(-radius, radius + 1))
        kernel = diagonal_kernel(size, weights, -radius)
        return kernel, kernel
    if family == "motion":
        return diagonal_kernel(size, [4, 3, 2, 1], 0), diagonal_kernel(size, [1, 2, 3, 4, 5, 6], -5)
    raise ValueError(f"Unknown kernel family: {family}")


def sensitivity(left, right):
    left_u, left_s, _ = svd(left, full_matrices=False)
    _, right_s, right_vh = svd(right, full_matrices=False)
    if min(left_s[-1], right_s[-1]) <= 0:
        raise ValueError("The direct-solve benchmark requires invertible kernels.")
    minimum = float(left_s[-1] * right_s[-1])
    return {
        "left_sigma_min": float(left_s[-1]),
        "right_sigma_min": float(right_s[-1]),
        "operator_condition_2": float(left_s[0] * right_s[0] / minimum),
        "maximum_absolute_gain": 1 / minimum,
    }, np.outer(left_u[:, -1], right_vh[-1])


def observation_grid(blurry, sensitive, amplitudes, seed):
    yield "clean", 0.0, blurry
    random = np.random.default_rng(seed).standard_normal(blurry.shape)
    scale = np.linalg.norm(blurry)
    for label, direction in (("random", random), ("sensitive", sensitive)):
        direction = direction / np.linalg.norm(direction)
        for amplitude in amplitudes:
            yield label, amplitude, blurry + (amplitude * scale) * direction


def relative_error(computed, expected):
    return float(np.linalg.norm(computed - expected) / np.linalg.norm(expected))
