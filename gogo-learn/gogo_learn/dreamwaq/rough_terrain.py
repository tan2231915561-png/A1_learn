"""Bounded curriculum roughness, independent of IsaacLab and the simulator."""

from __future__ import annotations

from numbers import Real

import numpy as np
from scipy.interpolate import RectBivariateSpline


def _finite_real(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real number, got {value!r}.")
    return float(value)


def _pair(values: tuple[float, float], name: str) -> tuple[float, float]:
    if not isinstance(values, (tuple, list, np.ndarray)) or np.shape(values) != (2,):
        raise ValueError(f"{name} must contain exactly two finite real numbers.")
    return _finite_real(values[0], name), _finite_real(values[1], name)


def curriculum_rough_height_field(
    difficulty: float,
    *,
    size: tuple[float, float],
    horizontal_scale: float = 0.1,
    vertical_scale: float = 0.005,
    amplitude_range: tuple[float, float] = (0.01, 0.05),
    downsampled_scale: float = 0.2,
) -> np.ndarray:
    """Return signed, quantized heights for IsaacLab's unpadded terrain interior.

    The amplitude is ``min + difficulty * (max - min)`` in meters. Uniform
    samples on a regular coarse grid are interpolated bilinearly onto the
    horizontal grid, then rounded to vertical units without exceeding that
    amplitude. Nonintegral amplitude limits round inward to a vertical unit.

    The returned int16 array has axes (x, y) and shape ``floor(size / scale)``
    (allowing roundoff at integer boundaries), with no added endpoint or border.
    Coarse knots extend past the final fine sample when needed, so every fine
    sample is interpolated, never extrapolated. Uses the global NumPy RNG,
    honoring ``np.random.seed`` like the installed height-field generators.

    Raises:
        ValueError: For invalid difficulty, scales, sizes or amplitude limits.
    """
    difficulty = _finite_real(difficulty, "difficulty")
    if not 0.0 <= difficulty <= 1.0:
        raise ValueError("difficulty must be between 0 and 1 inclusive.")
    size = _pair(size, "size")
    amplitude_min, amplitude_max = _pair(amplitude_range, "amplitude_range")
    if not 0.0 <= amplitude_min <= amplitude_max:
        raise ValueError("amplitude_range must be nonnegative and ordered from minimum to maximum.")
    horizontal_scale = _finite_real(horizontal_scale, "horizontal_scale")
    vertical_scale = _finite_real(vertical_scale, "vertical_scale")
    downsampled_scale = _finite_real(downsampled_scale, "downsampled_scale")
    if horizontal_scale <= 0.0:
        raise ValueError("horizontal_scale must be positive.")
    if vertical_scale <= 0.0:
        raise ValueError("vertical_scale must be positive.")
    if downsampled_scale < horizontal_scale:
        raise ValueError("downsampled_scale must be at least horizontal_scale.")
    if amplitude_max / vertical_scale > np.iinfo(np.int16).max:
        raise ValueError("amplitude_range / vertical_scale must fit in signed int16 heights.")

    pixel_counts = []
    for extent in size:
        count = extent / horizontal_scale
        if not np.isfinite(count) or count < 2.0:
            raise ValueError("size must span at least two horizontal_scale samples on each axis.")
        # The installed wrapper passes sizes such as 43 * 0.1: do not lose a pixel.
        pixel_counts.append(int(np.floor(np.nextafter(count, np.inf))))

    fine_axes = [np.arange(count, dtype=float) * horizontal_scale for count in pixel_counts]
    coarse_axes = []
    for fine_axis in fine_axes:
        intervals = int(np.ceil(np.nextafter(fine_axis[-1] / downsampled_scale, -np.inf)))
        coarse_axes.append(np.arange(intervals + 1, dtype=float) * downsampled_scale)

    amplitude = amplitude_min + difficulty * (amplitude_max - amplitude_min)
    coarse_heights = np.random.uniform(-amplitude, amplitude, size=tuple(map(len, coarse_axes)))
    interpolator = RectBivariateSpline(*coarse_axes, coarse_heights, kx=1, ky=1, s=0)
    heights = interpolator(*fine_axes) / vertical_scale
    limit = int(np.floor(np.nextafter(amplitude / vertical_scale, np.inf)))
    return np.clip(np.rint(heights), -limit, limit).astype(np.int16)
