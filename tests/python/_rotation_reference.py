"""Rotate reference layouts independently of Sim for the task and grid checks."""

import numpy as np

QUARTER_TURNS = (0, 2, 1, -1)


def rotate_xz(values: np.ndarray, side: int) -> np.ndarray:
    """Rotate the first and last axes of a material grid or floor mask."""
    return np.rot90(values, QUARTER_TURNS[side], axes=(0, -1))


def rot_point(x: int, z: int, side: int, size: int) -> tuple[int, int]:
    """Map a floor coordinate to the requested side of a square."""
    end = size - 1
    return ((x, z), (end - x, end - z), (end - z, x), (z, end - x))[side]
