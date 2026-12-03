import numpy as np


def mean_centroid(mask: np.ndarray) -> tuple[float, float]:
    """Return the foreground centroid as (x, y) pixel coordinates using mean method"""
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")

    y, x = np.nonzero(mask)
    if x.size == 0:
        raise ValueError("mask has no foreground")
    
    return float(x.mean()), float(y.mean())