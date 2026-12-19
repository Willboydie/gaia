from pathlib import Path

import cv2
import numpy as np


def measure_radius_consistency(
    mask: np.ndarray,
    num_rays: int = 360,
) -> dict[str, tuple[float, float] | float | np.ndarray]:
    """Measure centroid-to-boundary radii for a solid, star-shaped mask."""
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")
    if num_rays < 1:
        raise ValueError("num_rays must be positive")

    binary = mask > 0
    moments = cv2.moments(binary.astype(np.uint8), binaryImage=True)
    if moments["m00"] == 0:
        raise ValueError("mask has no foreground")
    cx, cy = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
    height, width = binary.shape
    centre_x, centre_y = round(cx), round(cy)
    if not (0 <= centre_x < width and 0 <= centre_y < height and binary[centre_y, centre_x]):
        raise ValueError("mask centroid must lie inside the foreground")

    step = 0.5
    distances = np.arange(0, np.hypot(height, width) + step, step)
    radii = []
    for angle in np.linspace(0, 2 * np.pi, num_rays, endpoint=False):
        x = np.rint(cx + np.cos(angle) * distances).astype(int)
        y = np.rint(cy + np.sin(angle) * distances).astype(int)
        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        inside = np.zeros(len(distances), dtype=bool)
        inside[valid] = binary[y[valid], x[valid]]
        exits = np.flatnonzero(~inside)
        if not exits.size:
            raise ValueError("could not find the mask boundary along a sampled ray")
        edge = exits[0]
        if not valid[edge]:
            raise ValueError("mask touches the image boundary along a sampled ray")
        if edge == 0:
            raise ValueError("mask centroid must lie inside the foreground")
        radii.append((distances[edge - 1] + distances[edge]) / 2)

    radii = np.asarray(radii)
    radius_min, radius_max = float(radii.min()), float(radii.max())
    return {
        "centroid_px": (cx, cy),
        "radii_px": radii,
        "mean_radius_px": float(radii.mean()),
        "radius_min_px": radius_min,
        "radius_max_px": radius_max,
        "radius_range_px": radius_max - radius_min,
        "std_radius_px": float(radii.std()),
    }


def analyze_image_radius_consistency(
    image_path: str | Path,
    num_rays: int = 360,
) -> dict[str, tuple[float, float] | float | np.ndarray]:
    """Load an image, segment its object mask, and measure its radial consistency."""
    image_path = Path(image_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    from image_segmentation.tracker import AOTracker
    mask, _ = AOTracker().update(image)
    return measure_radius_consistency(mask, num_rays)
