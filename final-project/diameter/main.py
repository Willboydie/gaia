from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np


class RadiusConsistency(TypedDict):
    centroid_px: tuple[float, float]
    radii_px: np.ndarray
    mean_radius_px: float
    radius_min_px: float
    radius_max_px: float
    radius_range_px: float
    std_radius_px: float


class DiameterEstimate(TypedDict):
    left_centroid_px: tuple[float, float]
    right_centroid_px: tuple[float, float]
    disparity_px: float
    left_diameter_px: float
    right_diameter_px: float
    mean_diameter_px: float
    depth_m: float
    diameter_m: float


def measure_radius_consistency(
    mask: np.ndarray,
    num_rays: int = 360,
) -> RadiusConsistency:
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


def estimate_diameter(
    left_mask: np.ndarray,
    right_mask: np.ndarray,
    focal_length_px: float,
    baseline_m: float,
    num_rays: int = 360,
) -> DiameterEstimate:
    """Estimate sphere diameter using its angular silhouette and stereo depth.

    The centroid disparity gives depth Z = fB/d; the silhouette gives the
    half-angle atan(diameter_px / (2f)), so the sphere diameter is 2Z sin(angle).
    """
    if left_mask.shape != right_mask.shape:
        raise ValueError("left and right masks must have the same shape")
    if not np.isfinite(focal_length_px) or focal_length_px <= 0:
        raise ValueError("focal_length_px must be finite and positive")
    if not np.isfinite(baseline_m) or baseline_m <= 0:
        raise ValueError("baseline_m must be finite and positive")

    left_stats = measure_radius_consistency(left_mask, num_rays)
    right_stats = measure_radius_consistency(right_mask, num_rays)
    left_centroid = left_stats["centroid_px"]
    right_centroid = right_stats["centroid_px"]
    disparity_px = left_centroid[0] - right_centroid[0]
    if disparity_px <= 0:
        raise ValueError("left centroid must have greater x than right centroid")

    left_diameter_px = 2 * left_stats["mean_radius_px"]
    right_diameter_px = 2 * right_stats["mean_radius_px"]
    mean_diameter_px = (left_diameter_px + right_diameter_px) / 2
    depth_m = focal_length_px * baseline_m / disparity_px
    angular_radius = np.arctan(mean_diameter_px / (2 * focal_length_px))
    diameter_m = 2 * depth_m * np.sin(angular_radius)

    return {
        "left_centroid_px": left_centroid,
        "right_centroid_px": right_centroid,
        "disparity_px": float(disparity_px),
        "left_diameter_px": left_diameter_px,
        "right_diameter_px": right_diameter_px,
        "mean_diameter_px": mean_diameter_px,
        "depth_m": float(depth_m),
        "diameter_m": float(diameter_m),
    }


def analyze_image_radius_consistency(
    image_path: str | Path,
    num_rays: int = 360,
) -> RadiusConsistency:
    """Load an image, segment its object mask, and measure its radial consistency."""
    image_path = Path(image_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    from image_segmentation.tracker import AOTracker
    mask, _ = AOTracker().update(image)
    return measure_radius_consistency(mask, num_rays)
