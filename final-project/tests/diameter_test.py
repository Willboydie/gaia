"""Estimate the AO diameter from the rectified stereo photos."""
import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from image_segmentation.tracker import AOTracker  # noqa: E402
from diameter.main import (  # noqa: E402
    estimate_diameter,
    measure_radius_consistency,
)

PHOTOS = PROJECT_ROOT.parent / "photos"
# Rectified 1280x800 calibration: stereoRectify focal length and translation baseline.
FOCAL_LENGTH_PX = 939.50
BASELINE_M = 1.1452


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate AO diameter from the rectified stereo photo pair."
    )
    parser.add_argument("--left", type=Path, default=PHOTOS / "left_frame_rect.jpg")
    parser.add_argument("--right", type=Path, default=PHOTOS / "right_frame_rect.jpg")
    parser.add_argument("--focal-length-px", type=float, default=FOCAL_LENGTH_PX)
    parser.add_argument("--baseline-m", type=float, default=BASELINE_M)
    args = parser.parse_args()

    left_image = cv2.imread(str(args.left))
    right_image = cv2.imread(str(args.right))
    if left_image is None or right_image is None:
        raise FileNotFoundError(f"Could not read stereo photos: {args.left}, {args.right}")
    images = (left_image, right_image)

    masks = tuple(AOTracker().update(image)[0] for image in images)
    left_mask, right_mask = masks
    result = estimate_diameter(
        left_mask, right_mask, args.focal_length_px, args.baseline_m
    )
    left_stats = measure_radius_consistency(left_mask)
    right_stats = measure_radius_consistency(right_mask)

    print(f"Left mean diameter:  {result['left_diameter_px']:.2f} px")
    print(f"Right mean diameter: {result['right_diameter_px']:.2f} px")
    print(f"Centroid disparity:  {result['disparity_px']:.2f} px")
    print(f"Stereo depth:        {result['depth_m']:.3f} m")
    print(f"Estimated diameter:  {result['diameter_m']:.3f} m")
    print(
        "Radius consistency: "
        f"left SD {left_stats['std_radius_px']:.2f} px, "
        f"right SD {right_stats['std_radius_px']:.2f} px"
    )


if __name__ == "__main__":
    main()
