"""Estimate and visualise the AO diameter from the rectified stereo photos."""
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from image_segmentation.tracker import AOTracker  # noqa: E402
from diameter.main import (  # noqa: E402
    DiameterEstimate,
    estimate_diameter,
    measure_radius_consistency,
)

PHOTOS = PROJECT_ROOT.parent / "photos"
RESULTS = PROJECT_ROOT / "results"
# Rectified 1280x800 calibration: stereoRectify focal length and translation baseline.
FOCAL_LENGTH_PX = 939.50
BASELINE_M = 1.1452


def save_diameter_figure(
    images: tuple[np.ndarray, np.ndarray],
    masks: tuple[np.ndarray, np.ndarray],
    result: DiameterEstimate,
    output_path: Path,
) -> None:
    """Save both detected silhouettes with the measured diameter marked."""
    centres = result["left_centroid_px"], result["right_centroid_px"]
    diameters = result["left_diameter_px"], result["right_diameter_px"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 6))

    for ax, image, mask, centre, diameter, label in zip(
        axes, images, masks, centres, diameters, ("Left", "Right")
    ):
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.contour(mask > 0, levels=[0.5], colors=["cyan"], linewidths=1.5)
        cx, cy = centre
        radius = diameter / 2
        ax.annotate(
            "",
            xy=(cx + radius, cy),
            xytext=(cx - radius, cy),
            arrowprops={"arrowstyle": "<->", "color": "white", "lw": 2},
        )
        ax.scatter(cx, cy, marker="x", color="red", s=70, label="AO centroid")
        ax.set_xlim(cx - 1.4 * radius, cx + 1.4 * radius)
        ax.set_ylim(cy + 1.4 * radius, cy - 1.4 * radius)
        ax.set_aspect("equal")
        ax.set_title(f"{label} view: {diameter:.1f} px")
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")
        ax.legend(loc="upper right")

    figure.suptitle(f"Estimated AO diameter: {result['diameter_m']:.2f} m")
    figure.text(
        0.5,
        0.02,
        (
            f"Mean apparent diameter = {result['mean_diameter_px']:.1f} px; "
            f"centroid disparity = {result['disparity_px']:.1f} px; "
            f"stereo depth = {result['depth_m']:.2f} m"
        ),
        ha="center",
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.93))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate AO diameter from the rectified stereo photo pair."
    )
    parser.add_argument("--left", type=Path, default=PHOTOS / "left_frame_rect.jpg")
    parser.add_argument("--right", type=Path, default=PHOTOS / "right_frame_rect.jpg")
    parser.add_argument("--focal-length-px", type=float, default=FOCAL_LENGTH_PX)
    parser.add_argument("--baseline-m", type=float, default=BASELINE_M)
    parser.add_argument("--figure", type=Path, default=RESULTS / "diameter_test.png")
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

    save_diameter_figure(
        (left_image, right_image),
        masks,
        result,
        args.figure,
    )
    print(f"Diameter figure:     {args.figure}")


if __name__ == "__main__":
    main()
