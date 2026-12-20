import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import to_rgb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from centroid_trajectory_height.main import get_depth

FOCAL_LENGTH_PX = 939.50
BASELINE_M = 1.1452


def save_overlay(left, right, result, output_path):
    """Save a tinted stereo overlay with centroid markers."""
    centres = result["left_centroid_px"], result["right_centroid_px"]
    colours = ("C0", "C1")
    greys = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (left, right)]
    stereo_overlay = np.clip(sum(
        grey[..., None] * np.asarray(to_rgb(colour), dtype=np.float32)
        for grey, colour in zip(greys, colours)
    ), 0, 255).astype(np.uint8)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(stereo_overlay)
    for centre, colour, label in zip(centres, colours, ("Left", "Right")):
        ax.scatter(*centre, color=colour, marker="x", linewidths=4, s=220,
                   label=f"{label} centroid", zorder=3)

    crop_scale = np.sqrt(0.5) / 1.25
    centre_x, centre_y = np.mean(centres, axis=0)
    half_width = left.shape[1] * crop_scale / 2
    half_height = left.shape[0] * crop_scale / 2
    ax.set_xlim(centre_x - half_width, centre_x + half_width)
    ax.set_ylim(centre_y + half_height, centre_y - half_height)
    ax.set_aspect("equal")
    ax.set_xlabel("x (px)", fontsize=20)
    ax.set_ylabel("y (px)", fontsize=20)
    ax.tick_params(axis="both", labelsize=18)
    ax.legend(loc="upper right", fontsize=18)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    photos = Path(__file__).resolve().parents[2] / "photos"
    results = Path(__file__).resolve().parents[1] / "results"
    parser = argparse.ArgumentParser(description="Estimate sphere depth from stereo photos.")
    for side in ("left", "right"):
        parser.add_argument(
            f"--{side}",
            type=Path,
            default=photos / f"{side}_frame_rect.jpg",
        )
    parser.add_argument("--figure", type=Path, default=results / "height_test_set1_overlay.png",
                        help="path for the centroid overlay figure")
    args = parser.parse_args()

    left = cv2.imread(str(args.left))
    right = cv2.imread(str(args.right))
    if left is None or right is None:
        raise FileNotFoundError(f"Could not read stereo photos: {args.left}, {args.right}")

    result = get_depth(left, right, FOCAL_LENGTH_PX, BASELINE_M)
    print(f"Rectified focal length: {FOCAL_LENGTH_PX:.2f} px")
    print(f"Stereo baseline:        {BASELINE_M:.3f} m")
    print(f"Left centroid:  {result['left_centroid_px']} px")
    print(f"Right centroid: {result['right_centroid_px']} px")
    print(f"Disparity:      {result['disparity_px']:.2f} px")
    print(f"Depth:          {result['depth_m']:.3f} m")

    args.figure.parent.mkdir(parents=True, exist_ok=True)
    save_overlay(left, right, result, args.figure)
    print(f"Overlay figure: {args.figure}")


if __name__ == "__main__":
    main()
