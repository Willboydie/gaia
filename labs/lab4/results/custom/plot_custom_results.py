"""
Plots each real photo next to its COLMAP reconstruction screenshot.

Run from the folder containing the images (results/custom/):
    python plot_custom_results.py

Outputs:
    <name>_comparison.png   – one figure per subject (photo | reconstruction)
    all_comparisons.png     – every subject stacked, one row each
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Image pairs – (subject name, real photo, reconstruction screenshot)
# ---------------------------------------------------------------------------

IMAGE_FOLDER = Path(".")
IMAGE_PAIRS = [
    ("Slide", "Slide-real.jpg", "Slide.png"),
    ("Tubs", "Tub-real.jpg", "Tubs.png"),
]
PANEL_WIDTH = 7


def draw_pair(left_axis, right_axis, subject_name, real_image, reconstruction_image):
    """
    Draws one photo/reconstruction pair onto two axes.

    Args:
        left_axis: axis for the real photo
        right_axis: axis for the reconstruction
        subject_name: name used in the panel titles
        real_image: loaded photo array
        reconstruction_image: loaded reconstruction screenshot array
    """
    left_axis.imshow(real_image)
    left_axis.set_title(f"{subject_name}: real photo", fontsize=12)
    right_axis.imshow(reconstruction_image)
    right_axis.set_title(f"{subject_name}: COLMAP reconstruction", fontsize=12)

    # Hide ticks and frames – these are pictures, not plots
    for axis in (left_axis, right_axis):
        axis.axis("off")


def get_row_height(real_image, reconstruction_image):
    """
    Returns a figure row height that fits the taller of the two images.

    Args:
        real_image: loaded photo array
        reconstruction_image: loaded reconstruction screenshot array
    """
    max_aspect_ratio = max(
        image.shape[0] / image.shape[1] for image in (real_image, reconstruction_image)
    )
    return PANEL_WIDTH * max_aspect_ratio + 0.5


def main():
    # Load every pair
    loaded_pairs = []
    for subject_name, real_file, reconstruction_file in IMAGE_PAIRS:
        real_image = mpimg.imread(IMAGE_FOLDER / real_file)
        reconstruction_image = mpimg.imread(IMAGE_FOLDER / reconstruction_file)
        loaded_pairs.append((subject_name, real_image, reconstruction_image))

    # One figure per subject
    for subject_name, real_image, reconstruction_image in loaded_pairs:
        row_height = get_row_height(real_image, reconstruction_image)
        figure, (left_axis, right_axis) = plt.subplots(1, 2, figsize=(PANEL_WIDTH * 2, row_height))
        draw_pair(left_axis, right_axis, subject_name, real_image, reconstruction_image)
        figure.tight_layout()
        output_path = IMAGE_FOLDER / f"{subject_name}_comparison.png"
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(figure)
        print(f"Saved {output_path}")

    # All subjects in one figure, one row each
    row_heights = [get_row_height(real_image, reconstruction_image) for _, real_image, reconstruction_image in loaded_pairs]
    figure, axes = plt.subplots(
        len(loaded_pairs), 2,
        figsize=(PANEL_WIDTH * 2, sum(row_heights)),
        gridspec_kw={"height_ratios": row_heights},
        squeeze=False,
    )
    for row_axes, (subject_name, real_image, reconstruction_image) in zip(axes, loaded_pairs):
        draw_pair(row_axes[0], row_axes[1], subject_name, real_image, reconstruction_image)
    figure.tight_layout()
    output_path = IMAGE_FOLDER / "all_comparisons.png"
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()