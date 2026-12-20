"""
Task 3 – reconstructs each own dataset variant and renders them from the same
angle on a white background, for comparing the full set with the reduced sets.

Reuses run_reconstruction() from run_experiments.py and the renderer from
render_runs.py, so keep this file next to those two.

Expected folders:
    example/Slide/images              (full set)
    example/Slide/images-half         (first half kept)
    example/Slide/images-downsampled  (every other image kept)
    example/Tubs/...                  (same)

Outputs:
    runs_custom/<subject>_<variant>/    – saved COLMAP models
    runs_custom/<subject>_comparison.png – variants side by side, same view

Usage:
    python compare_custom_datasets.py            # reuses finished runs
    python compare_custom_datasets.py --force    # reconstruct everything again
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pycolmap

import render_runs
import run_experiments
from render_runs import (
    draw_view,
    get_cam_from_world_matrix,
    is_registered,
    load_best_model,
    render_views,
)
from run_experiments import run_reconstruction, save_results


# ---------------------------------------------------------------------------
# Settings – edit these
# ---------------------------------------------------------------------------

DATASET_ROOT = Path("example")
OUTPUT_ROOT = Path("runs_custom")
SUBJECTS = ["Slide", "Tubs"]
VARIANTS = ["images", "images-half", "images-downsampled"]   # drop "images" to skip the full set

# Same settings as demo_colmap.py so results match the write-up
MAX_NUM_FEATURES = 4000
MAX_IMAGE_SIZE = 1024
EXTRA_EXTRACTION_SETTINGS = {"normalization": pycolmap.Normalization.L1_ROOT}
RANDOM_SEED = 0

# COLMAP's RANSAC gives different results run to run when it uses several threads,
# because each thread draws its own random numbers. One thread makes every run identical
# (slower, but these datasets are small). demo_colmap.py has the same randomness.
run_experiments.NUM_THREADS = 1

# White background: draw points at their true colour (no brightening)
render_runs.BACKGROUND_COLOUR = "white"
render_runs.COLOUR_BRIGHTNESS = 1.0
PANEL_WIDTH = 6
PANEL_HEIGHT = 4.5


def list_images(folder):
    """
    Returns the image file names in a folder, sorted.

    Args:
        folder: folder to look in
    """
    return sorted(
        path.name for path in folder.iterdir() if path.suffix.lower() in (".jpg", ".jpeg", ".png")
    )


def reconstruct_variant(subject, variant, force):
    """
    Runs COLMAP on one dataset variant, unless it has already been run.

    Args:
        subject: dataset name, e.g. "Slide"
        variant: image folder name, e.g. "images-half"
        force: rerun even if a saved model exists

    Returns:
        run folder, or None if the image folder is missing or mapping failed
    """
    image_path = DATASET_ROOT / subject / variant
    run_dir = OUTPUT_ROOT / f"{subject}_{variant}"
    if not image_path.is_dir():
        print(f"Skipping {image_path}: folder not found")
        return None

    # Reuse a finished run so nothing is recomputed unnecessarily
    if (run_dir / "best_model.txt").exists() and not force:
        print(f"Reusing {run_dir}")
        return run_dir

    print(f"\n=== {subject} / {variant} ===")
    pycolmap.set_random_seed(RANDOM_SEED)   # same seed as demo_colmap.py, so runs are repeatable
    run_stats = run_reconstruction(
        image_path, run_dir, MAX_NUM_FEATURES, MAX_IMAGE_SIZE, EXTRA_EXTRACTION_SETTINGS
    )

    # Record the run in runs_custom/results.csv (used by make_tables.py)
    run_stats["subject"] = subject
    run_stats["variant"] = variant
    run_stats["input_images"] = len(list_images(image_path))
    save_results([run_stats], OUTPUT_ROOT)

    if run_stats.get("num_models", 0) == 0:
        return None
    return run_dir


def get_camera_centres(reconstruction):
    """
    Returns the 3D position of every registered camera, keyed by image name.

    Args:
        reconstruction: pycolmap.Reconstruction
    """
    camera_centres = {}
    for image in reconstruction.images.values():
        if not is_registered(image):
            continue
        cam_from_world = get_cam_from_world_matrix(image)
        rotation, translation = cam_from_world[:, :3], cam_from_world[:, 3]
        camera_centres[image.name] = -rotation.T @ translation
    return camera_centres


def estimate_alignment(reconstruction, reference_reconstruction):
    """
    Finds the scale, rotation and shift that move one model into another model's
    coordinate frame, by lining up the cameras the two models share.

    Each COLMAP run picks its own origin, orientation and scale, so two runs of
    the same scene can't be drawn from the same camera until they are aligned.

    Args:
        reconstruction: model to move
        reference_reconstruction: model whose frame to move it into

    Returns:
        function mapping Nx3 points into the reference frame, or None if the
        models share fewer than 3 registered images (not enough to align)
    """
    # Camera positions for images registered in both models
    source_centres = get_camera_centres(reconstruction)
    target_centres = get_camera_centres(reference_reconstruction)
    shared_names = sorted(set(source_centres) & set(target_centres))
    if len(shared_names) < 3:
        return None
    source_points = np.array([source_centres[name] for name in shared_names])
    target_points = np.array([target_centres[name] for name in shared_names])

    # Umeyama method: best-fit similarity transform (scale, rotation, translation)
    source_mean, target_mean = source_points.mean(axis=0), target_points.mean(axis=0)
    source_centred, target_centred = source_points - source_mean, target_points - target_mean
    covariance = target_centred.T @ source_centred / len(shared_names)
    u_matrix, singular_values, vt_matrix = np.linalg.svd(covariance)
    reflection_fix = np.diag([1, 1, np.sign(np.linalg.det(u_matrix) * np.linalg.det(vt_matrix))])
    rotation = u_matrix @ reflection_fix @ vt_matrix
    scale = np.trace(np.diag(singular_values) @ reflection_fix) / (source_centred ** 2).sum(axis=1).mean()
    translation = target_mean - scale * rotation @ source_mean

    return lambda points: points @ (scale * rotation).T + translation


def choose_shared_reference_image(reconstructions, reference_variant):
    """
    Picks the photo to view every panel from: one registered in as many variants as
    possible, so most panels can use that photo's own camera pose (exact, no alignment).

    Args:
        reconstructions: dict of variant name -> pycolmap.Reconstruction
        reference_variant: variant whose photos are candidates (the full set)

    Returns:
        image name
    """
    registered_names = {
        variant: {image.name for image in reconstruction.images.values() if is_registered(image)}
        for variant, reconstruction in reconstructions.items()
    }
    candidate_names = sorted(registered_names[reference_variant])

    # Score each photo by how many variants registered it, keep the best-scoring ones
    scores = {
        name: sum(name in names for names in registered_names.values()) for name in candidate_names
    }
    best_score = max(scores.values())
    best_names = [name for name in candidate_names if scores[name] == best_score]

    # Of those, take the middle one (usually faces the centre of the object)
    return best_names[len(best_names) // 2]


def fraction_in_frame(rendered_view):
    """
    Returns the share of drawn points that land inside the image frame.

    Args:
        rendered_view: (pixel_xy, colours, width, height) from render_views
    """
    pixel_xy, _, image_width, image_height = rendered_view
    if len(pixel_xy) == 0:
        return 0.0
    inside_mask = (
        (pixel_xy[:, 0] >= 0) & (pixel_xy[:, 0] < image_width)
        & (pixel_xy[:, 1] >= 0) & (pixel_xy[:, 1] < image_height)
    )
    return inside_mask.mean()


def plot_camera_arc(subject, reference_reconstruction, reference_image_name):
    """
    Draws a top-down map of where every photo was taken, with the object's points,
    and marks which photos are in each reduced set and which one gives the view
    used for the comparison figure.

    Args:
        subject: dataset name, e.g. "Tubs"
        reference_reconstruction: model built from the full image set
        reference_image_name: photo whose camera is used for the comparison view
    """
    # Camera positions and viewing directions from the full model
    camera_centres, view_directions = {}, {}
    for image in reference_reconstruction.images.values():
        if not is_registered(image):
            continue
        cam_from_world = get_cam_from_world_matrix(image)
        rotation, translation = cam_from_world[:, :3], cam_from_world[:, 3]
        camera_centres[image.name] = -rotation.T @ translation
        view_directions[image.name] = rotation.T @ np.array([0.0, 0.0, 1.0])
    image_names = sorted(camera_centres)
    centres = np.array([camera_centres[name] for name in image_names])

    # The cameras lie roughly on a flat arc: use its two main directions as the map axes
    centres_mean = centres.mean(axis=0)
    _, _, principal_axes = np.linalg.svd(centres - centres_mean)
    map_axes = principal_axes[:2]

    def to_map(points):
        return (points - centres_mean) @ map_axes.T

    # Object points (trimmed to the central 90% so stray points don't squash the map)
    object_points = np.array([point.xyz for point in reference_reconstruction.points3D.values()])
    object_map = to_map(object_points)
    keep_mask = np.all(
        (object_map > np.percentile(object_map, 5, axis=0)) & (object_map < np.percentile(object_map, 95, axis=0)),
        axis=1,
    )
    object_map = object_map[keep_mask]
    camera_map = to_map(centres)
    arrow_length = 0.06 * np.ptp(np.vstack([camera_map, object_map]), axis=0).max()

    # One panel per reduced set, highlighting the photos it keeps
    reduced_variants = [variant for variant in VARIANTS[1:] if (DATASET_ROOT / subject / variant).is_dir()]
    figure, axes = plt.subplots(1, len(reduced_variants), figsize=(6 * len(reduced_variants), 5.5), squeeze=False)
    for axis, variant in zip(axes[0], reduced_variants):
        kept_names = set(list_images(DATASET_ROOT / subject / variant))
        axis.scatter(object_map[:, 0], object_map[:, 1], s=1, c="lightgrey", label="Object points")

        for name, (map_x, map_y) in zip(image_names, camera_map):
            is_kept = name in kept_names
            direction = view_directions[name] @ map_axes.T
            direction = direction / (np.linalg.norm(direction) + 1e-9) * arrow_length
            colour = "tab:blue" if is_kept else "tab:red"
            axis.scatter(map_x, map_y, s=40, c=colour, zorder=3)
            axis.arrow(map_x, map_y, direction[0], direction[1], color=colour,
                       width=arrow_length * 0.02, head_width=arrow_length * 0.15, zorder=3)

        # Star on the camera used for the comparison view
        reference_index = image_names.index(reference_image_name)
        axis.scatter(*camera_map[reference_index], s=300, marker="*", c="gold",
                     edgecolors="black", zorder=4, label="View used in comparison")

        axis.scatter([], [], c="tab:blue", label=f"Kept in {variant}")
        axis.scatter([], [], c="tab:red", label="Removed")
        axis.set_aspect("equal")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(f"{variant}: {len(kept_names & set(image_names))} of {len(image_names)} camera positions kept")
        axis.legend(loc="best", fontsize=8)

    figure.suptitle(f"{subject}: camera positions seen from above (arrows = viewing direction)", fontsize=12)
    figure.tight_layout()
    output_path = OUTPUT_ROOT / f"{subject}_camera_arc.png"
    figure.savefig(output_path, dpi=150, facecolor="white")
    plt.close(figure)
    print(f"Saved {output_path}")


def main():
    # Parse command-line options
    parser = argparse.ArgumentParser(description="Compare own dataset variants from the same view")
    parser.add_argument("--force", action="store_true", help="reconstruct again even if already run")
    args = parser.parse_args()
    OUTPUT_ROOT.mkdir(exist_ok=True)

    for subject in SUBJECTS:
        # Reconstruct every variant of this subject
        run_dirs = {variant: reconstruct_variant(subject, variant, args.force) for variant in VARIANTS}
        successful_variants = [variant for variant in VARIANTS if run_dirs[variant] is not None]
        if not successful_variants:
            print(f"No successful runs for {subject}")
            continue

        # Use one camera from the reference model (the full set if it worked) for every panel
        reconstructions = {variant: load_best_model(run_dirs[variant]) for variant in successful_variants}
        reference_variant = successful_variants[0]
        reference_reconstruction = reconstructions[reference_variant]
        reference_image_name = choose_shared_reference_image(reconstructions, reference_variant)
        reference_image = next(
            image for image in reference_reconstruction.images.values() if image.name == reference_image_name
        )
        reference_view = (
            get_cam_from_world_matrix(reference_image),
            reference_reconstruction.cameras[reference_image.camera_id],
        )
        print(f"{subject}: reference view {reference_image_name} from {reference_variant}")

        # Render only the straight-on view (0°)
        centre_view_index = render_runs.VIEW_ANGLES_DEG.index(0)

        figure, axes = plt.subplots(
            1, len(VARIANTS),
            figsize=(PANEL_WIDTH * len(VARIANTS), PANEL_HEIGHT),
            squeeze=False,
        )
        for axis, variant in zip(axes[0], VARIANTS):

            # Leave a labelled blank panel for missing or failed variants
            if variant not in reconstructions:
                axis.axis("off")
                axis.set_title(f"{variant} (no reconstruction)", fontsize=10)
                continue

            reconstruction = reconstructions[variant]

            registered_here = {image.name for image in reconstruction.images.values() if is_registered(image)}

            if reference_image_name in registered_here:
                # This model contains the reference photo: draw from its own pose of that photo
                # (exact – no alignment needed, and each model's scale doesn't matter)
                rendered_view = render_views(reconstruction, reference_image_name)[centre_view_index]
                view_note = ""
            else:
                # Reference photo missing: move this model into the full model's frame and use its camera
                rendered_view, view_note = None, "\n(own view: too few shared images to align)"
                point_transform = estimate_alignment(reconstruction, reference_reconstruction)
                if point_transform is not None:
                    rendered_view = render_views(
                        reconstruction, reference_image_name, reference_view, point_transform
                    )[centre_view_index]
                    view_note = "\n(aligned to full set)"

                    # If the alignment put the object out of shot, it failed – fall back
                    if fraction_in_frame(rendered_view) < 0.2:
                        rendered_view, view_note = None, "\n(own view: alignment failed)"

                if rendered_view is None:
                    rendered_view = render_views(reconstruction, reference_image_name)[centre_view_index]

            # Count input images from the folder (the saved model only lists registered ones)
            num_input_images = len(list_images(DATASET_ROOT / subject / variant))
            panel_title = (
                f"{variant}\n{reconstruction.num_reg_images()}/{num_input_images} images registered, "
                f"{reconstruction.num_points3D()} points{view_note}"
            )
            draw_view(axis, rendered_view, panel_title)

        figure.suptitle(f"{subject} (all panels drawn from the camera of {reference_image_name})", fontsize=12)
        figure.tight_layout()
        output_path = OUTPUT_ROOT / f"{subject}_comparison.png"
        figure.savefig(output_path, dpi=150)
        plt.close(figure)
        print(f"Saved {output_path}")

        # Map of where each photo was taken, if the full set reconstructed
        if reference_variant == VARIANTS[0]:
            plot_camera_arc(subject, reference_reconstruction, reference_image_name)


if __name__ == "__main__":
    main()