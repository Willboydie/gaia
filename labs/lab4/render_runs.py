"""
Lab 4 – automatic "screenshots" of every saved run.

For each run in runs/ this renders the sparse point cloud from the pose of one
of the real cameras (so the view looks like the original photo) plus two views
rotated left/right around the scene. Every run uses the same reference image
and angles, so the renders are directly comparable.

Outputs:
    runs/<run>/render.png      – 3 views + stats for that run
    runs/all_runs.png          – contact sheet of the centre view for every run

Usage:
    python render_runs.py                      # render every run in runs/
    python render_runs.py runs/best runs/res_320
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap


# ---------------------------------------------------------------------------
# Render settings – edit these
# ---------------------------------------------------------------------------

RUNS_ROOT = Path("runs")
VIEW_ANGLES_DEG = [-35, 0, 35]     # rotation about the scene's vertical axis
POINT_SIZE = 5.0
DEPTH_PERCENTILES = (2, 98)        # drop the nearest/farthest outlier points
BACKGROUND_COLOUR = "black"
COLOUR_BRIGHTNESS = 2.0           # point colours are dim stone tones, so brighten them
RUN_ORDER = ["feat_500", "feat_1000", "feat_2000", "feat_4000",
             "res_320", "res_640", "res_1280", "res_2048", "best"]


def get_cam_from_world_matrix(image):
    """
    Returns the 3x4 world-to-camera matrix, working on pycolmap 3.11 and newer.

    Args:
        image: a registered pycolmap.Image
    """
    # cam_from_world is an attribute in 3.11 and a method in later versions
    cam_from_world = image.cam_from_world
    if callable(cam_from_world):
        cam_from_world = cam_from_world()
    return cam_from_world.matrix()


def is_registered(image):
    """
    Checks whether an image has a pose, working on pycolmap 3.11 and newer.

    Args:
        image: a pycolmap.Image
    """
    # Older versions call this flag "registered" instead of "has_pose"
    return bool(getattr(image, "has_pose", getattr(image, "registered", True)))


def choose_reference_image_name(reconstructions):
    """
    Picks one image name registered in every run, so all renders share a viewpoint.

    Args:
        reconstructions: list of pycolmap.Reconstruction objects

    Returns:
        image name, or None if no image is registered in every run
    """
    # Find image names registered in all runs
    registered_name_sets = [
        {image.name for image in reconstruction.images.values() if is_registered(image)}
        for reconstruction in reconstructions
    ]
    common_names = sorted(set.intersection(*registered_name_sets))
    if not common_names:
        return None

    # The middle image of the sequence usually faces the centre of the scene
    return common_names[len(common_names) // 2]


def render_views(reconstruction, reference_image_name, reference_view=None, point_transform=None):
    """
    Projects the point cloud into the reference camera, rotated by each view angle.

    Args:
        reconstruction: pycolmap.Reconstruction to render
        reference_image_name: name of the image whose pose defines the view
        reference_view: optional (cam_from_world 3x4 matrix, pycolmap.Camera) taken from
            another model, used instead of looking the image up in this one
        point_transform: optional function applied to the Nx3 world points first,
            e.g. to move them into another model's coordinate frame

    Returns:
        list of (pixel_xy, colours, image_width, image_height) per view angle
    """
    if reference_view is not None:
        cam_from_world, camera = reference_view
    else:
        # Look up the reference image (fall back to any registered image)
        registered_images = [image for image in reconstruction.images.values() if is_registered(image)]
        reference_image = next(
            (image for image in registered_images if image.name == reference_image_name),
            registered_images[len(registered_images) // 2],
        )
        camera = reconstruction.cameras[reference_image.camera_id]
        cam_from_world = get_cam_from_world_matrix(reference_image)
    calibration_matrix = camera.calibration_matrix()

    # Gather point positions and colours
    points3D = list(reconstruction.points3D.values())
    world_points = np.array([point.xyz for point in points3D])
    point_colours = np.clip(
        np.array([point.color for point in points3D]) / 255.0 * COLOUR_BRIGHTNESS, 0, 1
    )

    # Optionally move the points into another model's frame first
    if point_transform is not None:
        world_points = point_transform(world_points)

    # Move points into the reference camera's frame
    camera_points = world_points @ cam_from_world[:, :3].T + cam_from_world[:, 3]

    # Remove points behind the camera and depth outliers
    in_front_mask = camera_points[:, 2] > 0
    camera_points, point_colours = camera_points[in_front_mask], point_colours[in_front_mask]
    depth_low, depth_high = np.percentile(camera_points[:, 2], DEPTH_PERCENTILES)
    inlier_mask = (camera_points[:, 2] >= depth_low) & (camera_points[:, 2] <= depth_high)
    camera_points, point_colours = camera_points[inlier_mask], point_colours[inlier_mask]

    # Rotate around the scene centre (camera y axis = image vertical)
    scene_centre = np.median(camera_points, axis=0)
    rendered_views = []
    for view_angle_deg in VIEW_ANGLES_DEG:
        angle = np.deg2rad(view_angle_deg)
        rotation_y = np.array([
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)],
        ])
        rotated_points = (camera_points - scene_centre) @ rotation_y.T + scene_centre

        # Project with the pinhole intrinsics, keeping points still in front
        visible_mask = rotated_points[:, 2] > 1e-6
        projected = rotated_points[visible_mask] @ calibration_matrix.T
        pixel_xy = projected[:, :2] / projected[:, 2:3]
        view_colours = point_colours[visible_mask]

        # Draw far points first so near points end up on top
        draw_order = np.argsort(-rotated_points[visible_mask, 2])
        rendered_views.append(
            (pixel_xy[draw_order], view_colours[draw_order], camera.width, camera.height)
        )
    return rendered_views


def draw_view(axis, rendered_view, title):
    """
    Draws one projected view onto a matplotlib axis.

    Args:
        axis: matplotlib axis to draw on
        rendered_view: (pixel_xy, colours, width, height) from render_views
        title: text shown above the view
    """
    pixel_xy, colours, image_width, image_height = rendered_view
    axis.scatter(pixel_xy[:, 0], pixel_xy[:, 1], c=colours, s=POINT_SIZE, linewidths=0)
    axis.set_xlim(0, image_width)
    axis.set_ylim(image_height, 0)   # image y axis points down
    axis.set_aspect("equal")
    axis.set_facecolor(BACKGROUND_COLOUR)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(title, fontsize=9)


def load_run_parameters(runs_root):
    """
    Reads each run's parameters from results.csv written by run_experiments.py.

    Args:
        runs_root: folder containing results.csv

    Returns:
        dict of run name -> (max_num_features, max_image_size, other_settings)
    """
    results_csv_path = runs_root / "results.csv"
    if not results_csv_path.exists():
        return {}
    with open(results_csv_path, newline="") as csv_file:
        return {
            row["run"]: (row["max_num_features"], row["max_image_size"], row.get("other_settings") or "")
            for row in csv.DictReader(csv_file)
        }


def make_parameter_title(run_name, run_parameters):
    """
    Builds a title with the full parameter names, e.g. for runs/res_1280.

    Args:
        run_name: run folder name
        run_parameters: dict from load_run_parameters
    """
    if run_name not in run_parameters:
        return run_name
    max_num_features, max_image_size, other_settings = run_parameters[run_name]
    title = f"max_num_features={max_num_features}, max_image_size={max_image_size}"

    # Extra settings go on a second line to keep titles readable
    if other_settings:
        title += "\n" + other_settings.replace("; ", ", ")
    return title


def load_best_model(run_dir):
    """
    Loads the model with the most registered images saved by run_experiments.py.

    Args:
        run_dir: run folder containing best_model.txt and sfm/
    """
    best_model_index = (run_dir / "best_model.txt").read_text().strip()
    return pycolmap.Reconstruction(str(run_dir / "sfm" / best_model_index))


def main():
    # Find the run folders to render (failed runs have no best_model.txt)
    if len(sys.argv) > 1:
        run_dirs = [Path(argument) for argument in sys.argv[1:]]
    else:
        run_dirs = [path.parent for path in RUNS_ROOT.glob("*/best_model.txt")]

        # Sweep runs in a logical order, any other runs (e.g. extra_*) after them
        def run_sort_key(run_dir):
            if run_dir.name in RUN_ORDER:
                return (0, RUN_ORDER.index(run_dir.name), "")
            return (1, 0, run_dir.name)
        run_dirs.sort(key=run_sort_key)
    # Report run folders that have no saved model (failed or unfinished runs)
    if len(sys.argv) == 1:
        for run_dir in sorted(path for path in RUNS_ROOT.iterdir() if path.is_dir()):
            if not (run_dir / "best_model.txt").exists():
                print(f"Skipping {run_dir.name}: no saved model (run failed or did not finish)")

    if not run_dirs:
        raise FileNotFoundError(f"No runs with best_model.txt found in {RUNS_ROOT}")

    # Load every model first so a common reference image can be chosen
    reconstructions = [load_best_model(run_dir) for run_dir in run_dirs]
    reference_image_name = choose_reference_image_name(reconstructions)
    run_parameters = load_run_parameters(RUNS_ROOT)
    print(f"Reference view: {reference_image_name}")

    # Render each run: three views side by side, with stats in the title
    centre_views = []
    for run_dir, reconstruction in zip(run_dirs, reconstructions):
        rendered_views = render_views(reconstruction, reference_image_name)
        stats_text = (
            f"{make_parameter_title(run_dir.name, run_parameters)}  |  "
            f"{reconstruction.num_reg_images()} images  |  "
            f"reproj. error {reconstruction.compute_mean_reprojection_error():.3f} px"
        )

        figure, axes = plt.subplots(1, len(rendered_views), figsize=(6 * len(rendered_views), 4.5))
        for axis, rendered_view, view_angle_deg in zip(axes, rendered_views, VIEW_ANGLES_DEG):
            draw_view(axis, rendered_view, f"{view_angle_deg:+d}°")
        figure.suptitle(stats_text)
        figure.tight_layout()
        figure.savefig(run_dir / "render.png", dpi=150)
        plt.close(figure)
        print(f"Saved {run_dir / 'render.png'}")

        centre_views.append((run_dir.name, rendered_views[len(rendered_views) // 2], reconstruction))

    # Contact sheet: centre view of every run in a grid
    num_columns = min(3, len(centre_views))
    num_rows = int(np.ceil(len(centre_views) / num_columns))
    figure, axes = plt.subplots(num_rows, num_columns, figsize=(6 * num_columns, 4.5 * num_rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, (run_name, rendered_view, reconstruction) in zip(axes.flat, centre_views):
        axis.axis("on")
        draw_view(axis, rendered_view, make_parameter_title(run_name, run_parameters))
    figure.tight_layout()
    figure.savefig(RUNS_ROOT / "all_runs.png", dpi=150)
    plt.close(figure)
    print(f"Saved {RUNS_ROOT / 'all_runs.png'}")


if __name__ == "__main__":
    main()
