"""
Lab 4 – automated parameter sweep for COLMAP reconstruction.

Runs Task 1 (vary max_num_features) and Task 2 (vary max_image_size) on a
dataset, records time / reprojection error / model stats for each run, and
saves every model so you can open it later for screenshots.

Usage:
    python run_experiments.py                          # both sweeps on Fountain
    python run_experiments.py --task features          # Task 1 only
    python run_experiments.py --task resolution        # Task 2 only
    python run_experiments.py --task extra             # only the high-setting EXTRA_RUNS
    python run_experiments.py --force                  # rerun runs that already finished

Runs that already have a saved model in runs/ are skipped unless --force is given.
    python run_experiments.py --view runs/res_1280     # open a saved run in Viser
"""

import argparse
import csv
import shutil
import time
from pathlib import Path

import pycolmap


# ---------------------------------------------------------------------------
# Experiment settings – edit these
# ---------------------------------------------------------------------------

DEFAULT_IMAGE_PATH = Path("example/Fountain/images")
OUTPUT_ROOT = Path("runs")
NUM_THREADS = 4

DEFAULT_NUM_FEATURES = 1000
DEFAULT_IMAGE_SIZE = 640

FEATURE_SWEEP = [500, 1000, 2000, 4000]      # Task 1 (image size fixed at default)
RESOLUTION_SWEEP = [320, 640, 1280, 2048]    # Task 2 (features fixed at default)

# Extra "best settings" run for Task 2's quality improvement (set to None to skip)
BEST_SETTINGS = {"max_num_features": 4000, "max_image_size": 2048}

# High-setting runs for --task extra. Each run is a dict of:
#   "extraction": any pycolmap.SiftExtractionOptions attribute
#   "matching":   any pycolmap.SiftMatchingOptions attribute (optional)
# Notes:
#   - Fountain images are 3072 px wide, so max_image_size above 3072 changes nothing
#   - SIFT stops finding new features before high max_num_features caps are reached;
#     lower peak_threshold (default 0.0067) to detect more, weaker features
#   - Check "keypoints_per_image" in the results to see whether the cap was hit
EXTRA_RUNS = [
    {"extraction": {"max_num_features": 8000, "max_image_size": 2048}},
    {"extraction": {"max_num_features": 8000, "max_image_size": 3072}},
    {"extraction": {"max_num_features": 16000, "max_image_size": 3072}},
    {"extraction": {"max_num_features": 32000, "max_image_size": 3072}},
    {"extraction": {"max_num_features": 32000, "max_image_size": 3072, "peak_threshold": 0.002}},
    # Disabled: these two crashed the laptop (out of memory)
    # {"extraction": {"max_num_features": 16000, "max_image_size": 3072},
    #  "matching": {"guided_matching": True}},
    # {"extraction": {"max_num_features": 16000, "max_image_size": 3072,
    #                 "estimate_affine_shape": True, "domain_size_pooling": True},
    #  "matching": {"guided_matching": True}},

    # Corner cases: one setting high, the other low
    {"extraction": {"max_num_features": 16000, "max_image_size": 320}},   # many features, tiny images
    {"extraction": {"max_num_features": 16000, "max_image_size": 640}},   # many features, default images
    {"extraction": {"max_num_features": 1000, "max_image_size": 3072}},   # few features, full-size images
]

# Short names used to build run folder names from the settings
SETTING_ABBREVIATIONS = {
    "max_num_features": "f",
    "max_image_size": "s",
    "peak_threshold": "pt",
    "guided_matching": "guided",
    "estimate_affine_shape": "affine",
    "domain_size_pooling": "dsp",
}


def make_run_name(extraction_settings, matching_settings):
    """
    Builds a folder name from a run's settings, e.g. extra_f16000_s3072_guided.

    Args:
        extraction_settings: dict of SiftExtractionOptions attributes
        matching_settings: dict of SiftMatchingOptions attributes
    """
    name_parts = ["extra"]
    for setting_name, setting_value in {**extraction_settings, **matching_settings}.items():
        abbreviation = SETTING_ABBREVIATIONS.get(setting_name, setting_name)
        if setting_value is True:
            name_parts.append(abbreviation)
        else:
            name_parts.append(f"{abbreviation}{setting_value}")
    return "_".join(name_parts)


def count_keypoints_per_image(database_path):
    """
    Returns the mean number of SIFT keypoints actually extracted per image.

    Args:
        database_path: COLMAP database written by extract_features
    """
    # Optional stat – skip quietly if this pycolmap version's Database API differs
    try:
        database = pycolmap.Database(str(database_path))

        # These are methods in some pycolmap versions and properties in others
        num_keypoints = database.num_keypoints
        num_images = database.num_images
        if callable(num_keypoints):
            num_keypoints, num_images = num_keypoints(), num_images()
        database.close()
        keypoints_per_image = num_keypoints / max(num_images, 1)
        return round(keypoints_per_image)
    except Exception:
        return ""


def run_reconstruction(image_path, run_dir, max_num_features, max_image_size,
                       extra_extraction_settings=None, matching_settings=None):
    """
    Runs feature extraction, matching and incremental mapping from scratch,
    timing each stage and returning the stats for the largest model.

    Args:
        image_path: folder containing the input images
        run_dir: output folder for this run (wiped before starting)
        max_num_features: SIFT max features per image
        max_image_size: longest image side used for SIFT extraction
        extra_extraction_settings: other SiftExtractionOptions attributes to set
        matching_settings: SiftMatchingOptions attributes to set

    Returns:
        dict of parameters, timings and reconstruction statistics
    """
    # Start from a clean folder so no cached features from earlier runs are reused
    if run_dir.exists():
        shutil.rmtree(run_dir)
    sfm_dir = run_dir / "sfm"
    sfm_dir.mkdir(parents=True)
    database_path = run_dir / "database.db"

    # Configure SIFT extraction for this run
    sift_extraction_options = pycolmap.SiftExtractionOptions()
    sift_extraction_options.max_num_features = max_num_features
    sift_extraction_options.max_image_size = max_image_size
    sift_extraction_options.num_threads = NUM_THREADS
    extra_extraction_settings = extra_extraction_settings or {}
    for setting_name, setting_value in extra_extraction_settings.items():
        setattr(sift_extraction_options, setting_name, setting_value)

    # Configure SIFT matching for this run
    sift_matching_options = pycolmap.SiftMatchingOptions()
    sift_matching_options.num_threads = NUM_THREADS
    matching_settings = matching_settings or {}
    for setting_name, setting_value in matching_settings.items():
        setattr(sift_matching_options, setting_name, setting_value)

    # Stage 1: feature extraction
    stage_start = time.perf_counter()
    pycolmap.extract_features(
        str(database_path), str(image_path), sift_options=sift_extraction_options
    )
    extraction_time = time.perf_counter() - stage_start

    # Stage 2: exhaustive feature matching
    stage_start = time.perf_counter()
    pycolmap.match_exhaustive(str(database_path), sift_options=sift_matching_options)
    matching_time = time.perf_counter() - stage_start

    # Stage 3: incremental mapping
    stage_start = time.perf_counter()
    mapping_options = pycolmap.IncrementalPipelineOptions()
    mapping_options.num_threads = NUM_THREADS
    reconstructions = pycolmap.incremental_mapping(
        str(database_path), str(image_path), str(sfm_dir), options=mapping_options
    )
    mapping_time = time.perf_counter() - stage_start

    run_stats = {
        "run": run_dir.name,
        "max_num_features": max_num_features,
        "max_image_size": max_image_size,
        "other_settings": "; ".join(
            f"{setting_name}={setting_value}"
            for setting_name, setting_value in {**extra_extraction_settings, **matching_settings}.items()
        ),
        "keypoints_per_image": count_keypoints_per_image(database_path),
        "extraction_s": round(extraction_time, 2),
        "matching_s": round(matching_time, 2),
        "mapping_s": round(mapping_time, 2),
        "total_s": round(extraction_time + matching_time + mapping_time, 2),
    }

    # Mapping can fail completely (e.g. too few features) – record that instead of crashing
    if not reconstructions:
        print(f"[{run_dir.name}] reconstruction FAILED")
        return {**run_stats, "num_models": 0}

    # Use the model with the most registered images (usually model 0)
    best_model_index, best_model = max(
        reconstructions.items(), key=lambda item: item[1].num_reg_images()
    )
    (run_dir / "best_model.txt").write_text(str(best_model_index))

    run_stats.update({
        "num_models": len(reconstructions),
        "registered_images": best_model.num_reg_images(),
        "total_images": best_model.num_images(),
        "points3D": best_model.num_points3D(),
        "mean_reproj_error_px": round(best_model.compute_mean_reprojection_error(), 4),
        "mean_track_length": round(best_model.compute_mean_track_length(), 3),
        "mean_obs_per_image": round(best_model.compute_mean_observations_per_reg_image(), 1),
    })
    print(f"[{run_dir.name}] {run_stats}")
    return run_stats


def save_results(all_run_stats, output_root):
    """
    Writes the results as a CSV and a markdown table ready for the report.

    Args:
        all_run_stats: list of dicts returned by run_reconstruction
        output_root: folder to write results.csv and results.md into
    """
    # Merge with results already on disk so earlier runs are kept (same run name -> replaced)
    results_csv_path = output_root / "results.csv"
    merged_run_stats = {}
    if results_csv_path.exists():
        with open(results_csv_path, newline="") as csv_file:
            for previous_run_stats in csv.DictReader(csv_file):
                merged_run_stats[previous_run_stats["run"]] = previous_run_stats
    for run_stats in all_run_stats:
        merged_run_stats[run_stats["run"]] = run_stats
    all_run_stats = list(merged_run_stats.values())

    # Collect every column that appears in any run (failed runs have fewer)
    column_names = []
    for run_stats in all_run_stats:
        for column_name in run_stats:
            if column_name not in column_names:
                column_names.append(column_name)

    # CSV for spreadsheets / plotting
    with open(results_csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=column_names)
        writer.writeheader()
        writer.writerows(all_run_stats)

    # Markdown table for pasting into the write-up
    markdown_lines = [
        "| " + " | ".join(column_names) + " |",
        "|" + "---|" * len(column_names),
    ]
    for run_stats in all_run_stats:
        row_values = [str(run_stats.get(column_name, "")) for column_name in column_names]
        markdown_lines.append("| " + " | ".join(row_values) + " |")
    (output_root / "results.md").write_text("\n".join(markdown_lines) + "\n")

    print(f"\nSaved {output_root / 'results.csv'} and {output_root / 'results.md'}")


def view_saved_run(run_dir, image_path):
    """
    Loads a saved run's best model and opens it in the lab's Viser visualiser.

    Args:
        run_dir: a run folder created by this script, e.g. runs/res_1280
        image_path: folder containing the input images (used for camera thumbnails)
    """
    # Imported here so the sweep itself doesn't depend on viser
    from visualizer import visualize_reconstruction

    # The visualiser reads the model files from disk, so pass the model folder path
    best_model_index = (run_dir / "best_model.txt").read_text().strip()
    model_path = run_dir / "sfm" / best_model_index
    print(pycolmap.Reconstruction(str(model_path)).summary())
    visualize_reconstruction(model_path, image_path)


def main():
    # Parse command-line options
    parser = argparse.ArgumentParser(description="Lab 4 COLMAP parameter sweep")
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGE_PATH)
    parser.add_argument("--task", choices=["features", "resolution", "both", "extra"], default="both")
    parser.add_argument("--view", type=Path, help="open a saved run folder instead of running")
    parser.add_argument("--force", action="store_true", help="rerun runs that already have a saved model")
    args = parser.parse_args()

    # View mode: just open an existing run for screenshots
    if args.view:
        view_saved_run(args.view, args.images)
        return

    if not args.images.exists():
        raise FileNotFoundError(
            f"{args.images} not found – run demo_colmap.py once with option 1 to "
            f"download Fountain, or pass --images <folder>"
        )
    OUTPUT_ROOT.mkdir(exist_ok=True)

    # Build the list of (run name, features, image size) to execute
    planned_runs = []
    if args.task in ("features", "both"):
        for num_features in FEATURE_SWEEP:
            planned_runs.append((f"feat_{num_features}", num_features, DEFAULT_IMAGE_SIZE, {}, {}))
    if args.task in ("resolution", "both"):
        for image_size in RESOLUTION_SWEEP:
            planned_runs.append((f"res_{image_size}", DEFAULT_NUM_FEATURES, image_size, {}, {}))
        if BEST_SETTINGS:
            planned_runs.append((
                "best",
                BEST_SETTINGS["max_num_features"],
                BEST_SETTINGS["max_image_size"],
                {},
                {},
            ))

    if args.task == "extra":
        for extra_run in EXTRA_RUNS:
            extraction_settings = dict(extra_run["extraction"])
            matching_settings = dict(extra_run.get("matching", {}))
            run_name = make_run_name(extraction_settings, matching_settings)
            num_features = extraction_settings.pop("max_num_features", DEFAULT_NUM_FEATURES)
            image_size = extraction_settings.pop("max_image_size", DEFAULT_IMAGE_SIZE)
            planned_runs.append((run_name, num_features, image_size, extraction_settings, matching_settings))

    # Execute every run, saving results after each so a crash doesn't lose earlier ones
    all_run_stats = []
    for run_name, num_features, image_size, extraction_settings, matching_settings in planned_runs:

        # Skip runs that already finished so long runs aren't repeated
        if (OUTPUT_ROOT / run_name / "best_model.txt").exists() and not args.force:
            print(f"Skipping {run_name}: already done (use --force to rerun)")
            continue

        print(f"\n=== {run_name} ===")
        run_stats = run_reconstruction(
            args.images, OUTPUT_ROOT / run_name, num_features, image_size,
            extraction_settings, matching_settings,
        )
        all_run_stats.append(run_stats)
        save_results(all_run_stats, OUTPUT_ROOT)


if __name__ == "__main__":
    main()
