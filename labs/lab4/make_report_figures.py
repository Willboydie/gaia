"""
Lab 4 – the four comparison figures for the write-up.

Uses the same renderer as render_runs.py (same reference view for every run),
so put this file next to render_runs.py and run_experiments.py.

Outputs (in runs/figures/):
    task1_features.png      – max_num_features sweep at 640 px
    task2_resolution.png    – max_image_size sweep at 1000 features
    interaction_2x2.png     – low/high features x low/high resolution
    best_vs_default.png     – default settings vs best result

Usage:
    python make_report_figures.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from render_runs import (
    RUNS_ROOT,
    VIEW_ANGLES_DEG,
    choose_reference_image_name,
    draw_view,
    load_best_model,
    load_run_parameters,
    make_parameter_title,
    render_views,
)


# ---------------------------------------------------------------------------
# Figure layouts – each is a grid of run folder names (None = empty cell)
# ---------------------------------------------------------------------------

FIGURES = {
    "task1_features": {
        "title": "Task 1: varying max_num_features (max_image_size = 640)",
        "grid": [
            ["feat_500", "feat_1000"],
            ["feat_2000", "feat_4000"],
        ],
    },
    "task2_resolution": {
        "title": "Task 2: varying max_image_size (max_num_features = 1000)",
        "grid": [
            ["res_320", "res_640"],
            ["res_1280", "res_2048"],
        ],
    },
    "interaction_2x2": {
        "title": "Features vs resolution: each setting limits the other",
        "grid": [
            ["res_320", "extra_f1000_s3072"],
            ["extra_f16000_s320", "extra_f16000_s3072"],
        ],
    },
    "best_vs_default": {
        "title": "Default settings vs best result",
        "grid": [["feat_1000", "extra_f32000_s3072_pt0.002"]],
    },
}

OUTPUT_DIR = RUNS_ROOT / "figures"
SHOW_STATS = True     # add time and reprojection error under each panel title
PANEL_WIDTH = 6
PANEL_HEIGHT = 4.5


def load_run_stats(runs_root):
    """
    Reads total time and reprojection error per run from results.csv.

    Args:
        runs_root: folder containing results.csv

    Returns:
        dict of run name -> (total_s, mean_reproj_error_px)
    """
    import csv

    results_csv_path = runs_root / "results.csv"
    if not results_csv_path.exists():
        return {}
    with open(results_csv_path, newline="") as csv_file:
        return {
            row["run"]: (row.get("total_s", ""), row.get("mean_reproj_error_px", ""))
            for row in csv.DictReader(csv_file)
        }


def main():
    # Collect every run used by any figure, and check they all exist
    all_run_names = sorted({
        run_name
        for figure_layout in FIGURES.values()
        for grid_row in figure_layout["grid"]
        for run_name in grid_row
        if run_name
    })
    missing_runs = [
        run_name for run_name in all_run_names
        if not (RUNS_ROOT / run_name / "best_model.txt").exists()
    ]
    if missing_runs:
        print(f"Missing runs (their panels will be left blank): {missing_runs}")
    available_run_names = [run_name for run_name in all_run_names if run_name not in missing_runs]

    # Load models and pick one reference view shared by every panel
    reconstructions = {
        run_name: load_best_model(RUNS_ROOT / run_name) for run_name in available_run_names
    }
    reference_image_name = choose_reference_image_name(list(reconstructions.values()))
    print(f"Reference view: {reference_image_name}")

    # Render the centre (0°) view of each run once
    centre_view_index = VIEW_ANGLES_DEG.index(0) if 0 in VIEW_ANGLES_DEG else len(VIEW_ANGLES_DEG) // 2
    centre_views = {
        run_name: render_views(reconstruction, reference_image_name)[centre_view_index]
        for run_name, reconstruction in reconstructions.items()
    }

    run_parameters = load_run_parameters(RUNS_ROOT)
    run_stats = load_run_stats(RUNS_ROOT)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Build each figure from its grid layout
    for figure_name, figure_layout in FIGURES.items():
        grid = figure_layout["grid"]
        num_rows, num_columns = len(grid), len(grid[0])
        figure, axes = plt.subplots(
            num_rows, num_columns,
            figsize=(PANEL_WIDTH * num_columns, PANEL_HEIGHT * num_rows + 0.6),
            squeeze=False,
        )

        for row_index, grid_row in enumerate(grid):
            for column_index, run_name in enumerate(grid_row):
                axis = axes[row_index][column_index]

                # Leave a blank, labelled cell for runs that don't exist
                if run_name not in centre_views:
                    axis.axis("off")
                    if run_name:
                        axis.set_title(f"{run_name} (not run)", fontsize=9)
                    continue

                # Panel title: full parameter names, plus time/error if enabled
                panel_title = make_parameter_title(run_name, run_parameters)
                if SHOW_STATS and run_name in run_stats:
                    total_time, reprojection_error = run_stats[run_name]
                    panel_title += f"\ntime {total_time} s, reproj. error {reprojection_error} px"
                draw_view(axis, centre_views[run_name], panel_title)

        figure.suptitle(figure_layout["title"], fontsize=12)
        figure.tight_layout()
        output_path = OUTPUT_DIR / f"{figure_name}.png"
        figure.savefig(output_path, dpi=150)
        plt.close(figure)
        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()