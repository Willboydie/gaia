# COMP0241 Computer Vision and Sensing — Final Project

This repository contains the final-project code and supporting material for image segmentation, object
tracking, centroid and depth estimation, angular-velocity estimation, and radius consistency analysis.
The project code is organized under `final-project/`.

## Repository layout

| Path | Contents |
|---|---|
| `final-project/image_segmentation/` | Image preprocessing, colour/geometric segmentation, and AO tracking |
| `final-project/ao_position/` | Apparent-object position and geometry helpers |
| `final-project/centroid_trajectory_height/` | Task 2 centroid, trajectory, and stereo-height analysis |
| `final-project/rotation/` | Task 3 angular-velocity pipeline and report analyses |
| `final-project/diameter/` | Stereo-diameter estimation and radius-consistency analysis |
| `final-project/tests/` | Evaluation, plotting, tracking, and demonstration scripts |
| `final-project/results/`, `final-project/rotation/out/` | Generated results and figures |

Run the analysis commands from `final-project/`. Input datasets and large generated outputs may not be
included, so a fresh checkout may need local input data before all workflows can run.

## Setup

Use Python with the project's scientific-computing dependencies. The Task 3 results were produced with
Python 3.14. From `final-project/`, install the packages used across the analysis scripts with:

```bash
python3 -m pip install numpy scipy opencv-python scikit-learn matplotlib pillow pytest
```

## Quick start

Run commands from `final-project/`:

```bash
# Focused segmentation unit tests; do not run interactive tracker demos as a batch.
python3 -m pytest tests/segmentation_test.py

# Compare colour, geometric, and combined segmentation.
python3 tests/method_comparison.py path/to/image.png

# Evaluate all segmentation methods on a small sample.
python3 tests/bulk_eval.py --dataset path/to/Dataset_25 --methods all --n 10

# Run the synthetic live tracker (move the mouse; press q to quit).
python3 tests/tracker_test_synthetic.py
```

## Main project workflows

### Segmentation and tracking

The segmentation package combines colour and geometric methods. To evaluate or visualize it:

```bash
python3 tests/segmentation_test.py --dataset path/to/Dataset_25 --n 10 --seed 42
python3 tests/segmentation_test.py --dataset path/to/Dataset_25 --groups Hard --show
python3 tests/segmentation_test.py --images path/to/image_or_folder
python3 tests/method_comparison.py path/to/image.png
python3 tests/method_comparison.py path/to/image.png --params scale=1.05 gmm_t=0.4
python3 tests/bulk_eval.py --dataset path/to/Dataset_25 --methods all
python3 tests/param_search.py --dataset path/to/Dataset_25 --x scale=0.85:1.15:7 --y w_edge=0.5,1,1.5,2 --metric iou
```

For the report's combined-method parameter search and final evaluation:

```bash
python3 tests/report_tests.py --dataset path/to/Dataset_25 --n 5 --no-apply  # quick check
python3 tests/report_tests.py --dataset path/to/Dataset_25  # full run
```

Use `--no-apply` to avoid changing the default parameters. A full run can write
`image_segmentation/params.json`; remove that generated file to return to the code defaults. Evaluation
scripts accept options such as `--n`, `--groups`, `--seed`, and `--help`.

Tracker options:

```bash
python3 tests/tracker_eval.py path/to/video.mp4
python3 tests/tracker_test.py path/to/video.mp4   # omit the path to use a webcam
python3 tests/tracker_test_synthetic.py
```

### Task 2: centroid, trajectory, and height

```bash
python3 tests/centroid_plot.py path/to/mask.png
python3 tests/centroid_runtime.py
python3 tests/centroid_trajectory_plot.py
python3 tests/trajectory_stats_test.py
```

The centroid scripts compare moment-based and ellipse-based methods. Consult each script's `--help` for
options and input requirements.

### Task 3: angular velocity

Run Task 3 modules from `final-project/` using `python3 -m rotation.<module>`. The pipeline tracks the
apparent object, maps image features onto a sphere, estimates frame-to-frame rotations, and derives spin
rate. The required recordings must be supplied locally.

Rebuild figures and tables from available saved runs:

```bash
python3 -m rotation.compare_views
python3 -m rotation.task3_report_figures
python3 -m rotation.klt_drift_figure
python3 -m rotation.spin_rate_sway
python3 -m rotation.axis_window
python3 -m rotation.pipeline_timing table
python3 -m rotation.robustness score plot
```

To reproduce the core pipeline from recordings, first calculate the period, then run the lookback
pipeline and report figures:

```bash
python3 -m rotation.period_check full_rotation.mp4
python3 -m rotation.period_check orange_floor6_full.mp4
python3 -m rotation.lookback
python3 -m rotation.lookback --video orange_floor6_full.mp4 --period 425.3694709418427
python3 -m rotation.task3_report_figures
```

For the 600-second and paired-camera runs, append `--period 600 --tag 600s` to the long recordings'
`lookback` commands, and use `--camera calibrated-left` for the left-camera clips. Additional analyses:

```bash
python3 -m rotation.period_check --compare full_rotation.mp4
python3 -m rotation.klt_drift full_rotation
python3 -m rotation.klt_drift orange_floor6_full
python3 -m rotation.pipeline_timing run
python3 -m rotation.robustness all
python3 -m rotation.surface_velocity --radius 4.5
```

The full timing and robustness runs can take a long time. Use `--limit N` with `lookback` for a short
smoke test. Generated arrays and figures are placed under `rotation/out/`.

### Task 4: height, diameter, and radius consistency

```bash
python3 tests/height_test.py
python3 tests/diameter_test.py
python3 tests/radius_consistency_plot.py path/to/image.jpg
python3 tests/radius_consistency_plot.py path/to/image1.jpg path/to/image2.jpg
```

These analyses require their source images and calibration/input data. `diameter.main.analyze_image_radius_consistency(path)`
returns the segmented centroid and sampled radius statistics. The `diameter` package also provides stereo
diameter estimation. `radius_consistency_plot.py` accepts one or more image paths and saves each plot under
`results/`; it no longer searches a fixed photo folder. The `moments_centroid(mask)` and `fit_ellipse(mask)`
functions accept 2D NumPy masks directly and do not read from a fixed folder.
