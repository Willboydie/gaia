# Task 3: Angular velocity — reproducing the report

This folder holds the code behind Task 3 (Angular Velocity) of the COMP0241 report, its Appendices A, B, C
and E, and the surface-velocity figure used in Task 4. Every Task 3 figure, table and quoted number comes
from one of the commands below, and all of them can be rebuilt from scratch from the videos.

- [1. Setup](#1-setup)
- [2. What the pipeline does](#2-what-the-pipeline-does)
- [3. Where each result comes from](#3-where-each-result-comes-from)
- [4. Rebuild the figures from the saved results (about 5 minutes)](#4-rebuild-the-figures-from-the-saved-results)
- [5. Reproduce everything from the videos (a few hours)](#5-reproduce-everything-from-the-videos)
- [6. Files](#6-files)
- [7. Notes and caveats](#7-notes-and-caveats)

## 1. Setup

**Run every command from `final-project/`, as a module** (`python -m rotation.<name>`). The scripts import
the sibling packages `image_segmentation`, `task2` and `ao_position`, which are only found that way.

**Python.** The results were made with the base Miniconda install, Python 3.14
(`C:\Users\Admin\miniconda3\python.exe`), with:

| Package | Used for |
|---|---|
| numpy, scipy | everything; `scipy.signal` for Appendix B, `scipy.optimize` for Task 4 |
| opencv-python (`cv2`) | video decoding, KLT, segmentation |
| scikit-learn | the colour (GMM) segmenter inside `image_segmentation` |
| matplotlib | all figures |
| Pillow, and ffmpeg (on `PATH`, or the `imageio-ffmpeg` package) | Task 4 figure and video only |

```powershell
C:\Users\Admin\miniconda3\python.exe -m pip install numpy scipy opencv-python scikit-learn matplotlib pillow imageio-ffmpeg
```

In the commands below `python` means that interpreter.

**Videos.** The recordings are not in git. They are read from `gaia/videos/` (two levels above this
folder, i.e. `..\videos` from `final-project/`):

| Video | In the report | Length | Use |
|---|---|---:|---|
| `full_rotation.mp4` | Recording A | 600 s | full turn (T = 464.77 s), headline result |
| `orange_floor6_full.mp4` | Recording B | 600 s | full turn (T = 425.37 s), about 10.7 new images/s padded to 30 fps |
| `floor2_view_edit.mp4`, `floor6_view_edit.mp4` | floor pair | 69 s | synced pair, left and right camera |
| `3f v2 level 0 black.mp4`, `3f v2 level 6 orange.mp4` | level pair | 66 s | synced pair, left and right camera |

`full_rotation.mp4` was recorded as `arducam_20261203_132427_818.mp4`; some saved JSON files still give
that name.

## 2. What the pipeline does

`lookback.py` is the real-time pipeline. For each frame it:

1. tracks the AO with `image_segmentation.tracker.AOTracker` (an ellipse around the globe);
2. fits a sphere to the ellipse by a cone through the camera centre (`--centre cone`), which gives the
   globe's 3D centre and its image radius;
3. keeps 300 Shi–Tomasi corners on the inner 70% of the disc;
4. moves every corner with one pyramidal Lucas–Kanade step straight from the frame 2 s earlier
   (21×21 window, 4 levels, 0.5 px forward–backward check), from a 61-frame ring buffer;
5. lifts both ends of every track onto the sphere and fits one rotation with Kabsch;
6. projects that rotation vector on the running spin axis (the normalised sum of all rotation vectors so
   far) and divides by 2 s: ω(t) = a·v / Δt. In the first 2 s it tracks from frame 0, so Δt is the time
   elapsed;
7. replaces corners that left the disc or failed the check.

Each run writes `out/lookback/<video>_w2s_<camera>_cone.{npz,json,png}`. The npz holds every per-frame
quantity (`t_s`, `omega_deg_s`, `rotvec`, `cx`, `cy`, `radius`, `alive`, ...). The JSON holds the settings,
the timing of each component and, when the run covers one full turn, its accuracy against 360°.

The ground truth is the period T. `period_check.py` warps every frame onto a common disc and correlates it
with frame 0. The similarity spikes when the same face comes back.

## 3. Where each result comes from

Labels are the LaTeX labels in the report. All outputs are under `rotation/out/`.

| Report item | Label | Made by | Output |
|---|---|---|---|
| Similarity to frame 0 and ω(t), both full turns | `fig:t3-headline` | `task3_report_figures` | `lookback/headline_omega.png` |
| Accuracy over one turn | `tab:t3-accuracy` | `task3_report_figures` | `lookback/full_turn_accuracy_table.tex` |
| Rates from both cameras of each synced pair | `fig:t3-pairs` | `task3_report_figures` | `lookback/synced_pairs_rates.png` |
| Two-view agreement, sway → tilt R² | `tab:t3-pairs` | `compare_views`, then `task3_report_figures` | `lookback/synced_pairs_table.tex` |
| Floor 2 sway predicts floor 6 tilt | `fig:t3-sway` | `task3_report_figures` | `lookback/lower_sway_predicts_tilt.png` |
| Rate range, lag cost, slope, start-up spike, sway periods, median tilt | text | `task3_report_figures` | `lookback/task3_numbers.json` |
| AO brightness, noise, lighting slope, new images/s | text (evaluation) | `robustness` | `lookback/lighting_robustness.json` (`properties`) |
| KLT error against step interval | `fig:t3-interval` | `period_check --compare` | `period/full_rotation_klt_interval_error.png`, `full_rotation_klt_compare.json` |
| 1-frame chained KLT against one 2 s step | `tab:t3-drift`, `fig:t3-drift` | `klt_drift`, `klt_drift_figure` | `lookback/klt_drift_points.{png,json}` |
| Spin rate at the sway period against sway velocity | `fig:t3-spin-sway` | `spin_rate_sway` | `lookback/spin_rate_vs_sway.{png,json}` |
| Accuracy against spin-axis window | `tab:t3-window` | `axis_window` | `lookback/sway_axis_window_table.tex`, `sway_axis_window.json` |
| Processing time per component | `tab:t3-timing` | `pipeline_timing` | `lookback/pipeline_timing_table.tex` |
| Image-quality tests | `fig:t3-robust` | `robustness` | `lookback/lighting_robustness.{png,json}` |
| Task 4 surface velocity | Task 4 | `surface_velocity` | `surface_velocity/full_rotation_surface_velocity.{png,mp4}` |

The `.tex` files hold only the `tabular`. The report wraps each one in its own `table`, with the caption
and label.

Where to find the numbers quoted in the Task 3 text, in `task3_numbers.json`:

- `full_turns["Recording A"]`:
  - `table2`: the accuracy table.
  - `rate_min_10s` / `rate_max_10s`: the 10 s-mean rate range.
  - `lag_rms_pct`, `lag_p95_pct`, `lag_max_pct`: the lag cost against the same series 1 s later.
  - `max_abs_slope_10s`: the fastest rate change.
  - `startup_peak_first_2s`: the start-up spike.
  - The same keys exist for Recording B.
- `synced_pairs["floor 2 / floor 6"]`:
  - every column of the synced-pair table;
  - `rate_sd` (the per-pair rate SD quoted for the level pair);
  - `sway_period_s` and `median_dev_deg` (the median tilt).
  - The same keys exist for the level pair.

## 4. Rebuild the figures from the saved results

The pipeline runs and the slow intermediates are kept in `out/`. Every figure and table can be rebuilt from
them without the videos (except the KLT drift figure, which draws frames from the videos).

Some saved runs are over GitHub's 50 MB limit, so `.gitignore` keeps them out of git:

- the one-turn and 600 s runs of both recordings;
- the KLT drift arrays;
- the degraded runs in `out/robustness/stress/`.

On a fresh clone they are missing. Make them with section 5 first.

```powershell
python -m rotation.compare_views
```
```powershell
python -m rotation.compare_views "level 0 (black, left camera)=3f v2 level 0 black_w2s_calibrated-left_cone" "level 6 (orange, right camera)=3f v2 level 6 orange_w2s_calibrated_cone" --out 3f_v2_level0_vs_level6
```
```powershell
python -m rotation.task3_report_figures
```
```powershell
python -m rotation.klt_drift_figure
```
```powershell
python -m rotation.spin_rate_sway
```
```powershell
python -m rotation.axis_window
```
```powershell
python -m rotation.pipeline_timing table
```
```powershell
python -m rotation.robustness score plot
```

These take about a minute each, and `task3_report_figures` and `spin_rate_sway` take the longest. Rerun
this way, every output matched the saved one exactly; section 7 lists the checks.

## 5. Reproduce everything from the videos

Run the steps in order. Times are from a 12th Gen Intel Core i7-12850HX (16 cores).

### 5.1 Period ground truth (about 10 min per video)

```powershell
python -m rotation.period_check full_rotation.mp4
```
```powershell
python -m rotation.period_check orange_floor6_full.mp4
```

Writes `out/period/<video>_similarity.{npz,png}` and `<video>_summary.json` (`period_s`). It also writes
`<video>_klt.png`, an older episode-wise KLT check that the report does not use.

Recording B reproduces its period exactly: 425.369 s. **Recording A gives 464.61 s, not the report's
464.77 s.** The saved `full_rotation_*` period files, and the period used by every later step, are the
original 464.77 s; section 7 explains the difference. To keep the report's values, don't overwrite
`out/period/full_rotation_similarity.npz`. Rerunning the `--compare` step reads that file.

### 5.2 Pipeline runs (about 50 min in all)

A one-turn run stops at `--period` seconds and is scored against 360°. The default period is Recording A's.

```powershell
python -m rotation.lookback
```
```powershell
python -m rotation.lookback --video ..\videos\orange_floor6_full.mp4 --period 425.3694709418427
```

The same recordings over all 600 s, for Appendices B, C and E. `--tag 600s` keeps them apart from the
one-turn runs. The first turn of each is identical to the one-turn run.

```powershell
python -m rotation.lookback --period 600 --tag 600s
```
```powershell
python -m rotation.lookback --video ..\videos\orange_floor6_full.mp4 --period 600 --tag 600s
```

The synced pairs are shorter than a turn and run to the end of the clip. The left cameras use their own
calibration.

```powershell
python -m rotation.lookback --video ..\videos\floor2_view_edit.mp4 --camera calibrated-left
```
```powershell
python -m rotation.lookback --video ..\videos\floor6_view_edit.mp4 --camera calibrated
```
```powershell
python -m rotation.lookback --video "..\videos\3f v2 level 0 black.mp4" --camera calibrated-left
```
```powershell
python -m rotation.lookback --video "..\videos\3f v2 level 6 orange.mp4" --camera calibrated
```

Use `--limit N` to stop after N frames for a quick check.

### 5.3 Main-text figures and tables (about 2 min)

The two `compare_views` commands and `task3_report_figures`, exactly as in section 4.

### 5.4 Appendix A: choice of the 2 s lookback

```powershell
python -m rotation.period_check --compare full_rotation.mp4
```
```powershell
python -m rotation.klt_drift full_rotation
```
```powershell
python -m rotation.klt_drift orange_floor6_full
```
```powershell
python -m rotation.klt_drift_figure
```

- `--compare` tracks one turn with KLT steps of several lengths, and needs 5.1. It writes the interval-error
  figure and `full_rotation_klt_compare.json`.
- `klt_drift` tracks the same corners with 1-frame chained steps and one direct 2 s step. It takes several
  minutes per video and needs the one-turn runs.
- `klt_drift_figure` writes the drift figure and table numbers.

### 5.5 Appendix B: sway in the spin rate (about 1 min)

```powershell
python -m rotation.spin_rate_sway
```

Needs Recording A's one-turn run, Recording B's 600 s run and the four synced-pair runs.

### 5.6 Appendix C: averaging the spin axis (seconds)

```powershell
python -m rotation.axis_window
```

Scores trailing spin-axis windows of 0.25 to 3 sway periods on the saved rotation vectors, so no video
pass is needed. Needs both 600 s runs and the synced-pair runs.

### 5.7 Appendix E: timing and image-quality tests

```powershell
python -m rotation.pipeline_timing run
```
```powershell
python -m rotation.robustness all
```

- `pipeline_timing run` takes about 10 min. It reruns one turn of each recording with every timing point
  logged, then writes the table. Keep the machine otherwise idle, because absolute times depend on the CPU
  and its load.
- `robustness all` is the longest step:
  - `stress` runs the same 45 s of each recording under 22 synthetic degradations (44 runs, 6 at a time);
  - `score` compares each degraded run with the undegraded one;
  - `props` and `illum` measure image properties and the lighting on the globe;
  - `plot` draws the figure.

  Each step can be run alone, e.g. `python -m rotation.robustness score plot`. `stress` skips runs that
  already exist.

### 5.8 Task 4 surface-velocity figure

```powershell
python -m rotation.surface_velocity --radius 4.5
```

Uses the middle 10 s of Recording A's one-turn run and an assumed radius R = 4.5 m.

## 6. Files

| File | Role |
|---|---|
| `lookback.py` | the real-time ω pipeline (section 2) |
| `time_budget.py` | AOTracker set-up, camera model and the pure-Python `ao_position.main` stand-in used by every script; its own `__main__` times segmenters and is not in the report |
| `compare_trackers.py` | shared geometry: LK settings, sphere lifting, Kabsch, `Globe` |
| `period_check.py` | period ground truth; `--compare` for Appendix A |
| `compare_views.py` | agreement between the two cameras of a synced pair |
| `sway.py` | shared sway helpers: tilt of the rotation vectors, centre movement, held-out fits, chance levels |
| `task3_report_figures.py` | main-text figures, accuracy and synced-pair tables, `task3_numbers.json` |
| `klt_drift.py`, `klt_drift_figure.py` | Appendix A drift study |
| `spin_rate_sway.py` | Appendix B |
| `axis_window.py` | Appendix C |
| `pipeline_timing.py`, `robustness.py` | Appendix E |
| `surface_velocity.py` | Task 4 figure |

Outputs:

- `out/lookback/`: pipeline runs, report figures, tables and numbers.
- `out/period/`: similarity curves and the KLT interval study.
- `out/robustness/`:
  - `stress/` (git-ignored) holds the degraded runs;
  - `stress.json`, `props_*.json`, `illum_*` and `sample_*.png` are the intermediates the figure is drawn from;
  - `timing/` holds the timing logs and `summary.json`.
- `out/surface_velocity/`: the Task 4 figure and video.

## 7. Notes and caveats

- **Determinism.** The pipeline has no random step, and the degradations use fixed seeds. Rebuilt from the
  saved runs, these outputs matched the saved ones exactly:
  - Appendices B and C;
  - the timing table;
  - the degradation scores;
  - the accuracy table and the level-pair agreement.

  Rerunning `lookback` on the same OpenCV build gives the same runs (checked on the first 120 frames of
  Recording A), and Recording B's period reproduces exactly. Recording A's period is the exception (next note).
- **Recording A's period (464.77 s) cannot be rebuilt exactly.** It was computed with the original
  `ao_position` globe fit, which survives only as Python 3.12 bytecode. That bytecode imports
  `image_segmentation.motion`, which is no longer in the tree, so it can't run anywhere now. Today's
  `period_check` uses the pure-Python stand-in in `time_budget.py`. Its globe centres differ by about 2 px,
  and it finds the similarity peak at 464.61 s instead (NCC 0.24, against 0.28 for the original).
  - Recording B's period reproduces exactly (425.369 s).
  - The difference for A is 0.15 s (0.03%), about 5 frames.
  - With 464.61 s as the truth, A's row in the accuracy table would read about 360.24° (+0.24°) and
    −0.31 s (−0.07%), instead of 360.40° (+0.40°) and −0.51 s (−0.11%). The conclusions don't change.
- **Timing** is machine-dependent. Only the shares and the conclusion (about 22 ms per frame, real time
  up to about 45 fps) should carry over to other hardware.
- **`ao_position/main.py`** runs saved Python 3.12 bytecode and crashes Python 3.14 when imported.
  `time_budget.py` installs an equivalent pure-Python module first, and every script imports it before
  anything else. Don't import `rotation.compare_trackers` on its own under 3.14.
- **Floor pair.** Both views use the cone-fit runs. Mean rates are 0.621 and 0.629 °/s, a 1.2% difference.
  An earlier draft quoted 0.621 / 0.625 (0.6%), taken from runs that used the tracker's 2D ellipse centre.
- The sway period is fitted to each recording separately: 23.0–24.2 s for the synced pairs, and from the
  3D centre for the long recordings.
- **Assumptions.** Nothing in the pipeline assumes the period, the sway, the axis or the size of the AO.
  It uses only the AO's shape (a sphere) and its visual texture. Appendix C shows the gain available from
  tuning the axis window to the sway period, which the pipeline deliberately does not use.
