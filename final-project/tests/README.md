# Tests

Run everything from the project root. Outputs go to `results/` unless `--out` is given.

| Script | What it does |
|---|---|
| [`report_tests.py`](#1d-final-run--report_testspy) | **1d** parameter search + final evaluation (the full report run) |
| [`bulk_eval.py`](#bulk-evaluation--bulk_evalpy) | every method on the dataset: IoU, ROC, best / failures |
| [`param_search.py`](#parameter-search--param_searchpy) | grid search over two parameters |
| [`segmentation_test.py`](#segmentation--segmentation_testpy) | unit tests + quick IoU / viewing |
| [`method_comparison.py`](#figures) | report figure: colour vs geometric vs combined |
| [`preprocessing_test.py`](#figures) | report figure: preprocessing outputs |
| [`centroid_plot.py`, `centroid_runtime.py`](#task-2--centroid) | Task 2: moments vs ellipse centroid |
| [`test_radius_consistency.py`](#task-4a--radius-consistency) | Task 4a: radius consistency |
| [`tracker_eval.py`](#tracking) | tracker accuracy + real-time timing on videos |
| [`tracker_test.py`, `tracker_test_synthetic.py`](#tracking) | live tracker windows |

## Unit tests
```bash
python -m pytest tests/
```
`segmentation_test.py` (synthetic images) and `label_masks_test.py` (labelling tool).

## 1d final run — `report_tests.py`
```bash
python tests/report_tests.py --n 5 --no-apply                      # quick check first
python tests/report_tests.py                                       # full run
python tests/report_tests.py --baseline                            # + hand-picked parameters first
python tests/report_tests.py --from results/run_<date-time> --illustrate my_photo.jpg
```
Combined method only: grid search over `scale` x `gmm_t` (widened if the best is on an edge, up to `--max-extend`), then a final evaluation with the best pair. Writes `report.txt` and `best_params.json`; full runs also write `image_segmentation/params.json`, which `segment()` and the tracker then use (`--no-apply` to skip, delete it to go back to the defaults).

| Flag | |
|---|---|
| `--x`, `--y` | searched parameters, `name=lo:hi:n` or `name=v1,v2,..` |
| `--metric` | `j` (Youden's J, default), `iou`, `dice` |
| `--n`, `--seed` | random n images per difficulty |
| `--illustrate` | extra images for default-vs-best panels |
| `--from` | add panels to an existing run only |

## Bulk evaluation — `bulk_eval.py`
```bash
python tests/bulk_eval.py                                          # combined, whole dataset
python tests/bulk_eval.py --methods combined no-grabcut ransac colour gmm
python tests/bulk_eval.py --methods all
python tests/bulk_eval.py --n 30 --groups Hard --threshold 0.9
python tests/bulk_eval.py --list                                   # methods + their ROC parameter
```
Saves `summary.txt`, `results.csv`, ROC curves, IoU / speed graphs and, per method, `best/` (`--n-best`) and `failures/` (IoU < `--threshold`). `--set scale=1.05 band=0.14` overrides combined-method parameters; `--no-roc` skips the ROC sweeps. Add a method: one line in `METHODS`.

## Parameter search — `param_search.py`
```bash
python tests/param_search.py                                       # scale x gmm_t, Youden's J
python tests/param_search.py --x scale=0.85:1.15:7 --y w_edge=0.5,1,1.5,2 --metric iou
python tests/param_search.py --list                                # searchable parameters
```
Heatmaps, 3D surface, `grid.csv` and `summary.txt` (best vs default, sensitivity). Same `--n`, `--groups`, `--illustrate` as above.

## Segmentation — `segmentation_test.py`
```bash
python tests/segmentation_test.py --dataset --n 10 --seed 42       # IoU per difficulty
python tests/segmentation_test.py --dataset --groups Hard --show   # step through Hard
python tests/segmentation_test.py --images path/to/img_or_folder   # view, no ground truth
```
`--masks` pairs ground truth by file name; `--save-every N` saves panels; `--show`: any key = next, `q` = quit.

## Figures
```bash
python tests/method_comparison.py img1.png img2.jpg [--edges]      # -> results/method_comparison.png
python tests/method_comparison.py img1.png --params scale=1.05 gmm_t=0.4   # default vs optimised
python tests/preprocessing_test.py img1.png [img2.jpg] [--edges-only]
```
Both default to `dataset/Dataset_25/Easy/images/000016.png`.

## Task 2 — centroid
```bash
python tests/centroid_plot.py dataset/Dataset_25/Easy/masks/000016.png   # -> results/centroid_plot_<name>
python tests/centroid_runtime.py                                         # ms per mask, moments vs ellipse
```

## Task 4a — radius consistency
```bash
python -m pytest tests/test_radius_consistency.py                       # radius stats + exaggerated graphic test
python tests/test_radius_consistency.py --output results/radius_demo.png # generate the exaggerated graphic
python tests/radius_consistency_plot.py                                 # figures for all radius*_rect.jpg photos
```
`task4a.main.analyze_image_radius_consistency(path)` segments an image and returns its centroid, mean radius, min/max and max-minus-min range, standard deviation, and sampled radii in pixels. The plots display standard deviation relative to the mean as a percentage. The test uses an exaggerated synthetic outline to make variation visible without depending on the real-image segmenter.

## Tracking
```bash
python tests/tracker_eval.py                                       # every video in dataset/videos
python tests/tracker_eval.py a.mp4 b.mp4 --ref-every 5 --max-frames 600 [--visualise]
python tests/tracker_test.py video.mp4                             # live (no path = webcam)
python tests/tracker_test_synthetic.py                             # live, AO follows the mouse
```
`tracker_eval.py` compares against `segment()` every `--ref-every` frames (videos have no ground truth) and times `update()` against the 1/FPS budget. Live windows: space = pause, `q` = quit; synthetic: arrows = size, `r` = reset.