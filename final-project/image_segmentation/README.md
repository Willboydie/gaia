# Pipeline Structure
## Preprocess
1. Downscale
2. 
## Candidates
1. **RANSAC** is used to fit an elipse to the AO \
    a. Close gaps in edge detection \
    b. Remove unlikely edges e.g. chains that are too long or short \
    c. Convert the chains into points \
    d. Limit the points and use RANSAC to fit ellipses to them
    e. Remove poor candidates and score each candidate
    f. Refit on larger set of points
2. **Hough circle transform** is also used, as it can be useful when the boundary of the AO is broken
3. Given the ellipse, a **GMM** model is fitted both to the inside and the outside of the ellipse, to refine the results based on colour.
# Tests

Run everything from the project root.

## Everything for 1c + 1d — `report_tests.py`
```bash
python tests/report_tests.py --n 5 --illustrate my_photo.jpg dataset/Dataset_25/Hard/images/000123.png   # quick check
python tests/report_tests.py                                      # full run (no photo needed yet)
python tests/report_tests.py --from results/run_<date-time> --illustrate my_photo.jpg   # add your photo later
```
Baseline (all methods) → parameter search (grid widened if the best is on an edge) → final run of all methods with the optimised parameters. See `report.txt` in `results/run_<date-time>/`. A full run (no `--n`) also writes `image_segmentation/params.json`, which `segment()` and the tracker then use; delete it to go back to the hand-picked values (`--no-apply` to skip).

## Unit tests
```bash
python -m pytest tests/
```

## Segmentation — `segmentation_test.py`
```bash
python tests/segmentation_test.py --dataset --n 10 --seed 42          # IoU per difficulty
python tests/segmentation_test.py --dataset --groups Hard --show       # step through Hard
python tests/segmentation_test.py --images path/to/img_or_folder      # view, no ground truth
```
| Flag | |
|---|---|
| `--dataset [path]` | `Dataset_25` with `<difficulty>/images` + `/masks` |
| `--images` / `--masks` | folders paired by file name |
| `--n`, `--seed` | random sample (per difficulty), reproducible |
| `--groups` | e.g. `Easy,Hard` |
| `--save-every N` | save every Nth result panel (`--out` sets folder) |
| `--show` | display panels (any key = next, `q` = quit) |

## Bulk evaluation — `bulk_eval.py`
```bash
python tests/bulk_eval.py                                      # combined, whole dataset
python tests/bulk_eval.py --methods combined no-grabcut ransac colour gmm
python tests/bulk_eval.py --n 30 --groups Hard --threshold 0.9
python tests/bulk_eval.py --methods all                        # every method
python tests/bulk_eval.py --list                               # all methods
```
`--set scale=1.05 band=0.14` overrides combined-method parameters. Saves to `results/bulk_<date-time>/` (`--out` to change): `summary.txt`, `results.csv`, graphs, and per method `best/` (`--n-best`, default 5) and `failures/` (IoU < `--threshold`, default 0.8). Add a method: one line in `METHODS` at the top of the file.

ROC: each method sweeps one parameter (`--list` shows which); `roc_curves.png` + `roc.csv`. `--no-roc` to skip.

## Parameter search (1d) — `param_search.py`
```bash
python tests/param_search.py                                   # scale x GrabCut band, Youden's J
python tests/param_search.py --x scale=0.85:1.15:7 --y w_edge=0.5,1,1.5,2 --metric iou
python tests/param_search.py --illustrate my_photo.jpg dataset/Dataset_25/Hard/images/000123.png
python tests/param_search.py --list                            # searchable parameters
```
Saves heatmap + 3D surface (best = max metric, default marked), `summary.txt` (best vs default per difficulty, sensitivity, biggest differences) and `illustrate/` panels.

## Task 2 — `ao_position_test.py`
```bash
python tests/ao_position_test.py --images path/to/img_or_folder       # centroid overlay
python tests/ao_position_test.py --images video.mp4 --every 2         # trajectory
```
Optional: `--calib calib.npz --diameter 1.0 --cam-height 1.2 --pitch 30` for distance / height, `--motion` for the motion prior, `--out` to save.

## Tracking — `tracker_test.py`
```bash
python tests/tracker_test.py video.mp4      # ms per frame + mode (track / detect)
```