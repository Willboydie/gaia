# Tests

Run everything from the project root.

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

## Task 2 — `ao_position_test.py`
```bash
python tests/ao_position_test.py --images path/to/img_or_folder       # centroid overlay
python tests/ao_position_test.py --images video.mp4 --every 2         # trajectory
```
Optional: `--calib calib.npz --diameter 1.0 --cam-height 1.2 --pitch 30` for distance / height, `--motion` for the motion prior, `--out` to save.

## Tracking — `tracker_test.py`
```bash
python3 tests/tracker_test.py video.mp4      # ms per frame + mode (track / detect)
```