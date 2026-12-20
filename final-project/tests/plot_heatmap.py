"""Redraw the parameter-search heatmaps (J and mean IoU, side by side) from a saved grid.csv (no re-run).
Best and default cells are boxed.

    python tests/plot_heatmap.py results/run_<date-time>            # newest grid.csv inside
    python tests/plot_heatmap.py results/run_<date-time> --default 1.0 0.5 --out heatmap.png
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from param_search import NAMES, heatmap  # noqa: E402  (same look as the original plots)

COLUMN = {"j": "j", "iou": "mean_iou", "dice": "mean_dice"}


def find_grid(path):
    """
    grid.csv itself, or the most recently written grid.csv inside a run folder
    """
    path = Path(path)
    if path.is_file(): return path

    # report_tests runs can hold several grids (the grid is widened if the best is on an edge)
    grids = sorted(path.rglob("grid.csv"), key=lambda p: p.stat().st_mtime)
    if not grids: sys.exit(f"no grid.csv in {path}")
    return grids[-1]


def read_grid(path, metric):
    """
    Returns (x axis, y axis, Z) with Z[i, j] = metric at (xs[i], ys[j])
    """
    with open(path) as f:
        rows = list(csv.DictReader(f))
    x_name, y_name = list(rows[0])[:2]

    # every grid value on each axis, sorted
    xs = sorted({float(r[x_name]) for r in rows})
    ys = sorted({float(r[y_name]) for r in rows})

    # fill the grid (cells missing from the csv stay NaN)
    Z = np.full((len(xs), len(ys)), np.nan)
    for r in rows:
        Z[xs.index(float(r[x_name])), ys.index(float(r[y_name]))] = float(r[COLUMN[metric]])
    return (x_name, np.array(xs), None), (y_name, np.array(ys), None), Z


# font sizes (pt)
CELL_SIZE = 11       # numbers in the cells
TICK_SIZE = 12
LABEL_SIZE = 14      # axis labels and titles


def enlarge(ax, colorbar):
    """
    Bigger text on one heatmap (param_search's heatmap() draws for a dense grid)
    """
    for text in ax.texts: text.set_fontsize(CELL_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)
    ax.xaxis.label.set_fontsize(LABEL_SIZE)
    ax.yaxis.label.set_fontsize(LABEL_SIZE)
    ax.title.set_fontsize(LABEL_SIZE + 1)
    colorbar.ax.tick_params(labelsize=TICK_SIZE)


def box(ax, cell, colour, style):
    """
    Outline one heatmap cell
    """
    ax.add_patch(Rectangle((cell[0] - 0.5, cell[1] - 0.5), 1, 1, fill=False,
                           edgecolor=colour, linestyle=style, linewidth=2.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path", help="grid.csv, or a results folder containing one")
    ap.add_argument("--default", type=float, nargs=2, default=[1.0, 0.5],
                    help="default (1b) values of the x and y parameters, marked with o")
    ap.add_argument("--out", default="", help="output png (default: heatmaps_j_iou.png next to grid.csv)")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid_path = find_grid(a.path)
    ax_x, ax_y, J = read_grid(grid_path, "j")
    _, _, IOU = read_grid(grid_path, "iou")
    (x_name, xs, _), (y_name, ys, _) = ax_x, ax_y

    # best cell = maximum J; default cell = nearest grid point to --default
    best = np.unravel_index(np.nanargmax(J), J.shape)
    default = (int(np.abs(xs - a.default[0]).argmin()), int(np.abs(ys - a.default[1]).argmin()))

    # J and mean IoU side by side, best and default boxed on both
    fig, axes = plt.subplots(1, 2, figsize=(2 * (0.75 * len(xs) + 2.5), 0.55 * len(ys) + 2.5))
    for ax, Z, name in ((axes[0], J, NAMES["j"]), (axes[1], IOU, NAMES["iou"])):
        im = heatmap(ax, Z, ax_x, ax_y, name)
        box(ax, default, "white", "--")
        box(ax, best, "red", "-")
        enlarge(ax, fig.colorbar(im, ax=ax))

    # one legend for both maps
    handles = [Line2D([], [], color="red", lw=2.5, label="best (max J)"),
               Line2D([], [], color="white", lw=2.5, ls="--", label="default (1b)")]
    legend = fig.legend(handles=handles, loc="lower center", ncol=2, frameon=True, fontsize=LABEL_SIZE)
    legend.get_frame().set_facecolor("0.6")
    fig.tight_layout(rect=(0, 0.09, 1, 1))

    out = Path(a.out) if a.out else grid_path.parent / "heatmaps_j_iou.png"
    fig.savefig(out, dpi=140)
    print(f"{grid_path} -> {out}")
    print(f"best:    {x_name}={xs[best[0]]:g}, {y_name}={ys[best[1]]:g}  J={J[best]:.3f}  IoU={IOU[best]:.3f}")
    print(f"default: {x_name}={xs[default[0]]:g}, {y_name}={ys[default[1]]:g}  J={J[default]:.3f}  IoU={IOU[default]:.3f}")


if __name__ == "__main__":
    main()