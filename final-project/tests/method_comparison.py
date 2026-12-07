"""Side-by-side comparison of the three Task 1 methods on a few images (report figure).

    python tests/method_comparison.py                                   # Easy/000016.png
    python tests/method_comparison.py dataset/Dataset_25/Easy/images/000016.png my_photo.jpg
    python tests/method_comparison.py ... --edges          # + a Canny edges column at the end
    python tests/method_comparison.py img1 img2 --params scale=1.05 gmm_t=0.4
        # combined: default vs optimised parameters + difference -> results/param_comparison.png

A table: one row per image (name on the left), one column per stage (titles on top):
input | colour (GMM) | geometric (RANSAC + Hough + GrabCut) | combined. Each method
cell: prediction tinted green with a yellow outline, ground truth (if the image is in
the dataset) as a magenta outline, IoU (if ground truth) and time inside the cell.
Text is as large as possible without running past its cell. Saves results/method_comparison.png (--out to change).
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bulk_eval import GMM, Combined, Geometric, counts, full_res  # noqa: E402
from image_segmentation.main import get_param, set_param  # noqa: E402
from param_search import gt_for  # noqa: E402
from image_segmentation.preprocessing import preprocess  # noqa: E402

FONT = 40                                   # largest text size tried (pt); shrunk to fit

METHODS = [("Colour\n(GMM)", GMM), ("Geometric\n(RANSAC + GrabCut)", Geometric),
           ("Combined", Combined)]


def overlay(img, mask, gt=None):
    """RGB image: prediction tinted green with a yellow outline; ground truth (if
    given) drawn on top as a magenta outline."""
    out = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    m = mask > 0
    th = max(2, img.shape[1] // 300)
    out[m] = (0.55 * out[m] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, (255, 255, 0), th)
    if gt is not None:
        cnts, _ = cv2.findContours((gt > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, (255, 0, 255), 2 * th)
    return out


def fit(fig, texts, max_px, dim, start=FONT):
    """Set all texts to the largest common font size (<= start) at which each one's
    width/height is at most max_px."""
    r = fig.canvas.get_renderer()
    size = start
    while size > 5:
        for t in texts:
            t.set_fontsize(size)
        if all(getattr(t.get_window_extent(r), dim) <= max_px for t in texts):
            return size
        size -= 1
    return size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*", default=["dataset/Dataset_25/Easy/images/000016.png"])
    ap.add_argument("--out", default="results/method_comparison.png")
    ap.add_argument("--edges", action="store_true", help="add a Canny edges column at the end")
    ap.add_argument("--params", nargs="+", metavar="NAME=VALUE",
                    help="instead of the 3 methods: combined with default vs these parameters "
                         "(e.g. scale=1.05 gmm_t=0.4), plus a difference column")
    a = ap.parse_args()

    if a.params:                                       # default vs optimised combined method
        best = {k: float(v) for k, v in (kv.split("=") for kv in a.params)}
        ref = Combined()
        dflt = {k: get_param(ref.seg, k) for k in best}
        tuned = Combined()
        for k, v in best.items():
            set_param(tuned.seg, k, v)
        fmt = lambda d: ", ".join(f"{k}={v:g}" for k, v in d.items())  # noqa: E731
        methods = [(f"Default\n({fmt(dflt)})", ref), (f"Optimised\n({fmt(best)})", tuned)]
        if a.out == "results/method_comparison.png":
            a.out = "results/param_comparison.png"
    else:
        methods = [(name, make()) for name, make in METHODS]
    rows = []
    for p in map(Path, a.images):
        img = cv2.imread(str(p))
        if img is None:
            sys.exit(f"cannot read {p}")
        gt = gt_for(p)
        cells = []
        for name, m in methods:
            m.run(preprocess(img))                                  # warm-up: not timed
            t = time.perf_counter()
            mask = full_res(m.run(preprocess(img)), img)
            ms = 1000 * (time.perf_counter() - t)
            note = f"{ms:.0f} ms"
            if gt is not None:
                c = counts(mask, gt)
                note = f"IoU {c[0] / max(c[0] + c[1] + c[2], 1):.3f} | {ms:.0f} ms"
            cells.append((overlay(img, mask, gt), note, mask))
            print(f"{p.name:24s} {name.replace(chr(10), ' '):30s} {note}")
        if a.params:                                   # where default and optimised disagree
            m0, m1 = cells[0][2] > 0, cells[1][2] > 0
            diff = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) // 3
            diff[m0 & ~m1] = (255, 60, 60)             # default only: red
            diff[m1 & ~m0] = (0, 230, 255)             # optimised only: cyan
            cells.append((diff, f"{int((m0 ^ m1).sum())} px differ", None))
        rows.append((p, img, gt, cells))

    headers = (["Input"] + [n for n, _ in methods] + (["Difference"] if a.params else [])
               + (["Edges\n(Canny)"] if a.edges else []))
    h, w = rows[0][1].shape[:2]
    cell_w = 4.8                                        # inches per column
    cell_h = cell_w * h / w                             # keep the image aspect ratio
    fig, axes = plt.subplots(len(rows), len(headers), squeeze=False,
                             figsize=(cell_w * len(headers), cell_h * len(rows)),
                             gridspec_kw={"wspace": 0.03, "hspace": 0.03})
    stats = []
    for r, (p, img, gt, cells) in enumerate(rows):
        ims = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB)] + [c[0] for c in cells]
        notes = [""] + [c[1] for c in cells]
        if a.edges:                                    # working-res edges, shown at image size
            e = cv2.resize(preprocess(img).edges, img.shape[1::-1], interpolation=cv2.INTER_NEAREST)
            ims.append(cv2.cvtColor(e, cv2.COLOR_GRAY2RGB))
            notes.append("")
        for ax, im, note in zip(axes[r], ims, notes):
            ax.imshow(im, aspect="auto")
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if note:                                    # IoU / time inside the cell
                stats.append(ax.text(0.5, 0.03, note, transform=ax.transAxes, ha="center",
                                     va="bottom", bbox=dict(fc="white", alpha=0.8, lw=0)))
        axes[r, 0].set_ylabel(p.name)
    col_titles = [axes[0, c].set_title(t) for c, t in enumerate(headers)]
    row_titles = [axes[r, 0].yaxis.label for r in range(len(rows))]

    # biggest font that still fits: headers in a column width, row names in a row height,
    # cell notes in 95% of a cell width
    fig.canvas.draw()
    box = axes[0, 0].get_window_extent()               # real cell size on the canvas (px)
    fit(fig, col_titles, box.width * 0.97, "width")
    fit(fig, row_titles, box.height * 0.97, "height")
    fit(fig, stats, box.width * 0.95, "width", start=0.7 * col_titles[0].get_fontsize())

    # key, centred under the table
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=(0.3, 0.85, 0.3), edgecolor="yellow", lw=3, label="Prediction")]
    if any(r[2] is not None for r in rows):
        handles.append(Line2D([], [], color="magenta", lw=4, label="Ground truth"))
    if a.params:
        handles += [Patch(facecolor=(1, 0.24, 0.24), label="Default only"),
                    Patch(facecolor=(0, 0.9, 1), label="Optimised only")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, axes[-1, 0].get_position().y0),
               ncol=len(handles), frameon=False, fontsize=col_titles[0].get_fontsize(),
               handlelength=2.5)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()