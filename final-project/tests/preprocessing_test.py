"""Show the outputs of the preprocessing step.

    python tests/preprocess_view.py                                   # Easy/000016.png
    python tests/preprocess_view.py img1.png img2.jpg                 # one full figure each
    python tests/preprocess_view.py img1.png img2.jpg --edges-only    # edges, side by side

Full figures: results/preprocess_<image name>.png
Edges only:   results/preprocess_edges.png (several images) or _<name>_edges.png (one)
"""
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                                  # save only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root
from image_segmentation.preprocessing import preprocess  # noqa: E402


def full_figure(path, out=""):
    """All preprocessing outputs of one image -> results/preprocess_<name>.png"""
    img = cv2.imread(str(path))
    if img is None:
        sys.exit(f"cannot read {path}")
    d = preprocess(img)
    rgb = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2RGB)  # noqa: E731
    panels = [
        (rgb(img), None, f"original {img.shape[1]}x{img.shape[0]}"),
        (rgb(d.small), None, f"small {d.small.shape[1]}x{d.small.shape[0]} (scale {d.scale:.3f})"),
        (d.valid, "gray", "valid (not padding)"),
        (d.interior, "gray", "interior (valid minus border)"),
        (rgb(d.img_wb), None, "img_wb (shades-of-grey white balance)"),
        (d.L, "gray", "L (lightness)"),
        (d.contrast, "gray", "contrast (CLAHE on L)"),
        (d.a, "gray", "a  (dark = green, light = red, mid = neutral)"),
        (d.b, "gray", "b  (dark = blue, light = yellow, mid = neutral)"),
        (d.saturation, "gray", "saturation = hypot(a, b)"),
        (d.edges, "gray", "edges (Canny, interior only)"),
        (d.gx, "gray", "gx (dark = getting darker to the right)"),
        (d.gy, "gray", "gy (dark = getting darker downwards)"),
        (np.hypot(d.gx, d.gy), "gray", "gradient magnitude hypot(gx, gy)"),
    ]
    cols = 4
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.2 * rows), squeeze=False)
    for ax, (im, cmap, title) in zip(axes.flat, panels):
        if title.startswith(("a ", "b ", "gx", "gy")):          # signed: mid-grey = 0
            m = np.abs(im).max() or 1
            h = ax.imshow(im, cmap=cmap, vmin=-m, vmax=m)
        else:
            h = ax.imshow(im, cmap=cmap)
        if cmap is not None and im.dtype != bool:              # value scale
            fig.colorbar(h, ax=ax, fraction=0.046, pad=0.02)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    fig.suptitle(Path(path).name, fontsize=12)
    fig.tight_layout()
    out = Path(out or f"results/preprocess_{Path(path).stem}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


def edges_figure(paths, out=""):
    """Canny edges of several images side by side -> results/preprocess_edges.png"""
    ds = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            sys.exit(f"cannot read {p}")
        ds.append(preprocess(img))
    w = 6.0                                                    # inches per image
    h = max(d.edges.shape[0] / d.edges.shape[1] for d in ds) * w
    fig, axes = plt.subplots(1, len(ds), figsize=(w * len(ds), h + 0.6), squeeze=False)
    for ax, p, d in zip(axes[0], paths, ds):
        ax.imshow(d.edges, cmap="gray")
        ax.set_title(Path(p).name, fontsize=14)
        ax.axis("off")
    fig.tight_layout()
    out = Path(out or ("results/preprocess_edges.png" if len(paths) > 1
                       else f"results/preprocess_{Path(paths[0]).stem}_edges.png"))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*", default=["dataset/Dataset_25/Easy/images/000016.png"])
    ap.add_argument("--out", default="", help="output file (one image, or --edges-only)")
    ap.add_argument("--edges-only", action="store_true",
                    help="only the Canny edges; several images go side by side in ONE figure")
    a = ap.parse_args()
    if a.edges_only:
        edges_figure(a.images, a.out)
    else:
        for p in a.images:                                     # one full figure per image
            full_figure(p, a.out if len(a.images) == 1 else "")


if __name__ == "__main__":
    main()