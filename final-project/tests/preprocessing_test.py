"""Show every output of the preprocessing step for one image.

    python tests/preprocess_view.py                                   # Easy/000016.png
    python tests/preprocess_view.py dataset/Dataset_25/Hard/images/000041.png
    python tests/preprocess_view.py --out my_name.png

Saves the figure (default results/preprocess_<image name>.png).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", default="dataset/Dataset_25/Easy/images/000016.png")
    ap.add_argument("--out", default="", help="default results/preprocess_<image name>.png")
    a = ap.parse_args()

    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f"cannot read {a.image}")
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
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.2 * rows))
    for ax, (im, cmap, title) in zip(axes.flat, panels):
        if title.startswith(("a ", "b ", "gx", "gy")):          # signed: mid-grey = 0
            m = np.abs(im).max() or 1
            h = ax.imshow(im, cmap=cmap, vmin=-m, vmax=m)
        else:
            h = ax.imshow(im, cmap=cmap)
        if cmap is not None and im.dtype != bool:              # value scale for single-channel maps
            fig.colorbar(h, ax=ax, fraction=0.046, pad=0.02)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    fig.suptitle(Path(a.image).name, fontsize=12)
    fig.tight_layout()
    out = Path(a.out or f"results/preprocess_{Path(a.image).stem}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    main()