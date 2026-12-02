"""
Quickly label ground-truth AO masks (e.g. for a NEW AO, before training a
colour prior or plotting ROC curves).

    python tools/label_masks.py --images <dir> --masks <out_dir> [--n 10]
        [--colour-prior p.npz] [--redo]

Each image starts with segment()'s mask. Fix it with brush strokes and
GrabCut, then save. Masks are written as PNG (255 = AO) under --masks with the
same relative path as the image.

Mouse:  left drag  = paint AO (foreground)
        right drag = paint background
Keys:   g      run GrabCut with your strokes (repeat as needed)
        f      fit an ellipse to the current mask (smooth outline)
        e      reset to segment()'s automatic mask
        + / -  brush size
        r      clear strokes (keep mask)
        space / enter / s   save and next
        n      skip (don't save)
        b      back to previous image
        q / esc            quit
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import image_segmentation.main as seg  # noqa: E402

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MAX_W = 1400


def refine_with_strokes(img, mask, fg_strokes, bg_strokes, iters=4, band_frac=0.05):
    """GrabCut initialised from `mask` (probable) + user strokes (definite).

    Pixels far from the current boundary (> band_frac * image size) are fixed
    as definite FG/BG so the edit stays local, except around strokes, where a
    wider zone (3x) is opened up so a misplaced edge can move to the stroke."""
    m = (mask > 0).astype(np.uint8)
    band = max(5, int(band_frac * max(m.shape)))
    k = np.ones((2 * band + 1, 2 * band + 1), np.uint8)
    k3 = np.ones((6 * band + 1, 6 * band + 1), np.uint8)
    gc = np.where(m > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    gc[cv2.erode(m, k) > 0] = cv2.GC_FGD
    gc[cv2.dilate(m, k) == 0] = cv2.GC_BGD
    # strokes win; also let GrabCut reconsider the area around them
    near = cv2.dilate(((fg_strokes > 0) | (bg_strokes > 0)).astype(np.uint8), k3) > 0
    gc[near & (gc == cv2.GC_FGD)] = cv2.GC_PR_FGD
    gc[near & (gc == cv2.GC_BGD)] = cv2.GC_PR_BGD
    gc[fg_strokes > 0] = cv2.GC_FGD
    gc[bg_strokes > 0] = cv2.GC_BGD
    if not ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).any():
        return m * 255
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(img, gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    out = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    # keep the component(s) touching FG strokes, else the largest
    n, lab, stats, _ = cv2.connectedComponentsWithStats(out)
    if n > 1:
        keep = set(np.unique(lab[(fg_strokes > 0) & (lab > 0)]))
        if not keep:
            keep = {1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))}
        out = np.isin(lab, list(keep)).astype(np.uint8)
    cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(out)
    cv2.drawContours(filled, cnts, -1, 1, -1)  # fill holes
    return filled * 255


def fit_ellipse(mask):
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return mask
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 5:
        return mask
    out = np.zeros(mask.shape, np.uint8)
    cv2.ellipse(out, cv2.fitEllipse(c), 255, -1)
    return out


class Labeller:
    def __init__(self, img, auto_mask):
        self.img, self.auto = img, auto_mask
        self.mask = auto_mask.copy()
        self.fg = np.zeros(img.shape[:2], np.uint8)
        self.bg = np.zeros(img.shape[:2], np.uint8)
        self.s = min(1.0, MAX_W / img.shape[1])
        self.brush = max(3, int(0.01 * max(img.shape[:2])))
        self.drawing = None

    def on_mouse(self, ev, x, y, flags, _):
        x, y = int(x / self.s), int(y / self.s)
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.drawing = "fg"
        elif ev == cv2.EVENT_RBUTTONDOWN:
            self.drawing = "bg"
        elif ev in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            self.drawing = None
        if self.drawing and ev in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONDOWN,
                                   cv2.EVENT_RBUTTONDOWN):
            tgt, other = (self.fg, self.bg) if self.drawing == "fg" else (self.bg, self.fg)
            cv2.circle(tgt, (x, y), self.brush, 255, -1)
            cv2.circle(other, (x, y), self.brush, 0, -1)

    def render(self, title):
        vis = self.img.copy()
        m = self.mask > 0
        vis[m] = (0.6 * vis[m] + (0, 90, 0)).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cnts, -1, (0, 255, 0), 2)
        vis[self.fg > 0] = (255, 200, 0)
        vis[self.bg > 0] = (0, 0, 255)
        vis = cv2.resize(vis, None, fx=self.s, fy=self.s) if self.s < 1 else vis
        txt = f"{title} | brush {self.brush} | L=AO R=bg g=grabcut f=ellipse e=reset space=save n=skip b=back q=quit"
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(vis, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return vis


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Label AO masks")
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True, help="output folder")
    ap.add_argument("--n", type=int, default=0, help="random subset of n images")
    ap.add_argument("--colour-prior", help="learned prior for the automatic masks")
    ap.add_argument("--redo", action="store_true", help="also show already-labelled images")
    a = ap.parse_args()
    if a.colour_prior:
        seg.set_colour_prior(a.colour_prior)

    root = Path(a.images)
    paths = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTS)
    if a.n and a.n < len(paths):
        rng = np.random.default_rng(0)
        paths = [paths[i] for i in sorted(rng.choice(len(paths), a.n, replace=False))]

    def out_path(p):
        rel = p.relative_to(root) if root.is_dir() else Path(p.name)
        return Path(a.masks) / rel.with_suffix(".png")

    if not a.redo:
        paths = [p for p in paths if not out_path(p).exists()]
    print(f"{len(paths)} images to label")
    win = "label_masks"
    cv2.namedWindow(win)
    i, saved = 0, 0
    while 0 <= i < len(paths):
        p = paths[i]
        img = cv2.imread(str(p))
        existing = out_path(p)
        auto = (cv2.imread(str(existing), cv2.IMREAD_GRAYSCALE) if existing.exists()
                else seg.segment(img))
        L = Labeller(img, auto)
        cv2.setMouseCallback(win, L.on_mouse)
        step = 1
        while True:
            cv2.imshow(win, L.render(f"[{i + 1}/{len(paths)}] {p.name}"))
            k = cv2.waitKey(20) & 0xFF
            if k in (ord("q"), 27):
                cv2.destroyAllWindows()
                print(f"saved {saved} masks")
                return
            if k == ord("g"):
                L.mask = refine_with_strokes(img, L.mask, L.fg, L.bg)
            elif k == ord("f"):
                L.mask = fit_ellipse(L.mask)
            elif k == ord("e"):
                L.mask = seg.segment(img)
                L.fg[:] = 0
                L.bg[:] = 0
            elif k == ord("r"):
                L.fg[:] = 0
                L.bg[:] = 0
            elif k in (ord("+"), ord("=")):
                L.brush += 2
            elif k == ord("-"):
                L.brush = max(1, L.brush - 2)
            elif k in (ord(" "), 13, ord("s")):
                existing.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(existing), L.mask)
                saved += 1
                print("saved", existing)
                break
            elif k == ord("n"):
                break
            elif k == ord("b"):
                step = -1
                break
        i = max(0, i + step) if step < 0 else i + step
    cv2.destroyAllWindows()
    print(f"done, saved {saved} masks")


if __name__ == "__main__":
    main()
