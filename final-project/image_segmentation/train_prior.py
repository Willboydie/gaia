"""
Train a colour prior (foreground / background GMMs) for the current AO.

    python -m image_segmentation.train_prior --images <dir> --masks <dir> --out ao_prior.npz
    python -m image_segmentation.train_prior --images <dir> --pseudo --out ao_prior.npz

Masks are matched to images by relative path (any extension). With --pseudo
(no labels), masks come from segment() itself - fine for the Earth, where the
built-in blue prior is already good; for a NEW AO, label a few images first
(tools/label_masks.py).

Then use it:
    from image_segmentation.main import set_colour_prior
    set_colour_prior("ao_prior.npz")
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from image_segmentation.colour_model import ColourPrior, lab_features  # noqa: E402
from image_segmentation.main import preprocess, segment  # noqa: E402

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
FG_ERODE, BG_GAP = 0.03, 0.06   # ignore pixels near the boundary (frac of min side)


def samples_from(img: np.ndarray, mask: np.ndarray):
    """(features, fg, bg) for one image, at segment()'s working resolution.
    Pixels close to the AO boundary are skipped (labels least reliable)."""
    small, s, valid, _, col = preprocess(img)
    m = cv2.resize((mask > 0).astype(np.uint8), small.shape[1::-1],
                   interpolation=cv2.INTER_NEAREST)
    k1 = max(3, int(FG_ERODE * min(m.shape)) | 1)
    k2 = max(3, int(BG_GAP * min(m.shape)) | 1)
    fg = cv2.erode(m, np.ones((k1, k1), np.uint8)) > 0
    bg = cv2.dilate(m, np.ones((k2, k2), np.uint8)) == 0
    return lab_features(col), fg & valid, bg & valid


def train(images, masks=None, pseudo=False, **kw) -> ColourPrior:
    """images: list of paths or arrays; masks: same length (paths/arrays) or
    None with pseudo=True."""
    def gen():
        for i, im in enumerate(images):
            img = cv2.imread(str(im)) if not isinstance(im, np.ndarray) else im
            if masks is not None:
                m = masks[i]
                m = cv2.imread(str(m), cv2.IMREAD_GRAYSCALE) if not isinstance(m, np.ndarray) else m
            elif pseudo:
                m = segment(img)
            else:
                raise ValueError("need masks or pseudo=True")
            yield samples_from(img, m)
    return ColourPrior.train(gen(), **kw)


def _pairs(images_dir, masks_dir):
    masks = {p.relative_to(masks_dir).with_suffix(""): p
             for p in Path(masks_dir).rglob("*") if p.suffix.lower() in EXTS}
    out = []
    for p in sorted(Path(images_dir).rglob("*")):
        if p.suffix.lower() in EXTS:
            k = p.relative_to(images_dir).with_suffix("")
            if k in masks:
                out.append((p, masks[k]))
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Train an AO colour prior")
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", help="GT mask folder (same relative paths)")
    ap.add_argument("--pseudo", action="store_true", help="no labels: use segment() masks")
    ap.add_argument("--n", type=int, default=0, help="use at most n images (random)")
    ap.add_argument("--out", default="ao_prior.npz")
    a = ap.parse_args()

    if a.masks:
        pairs = _pairs(a.images, a.masks)
        imgs, msks = [p for p, _ in pairs], [m for _, m in pairs]
    else:
        imgs = sorted(p for p in Path(a.images).rglob("*") if p.suffix.lower() in EXTS)
        msks = None
    if a.n and a.n < len(imgs):
        idx = sorted(np.random.default_rng(0).choice(len(imgs), a.n, replace=False))
        imgs = [imgs[i] for i in idx]
        msks = [msks[i] for i in idx] if msks else None
    print(f"training on {len(imgs)} images ({'GT masks' if msks else 'pseudo masks'})")
    prior = train(imgs, msks, pseudo=msks is None)
    prior.save(a.out)
    print("saved", a.out)
