"""
Tests for image_segmentation.main.segment

Run from the project root:
    python -m pytest tests/                      # unit tests on synthetic images
    python tests/segmentation_test.py --images <dir> --masks <dir> [--show]
                                                 # IoU on a real test set
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root
from image_segmentation.main import segment  # noqa: E402


# ---------------------------------------------------------------- helpers
def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred > 0, gt > 0
    union = (p | g).sum()
    return float((p & g).sum() / union) if union else 1.0


def make_globe(h=720, w=960, centre=(500, 380), r=200, occlude=False, seed=0):
    """Synthetic 'globe': blue disc with green continents on a noisy grey bg."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (140, 135, 130), np.uint8)
    img = cv2.add(img, rng.integers(0, 40, img.shape, dtype=np.uint8))
    cv2.circle(img, centre, r, (180, 90, 20), -1)
    cx, cy = centre
    for fx, fy, fr in [(-0.25, -0.4, 1 / 3), (0.3, 0.35, 1 / 4), (-0.4, 0.45, 1 / 5)]:
        cv2.circle(img, (cx + int(fx * r), cy + int(fy * r)), int(fr * r),
                   (40, 140, 60), -1)  # 'continents', kept inside the disc
    gt = np.zeros((h, w), np.uint8)
    cv2.circle(gt, centre, r, 255, -1)
    if occlude:
        x0 = cx + r // 2
        cv2.rectangle(img, (x0, 0), (x0 + 150, h), (90, 90, 90), -1)
        gt[:, x0:x0 + 151] = 0
    return img, gt


# ---------------------------------------------------------------- unit tests
def test_output_format():
    img, _ = make_globe()
    m = segment(img)
    assert isinstance(m, np.ndarray)
    assert m.shape == img.shape[:2]
    assert m.dtype == np.uint8
    assert set(np.unique(m)) <= {0, 255}


def test_greyscale_input():
    img, _ = make_globe()
    m = segment(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    assert m.shape == img.shape[:2]


def test_blank_image_returns_empty():
    assert segment(np.zeros((240, 320, 3), np.uint8)).max() == 0


def test_synthetic_globe():
    img, gt = make_globe()
    assert iou(segment(img), gt) > 0.85


def test_synthetic_globe_other_position():
    img, gt = make_globe(centre=(300, 300), r=150, seed=1)
    assert iou(segment(img), gt) > 0.85


def test_synthetic_globe_occluded():
    img, gt = make_globe(occlude=True)
    assert iou(segment(img), gt) > 0.7


def test_small_image():
    img, gt = make_globe(h=240, w=320, centre=(160, 120), r=70)
    assert iou(segment(img), gt) > 0.8


def test_deterministic():
    img, _ = make_globe()
    assert np.array_equal(segment(img), segment(img))


# ---------------------------------------------------------------- dataset eval
def evaluate(images_dir: str, masks_dir: str, show: bool = False) -> None:
    """IoU for every image with a same-named mask (any extension, recursive)."""
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    masks = {p.relative_to(masks_dir).with_suffix(""): p
             for p in Path(masks_dir).rglob("*") if p.suffix.lower() in exts}
    scores = []
    for img_path in sorted(Path(images_dir).rglob("*")):
        if img_path.suffix.lower() not in exts:
            continue
        key = img_path.relative_to(images_dir).with_suffix("")
        if key not in masks:
            continue
        img = cv2.imread(str(img_path))
        gt = cv2.imread(str(masks[key]), cv2.IMREAD_GRAYSCALE)
        pred = segment(img)
        s = iou(pred, gt)
        scores.append(s)
        print(f"{str(key):40s} IoU {s:.3f}")
        if show:
            overlay = img.copy()
            overlay[pred > 0] = (0.5 * overlay[pred > 0] + (0, 127, 0)).astype(np.uint8)
            cnts, _ = cv2.findContours((gt > 0).astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, cnts, -1, (0, 0, 255), 2)  # red = GT
            cv2.imshow("pred (green) vs GT (red) - any key, q to quit", overlay)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
    if show:
        cv2.destroyAllWindows()
    if scores:
        print(f"\n{len(scores)} images | mean IoU {np.mean(scores):.3f} "
              f"| median {np.median(scores):.3f} | min {np.min(scores):.3f}")
    else:
        print("No matching image/mask pairs found.")


def inspect(images: str, n: int = 0, out: str = "", show: bool = True,
            seed: int = 0) -> None:
    """Visual check with no ground truth. `images` = a file or a folder
    (searched recursively). n > 0 picks n random images."""
    import time
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    p = Path(images)
    paths = [p] if p.is_file() else sorted(q for q in p.rglob("*")
                                           if q.suffix.lower() in exts)
    if n and n < len(paths):
        rng = np.random.default_rng(seed)
        paths = [paths[i] for i in sorted(rng.choice(len(paths), n, replace=False))]
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)

    for path in paths:
        img = cv2.imread(str(path))
        t = time.perf_counter()
        pred = segment(img)
        dt = time.perf_counter() - t
        area = (pred > 0).mean() * 100
        print(f"{str(path):60s} {dt:.2f}s  mask {area:5.1f}% of image")

        overlay = img.copy()
        overlay[pred > 0] = (0.5 * overlay[pred > 0] + (0, 127, 0)).astype(np.uint8)
        cnts, _ = cv2.findContours((pred > 0).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cnts, -1, (0, 255, 0), 2)
        side = np.hstack([img, overlay, cv2.cvtColor(pred, cv2.COLOR_GRAY2BGR)])
        if out:
            cv2.imwrite(str(Path(out) / f"{path.parent.name}_{path.stem}.png"), side)
        if show:
            s = min(1.0, 1800 / side.shape[1])
            cv2.imshow("original | overlay | mask  (any key = next, q = quit)",
                       cv2.resize(side, None, fx=s, fy=s))
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
    if show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="file or folder")
    ap.add_argument("--masks", help="GT folder; omit for visual-only mode")
    ap.add_argument("--n", type=int, default=0, help="random sample size (visual mode)")
    ap.add_argument("--out", default="", help="save side-by-sides here (visual mode)")
    ap.add_argument("--show", action="store_true", help="display windows")
    a = ap.parse_args()
    if a.masks:
        evaluate(a.images, a.masks, a.show)
    else:
        inspect(a.images, a.n, a.out, a.show or not a.out)