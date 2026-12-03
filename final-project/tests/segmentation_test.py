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


def test_threaded_matches_serial():
    img, _ = make_globe(occlude=True)
    assert np.array_equal(segment(img, threaded=True), segment(img, threaded=False))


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
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _sample(items: list, n: int, seed):
    """n random items (all if n <= 0), order kept. seed=None -> random seed,
    printed so the same sample can be repeated with --seed."""
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % 2**31)
    if n and n < len(items):
        idx = sorted(np.random.default_rng(seed).choice(len(items), n, replace=False))
        items = [items[i] for i in idx]
        print(f"random sample of {n} (seed {seed})")
    return items


def evaluate(images_dir: str, masks_dir: str, show: bool = False,
             n: int = 0, seed=None, out: str = "", save_every: int = 0) -> None:
    """IoU for every image with a same-named mask (relative path, any
    extension, recursive). n > 0: random subset of n pairs."""
    masks = {p.relative_to(masks_dir).with_suffix(""): p
             for p in Path(masks_dir).rglob("*") if p.suffix.lower() in EXTS}
    pairs = []
    for img_path in sorted(Path(images_dir).rglob("*")):
        if img_path.suffix.lower() in EXTS:
            key = img_path.relative_to(images_dir).with_suffix("")
            if key in masks:
                pairs.append((key, img_path, masks[key]))
    pairs = _sample(pairs, n, seed)
    scores = []
    for key, img_path, mask_path in pairs:
        img = cv2.imread(str(img_path))
        gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        pred = segment(img)
        s = iou(pred, gt)
        scores.append(s)
        print(f"{str(key):40s} IoU {s:.3f}")
        if out and save_every and (len(scores) - 1) % save_every == 0:
            save_panel(out, str(key).replace("/", "_"), img, pred, gt, s)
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


DEFAULT_DATASET = "dataset/Dataset_25"


def save_panel(out_dir, name, img, pred, gt, score):
    """original | overlay (green = prediction, red = GT outline) | predicted mask,
    saved as <out_dir>/<name>_iou<score>.png"""
    ov = img.copy()
    ov[pred > 0] = (0.5 * ov[pred > 0] + (0, 127, 0)).astype(np.uint8)
    cnts, _ = cv2.findContours((gt > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov, cnts, -1, (0, 0, 255), max(2, img.shape[1] // 400))
    cv2.putText(ov, f"IoU {score:.3f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (255, 255, 255), 2, cv2.LINE_AA)
    side = np.hstack([img, ov, cv2.cvtColor(pred, cv2.COLOR_GRAY2BGR)])
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(Path(out_dir) / f"{name}_iou{score:.3f}.png"), side)


def evaluate_dataset(root: str = DEFAULT_DATASET, n: int = 0, seed=None,
                     groups=None, show: bool = False, out: str = "",
                     save_every: int = 0) -> dict:
    """IoU on <root>/<Easy|Medium|Hard>/{images,masks}: n random pairs PER
    difficulty (0 = all), reported per difficulty and overall."""
    from image_segmentation.dataset import find_pairs, group_of
    pairs = find_pairs(root)
    if not pairs:
        print(f"No image/mask pairs under {root} (expected <difficulty>/images + /masks)")
        return {}
    by_group = {}
    for img_p, mask_p in pairs:
        by_group.setdefault(group_of(img_p, root), []).append((img_p, mask_p))
    order = [g for g in ("Easy", "Medium", "Hard") if g in by_group]
    order += sorted(g for g in by_group if g not in order)
    if groups:
        order = [g for g in order if g in groups]
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % 2**31)
    print(f"seed {seed}" + (f", {n} per difficulty" if n else ", all images"))

    results = {}
    for gi, g in enumerate(order):
        items = by_group[g]
        if n and n < len(items):
            rng = np.random.default_rng([seed, gi])  # independent stream per group
            items = [items[i] for i in sorted(rng.choice(len(items), n, replace=False))]
        print(f"\n== {g} ({len(items)} of {len(by_group[g])}) ==")
        scores = []
        for img_p, mask_p in items:
            img = cv2.imread(str(img_p))
            gt = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
            pred = segment(img)
            scores.append(iou(pred, gt))
            if out and save_every and (len(scores) - 1) % save_every == 0:
                save_panel(Path(out) / g, img_p.stem, img, pred, gt, scores[-1])
            print(f"  {img_p.name:30s} IoU {scores[-1]:.3f}")
            if show:
                ov = img.copy()
                ov[pred > 0] = (0.5 * ov[pred > 0] + (0, 127, 0)).astype(np.uint8)
                cnts, _ = cv2.findContours((gt > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(ov, cnts, -1, (0, 0, 255), 2)
                cv2.imshow("pred (green) vs GT (red) - any key, q to quit", ov)
                if cv2.waitKey(0) & 0xFF == ord("q"):
                    show = False
                    cv2.destroyAllWindows()
        results[g] = scores

    print(f"\n{'':8s} {'n':>4s} {'mean':>6s} {'median':>6s} {'min':>6s} {'<0.8':>5s}")
    allv = []
    for g, v in results.items():
        allv += v
        print(f"{g:8s} {len(v):4d} {np.mean(v):6.3f} {np.median(v):6.3f} {np.min(v):6.3f} "
              f"{sum(x < 0.8 for x in v):5d}")
    if len(results) > 1:
        print(f"{'ALL':8s} {len(allv):4d} {np.mean(allv):6.3f} {np.median(allv):6.3f} "
              f"{np.min(allv):6.3f} {sum(x < 0.8 for x in allv):5d}")
    print(f"(repeat with --seed {seed})")
    if show:
        cv2.destroyAllWindows()
    return results


def inspect(images: str, n: int = 0, out: str = "", show: bool = True,
            seed=None) -> None:
    """Visual check with no ground truth. `images` = a file or a folder
    (searched recursively, 'masks' folders skipped). n > 0: random subset."""
    import time
    from image_segmentation.dataset import list_images
    paths = _sample(list_images(images), n, seed)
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
    ap.add_argument("--dataset", nargs="?", const=DEFAULT_DATASET,
                    help=f"evaluate on <dataset>/<Easy|Medium|Hard>/(images,masks) "
                         f"(default path: {DEFAULT_DATASET}); --n = per difficulty")
    ap.add_argument("--groups", help="e.g. Easy,Hard (with --dataset)")
    ap.add_argument("--images", help="file or folder")
    ap.add_argument("--masks", help="GT folder; omit for visual-only mode")
    ap.add_argument("--n", type=int, default=0, help="random sample of n images (0 = all)")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed for the random sample (default: random, printed)")
    ap.add_argument("--save-every", type=int, default=0,
                    help="save every n-th result panel (0 = don't save)")
    ap.add_argument("--out", default="",
                    help="folder for saved panels (default: results/<date_time>)")
    ap.add_argument("--show", action="store_true", help="display windows")
    a = ap.parse_args()
    if a.save_every and not a.out:
        from datetime import datetime
        a.out = f"results/{datetime.now():%Y-%m-%d_%H-%M-%S}"
    if a.save_every:
        print(f"saving every {a.save_every} result(s) to {a.out}")
    elif a.masks or a.dataset:
        a.out = ""      # scoring modes: saving is controlled by --save-every alone
    if a.dataset:
        evaluate_dataset(a.dataset, a.n, a.seed,
                         a.groups.split(",") if a.groups else None, a.show,
                         a.out, a.save_every)
    elif not a.images:
        ap.error("give --dataset or --images")
    elif a.masks:
        evaluate(a.images, a.masks, a.show, a.n, a.seed, a.out, a.save_every)
    else:
        inspect(a.images, a.n, a.out, a.show or not a.out, a.seed)