"""
Robustness to a NEW AO appearance: recolouring, learned colour priors,
motion priors.

Run from the project root:
    python -m pytest tests/recolour_test.py -v          # unit tests (synthetic)

    # evaluate on real images: IoU per recoloured variant
    python tests/recolour_test.py --images dataset/Dataset_25 --masks <gt> --n 20
    python tests/recolour_test.py --images dataset/Dataset_25 --n 10 --show
        (no --masks: the reference is segment() on the ORIGINAL image)
    options: --variants sun,greyscale   --no-blue-prior   --colour-prior p.npz
             --train-prior 5  (train a prior on 5 recoloured images per variant,
                               test on the rest: the 'new AO' workflow)
             --out vis/  (save comparison panels)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root
sys.path.insert(0, str(Path(__file__).resolve().parent))      # tests/
import image_segmentation.main as seg  # noqa: E402
from image_segmentation.augment import VARIANTS  # noqa: E402
from image_segmentation.colour_model import GMM, ColourPrior  # noqa: E402
from image_segmentation.motion import MotionPrior, motion_prior  # noqa: E402
from image_segmentation.train_prior import train  # noqa: E402
from segmentation_test import iou, make_globe  # noqa: E402


@pytest.fixture
def no_blue_prior(monkeypatch):
    """Segment without any Earth-specific colour knowledge."""
    monkeypatch.setattr(seg, "USE_BLUE_PRIOR", False)
    monkeypatch.setattr(seg, "COLOUR_PRIOR", None)


# ---------------------------------------------------------------- augmentations
@pytest.mark.parametrize("name", list(VARIANTS))
def test_variant_only_changes_ao(name):
    img, gt = make_globe()
    out = VARIANTS[name](img, gt)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.array_equal(out[gt == 0], img[gt == 0])


def test_hue_shift_moves_hue():
    img, gt = make_globe()
    out = VARIANTS["hue_180"](img, gt)
    h0 = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 0][gt > 0].astype(int)
    h1 = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)[..., 0][gt > 0].astype(int)
    d = np.abs(h1 - h0) % 180
    assert np.median(np.minimum(d, 180 - d)) > 60


# ---------------------------------------------------------------- colour model
def test_gmm_recovers_clusters():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal([0, 0, 0], 2, (500, 3)), rng.normal([40, 10, -20], 2, (500, 3))])
    g = GMM(2, reg=0.1).fit(X)
    mu = g.mu[np.argsort(g.mu[:, 0])]
    assert np.allclose(mu[0], [0, 0, 0], atol=1) and np.allclose(mu[1], [40, 10, -20], atol=1)
    assert g.score_samples(np.array([[0, 0, 0.0]]))[0] > g.score_samples(np.array([[20, 5, -10.0]]))[0]


def test_colour_prior_save_load(tmp_path):
    imgs, masks = zip(*[make_globe(seed=s) for s in range(2)])
    p = train(list(imgs), list(masks))
    p.save(str(tmp_path / "p.npz"))
    q = ColourPrior.load(str(tmp_path / "p.npz"))
    X = np.random.default_rng(0).normal(100, 30, (50, 3))
    assert np.allclose(p.fg.score_samples(X), q.fg.score_samples(X))


# ---------------------------------------------------------------- unsupervised
@pytest.mark.parametrize("name", ["original", "sun", "red_planet", "hue_180"])
def test_unsupervised_new_appearance(no_blue_prior, name):
    """No colour knowledge at all: shape + distinctness + per-image GMM."""
    img, gt = make_globe(centre=(450, 340), r=170, seed=3)
    out = VARIANTS[name](img, gt)
    assert iou(seg.segment(out), gt) > 0.85


def test_learned_prior_new_ao(no_blue_prior):
    """'New AO' workflow: label a few images, train a prior, segment others."""
    train_set = [make_globe(centre=c, r=r, seed=s) for c, r, s in
                 [((500, 380), 200, 0), ((300, 300), 150, 1), ((600, 350), 120, 2)]]
    imgs = [VARIANTS["greyscale"](i, m) for i, m in train_set]
    prior = train(imgs, [m for _, m in train_set])
    img, gt = make_globe(centre=(420, 330), r=160, seed=7)
    assert iou(seg.segment(VARIANTS["greyscale"](img, gt), colour_prior=prior), gt) > 0.85


# ---------------------------------------------------------------- motion prior
def _grey_on_grey_video(n=120, step=3, seed=0):
    """Grey rotating, slightly swinging globe on a grey textured background:
    colour alone cannot separate it."""
    rng = np.random.default_rng(seed)
    H, W, r = 360, 640, 95
    bg = cv2.resize(rng.integers(90, 170, (36, 64)).astype(np.uint8), (W, H),
                    interpolation=cv2.INTER_NEAREST)
    bg = cv2.cvtColor(cv2.GaussianBlur(bg, (0, 0), 2), cv2.COLOR_GRAY2BGR)
    tex = cv2.GaussianBlur(cv2.resize(rng.integers(90, 170, (40, 80)).astype(np.uint8),
                                      (800, 400)), (0, 0), 3)
    yy, xx = np.mgrid[:H, :W]
    out = []
    for i in range(0, n, step):
        cx, cy = 330 + int(8 * np.sin(i / 10)), 170
        m = (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
        u = ((np.arcsin(np.clip((xx - cx) / r, -1, 1)) / np.pi + 0.5) * 400 + i * 6) % 800
        v = np.clip(yy - cy + r, 0, 399)
        f = bg.copy()
        f[m] = np.repeat(tex[v.astype(int), u.astype(int)][..., None], 3, -1)[m]
        out.append((f, m))
    return out


def test_motion_prior_highlights_ao():
    frames = _grey_on_grey_video()
    p = motion_prior([f for f, _ in frames])
    m = frames[0][1]
    assert p[m].mean() > 0.6 and p[~m].mean() < 0.1


def test_motion_prior_rescues_grey_on_grey(no_blue_prior):
    frames = _grey_on_grey_video()
    p = motion_prior([f for f, _ in frames])
    f, gt = frames[len(frames) // 2]
    assert iou(seg.segment(f, prior=p), gt) > 0.85


def test_motion_prior_streaming():
    mp = MotionPrior(window=20, every=1, recompute=5)
    outs = [mp.update(f) for f, _ in _grey_on_grey_video(n=60, step=3)]
    assert outs[0] is None and outs[-1] is not None
    assert outs[-1].shape == (360, 640)


def test_static_scene_gives_no_motion():
    f, _ = _grey_on_grey_video(n=3, step=3)[0]
    noise = np.random.default_rng(0)
    frames = [cv2.add(f, noise.integers(0, 3, f.shape, dtype=np.uint8)) for _ in range(10)]
    assert motion_prior(frames).mean() < 0.15


# ================================================================ evaluation CLI
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _outline(img, m, colour, t=2):
    cnts, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, colour, t)


def evaluate(images, masks=None, n=0, variants=None, train_n=0,
             out="", show=False, seed=0):
    """IoU per recoloured variant. Reference = GT masks if given, else
    segment() on the original image (pseudo-GT)."""
    root = Path(images)
    paths = [root] if root.is_file() else sorted(p for p in root.rglob("*")
                                                 if p.suffix.lower() in EXTS)
    if n and n < len(paths):
        rng = np.random.default_rng(seed)
        paths = [paths[i] for i in sorted(rng.choice(len(paths), n, replace=False))]
    gt_by = {}
    if masks:
        gt_by = {p.relative_to(masks).with_suffix(""): p
                 for p in Path(masks).rglob("*") if p.suffix.lower() in EXTS}
    variants = variants or list(VARIANTS)
    data = []
    for p in paths:
        img = cv2.imread(str(p))
        key = p.relative_to(root).with_suffix("") if root.is_dir() else None
        if masks and key in gt_by:
            gt = cv2.imread(str(gt_by[key]), cv2.IMREAD_GRAYSCALE) > 127
        elif masks:
            continue
        else:
            gt = seg.segment(img) > 0
        data.append((p, img, gt))
    if not data:
        print("no images (or no matching masks)")
        return
    print(f"{len(data)} images, reference = {'GT masks' if masks else 'segment() on original'}")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)

    k9 = np.ones((9, 9), np.uint8)
    results = {}
    panels = {p: [] for p, _, _ in data}
    for v in variants:
        aug = [VARIANTS[v](img, cv2.dilate(gt.astype(np.uint8), k9)) for _, img, gt in data]
        prior, test = None, range(len(data))
        if train_n:
            prior = train(aug[:train_n], [gt.astype(np.uint8) * 255 for _, _, gt in data[:train_n]])
            test = range(train_n, len(data))
        scores = []
        for i in test:
            pred = seg.segment(aug[i], colour_prior=prior) > 0
            scores.append(iou(pred, data[i][2]))
            vis = aug[i].copy()
            _outline(vis, data[i][2], (0, 0, 255))
            _outline(vis, pred, (0, 255, 0))
            cv2.putText(vis, f"{v}  IoU {scores[-1]:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            panels[data[i][0]].append(vis)
        results[v] = scores
        print(f"  {v:12s} mean IoU {np.mean(scores):.3f}  min {np.min(scores):.3f}  "
              f"< 0.8: {sum(s < 0.8 for s in scores)}/{len(scores)}", flush=True)

    for p, tiles in panels.items():
        if not tiles:
            continue
        h = 240
        row = np.hstack([cv2.resize(t, (int(t.shape[1] * h / t.shape[0]), h)) for t in tiles])
        if out:
            cv2.imwrite(str(Path(out) / f"{p.parent.name}_{p.stem}.png"), row)
        if show:
            cv2.imshow("variants: green = prediction, red = reference (any key, q = quit)", row)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
    if show:
        cv2.destroyAllWindows()
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Segmentation robustness to AO appearance")
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", help="GT masks (same relative paths); else pseudo-GT")
    ap.add_argument("--n", type=int, default=0, help="random sample size")
    ap.add_argument("--variants", help=f"comma list from {','.join(VARIANTS)}")
    ap.add_argument("--no-blue-prior", action="store_true", help="no Earth colour knowledge")
    ap.add_argument("--colour-prior", help="learned prior .npz to use for all variants")
    ap.add_argument("--train-prior", type=int, default=0,
                    help="train a prior on the first N images of each variant, test on the rest")
    ap.add_argument("--out", default="")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    if a.no_blue_prior:
        seg.USE_BLUE_PRIOR = False
    if a.colour_prior:
        seg.set_colour_prior(a.colour_prior)
    evaluate(a.images, a.masks, a.n, a.variants.split(",") if a.variants else None,
             a.train_prior, a.out, a.show)
