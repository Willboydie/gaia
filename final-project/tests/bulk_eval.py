"""Bulk evaluation of segmentation methods on the labelled dataset, with ROC curves.

    python tests/bulk_eval.py                                   # combined, all images
    python tests/bulk_eval.py --methods all                     # every method
    python tests/bulk_eval.py --methods combined ransac colour  # compare some
    python tests/bulk_eval.py --n 30 --groups Hard --threshold 0.9
    python tests/bulk_eval.py --list                            # methods + ROC parameters

Writes to --out (default results/bulk_<date-time>/):
    summary.txt                      table per method (+ per difficulty) and ROC summary
    results.csv                      one row per method x image (default parameters)
    roc.csv                          pixel counts / TPR / FPR / J per method x ROC value
    roc_curves.png                   ROC of every method (full + zoomed)
    iou_by_difficulty.png            IoU box plots
    iou_cumulative.png               % of images with IoU >= x
    speed_vs_accuracy.png            ms per image vs IoU
    <method>/best/                   the --n-best highest-IoU results
    <method>/failures/               every result below --threshold
Panels: image | overlay (green = correct, red = missed, blue = false positive) | mask.

ROC: each method has ONE swept parameter (everything else fixed at its default),
the one that most directly trades false positives against false negatives:
    combined variants, ransac,  scale   final ellipse grown / shrunk about its centre
    geometric
    colour                      s_min   min saturation of an "Earth blue" pixel (hard rule)
    gmm                         t       threshold on the GMM's P(AO) map
    grabcut                     margin  size of the initial "probably AO" rectangle
TPR / FPR are pixel-level, summed over all images. Sweeps reuse the expensive work
of the default run where possible and are not included in the timings.
"""
import argparse
import csv
import heapq
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root
from image_segmentation.colour import ColourCues, GMMSegmenter  # noqa: E402
from image_segmentation.dataset import find_pairs, group_of  # noqa: E402
from image_segmentation.grabcut import GrabCutRefiner  # noqa: E402
from image_segmentation.main import PARAMS as LIB_PARAMS, CombinedSegmenter, get_param, set_param  # noqa: E402
from image_segmentation.preprocessing import preprocess  # noqa: E402
from image_segmentation.ransac import Ellipse, RansacSegmenter  # noqa: E402

DEFAULT_DATASET = "dataset/Dataset_25"
ORDER = ("Easy", "Medium", "Hard")
T0 = time.perf_counter()                 # for the total-time counter


def elapsed() -> str:
    return str(timedelta(seconds=int(time.perf_counter() - T0)))


@contextmanager
def setting(obj, name, value):
    """Temporarily set obj.name = value."""
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


# ---------------------------------------------------------------- combined-method parameters
# Used by --set here and by param_search.py.
# name: (stage, (get(seg), set(seg, v)), description); the registry lives in main.py
PARAMS = {k: (stage, (lambda seg, k=k: get_param(seg, k), lambda seg, v, k=k: set_param(seg, k, v)), desc)
          for k, (_, stage, desc) in LIB_PARAMS.items()}


def apply(seg, params: dict):
    """Set {name: value} (names from PARAMS) on a CombinedSegmenter."""
    for k, v in params.items():
        PARAMS[k][1][1](seg, v)
    return seg


OVERRIDES = {}                           # --set name=value, applied to every combined variant


# ---------------------------------------------------------------- methods
# Each method: run(data) -> uint8 0/255 mask at working resolution (timed), and
# sweep(data, v) -> mask with the ROC parameter set to v (reuses run()'s work).
SCALES = tuple(np.round(np.arange(0.5, 1.51, 0.1), 2))
THRESHOLDS = tuple(np.round(np.arange(0.0, 1.01, 0.1), 2))
MARGINS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45)


class Combined:
    param = "scale"

    def __init__(self, threaded=True, **kw):
        self.seg, self.threaded = apply(CombinedSegmenter(**kw), OVERRIDES), threaded
        self.default = self.seg.scale
        self.values = tuple(sorted(set(SCALES) | {round(float(self.default), 4)}))

    def run(self, data):
        m = self.seg.segment(data, threaded=self.threaded)
        self.ell = self.seg.last_ellipse
        return m

    def sweep(self, data, v):
        if self.ell is None:
            return np.zeros(data.L.shape, np.uint8)
        with setting(self.seg, "scale", v):
            return self.seg.finish(data, self.ell)


class Ransac:
    param, values = "scale", SCALES

    def __init__(self, **kw):
        self.seg = RansacSegmenter(**kw)
        self.default = self.seg.scale

    def run(self, data):
        return self.seg.segment(data)

    def sweep(self, data, v):
        if self.seg.last_ellipse is None:
            return np.zeros(data.L.shape, np.uint8)
        return (Ellipse.fill(self.seg.last_ellipse, data.L.shape, v) & data.valid).astype(np.uint8) * 255


class Geometric:
    """Report's 'geometric' method: Hough + RANSAC ellipse, then GrabCut boundary."""
    param, values = "scale", SCALES

    def __init__(self, **kw):
        self.seg, self.gc = RansacSegmenter(**kw), GrabCutRefiner()
        self.default = 1.0

    def run(self, data):
        return self.sweep(data, self.default, fresh=True)

    def sweep(self, data, v, fresh=False):
        if fresh:
            self.seg.segment(data)                 # finds self.seg.last_ellipse
        ell = self.seg.last_ellipse
        if ell is None:
            return np.zeros(data.L.shape, np.uint8)
        (c, (w, h), a) = ell
        return self.gc.refine(data, (c, (w * v, h * v), a)).astype(np.uint8) * 255


class Colour:
    # the hand-made prior is a hard (0/1) rule, so a probability threshold does
    # nothing; its key knob is the minimum saturation for a pixel to count as "blue"
    param, values = "s_min", (0, 20, 40, 60, 80, 100, 120, 140, 160, 200, 255)

    def __init__(self, **kw):
        self.seg = ColourCues(**kw)
        self.default = self.seg.sat_min

    def run(self, data):
        return self.seg.segment(data)

    def sweep(self, data, v):
        with setting(self.seg, "sat_min", v):
            return self.seg.segment(data)


class GMM:
    param, values = "t", THRESHOLDS

    def __init__(self, **kw):
        self.seg = GMMSegmenter(**kw)
        self.default = self.seg.t

    def run(self, data):
        self.p = self.seg.probability(data)
        return self.seg.from_probability(*self.p, self.seg.t)

    def sweep(self, data, v):
        return self.seg.from_probability(*self.p, v)


class GrabCut:
    param, values, default = "margin", MARGINS, 0.15

    def __init__(self, **kw):
        self.seg = GrabCutRefiner(**kw)

    def run(self, data):
        return self.seg.segment(data, margin=self.default)

    def sweep(self, data, v):                     # nothing to reuse: full GrabCut each time
        return self.seg.segment(data, margin=v)


# name -> (description, factory). Add your own here: one line each.
METHODS = {
    "combined":      ("full pipeline (default settings)", lambda: Combined()),
    "serial":        ("combined, no multi-threading", lambda: Combined(threaded=False)),
    "no-grabcut":    ("combined, ellipse mask instead of GrabCut boundary",
                      lambda: Combined(use_grabcut=False)),
    "fast-grabcut":  ("combined, GrabCut on a <=200 px window",
                      lambda: Combined(grabcut=GrabCutRefiner(max_side=200))),
    "no-adaptive":   ("combined, no per-image colour model", lambda: Combined(adapt_iters=0)),
    "no-clusters":   ("combined, no k-means colour clusters", lambda: Combined(use_clusters=False)),
    "no-blue-prior": ("combined, without the hand-made blue/cloud prior",
                      lambda: Combined(use_blue_prior=False)),
    "ransac":        ("edges only: Hough + edge-chain RANSAC ellipse", lambda: Ransac()),
    "geometric":     ("ransac + GrabCut boundary (report's geometric method)", lambda: Geometric()),
    "colour":        ("colour only: hand-made blue/cloud prior, largest blob", lambda: Colour()),
    "gmm":           ("colour only: unsupervised GMM clusters", lambda: GMM()),
    "grabcut":       ("GrabCut from a central rectangle (baseline)", lambda: GrabCut()),
}


# ---------------------------------------------------------------- metrics
def counts(pred, gt) -> np.ndarray:
    """[TP, FP, FN, TN] pixel counts."""
    p, g = pred > 0, gt > 0
    tp, fp, fn = np.count_nonzero(p & g), np.count_nonzero(p & ~g), np.count_nonzero(~p & g)
    return np.array([tp, fp, fn, p.size - tp - fp - fn], np.int64)


def metrics(pred, gt) -> dict:
    tp, fp, fn, _ = counts(pred, gt)
    union = tp + fp + fn
    m = {"iou": tp / union if union else 1.0,
         "dice": 2 * tp / (2 * tp + fp + fn) if union else 1.0,
         "precision": tp / (tp + fp) if tp + fp else float(not (gt > 0).any()),
         "recall": tp / (tp + fn) if tp + fn else 1.0}
    p, g = pred > 0, gt > 0
    if p.any() and g.any():                      # centre error: mask centroids, px
        (py, px), (gy, gx) = np.argwhere(p).mean(0), np.argwhere(g).mean(0)
        m["centre_err"] = float(np.hypot(px - gx, py - gy))
    else:
        m["centre_err"] = float("nan")
    return {k: float(v) for k, v in m.items()}


def rates(c) -> tuple:
    """(TPR, FPR, Youden's J) from summed [TP, FP, FN, TN]."""
    tp, fp, fn, tn = c
    tpr, fpr = tp / max(tp + fn, 1), fp / max(fp + tn, 1)
    return tpr, fpr, tpr - fpr


def auc(fpr, tpr) -> float:
    """Trapezoid area under the swept points, anchored at (0,0) and (1,1)."""
    pts = sorted(zip(fpr, tpr))
    x = np.array([0.0] + [p[0] for p in pts] + [1.0])
    y = np.array([0.0] + [p[1] for p in pts] + [1.0])
    y = np.maximum.accumulate(y)                 # keep the curve monotone
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))


def panel(img, pred, gt, title, max_w=1800):
    """image | overlay (green TP, red FN, blue FP, white = GT outline) | mask."""
    p, g = pred > 0, gt > 0
    ov = img.copy()
    for sel, col in ((p & g, (0, 200, 0)), (g & ~p, (0, 0, 255)), (p & ~g, (255, 80, 0))):
        ov[sel] = (0.5 * ov[sel] + 0.5 * np.array(col)).astype(np.uint8)
    cnts, _ = cv2.findContours(g.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov, cnts, -1, (255, 255, 255), max(1, img.shape[1] // 500))
    out = np.hstack([img, ov, cv2.cvtColor(pred, cv2.COLOR_GRAY2BGR)])
    return label(out, title, max_w)


def label(out, title, max_w=1800):
    """Title in a black box at the top left; text scales with the image width."""
    if out.shape[1] > max_w:
        out = cv2.resize(out, None, fx=max_w / out.shape[1], fy=max_w / out.shape[1],
                         interpolation=cv2.INTER_AREA)
    if not title:
        return out
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, max(0.6, out.shape[1] / 900)
    th = max(1, round(scale * 1.6))
    (w, h), base = cv2.getTextSize(title, font, scale, th)
    while w > out.shape[1] - 12 and scale > 0.4:          # shrink only if it would not fit
        scale *= 0.9
        th = max(1, round(scale * 1.6))
        (w, h), base = cv2.getTextSize(title, font, scale, th)
    pad = max(4, h // 3)
    cv2.rectangle(out, (0, 0), (w + 2 * pad, h + base + 2 * pad), (0, 0, 0), -1)
    cv2.putText(out, title, (pad, pad + h), font, scale, (255, 255, 255), th, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------- data
def load_pairs(root, groups=None, n=0, seed=None):
    """{difficulty: [(image_path, mask_path)]}; n > 0 = random n per difficulty."""
    by_group = {}
    for img_p, mask_p in find_pairs(root):
        by_group.setdefault(group_of(img_p, root), []).append((img_p, mask_p))
    names = [g for g in ORDER if g in by_group] + sorted(g for g in by_group if g not in ORDER)
    if groups:
        names = [g for g in names if g in groups]
    rng = np.random.default_rng(seed)
    out = {}
    for g in names:
        items = by_group[g]
        if n and n < len(items):
            items = [items[i] for i in sorted(rng.choice(len(items), n, replace=False))]
        out[g] = items
    return out


def read_pair(img_p, mask_p):
    img = cv2.imread(str(img_p))
    gt = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
    if gt.shape != img.shape[:2]:
        gt = cv2.resize(gt, img.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    return img, gt


def full_res(mask, img):
    return cv2.resize(mask, img.shape[1::-1], interpolation=cv2.INTER_NEAREST)


# ---------------------------------------------------------------- evaluation
def evaluate(method, pairs, out_dir, threshold=0.8, n_best=5, roc=True, tag=""):
    """Run one method on every pair; save best/failure panels.
    -> (rows, roc_counts {value: [TP, FP, FN, TN]}, roc_ious {value: [IoU per image]})"""
    m_obj = METHODS[method][1]()
    first = cv2.imread(str(next(iter(pairs.values()))[0][0]))
    pre = getattr(m_obj, "pre", preprocess)
    m_obj.run(pre(first))                          # warm-up (imports, caches): not timed
    rows, best = [], []                            # best = min-heap of (iou, i, ...)
    roc_c = {v: np.zeros(4, np.int64) for v in m_obj.values} if roc else {}
    roc_iou = {v: [] for v in roc_c}
    fail_dir = Path(out_dir) / method / "failures"
    total = sum(len(v) for v in pairs.values())
    t_method = time.perf_counter()
    i = 0
    for g, items in pairs.items():
        for img_p, mask_p in items:
            img, gt = read_pair(img_p, mask_p)
            t = time.perf_counter()
            data = pre(img)                        # same steps as segment(img)
            pred = full_res(m_obj.run(data), img)
            ms = 1000 * (time.perf_counter() - t)
            m = metrics(pred, gt)
            rows.append({"method": method, "difficulty": g, "image": img_p.name, "ms": ms, **m})
            for v in roc_c:                        # ROC sweep (not timed)
                sw = full_res(m_obj.sweep(data, v), img)
                c = counts(sw, gt)
                roc_c[v] += c
                roc_iou[v].append(c[0] / max(c[0] + c[1] + c[2], 1))
            i += 1
            print(f"\r{tag} {method:13s} image {i}/{total} | {g:6s} {img_p.name[:20]:20s} "
                  f"IoU {m['iou']:.3f} {ms:5.0f} ms | total {elapsed()}  ", end="", flush=True)
            title = f"{method} | {g}/{img_p.name} | IoU {m['iou']:.3f} | {ms:.0f} ms"
            if m["iou"] < threshold:
                fail_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(fail_dir / f"iou{m['iou']:.3f}_{g}_{img_p.stem}.jpg"),
                            panel(img, pred, gt, title))
            if n_best:
                item = (m["iou"], i, title, img_p, mask_p, pred)
                (heapq.heappush if len(best) < n_best else heapq.heappushpop)(best, item)
    print(f"\n{'':{len(tag)}s} {method} done in {timedelta(seconds=int(time.perf_counter() - t_method))}")
    best_dir = Path(out_dir) / method / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    for iou, _, title, img_p, mask_p, pred in best:
        img, gt = read_pair(img_p, mask_p)
        cv2.imwrite(str(best_dir / f"iou{iou:.3f}_{img_p.parent.parent.name}_{img_p.stem}.jpg"),
                    panel(img, pred, gt, title))
    return rows, roc_c, roc_iou


# ---------------------------------------------------------------- reporting
def summary(rows, methods, threshold) -> str:
    head = (f"{'method':14s} {'group':7s} {'n':>5s} {'IoU mean':>8s} {'median':>7s} {'min':>6s} "
            f"{'<' + str(threshold):>6s} {'Dice':>6s} {'prec':>6s} {'recall':>6s} "
            f"{'centre px':>9s} {'ms mean':>8s} {'ms med':>7s}")
    lines = [head, "-" * len(head)]
    for meth in methods:
        mr = [r for r in rows if r["method"] == meth]
        groups = list(dict.fromkeys(r["difficulty"] for r in mr))
        for g in groups + (["ALL"] if len(groups) > 1 else []):
            rr = mr if g == "ALL" else [r for r in mr if r["difficulty"] == g]
            v = lambda k: np.array([r[k] for r in rr])  # noqa: E731
            iou = v("iou")
            lines.append(f"{meth:14s} {g:7s} {len(rr):5d} {iou.mean():8.3f} {np.median(iou):7.3f} "
                         f"{iou.min():6.3f} {(iou < threshold).sum():6d} {v('dice').mean():6.3f} "
                         f"{v('precision').mean():6.3f} {v('recall').mean():6.3f} "
                         f"{np.nanmedian(v('centre_err')):9.1f} {v('ms').mean():8.0f} "
                         f"{np.median(v('ms')):7.0f}")
        lines.append("")
    return "\n".join(lines)


def roc_table(roc) -> tuple:
    """roc: {method: (param, default, {v: counts}, {v: ious})} -> (text, csv rows)."""
    rows = []
    head = (f"{'method':14s} {'param':6s} {'AUC':>6s} | {'default':>7s} {'TPR':>6s} {'FPR':>6s} "
            f"{'J':>6s} | {'best J':>7s} {'TPR':>6s} {'FPR':>6s} {'J':>6s} {'IoU':>6s}")
    lines = ["ROC (pixel-level, summed over all images)", head, "-" * len(head)]
    for meth, (param, default, cs, ious) in roc.items():
        r = {v: rates(c) for v, c in cs.items()}
        for v, c in cs.items():
            rows.append({"method": meth, "param": param, "value": v, "tp": c[0], "fp": c[1],
                         "fn": c[2], "tn": c[3], "tpr": r[v][0], "fpr": r[v][1], "j": r[v][2],
                         "mean_iou": float(np.mean(ious[v]))})
        a = auc([x[1] for x in r.values()], [x[0] for x in r.values()])
        d = r.get(default, (np.nan,) * 3)
        b = max(r, key=lambda v: r[v][2])
        lines.append(f"{meth:14s} {param:6s} {a:6.3f} | {default:7.2f} {d[0]:6.3f} {d[1]:6.3f} "
                     f"{d[2]:6.3f} | {b:7.2f} {r[b][0]:6.3f} {r[b][1]:6.3f} {r[b][2]:6.3f} "
                     f"{np.mean(ious[b]):6.3f}")
    return "\n".join(lines), rows


def plots(rows, methods, out_dir, threshold, roc=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping graphs (pip install matplotlib)")
        return
    out = Path(out_dir)
    groups = list(dict.fromkeys(r["difficulty"] for r in rows))
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    col = {m: colours[i % len(colours)] for i, m in enumerate(methods)}
    get = lambda m, g, k: [r[k] for r in rows  # noqa: E731
                           if r["method"] == m and (g is None or r["difficulty"] == g)]

    # 1. IoU box plots per difficulty, one box per method
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(groups) * len(methods) + 2), 4.5))
    w = 0.8 / len(methods)
    for j, m in enumerate(methods):
        pos = [i + (j - (len(methods) - 1) / 2) * w for i in range(len(groups))]
        bp = ax.boxplot([get(m, g, "iou") for g in groups], positions=pos, widths=w * 0.9,
                        patch_artist=True, showfliers=True, flierprops={"markersize": 3})
        for b in bp["boxes"]:
            b.set(facecolor=col[m], alpha=0.6)
        ax.plot([], [], "s", color=col[m], label=m)
    ax.axhline(threshold, color="grey", ls="--", lw=1)
    ax.set_xticks(range(len(groups)), groups)
    ax.set(ylabel="IoU", ylim=(-0.02, 1.02), title="IoU by difficulty")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "iou_by_difficulty.png", dpi=120)
    plt.close(fig)

    # 2. cumulative: % of images with IoU >= x
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    xs = np.linspace(0, 1, 201)
    for m in methods:
        v = np.array(get(m, None, "iou"))
        ax.plot(xs, [100 * (v >= x).mean() for x in xs], color=col[m], label=m)
    ax.axvline(threshold, color="grey", ls="--", lw=1)
    ax.set(xlabel="IoU threshold", ylabel="% of images with IoU >= threshold",
           title="Success rate vs IoU threshold", xlim=(0, 1), ylim=(0, 101))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "iou_cumulative.png", dpi=120)
    plt.close(fig)

    # 3. speed vs accuracy: every image (dots) + mean per method (big marker)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for m in methods:
        ms, iou = np.array(get(m, None, "ms")), np.array(get(m, None, "iou"))
        ax.scatter(ms, iou, s=6, alpha=0.3, color=col[m])
        ax.scatter(ms.mean(), iou.mean(), s=90, color=col[m], edgecolor="k", label=m, zorder=3)
    ax.axhline(threshold, color="grey", ls="--", lw=1)
    ax.set(xlabel="time per image (ms)", ylabel="IoU", title="Speed vs accuracy (big = mean)",
           ylim=(-0.02, 1.02))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "speed_vs_accuracy.png", dpi=120)
    plt.close(fig)

    # 4. ROC curves: full + zoomed on the low-FPR corner
    if not roc:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, zoom in zip(axes, (False, True)):
        for m, (param, default, cs, _) in roc.items():
            vals = sorted(cs, key=lambda v: rates(cs[v])[1])
            r = [rates(cs[v]) for v in vals]
            fpr, tpr = [x[1] for x in r], [x[0] for x in r]
            a = auc(fpr, tpr)
            ax.plot([0] + fpr + [1], [0] + tpr + [1], "-", color=col[m], lw=1.2,
                    label=f"{m} ({param}, AUC {a:.3f})")
            ax.plot(fpr, tpr, ".", color=col[m], ms=5)
            if default in cs:                      # default operating point
                d = rates(cs[default])
                ax.plot(d[1], d[0], "o", mfc="none", mec=col[m], ms=10, mew=1.5)
            b = max(cs, key=lambda v: rates(cs[v])[2])  # max Youden's J
            rb = rates(cs[b])
            ax.plot(rb[1], rb[0], "*", color=col[m], mec="k", ms=12)
            if zoom:
                for v, (t_, f_, _) in zip(vals, r):
                    ax.annotate(f"{v:g}", (f_, t_), fontsize=6, color=col[m],
                                xytext=(3, -8), textcoords="offset points")
        ax.plot([0, 1], [0, 1], ":", color="grey", lw=1, label="random guess")
        ax.set(xlabel="false positive rate", ylabel="true positive rate")
        ax.grid(alpha=0.3)
        if zoom:
            key = [rates(cs[max(cs, key=lambda v: rates(cs[v])[2])])[0] for _, _, cs, _ in roc.values()]
            key += [rates(cs[d])[0] for _, d, cs, _ in roc.values() if d in cs]
            ax.set(xlim=(0, 0.1), ylim=(max(0.0, min(key) - 0.08), 1.0),
                   title="zoom (labels = parameter value)")
        else:
            ax.set(xlim=(0, 1), ylim=(0, 1.01), title="ROC per method")
    # one shared key below both panels: methods (+ AUC), then the marker meanings
    from matplotlib.lines import Line2D
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Line2D([], [], ls="", marker="o", mfc="none", mec="k", ms=10, mew=1.5),
                Line2D([], [], ls="", marker="*", color="grey", mec="k", ms=12)]
    labels += ["default parameter value", "max Youden's J (TPR - FPR)"]
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=min(3, len(handles)),
               fontsize=10, frameon=False)
    fig.savefig(out / "roc_curves.png", dpi=130)
    plt.close(fig)


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--methods", nargs="+", default=["combined"], help="names (see --list) or 'all'")
    ap.add_argument("--list", action="store_true", help="list the methods and exit")
    ap.add_argument("--groups", nargs="+", help="e.g. Easy Hard (default: all)")
    ap.add_argument("--n", type=int, default=0, help="random n images per difficulty (0 = all)")
    ap.add_argument("--seed", type=int, default=0, help="for --n sampling")
    ap.add_argument("--threshold", type=float, default=0.8, help="save failures below this IoU")
    ap.add_argument("--n-best", type=int, default=5, help="best results to save per method")
    ap.add_argument("--no-roc", action="store_true", help="skip the ROC sweeps (faster)")
    ap.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE",
                    help="override combined-method parameters, e.g. scale=1.05 band=0.14 "
                         f"(names: {', '.join(PARAMS)})")
    ap.add_argument("--out", default="", help="default results/bulk_<date-time>")
    a = ap.parse_args()
    for kv in a.set:
        k, _, v = kv.partition("=")
        if k not in PARAMS or not v:
            ap.error(f"bad --set {kv!r}; names: {list(PARAMS)}")
        OVERRIDES[k] = float(v)

    if a.list:
        for k, (desc, make) in METHODS.items():
            m = make()
            vals = ", ".join(f"{float(v):g}" for v in m.values)
            print(f"  {k:14s} {desc:54s} ROC: {m.param} = {vals} (default {m.default:g})")
        return
    if "all" in a.methods:
        a.methods = list(METHODS)
    bad = [m for m in a.methods if m not in METHODS]
    if bad:
        ap.error(f"unknown method(s) {bad}; choose from {list(METHODS)}")
    pairs = load_pairs(a.dataset, a.groups, a.n, a.seed)
    if not pairs:
        sys.exit(f"No image/mask pairs under {a.dataset} (expected <difficulty>/images + /masks)")
    out = Path(a.out or f"results/bulk_{datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"{sum(map(len, pairs.values()))} images ({', '.join(f'{g} {len(v)}' for g, v in pairs.items())})"
          f" x {len(a.methods)} method(s) -> {out}")
    if OVERRIDES:
        print("combined-method overrides: " + ", ".join(f"{k}={v:g}" for k, v in OVERRIDES.items()))

    rows, roc = [], {}
    for k, m in enumerate(a.methods, 1):
        r, cs, ious = evaluate(m, pairs, out, a.threshold, a.n_best, not a.no_roc,
                               tag=f"[method {k}/{len(a.methods)}]")
        rows += r
        if cs:
            obj = METHODS[m][1]()
            roc[m] = (obj.param, obj.default, cs, ious)
    write_csv(out / "results.csv", rows)
    text = summary(rows, a.methods, a.threshold)
    if OVERRIDES:
        text = ("combined-method parameters overridden: "
                + ", ".join(f"{k}={v:g}" for k, v in OVERRIDES.items()) + "\n\n" + text)
    if roc:
        roc_text, roc_rows = roc_table(roc)
        write_csv(out / "roc.csv", roc_rows)
        text += "\n" + roc_text
    text += f"\n\ntotal time {elapsed()}"
    (out / "summary.txt").write_text(text + "\n")
    print("\n" + text)
    plots(rows, a.methods, out, a.threshold, roc)
    print(f"saved to {out}/")


if __name__ == "__main__":
    main()