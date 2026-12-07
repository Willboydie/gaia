"""Grid search over two parameters of the combined method (task 1d).

    python tests/param_search.py                                  # scale x gmm_t, Youden's J
    python tests/param_search.py --n 25 --metric iou
    python tests/param_search.py --x scale=0.85:1.15:7 --y w_edge=0.5,1,1.5,2
    python tests/param_search.py --illustrate my_photo.jpg dataset/Dataset_25/Hard/images/000123.png
    python tests/param_search.py --list                           # searchable parameters

Grid values: lo:hi:n (n evenly spaced) or a comma list; the default value is always
added so the hand-picked (qualitative) setting is on the grid. Parameters marked
"final" only affect the last stage, so the expensive part runs once per image
(fast); "full" parameters re-run the whole pipeline for every grid value.

Metric (--metric):
    j      Youden's J = TPR - FPR, pixel counts summed over all images (default)
    iou    mean per-image IoU
    dice   mean per-image Dice
Best pair = the grid cell with the maximum metric.

Writes to --out (default results/param_search_<date-time>/):
    heatmap_<metric>.png     2D heatmap, * = best, o = default
    surface_<metric>.png     3D surface of the same
    heatmaps_all.png         J, mean IoU, TPR, FPR side by side
    grid.csv                 every cell: counts, TPR, FPR, J, mean IoU / Dice
    summary.txt              best vs default (overall + per difficulty), sensitivity,
                             images where best and default differ most
    illustrate/              default vs best panels: the --illustrate images, plus the
                             test images with the largest gain and loss
"""
import argparse
import csv
import itertools
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bulk_eval import (DEFAULT_DATASET, PARAMS, counts, elapsed, full_res,  # noqa: E402
                       label, load_pairs, rates, read_pair)
from image_segmentation.dataset import find_pairs  # noqa: E402
from image_segmentation.main import CombinedSegmenter  # noqa: E402
from image_segmentation.preprocessing import preprocess  # noqa: E402


def parse_axis(spec, seg):
    """'scale=0.85:1.15:7' or 'w_edge=0.5,1,2' -> (name, sorted values incl. default)."""
    name, _, vals = spec.partition("=")
    if name not in PARAMS:
        sys.exit(f"unknown parameter {name!r}; see --list")
    if ":" in vals:
        lo, hi, n = vals.split(":")
        v = list(np.linspace(float(lo), float(hi), int(n)))
    else:
        v = [float(x) for x in vals.split(",")]
    default = float(PARAMS[name][1][0](seg))
    return name, sorted({round(float(x), 4) for x in v} | {round(default, 4)}), default


# ---------------------------------------------------------------- search
def search(pairs, ax_x, ax_y):
    """-> C (nx, ny, 4) summed [TP, FP, FN, TN]; IOU, DICE (nx, ny, n_images)."""
    seg = CombinedSegmenter()
    (xn, xv, _), (yn, yv, _) = ax_x, ax_y
    items = [(g, i, m) for g, v in pairs.items() for i, m in v]
    C = np.zeros((len(xv), len(yv), 4), np.int64)
    IOU = np.zeros((len(xv), len(yv), len(items)))
    DICE = np.zeros_like(IOU)
    axes = [(0, xn, xv), (1, yn, yv)]
    outer = [a for a in axes if PARAMS[a[1]][0] == "full"]   # need a full re-run
    inner = [a for a in axes if PARAMS[a[1]][0] == "final"]  # only the last stage
    outer_combos = list(itertools.product(*[list(enumerate(a[2])) for a in outer]))
    inner_combos = list(itertools.product(*[list(enumerate(a[2])) for a in inner]))
    print(f"grid {len(xv)} x {len(yv)}: {len(outer_combos)} full run(s) x "
          f"{len(inner_combos)} final-stage setting(s) x {len(items)} images")
    for k, oc in enumerate(outer_combos, 1):
        for (_, name, _), (_, v) in zip(outer, oc):
            PARAMS[name][1][1](seg, v)
        for n_img, (g, img_p, mask_p) in enumerate(items):
            img, gt = read_pair(img_p, mask_p)
            data = preprocess(img)
            seg.segment(data)
            ell = seg.last_ellipse
            for ic in inner_combos:
                for (_, name, _), (_, v) in zip(inner, ic):
                    PARAMS[name][1][1](seg, v)
                idx = [0, 0]
                for (dim, _, _), (j, _) in zip(outer, oc):
                    idx[dim] = j
                for (dim, _, _), (j, _) in zip(inner, ic):
                    idx[dim] = j
                pred = (seg.finish(data, ell) if ell is not None
                        else np.zeros(data.L.shape, np.uint8))
                c = counts(full_res(pred, img), gt)
                C[idx[0], idx[1]] += c
                IOU[idx[0], idx[1], n_img] = c[0] / max(c[0] + c[1] + c[2], 1)
                DICE[idx[0], idx[1], n_img] = 2 * c[0] / max(2 * c[0] + c[1] + c[2], 1)
            print(f"\r  run {k}/{len(outer_combos)} | image {n_img + 1}/{len(items)} "
                  f"{g:6s} {img_p.name[:20]:20s} | total {elapsed()}  ", end="", flush=True)
    print()
    return C, IOU, DICE, items


def metric_grid(C, IOU, DICE, metric):
    if metric == "j":
        return np.array([[rates(c)[2] for c in row] for row in C])
    return (IOU if metric == "iou" else DICE).mean(-1)


# ---------------------------------------------------------------- plots
NAMES = {"j": "Youden's J (TPR - FPR)", "iou": "mean IoU", "dice": "mean Dice"}


def heatmap(ax, Z, ax_x, ax_y, title, best=None, default=None, fmt=".3f", cmap="viridis"):
    (xn, xv, _), (yn, yv, _) = ax_x, ax_y
    im = ax.imshow(Z.T, origin="lower", cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(xv)), [f"{v:g}" for v in xv], fontsize=7, rotation=45)
    ax.set_yticks(range(len(yv)), [f"{v:g}" for v in yv], fontsize=7)
    ax.set(xlabel=xn, ylabel=yn, title=title)
    if Z.size <= 150:
        for i in range(Z.shape[0]):
            for j in range(Z.shape[1]):
                r, g, b, _ = im.cmap(im.norm(Z[i, j]))
                ax.text(i, j, format(Z[i, j], fmt), ha="center", va="center", fontsize=6,
                        color="k" if 0.3 * r + 0.6 * g + 0.1 * b > 0.5 else "w")
    if default is not None:
        ax.plot(*default, "o", mfc="none", mec="red", ms=16, mew=2, label="default (1b)")
    if best is not None:
        ax.plot(*best, "*", color="red", mec="k", ms=16, label="best")
    if best is not None or default is not None:
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, frameon=False)
    return im


def plots(out, Z, metric, ax_x, ax_y, best, default, C, IOU):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (xn, xv, _), (yn, yv, _) = ax_x, ax_y

    fig, ax = plt.subplots(figsize=(1 + 0.75 * len(xv) + 2, 1 + 0.55 * len(yv) + 1.5))
    im = heatmap(ax, Z, ax_x, ax_y, f"{NAMES[metric]} over {xn} x {yn}", best, default)
    fig.colorbar(im, ax=ax, label=NAMES[metric])
    fig.tight_layout()
    fig.savefig(out / f"heatmap_{metric}.png", dpi=140)
    plt.close(fig)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    X, Y = np.meshgrid(xv, yv, indexing="ij")
    ax.plot_surface(X, Y, Z, cmap="viridis", edgecolor="k", lw=0.3, alpha=0.9)
    lift = 0.01 * (np.nanmax(Z) - np.nanmin(Z))          # keep markers above the surface
    ax.scatter(xv[best[0]], yv[best[1]], Z[best] + lift, color="red", s=120, marker="*",
               edgecolor="k", label="best", depthshade=False, zorder=5)
    ax.scatter(xv[default[0]], yv[default[1]], Z[default] + lift, color="orange", s=70, marker="o",
               edgecolor="k", label="default (1b)", depthshade=False, zorder=5)
    ax.set(xlabel=xn, ylabel=yn, zlabel=NAMES[metric], title=f"{NAMES[metric]} surface")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"surface_{metric}.png", dpi=140)
    plt.close(fig)

    R = np.array([[rates(c) for c in row] for row in C])          # (nx, ny, 3)
    fig, axes = plt.subplots(2, 2, figsize=(2 * (0.6 * len(xv) + 2.5), 2 * (0.45 * len(yv) + 2)))
    for a, Zk, t, cm in ((axes[0, 0], R[..., 2], NAMES["j"], "viridis"),
                         (axes[0, 1], IOU.mean(-1), NAMES["iou"], "viridis"),
                         (axes[1, 0], R[..., 0], "TPR (recall)", "Greens"),
                         (axes[1, 1], R[..., 1], "FPR", "Reds")):
        im = heatmap(a, Zk, ax_x, ax_y, t, best, default, fmt=".3f" if t != "FPR" else ".4f", cmap=cm)
        fig.colorbar(im, ax=a)
    fig.tight_layout()
    fig.savefig(out / "heatmaps_all.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- illustration
def illustrate(path, settings, out_dir, gt=None):
    """image | default | best | disagreement. With GT: green TP, red missed, blue FP.
    Without GT: outlines only (yellow = default, magenta = best)."""
    img = cv2.imread(str(path))
    if img is None:
        print(f"  cannot read {path}")
        return
    masks, titles = [], []
    for name, params in settings:
        seg = CombinedSegmenter()
        for k, v in params.items():
            PARAMS[k][1][1](seg, v)
        masks.append(full_res(seg.segment(preprocess(img)), img) > 0)
        s = ", ".join(f"{k}={v:g}" for k, v in params.items())
        if gt is not None:
            c = counts(masks[-1], gt)
            s += f" | IoU {c[0] / max(c[0] + c[1] + c[2], 1):.3f}"
        titles.append(f"{name}: {s}")
    th = max(2, img.shape[1] // 400)
    tiles = [label(img.copy(), Path(path).name, 10**6)]
    for m, t, col in zip(masks, titles, ((0, 255, 255), (255, 0, 255))):
        ov = img.copy()
        if gt is not None:
            g = gt > 0
            for sel, c in ((m & g, (0, 200, 0)), (g & ~m, (0, 0, 255)), (m & ~g, (255, 80, 0))):
                ov[sel] = (0.5 * ov[sel] + 0.5 * np.array(c)).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cnts, -1, col, th)
        tiles.append(label(ov, t, 10**6))
    diff = img.copy() // 3                                         # where they disagree
    diff[masks[0] & ~masks[1]] = (0, 255, 255)                     # default only: yellow
    diff[masks[1] & ~masks[0]] = (255, 0, 255)                     # best only: magenta
    n_diff = int((masks[0] ^ masks[1]).sum())
    tiles.append(label(diff, f"disagreement: {n_diff} px (yellow = default only, magenta = best only)", 10**6))
    top, bottom = np.hstack(tiles[:2]), np.hstack(tiles[2:])
    out = label(np.vstack([top, bottom]), "", 2400)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(Path(out_dir) / f"{Path(path).stem}.jpg"), out)


def gt_for(path):
    pairs = find_pairs(path)
    if not pairs:
        return None
    img = cv2.imread(str(path))
    return read_pair(path, pairs[0][1])[1] if img is not None else None


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--x", default="scale=0.85:1.15:7", help="name=lo:hi:n or name=v1,v2,..")
    ap.add_argument("--y", default="gmm_t=0.2:0.8:7")
    ap.add_argument("--metric", choices=list(NAMES), default="j")
    ap.add_argument("--groups", nargs="+", help="e.g. Easy Hard (default: all)")
    ap.add_argument("--n", type=int, default=0, help="random n images per difficulty (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--illustrate", nargs="*", default=[], help="extra images for default vs best panels")
    ap.add_argument("--list", action="store_true", help="list searchable parameters and exit")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    seg = CombinedSegmenter()
    if a.list:
        for k, (stage, (get, _), desc) in PARAMS.items():
            print(f"  {k:13s} {stage:5s} default {float(get(seg)):<6g} {desc}")
        return
    ax_x, ax_y = parse_axis(a.x, seg), parse_axis(a.y, seg)
    if ax_x[0] == ax_y[0]:
        sys.exit("--x and --y must be different parameters")
    pairs = load_pairs(a.dataset, a.groups, a.n, a.seed)
    if not pairs:
        sys.exit(f"No image/mask pairs under {a.dataset}")
    out = Path(a.out or f"results/param_search_{datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"{ax_x[0]} = {ax_x[1]}\n{ax_y[0]} = {ax_y[1]}\n"
          f"{sum(map(len, pairs.values()))} images -> {out}")

    C, IOU, DICE, items = search(pairs, ax_x, ax_y)
    Z = metric_grid(C, IOU, DICE, a.metric)
    best = np.unravel_index(np.nanargmax(Z), Z.shape)
    default = (ax_x[1].index(round(ax_x[2], 4)), ax_y[1].index(round(ax_y[2], 4)))
    (xn, xv, _), (yn, yv, _) = ax_x, ax_y
    best_p = {xn: xv[best[0]], yn: yv[best[1]]}
    default_p = {xn: xv[default[0]], yn: yv[default[1]]}

    # ---- grid.csv
    with open(out / "grid.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([xn, yn, "tp", "fp", "fn", "tn", "tpr", "fpr", "j", "mean_iou", "mean_dice"])
        for i, j in np.ndindex(Z.shape):
            w.writerow([xv[i], yv[j], *C[i, j], *[round(r, 6) for r in rates(C[i, j])],
                        round(IOU[i, j].mean(), 6), round(DICE[i, j].mean(), 6)])

    # ---- summary
    def row(name, cell):
        tpr, fpr, j = rates(C[cell])
        return (f"{name:9s} {xn}={xv[cell[0]]:<6g} {yn}={yv[cell[1]]:<6g} | {NAMES[a.metric]} "
                f"{Z[cell]:.4f} | TPR {tpr:.4f} FPR {fpr:.4f} J {j:.4f} | "
                f"IoU mean {IOU[cell].mean():.4f} min {IOU[cell].min():.4f} | "
                f"Dice {DICE[cell].mean():.4f}")

    groups = list(pairs)
    lines = [f"metric: {NAMES[a.metric]} (best = maximum over the grid)",
             f"grid: {xn} {xv}", f"      {yn} {yv}", "",
             row("best", best), row("default", default), ""]
    edge = [n for n, i, vals in ((xn, best[0], xv), (yn, best[1], yv)) if i in (0, len(vals) - 1)]
    if edge:
        lines += [f"NOTE: best is on the edge of the grid for {', '.join(edge)}: extend that "
                  "range to check the true optimum is not outside it", ""]
    lines.append(f"{'group':7s} {'n':>4s} | {'IoU default':>11s} {'IoU best':>9s} {'diff':>7s} | "
                 f"{'improved':>8s} {'worse':>6s}")
    for g in groups + (["ALL"] if len(groups) > 1 else []):
        idx = np.array([k for k, it in enumerate(items) if g == "ALL" or it[0] == g])
        d, b = IOU[default][idx], IOU[best][idx]
        lines.append(f"{g:7s} {len(idx):4d} | {d.mean():11.4f} {b.mean():9.4f} {b.mean() - d.mean():+7.4f} | "
                     f"{(b > d + 1e-3).sum():8d} {(b < d - 1e-3).sum():6d}")
    span = np.nanmax(Z) - np.nanmin(Z)
    near = (Z >= np.nanmax(Z) - 0.01 * max(abs(np.nanmax(Z)), 1e-9)).sum()
    gx, gy = np.gradient(Z, np.array(xv), np.array(yv)) if min(Z.shape) > 1 else (Z * 0, Z * 0)
    lines += ["", "sensitivity:",
              f"  metric range over grid {np.nanmin(Z):.4f} .. {np.nanmax(Z):.4f} (span {span:.4f})",
              f"  cells within 1% of the best: {near}/{Z.size} (many = flat optimum = robust choice)",
              f"  mean |d metric / d {xn}| {np.abs(gx).mean():.4f}, |d metric / d {yn}| {np.abs(gy).mean():.4f}"
              " (larger = more sensitive parameter)"]
    delta = IOU[best] - IOU[default]
    order = np.argsort(delta)
    lines += ["", "images where best and default differ most (IoU best - default):"]
    for k in list(order[::-1][:5]) + list(order[:5]):
        g, img_p, _ = items[k]
        lines.append(f"  {delta[k]:+.4f}  {g}/{img_p.name}  default {IOU[default][k]:.3f}  best {IOU[best][k]:.3f}")
    lines.append(f"\ntotal time {elapsed()}")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print("\n" + text)

    try:
        plots(out, Z, a.metric, ax_x, ax_y, best, default, C, IOU)
    except ImportError:
        print("matplotlib not installed: skipping graphs")

    # ---- illustrations: given images + largest gain / loss in the test set
    settings = [("default", default_p), ("best", best_p)]
    todo = [(Path(p), None) for p in a.illustrate]
    if best != default:
        todo += [(items[order[-1]][1], "largest gain"), (items[order[0]][1], "largest loss")]
    for p, why in todo:
        print(f"illustrating {p}" + (f" ({why})" if why else ""))
        illustrate(p, settings, out / "illustrate", gt_for(p))
    print(f"saved to {out}/  ({elapsed()})")


if __name__ == "__main__":
    main()