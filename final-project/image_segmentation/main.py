"""
Placeholder AO (globe) segmentation for COMP0241 Task 1.

Pipeline:
    0. Valid region: ignore black padding (rotated/warped images) and the frame
       border, so their straight edges are never mistaken for the AO outline.
    1. Preprocess: shades-of-grey white balance; CLAHE on L for edges.
    2. Candidates (ellipses) from independent sources:
         a. colour - largest 'globe-blue' blob: RANSAC ellipse on the VISIBLE
            part of its contour (works when the AO is cut off by the frame),
            plus its hull ellipse / enclosing circle; repeated with white
            'cloud' pixels that have blue nearby (mostly-white faces)
         b. shape  - Hough circles (HOUGH_GRADIENT_ALT)
    3. Score: colour contrast (inside vs ring; best of blue / blue+cloud) +
       edge support on the visible outline. Candidates inside a comparably supported outer one are dropped
       (patches on the globe surface).
    4. Refine best: RANSAC ellipse on radial-gradient edge points in a band
       around it, scored by angular coverage; prefer the outermost of near-
       equal fits (beats inner shading rings, e.g. a shadowed rim).
    5. GrabCut restricted to a narrow ring around the ellipse, then convex
       hull: follows the true outline without leaking.

TODO: swap `_globe_prob` for the trained globe/background GMMs.
"""
import cv2
import numpy as np

try:  # package import (normal use)
    from .colour_model import (ColourPrior, adaptive_prob, cluster_maps, distinctness,
                               lab_features, quantise)
except ImportError:  # run as a script
    from colour_model import (ColourPrior, adaptive_prob, cluster_maps, distinctness,
                              lab_features, quantise)

# ---------------------------------------------------------------- params
MAX_SIDE = 640            # downscale for speed; mask upscaled at the end
USE_WB = True             # shades-of-grey white balance
WB_P = 6
CLAHE_CLIP, CLAHE_TILES = 2.0, 8
CANNY_LO, CANNY_HI = 50, 150
PAD_THRESH = 4            # pixels with all channels <= this count as padding
BORDER_PX = 4             # ignore edges this close to frame / padding

# appearance-agnostic stages
USE_CLUSTERS = True       # k-means colour-cluster blobs as region candidates
N_CLUSTERS = 6
W_DISTINCT = 1.0          # weight of 'looks different from its surroundings'
ADAPT_ITERS = 2           # rounds of per-image colour GMM re-selection
ADAPT_FG, ADAPT_BG = 0.85, 1.15   # GMM training: inside / outside (x ellipse)

# Colour knowledge of the AO, in order of preference:
#   1. a learned ColourPrior (train_prior.py) - any AO; set with
#      set_colour_prior(path) or segment(..., colour_prior=...)
#   2. else the hand-made blue/cloud prior (Earth only) if USE_BLUE_PRIOR
#   3. else nothing: unsupervised (clusters + shape + per-image GMM)
COLOUR_PRIOR = None
USE_BLUE_PRIOR = True
# (OpenCV HSV: H in [0,180])
BLUE_H = (90, 130)
BLUE_S_MIN, BLUE_V_MIN = 60, 40
WHITE_S_MAX, WHITE_V_MIN = 50, 140   # 'cloud' = bright, unsaturated ...
CLOUD_SIGMA_FRAC = 0.03   # ... with local blue density (blur sigma, frac of size)
CLOUD_MIN_BLUE = 0.15     # ... above this

# Hough
HOUGH_PARAM1 = 150
HOUGH_PARAM2 = 0.5        # circle 'perfectness' in [0,1]; lower = more candidates
MIN_R_FRAC, MAX_R_FRAC = 0.05, 0.6   # Hough radius range, fraction of min(h, w)

# geometry limits
MAX_ASPECT = 1.7          # warped images can stretch the AO
MAX_AXIS_FRAC = 3.0       # semi-major axis <= this * max(h, w)
MIN_VISIBLE = 0.25        # at least this fraction of the outline must be visible
EDGE_TOL_FRAC = 0.04      # edge-support tolerance as fraction of radius
EDGE_COS = 0.85           # edge gradient must be ~normal to the outline
N_CHAINS = 15             # longest edge chains tried as ellipse candidates
CHAIN_MIN_FRAC = 0.3      # min chain length (px) as fraction of min(h, w)

# scoring / refinement
W_COLOUR, W_EDGE = 1.0, 1.0
CONTAIN_SCORE_FRAC = 0.95 # see containment rule in segment()
BAND_IN, BAND_OUT = 0.85, 1.2   # refinement search band (x candidate size)
RANSAC_ITERS = 300
RANSAC_TOL_FRAC = 0.01    # inlier tolerance as fraction of radius (min 1.5 px)
N_RAYS = 180              # angular bins for outline-coverage scoring
KEEP_FRAC = 0.95          # of fits with coverage >= this * best, take largest
RADIAL_COS = 0.8          # keep edge points whose gradient is ~radial

USE_GRABCUT = True        # boundary refinement in a narrow ring only
GRABCUT_BAND = (0.92, 1.08)
GRABCUT_MIN_IOU = 0.85    # else fall back to the ellipse


# ---------------------------------------------------------------- preprocessing
def _white_balance(img: np.ndarray, valid: np.ndarray, p: float = WB_P) -> np.ndarray:
    f = img.astype(np.float32) + 1e-6
    px = f[valid] if valid.any() else f.reshape(-1, 3)
    e = np.power(np.mean(np.power(px, p), axis=0), 1.0 / p)
    f *= e.mean() / e
    return np.clip(f, 0, 255).astype(np.uint8)


def _clahe_grey(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(CLAHE_CLIP, (CLAHE_TILES, CLAHE_TILES))
    return clahe.apply(lab[..., 0])


def _valid_region(img: np.ndarray):
    """(valid, interior): valid = not black padding; interior = valid and at
    least BORDER_PX away from padding and the frame edge."""
    valid = (img.max(axis=2) > PAD_THRESH).astype(np.uint8)
    valid = cv2.morphologyEx(valid, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # dark-but-real pixels inside the scene: fill holes in the valid region
    cnts, _ = cv2.findContours(valid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(valid, cnts, -1, 1, -1)
    inner = valid.copy()
    b = BORDER_PX
    inner[:b, :] = inner[-b:, :] = 0
    inner[:, :b] = inner[:, -b:] = 0
    inner = cv2.erode(inner, np.ones((2 * b + 1, 2 * b + 1), np.uint8))
    return valid.astype(bool), inner.astype(bool)


def _globe_prob(img: np.ndarray) -> np.ndarray:
    """PLACEHOLDER for GMM: binary 'globe-blue' map in [0,1] (float32)."""
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    m = ((h >= BLUE_H[0]) & (h <= BLUE_H[1]) &
         (s >= BLUE_S_MIN) & (v >= BLUE_V_MIN))
    return m.astype(np.float32)


def _cloud_mask(img: np.ndarray, blue: np.ndarray) -> np.ndarray:
    """Globe = blue + bright unsaturated (clouds/ice) pixels that have blue
    NEARBY. Clouds are interleaved with ocean; large uniform white background
    (skylights, walls) has no blue around it, so it is excluded."""
    _, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    white = (s < WHITE_S_MAX) & (v > WHITE_V_MIN)
    sigma = CLOUD_SIGMA_FRAC * min(img.shape[:2])
    density = cv2.GaussianBlur(blue.astype(np.float32), (0, 0), sigma)
    return ((blue > 0.5) | (white & (density > CLOUD_MIN_BLUE))).astype(np.float32)


# ---------------------------------------------------------------- geometry
def _fill(ell, shape, scale: float = 1.0) -> np.ndarray:
    (cx, cy), (w, h), ang = ell
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, ((float(cx), float(cy)), (float(w * scale), float(h * scale)),
                    float(ang)), 1, -1)
    return m.astype(bool)


def _circle_to_ell(x, y, r):
    return ((float(x), float(y)), (2.0 * r, 2.0 * r), 0.0)


def _mean_radius(ell) -> float:
    return (ell[1][0] + ell[1][1]) / 4.0


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def _valid(ell, shape) -> bool:
    (cx, cy), (w, h), _ = ell
    H, W = shape
    if not np.all(np.isfinite([cx, cy, w, h])) or min(w, h) <= 0:
        return False
    a, b = sorted((w / 2, h / 2))
    return (a >= MIN_R_FRAC * min(H, W) and b <= MAX_AXIS_FRAC * max(H, W)
            and b / a <= MAX_ASPECT
            and -W <= cx <= 2 * W and -H <= cy <= 2 * H)


def _outline(ell, n: int = N_RAYS):
    (cx, cy), (w, h), ang = ell
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a, b, r = w / 2, h / 2, np.deg2rad(ang)
    x = cx + a * np.cos(t) * np.cos(r) - b * np.sin(t) * np.sin(r)
    y = cy + a * np.cos(t) * np.sin(r) + b * np.sin(t) * np.cos(r)
    return x, y


def _visible(mask: np.ndarray, x, y) -> np.ndarray:
    H, W = mask.shape
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    ok[ok] = mask[y[ok].astype(int), x[ok].astype(int)]
    return ok


def _ellipse_dist(pts: np.ndarray, ell) -> np.ndarray:
    """Approximate distance (px) from points to an ellipse outline."""
    (cx, cy), (w, h), ang = ell
    a, b = w / 2.0, h / 2.0
    t = np.deg2rad(ang)
    c, s = np.cos(t), np.sin(t)
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    x, y = dx * c + dy * s, -dx * s + dy * c
    return np.abs(np.sqrt((x / a) ** 2 + (y / b) ** 2) - 1.0) * min(a, b)


def _ray_coverage(pts: np.ndarray, ell) -> int:
    """Number of angular bins (around the ellipse centre) containing a point."""
    if len(pts) == 0:
        return 0
    (cx, cy), _, _ = ell
    ang = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    bins = ((ang + np.pi) / (2 * np.pi) * N_RAYS).astype(int) % N_RAYS
    return len(np.unique(bins))


def _ransac_ellipse(pts, shape, rng, tol_frac, iters=RANSAC_ITERS,
                    ref=None, band=None):
    """Best ellipse through `pts` by angular coverage of inliers.
    If `ref` and `band` given, only accept sizes within band * size(ref).
    Of near-best hypotheses (>= KEEP_FRAC) the largest wins."""
    if len(pts) < 20:
        return None
    hyps = []
    for _ in range(iters):
        sample = pts[rng.choice(len(pts), 5, replace=False)]
        try:
            e = cv2.fitEllipse(sample)
        except cv2.error:
            continue
        if not _valid(e, shape):
            continue
        if ref is not None and not band[0] <= _mean_radius(e) / _mean_radius(ref) <= band[1]:
            continue
        tol = max(1.5, tol_frac * _mean_radius(e))
        inl = pts[_ellipse_dist(pts, e) < tol]
        if len(inl) >= 5:
            hyps.append((_ray_coverage(inl, e), e[1][0] * e[1][1], e))
    if not hyps:
        return None
    best_cov = max(h[0] for h in hyps)
    e = max((h for h in hyps if h[0] >= KEEP_FRAC * best_cov), key=lambda h: h[1])[2]
    for _ in range(2):  # least-squares polish on inliers only
        tol = max(1.5, tol_frac * _mean_radius(e))
        inl = pts[_ellipse_dist(pts, e) < tol]
        if len(inl) < 5:
            break
        new = cv2.fitEllipse(inl)
        if not _valid(new, shape):
            break
        e = new
    return e


# ---------------------------------------------------------------- candidates
def _colour_candidates(prob: np.ndarray, interior: np.ndarray, rng) -> list:
    H, W = prob.shape
    m = (prob > 0.5).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    k = max(3, int(0.04 * min(H, W)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return []
    out = []
    for i in 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:2]:
        if stats[i, cv2.CC_STAT_AREA] < (MIN_R_FRAC * min(H, W)) ** 2:
            continue
        blob = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)[:, 0, :]
        vis = c[interior[c[:, 1], c[:, 0]]].astype(np.float32)
        # (a) ellipse through the visible contour only: handles cut-off AOs
        e = _ransac_ellipse(vis, (H, W), rng, tol_frac=0.02, iters=150)
        if e is not None:
            out.append(e)
        # (b) whole-blob fits: good when the AO is fully in view
        if len(vis) > 0.9 * len(c):
            hull = cv2.convexHull(c)
            if len(hull) >= 5:
                out.append(cv2.fitEllipse(hull))
            (x, y), r = cv2.minEnclosingCircle(c)
            out.append(_circle_to_ell(x, y, r))
    return out


def _hough_candidates(grey: np.ndarray) -> list:
    H, W = grey.shape
    g = cv2.GaussianBlur(grey, (0, 0), 2)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT_ALT, 1.5, 0.1 * min(H, W),
                         param1=HOUGH_PARAM1, param2=HOUGH_PARAM2,
                         minRadius=int(MIN_R_FRAC * min(H, W)),
                         maxRadius=int(MAX_R_FRAC * min(H, W)))
    return [] if c is None else [_circle_to_ell(*xyr) for xyr in c[0][:8]]


def _edge_chain_candidates(edges: np.ndarray, interior: np.ndarray, rng) -> list:
    """Colour-free shape candidates: the AO outline is usually one of the
    longest smooth curves. Link edges into chains (small closing joins
    gaps), and fit a robust ellipse to each of the longest chains."""
    H, W = edges.shape
    e = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(e, connectivity=8)
    if n <= 1:
        return []
    min_len = CHAIN_MIN_FRAC * min(H, W)
    order = 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:N_CHAINS]
    out = []
    for i in order:
        bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if stats[i, cv2.CC_STAT_AREA] < min_len or min(bw, bh) < MIN_R_FRAC * min(H, W):
            continue  # too short, or a (near-)straight line
        ys, xs = np.nonzero(lab == i)
        pts = np.column_stack([xs, ys]).astype(np.float32)
        if len(pts) > 1500:
            pts = pts[rng.choice(len(pts), 1500, replace=False)]
        el = _ransac_ellipse(pts, (H, W), rng, tol_frac=0.02, iters=80)
        if el is not None:
            out.append(el)
    return out


# ---------------------------------------------------------------- scoring
def _colour_score(prob: np.ndarray, valid: np.ndarray, ell) -> float:
    inside = _fill(ell, prob.shape, 0.9) & valid
    ring = _fill(ell, prob.shape, 1.3) & ~_fill(ell, prob.shape, 1.1) & valid
    if not inside.any():
        return 0.0
    return float(prob[inside].mean() - (prob[ring].mean() if ring.any() else 0.0))


class EdgeMap:
    """Canny edges + gradients, for tolerant, orientation-aware edge support."""

    def __init__(self, edges: np.ndarray, gx: np.ndarray, gy: np.ndarray):
        src = (edges == 0).astype(np.uint8)
        self.dist, self.lab = cv2.distanceTransformWithLabels(
            src, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        self.yx = np.argwhere(src == 0)       # label k -> pixel yx[k-1]
        self.gx, self.gy = gx, gy

    def support(self, interior: np.ndarray, ell) -> float:
        """Fraction of the VISIBLE outline that has an edge pixel within
        EDGE_TOL_FRAC * radius whose gradient is roughly normal to the
        outline (|cos| >= EDGE_COS). Tolerance: a coarse candidate a few px
        off still counts. Orientation: random clutter edges near the outline
        do not. Off-image / padding outline is neither support nor penalty."""
        if len(self.yx) == 0:
            return 0.0
        (cx, cy), (w, h), ang = ell
        t = np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False)
        a, b, r = w / 2, h / 2, np.deg2rad(ang)
        c, s_ = np.cos(r), np.sin(r)
        x = cx + a * np.cos(t) * c - b * np.sin(t) * s_
        y = cy + a * np.cos(t) * s_ + b * np.sin(t) * c
        ok = _visible(interior, x, y)
        if ok.mean() < MIN_VISIBLE:
            return 0.0
        xi, yi = x[ok].astype(int), y[ok].astype(int)
        nx_, ny_ = np.cos(t[ok]) / a, np.sin(t[ok]) / b          # normal, ellipse frame
        nx, ny = nx_ * c - ny_ * s_, nx_ * s_ + ny_ * c           # image frame
        e = self.yx[self.lab[yi, xi] - 1]
        gx, gy = self.gx[e[:, 0], e[:, 1]], self.gy[e[:, 0], e[:, 1]]
        cos = np.abs(gx * nx + gy * ny) / (np.hypot(gx, gy) * np.hypot(nx, ny) + 1e-9)
        tol = max(1.5, EDGE_TOL_FRAC * _mean_radius(ell))
        return float(((self.dist[yi, xi] <= tol) & (cos >= EDGE_COS)).mean())


# ---------------------------------------------------------------- refinement
def _refine(edges: np.ndarray, grad, ell, rng, band=(BAND_IN, BAND_OUT)):
    """Robust silhouette fit: RANSAC on radial-gradient edge points in a band
    around `ell` (see _ransac_ellipse for the scoring)."""
    shape = edges.shape
    pts = np.column_stack(np.nonzero(edges)[::-1]).astype(np.float32)
    m = _fill(ell, shape, band[1]) & ~_fill(ell, shape, band[0])
    pts = pts[m[pts[:, 1].astype(int), pts[:, 0].astype(int)]]
    if len(pts) < 20:
        return ell
    gx, gy = grad
    xi, yi = pts[:, 0].astype(int), pts[:, 1].astype(int)
    (cx, cy), _, _ = ell
    rx, ry = pts[:, 0] - cx, pts[:, 1] - cy
    g = np.hypot(gx[yi, xi], gy[yi, xi]) * np.hypot(rx, ry) + 1e-6
    cos = np.abs(gx[yi, xi] * rx + gy[yi, xi] * ry) / g
    pts = pts[cos >= RADIAL_COS]
    e = _ransac_ellipse(pts, shape, rng, RANSAC_TOL_FRAC, ref=ell, band=band)
    return ell if e is None else e


def _grabcut(img: np.ndarray, valid: np.ndarray, ell) -> np.ndarray:
    shape = img.shape[:2]
    lo, hi = GRABCUT_BAND
    gc = np.full(shape, cv2.GC_BGD, np.uint8)
    gc[_fill(ell, shape, hi)] = cv2.GC_PR_BGD
    gc[_fill(ell, shape, 1.0)] = cv2.GC_PR_FGD
    gc[_fill(ell, shape, lo)] = cv2.GC_FGD
    gc[~valid] = cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, gc, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
    m = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    m[:] = 0
    if cnts:  # AO is convex: hull removes notches where it meets a similar bg
        cv2.drawContours(m, [cv2.convexHull(max(cnts, key=cv2.contourArea))],
                         -1, 1, -1)
    return m.astype(bool) & valid


def set_colour_prior(prior) -> None:
    """Use a learned colour prior (path to .npz or ColourPrior) by default."""
    global COLOUR_PRIOR
    COLOUR_PRIOR = ColourPrior.load(prior) if isinstance(prior, str) else prior


def preprocess(img: np.ndarray):
    """Shared preprocessing (also used to train colour priors).
    Returns (small BGR, scale, valid, interior, colour-corrected BGR)."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    H0, W0 = img.shape[:2]
    s = min(1.0, MAX_SIDE / max(H0, W0))
    small = (cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
             if s < 1 else img)
    valid, interior = _valid_region(small)
    col = _white_balance(small, valid) if USE_WB else small
    return small, s, valid, interior, col


# ---------------------------------------------------------------- selection
def _select(cands, maps, q, emap, interior, valid, shape):
    """Best candidate by: colour contrast on any probability map (inside vs
    ring), colour distinctness from the surroundings (appearance-agnostic),
    and edge support. Candidates inside a comparably scoring outer candidate
    are dropped (patches ON the AO surface)."""
    scores = []
    for e in cands:
        colour = max([_colour_score(m, valid, e) for m in maps] or [0.0])
        inside = _fill(e, shape, 0.9) & valid
        ring = _fill(e, shape, 1.3) & ~_fill(e, shape, 1.1) & valid
        scores.append(W_COLOUR * max(colour, 0.0) +
                      W_DISTINCT * distinctness(q, inside, ring) +
                      W_EDGE * emap.support(interior, e))
    fills = [_fill(e, shape) & valid for e in cands]
    final = list(scores)
    for i, fi in enumerate(fills):
        for j, fj in enumerate(fills):
            if (i != j and fj.sum() > 1.2 * fi.sum()
                    and (fi & fj).sum() >= 0.9 * fi.sum()
                    and scores[j] >= CONTAIN_SCORE_FRAC * scores[i]):
                final[i] = -np.inf
                break
    return cands[int(np.argmax(final))]


# ---------------------------------------------------------------- main
def segment(img: np.ndarray, seed: int = 0, return_ellipse: bool = False,
            prior: np.ndarray | None = None, colour_prior=None):
    """Segment the AO.

    Args:
        img: HxWx3 BGR uint8 (as from cv2.imread) or HxW greyscale.
        return_ellipse: also return the fitted ellipse ((cx,cy),(w,h),angle)
            in original-image pixels (None if nothing found). The centre may
            lie outside the image if the AO is cut off.
        prior: optional HxW map in [0,1] of where the AO is likely to be,
            e.g. image_segmentation.motion.motion_prior() for a static camera.
        colour_prior: learned ColourPrior (or .npz path) for this AO;
            default = the one set with set_colour_prior(), if any.
    Returns:
        HxW uint8 mask, 255 = AO, 0 = background. All zeros if nothing found.
    """
    H0, W0 = img.shape[:2]
    small, s, valid, interior, col = preprocess(img)
    shape = small.shape[:2]
    rng = np.random.default_rng(seed)
    empty = np.zeros((H0, W0), np.uint8)
    cp = colour_prior if colour_prior is not None else COLOUR_PRIOR
    if isinstance(cp, str):
        cp = ColourPrior.load(cp)

    grey = _clahe_grey(col)
    edges = cv2.Canny(cv2.GaussianBlur(grey, (5, 5), 1.5), CANNY_LO, CANNY_HI)
    edges[~interior] = 0
    g = cv2.GaussianBlur(grey, (5, 5), 1.5).astype(np.float32)
    grad = (cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    emap = EdgeMap(edges, *grad)
    feat = lab_features(col)
    q = quantise(col)

    # ---- stage 1: bootstrap estimate --------------------------------------
    maps = []                                   # AO-probability maps
    if cp is not None:                          # learned appearance (any AO)
        maps.append(cp.prob(feat) * valid)
    elif USE_BLUE_PRIOR:                        # hand-made prior (Earth)
        blue = _globe_prob(col) * valid
        maps += [blue, _cloud_mask(col, blue) * valid]
    if prior is not None:                       # e.g. motion prior (video)
        maps.append(cv2.resize(prior.astype(np.float32), shape[::-1]) * valid)
    region_maps = maps + (cluster_maps(feat, valid, N_CLUSTERS, seed=seed)
                          if USE_CLUSTERS else [])
    cands = _hough_candidates(grey) + _edge_chain_candidates(edges, interior, rng)
    for m in region_maps:
        cands += _colour_candidates(m, interior, rng)
    cands = [e for e in cands if _valid(e, shape)]
    if not cands:
        return (empty, None) if return_ellipse else empty
    best = _select(cands, maps, q, emap, interior, valid, shape)
    best = _refine(edges, grad, best, rng)
    best = _refine(edges, grad, best, rng, band=(0.95, 1.05))

    # ---- stage 2: learn THIS AO's colours, re-select ----------------------
    for _ in range(ADAPT_ITERS):
        p = adaptive_prob(feat, _fill(best, shape, ADAPT_FG), ~_fill(best, shape, ADAPT_BG),
                          valid, rng)
        if p is None:
            break
        cands = [best] + _hough_candidates(grey) + _colour_candidates(p, interior, rng)
        for m in maps[len(maps) - (prior is not None):]:   # keep prior-map candidates
            cands += _colour_candidates(m, interior, rng)
        cands = [e for e in cands if _valid(e, shape)]
        # adaptive map ADDS to the external evidence (learned / motion prior)
        new = _select(cands, maps + [p], q, emap, interior, valid, shape)
        if new is not best:
            new = _refine(edges, grad, new, rng)
            new = _refine(edges, grad, new, rng, band=(0.95, 1.05))
        converged = _iou(_fill(new, shape), _fill(best, shape)) > 0.97
        best = new
        if converged:
            break

    # ---- stage 3: pixel-level boundary ------------------------------------
    mask = _fill(best, shape) & valid
    if USE_GRABCUT:
        try:
            cv2.setRNGSeed(seed)
            gc = _grabcut(small, valid, best)
            if _iou(gc, mask) >= GRABCUT_MIN_IOU:
                mask = gc
        except cv2.error:
            pass

    mask = mask.astype(np.uint8) * 255
    if s < 1:
        mask = cv2.resize(mask, (W0, H0), interpolation=cv2.INTER_NEAREST)
    if return_ellipse:
        (cx, cy), (w, h), a = best
        return mask, ((cx / s, cy / s), (w / s, h / s), a)
    return mask


if __name__ == "__main__":
    import sys
    m = segment(cv2.imread(sys.argv[1]))
    cv2.imwrite(sys.argv[2] if len(sys.argv) > 2 else "mask.png", m)
