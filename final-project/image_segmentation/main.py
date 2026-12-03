"""AO segmentation: the full pipeline (CombinedSegmenter) and the public segment().

CombinedSegmenter chains the methods:
  1. Candidates: Hough + edge chains (RansacSegmenter), plus ellipses from
     colour maps: Earth blue/cloud prior, colour clusters, optional prior.
  2. Select: colour contrast + colour distinctness + edge support; candidates
     inside a comparably scoring larger one are dropped (patches on the AO).
  3. Refine the winner with RANSAC.
  4. Adaptive GMM: learn this image's AO colours from the ellipse, re-select
     with that evidence, refine (repeat until stable).
  5. GrabCut in a thin ring around the final ellipse.
Every stage can be switched off.

Swap the method used by segment() by changing SEGMENTER, e.g.
    SEGMENTER = RansacSegmenter()          # geometry only
    SEGMENTER = GMMSegmenter()             # unsupervised colour only
    SEGMENTER = ColourCues()               # hand-made Earth colour prior only
    SEGMENTER = CombinedSegmenter(use_grabcut=False, adapt_iters=0)   # partial pipeline
"""
import cv2
import numpy as np

from .colour import AdaptiveGMM, ColourCues, GMMSegmenter  # noqa: F401
from .grabcut import GrabCutRefiner
from .parallel import run_jobs
from .preprocessing import preprocess
from .ransac import EdgeMap, Ellipse, RansacSegmenter  # noqa: F401


class CombinedSegmenter:
    def __init__(self, ransac=None, colour=None, adaptive=None, grabcut=None,
                 use_blue_prior=True, use_clusters=True, adapt_iters=1,
                 use_grabcut=True, w_colour=1.0, w_distinct=1.0, w_edge=1.0,
                 contain_frac=0.95, seed=0):
        self.ransac = ransac or RansacSegmenter(seed=seed)
        self.colour = colour or ColourCues(seed=seed)
        self.adaptive = adaptive or AdaptiveGMM(seed=seed)
        self.grabcut = grabcut or GrabCutRefiner(seed=seed)
        self.use_blue_prior, self.use_clusters = use_blue_prior, use_clusters
        self.adapt_iters, self.use_grabcut = adapt_iters, use_grabcut
        self.w_colour, self.w_distinct, self.w_edge = w_colour, w_distinct, w_edge
        self.contain_frac, self.seed = contain_frac, seed
        self.last_ellipse = None

    def segment(self, data, threaded: bool = True) -> np.ndarray:
        """uint8 mask (0/255) at working resolution; ellipse in self.last_ellipse.
        threaded: run independent stages on a thread pool (same result either way)."""
        rng = np.random.default_rng(self.seed)
        shape = data.L.shape
        emap = EdgeMap(data)
        self.last_ellipse = None

        # 1. candidates -------------------------------------------------------
        maps = []                                         # AO-probability evidence
        if self.use_blue_prior:
            blue = self.colour.blue(data)
            maps += [blue, self.colour.cloud(data, blue)]
        if data.prior is not None:
            maps.append(data.prior)
        region_maps = maps + (self.colour.clusters(data) if self.use_clusters else [])
        self.ransac.hough(data)                       # build the shared cache before threading
        jobs = [lambda r: self.ransac.candidates(data, r)]
        jobs += [lambda r, m=m: self.colour.candidates(m, data, self.ransac, r) for m in region_maps]
        cands = run_jobs(jobs, rng, threaded)
        cands = [e for e in cands if self.ransac.plausible(e, shape)]
        if not cands:
            return np.zeros(shape, np.uint8)

        # 2-3. select + refine ------------------------------------------------
        best = self.ransac.refine(data, self.select(cands, maps, data, emap), rng)

        # 4. adaptive colour model --------------------------------------------
        for _ in range(self.adapt_iters):
            p = self.adaptive.probability(data, best, rng, threaded)
            if p is None:
                break
            new_maps = [p] + ([data.prior] if data.prior is not None else [])
            jobs = [lambda r, m=m: self.colour.candidates(m, data, self.ransac, r) for m in new_maps]
            cands = [best] + self.ransac.hough(data) + run_jobs(jobs, rng, threaded)
            cands = [e for e in cands if self.ransac.plausible(e, shape)]
            new = self.select(cands, maps + [p], data, emap)
            if new is not best:
                new = self.ransac.refine(data, new, rng)
            stable = Ellipse.iou(Ellipse.fill(new, shape), Ellipse.fill(best, shape)) > 0.97
            best = new
            if stable:
                break
        self.last_ellipse = best

        # 5. pixel-level boundary ---------------------------------------------
        mask = (self.grabcut.refine(data, best) if self.use_grabcut
                else Ellipse.fill(best, shape) & data.valid)
        return mask.astype(np.uint8) * 255

    def select(self, cands, maps, data, emap):
        """Best candidate by colour contrast (best over maps) + distinctness +
        edge support. A candidate lying inside a larger one that scores almost
        as well is dropped (e.g. a continent ON the globe)."""
        shape = data.L.shape
        regions = [self._regions(e, data) for e in cands]
        scores = []
        for e, (inside, ring) in zip(cands, regions):
            colour = max([self._contrast(m, inside, ring) for m in maps] or [0.0])
            scores.append(self.w_colour * max(colour, 0.0)
                          + self.w_distinct * self._distinct(data, inside, ring)
                          + self.w_edge * emap.support(e))
        # containment test on quarter-resolution masks (only needs rough overlap)
        q = 0.25
        small = (int(shape[0] * q) + 1, int(shape[1] * q) + 1)
        vs = data.valid[::4, ::4]
        vs = np.pad(vs, ((0, small[0] - vs.shape[0]), (0, small[1] - vs.shape[1])))
        fills = [(Ellipse.fill(Ellipse.scale(e, q), small) & vs).ravel() for e in cands]
        sums = [f.sum() for f in fills]
        final = list(scores)
        for i, fi in enumerate(fills):
            for j, fj in enumerate(fills):
                if (i != j and sums[j] > 1.2 * sums[i]
                        and scores[j] >= self.contain_frac * scores[i]
                        and np.count_nonzero(fi & fj) >= 0.9 * sums[i]):
                    final[i] = -np.inf
                    break
        return cands[int(np.argmax(final))]

    @staticmethod
    def _regions(ell, data):
        """Flat pixel indices of the inner disc (0.9x) and the ring (1.1-1.3x),
        valid pixels only, drawn inside the ellipse's bounding box (fast)."""
        H, W = data.L.shape
        (cx, cy), (w, h), a = ell
        half = 1.3 * max(w, h) / 2 + 2
        x0, x1 = int(max(0, cx - half)), int(min(W, cx + half))
        y0, y1 = int(max(0, cy - half)), int(min(H, cy + half))
        if x1 <= x0 or y1 <= y0:
            return np.empty(0, int), np.empty(0, int)
        local = ((cx - x0, cy - y0), (w, h), a)
        sub = (y1 - y0, x1 - x0)
        v = data.valid[y0:y1, x0:x1]
        inner = Ellipse.fill(local, sub, 0.9) & v
        ring = Ellipse.ring(local, sub, 1.1, 1.3) & v
        def flat(m):
            ys, xs = np.nonzero(m)
            return (ys + y0) * W + (xs + x0)
        return flat(inner), flat(ring)

    @staticmethod
    def _contrast(prob, inside, ring) -> float:
        if len(inside) == 0:
            return 0.0
        p = prob.ravel()
        return float(p[inside].mean() - (p[ring].mean() if len(ring) else 0.0))

    def _distinct(self, data, inside, ring, bins=(4, 8, 8)) -> float:
        if len(inside) < 20 or len(ring) < 20:
            return 0.0
        if not hasattr(data, "_q"):
            self.colour.distinctness(data, ((0, 0), (1, 1), 0))   # builds the cached data._q
        q, n = data._q.ravel(), int(np.prod(bins))
        h1 = np.bincount(q[inside], minlength=n).astype(np.float64)
        h2 = np.bincount(q[ring], minlength=n).astype(np.float64)
        bc = np.sqrt(h1 / h1.sum() * h2 / h2.sum()).sum()
        return float(np.sqrt(max(0.0, 1.0 - bc)))


# ---------------------------------------------------------------- public API
SEGMENTER = CombinedSegmenter()          # <- swap here


def segment(img: np.ndarray, seed: int = 0, return_ellipse: bool = False,
            prior: np.ndarray | None = None, colour_prior=None, threaded: bool = True):
    """img: HxWx3 BGR uint8 (or HxW grey).
    Returns HxW uint8 mask (255 = AO, 0 = background), same size as img.
    If return_ellipse: returns (mask, ellipse) where ellipse is
    ((cx, cy), (w, h), angle) in img pixels, or None if not found.
    prior: optional HxW [0,1] map of where the AO is likely (e.g. motion prior).
    colour_prior: accepted and ignored.
    threaded: multi-thread independent stages (identical output, faster on multi-core)."""
    H, W = img.shape[:2]
    data = preprocess(img, prior)
    mask = SEGMENTER.segment(data, threaded=threaded)
    mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
    if not return_ellipse:
        return mask
    ell = getattr(SEGMENTER, "last_ellipse", None)       # methods that fit one
    ell = Ellipse.scale(ell, 1 / data.scale) if ell is not None else Ellipse.of_mask(mask)
    return mask, ell

def set_colour_prior(p) -> None:   # stub: other tools call it behind optional flags
    pass