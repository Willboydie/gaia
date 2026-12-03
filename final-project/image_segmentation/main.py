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
from .preprocessing import preprocess
from .ransac import EdgeMap, Ellipse, RansacSegmenter  # noqa: F401


class CombinedSegmenter:
    def __init__(self, ransac=None, colour=None, adaptive=None, grabcut=None,
                 use_blue_prior=True, use_clusters=True, adapt_iters=2,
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

    def segment(self, data) -> np.ndarray:
        """uint8 mask (0/255) at working resolution; ellipse in self.last_ellipse."""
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
        cands = self.ransac.candidates(data, rng)
        for m in region_maps:
            cands += self.colour.candidates(m, data, self.ransac, rng)
        cands = [e for e in cands if self.ransac.plausible(e, shape)]
        if not cands:
            return np.zeros(shape, np.uint8)

        # 2-3. select + refine ------------------------------------------------
        best = self.ransac.refine(data, self.select(cands, maps, data, emap), rng)

        # 4. adaptive colour model --------------------------------------------
        for _ in range(self.adapt_iters):
            p = self.adaptive.probability(data, best, rng)
            if p is None:
                break
            cands = [best] + self.ransac.hough(data) + self.colour.candidates(p, data, self.ransac, rng)
            if data.prior is not None:
                cands += self.colour.candidates(data.prior, data, self.ransac, rng)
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
        scores = []
        for e in cands:
            colour = max([self.colour.contrast(m, data, e) for m in maps] or [0.0])
            scores.append(self.w_colour * max(colour, 0.0)
                          + self.w_distinct * self.colour.distinctness(data, e)
                          + self.w_edge * emap.support(e))
        fills = [Ellipse.fill(e, shape) & data.valid for e in cands]
        final = list(scores)
        for i, fi in enumerate(fills):
            for j, fj in enumerate(fills):
                if (i != j and fj.sum() > 1.2 * fi.sum() and (fi & fj).sum() >= 0.9 * fi.sum()
                        and scores[j] >= self.contain_frac * scores[i]):
                    final[i] = -np.inf
                    break
        return cands[int(np.argmax(final))]


# ---------------------------------------------------------------- public API
SEGMENTER = CombinedSegmenter()          # <- swap here


def segment(img: np.ndarray, seed: int = 0, return_ellipse: bool = False,
            prior: np.ndarray | None = None, colour_prior=None):
    """img: HxWx3 BGR uint8 (or HxW grey).
    Returns HxW uint8 mask (255 = AO, 0 = background), same size as img.
    If return_ellipse: returns (mask, ellipse) where ellipse is
    ((cx, cy), (w, h), angle) in img pixels, or None if not found.
    prior: optional HxW [0,1] map of where the AO is likely (e.g. motion prior).
    colour_prior: accepted and ignored."""
    H, W = img.shape[:2]
    data = preprocess(img, prior)
    mask = SEGMENTER.segment(data)
    mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
    if not return_ellipse:
        return mask
    ell = getattr(SEGMENTER, "last_ellipse", None)       # methods that fit one
    ell = Ellipse.scale(ell, 1 / data.scale) if ell is not None else Ellipse.of_mask(mask)
    return mask, ell


def set_colour_prior(p) -> None:   # stub: other tools call it behind optional flags
    pass
