"""Real-time AO tracking: full detection once, then cheap per-frame refinement.

    tracker = AOTracker()
    mask, ell = tracker.update(frame)      # every frame; tracker.mode says what it did
"""
import numpy as np

from .main import CombinedSegmenter
from .preprocessing import Preprocessor
from .ransac import EdgeMap, Ellipse, RansacSegmenter


class AOTracker:
    def __init__(self,
                 detector=None,
                 max_side=480,
                 band=(0.9, 1.1),
                 iters=150,
                 min_support=0.5,
                 alpha=0.01,
                 shape_alpha=0.01,
                 max_jump=0.15,
                 redetect_every=0,
                 retry_every=15,
                 seed=0
                 ):
        """
        detector        full segmenter used to (re)acquire the AO
        max_side        working resolution for tracking (px)
        band            refit to edges within band x previous ellipse
        min_support     edge support below this = lost -> full re-detection
        alpha           position smoothing (0..1): lower = steadier, higher = more responsive
        shape_alpha     size / shape / angle smoothing: the AO barely changes shape, so
                        keep this much lower than alpha (0 = freeze the first shape)
        max_jump        ignore fits whose centre jumps > max_jump x radius
        redetect_every  also re-detect every N frames (0 = only when lost)
        retry_every     when nothing is found, retry detection every N frames
        """
        self.detector = detector or CombinedSegmenter(seed=seed)
        self.pre = Preprocessor(max_side=max_side)
        self.ransac = RansacSegmenter(iters=iters, seed=seed)
        self.band, self.min_support = band, min_support
        self.alpha, self.shape_alpha, self.max_jump = alpha, shape_alpha, max_jump
        self.redetect_every, self.retry_every, self.seed = redetect_every, retry_every, seed
        self.ellipse = None          # current ellipse, at working resolution
        self.n = 0                   # frames seen
        self.mode = ""               # what the last update did

    # ------------------------------------------------------------ public
    def update(self, frame):
        """Returns (mask uint8 0/255 at frame size, ellipse in frame pixels or None)."""
        data = self.pre(frame)
        if self.ellipse is None and self.n % self.retry_every != 0:
            self.mode = "waiting"                           # nothing found: don't retry every frame
        elif self.ellipse is None or (self.redetect_every and self.n % self.redetect_every == 0):
            self._detect(data)
            self.mode = "detect" if self.ellipse is not None else "detect (not found)"
        else:
            fit = self.ransac._refine_band(data, self.ellipse, self.band,
                                           np.random.default_rng(self.seed))   # fixed seed: stable
            s = EdgeMap(data).support(fit)
            if s >= self.min_support:
                self.ellipse = self._smooth(self.ellipse, fit)
                self.mode = f"track ({s:.2f})"
            else:
                self._detect(data)
                self.mode = f"detect (support {s:.2f})"
        self.n += 1
        return self._outputs(frame, data)

    def reset(self):
        self.ellipse, self.n, self.mode = None, 0, ""

    # ------------------------------------------------------------ internals
    def _detect(self, data):
        self.detector.segment(data)
        self.ellipse = self.detector.last_ellipse

    @staticmethod
    def _canon(ell):
        """Same ellipse, written with w <= h and angle in [0, 180)."""
        (cx, cy), (w, h), a = ell
        if w > h:
            w, h, a = h, w, a + 90
        return cx, cy, w, h, a % 180

    def _smooth(self, prev, new):
        """Exponential moving average: centre with alpha, shape with shape_alpha
        (the AO's size and shape barely change, so they are smoothed much more)."""
        px, py, pw, ph, pa = self._canon(prev)
        nx, ny, nw, nh, na = self._canon(new)
        if np.hypot(nx - px, ny - py) > self.max_jump * (pw + ph) / 4:
            return prev                                     # implausible jump: ignore this fit
        da = (na - pa + 90) % 180 - 90                      # shortest angle difference
        k, ks = self.alpha, self.shape_alpha
        return ((px + k * (nx - px), py + k * (ny - py)),
                (pw + ks * (nw - pw), ph + ks * (nh - ph)),
                (pa + ks * da) % 180)

    def _outputs(self, frame, data):
        H, W = frame.shape[:2]
        if self.ellipse is None:
            return np.zeros((H, W), np.uint8), None
        ell = Ellipse.scale(self.ellipse, 1 / data.scale)   # back to frame pixels
        return Ellipse.fill(ell, (H, W)).astype(np.uint8) * 255, ell