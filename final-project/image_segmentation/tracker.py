"""Real-time AO tracking: full detection once, then cheap per-frame refinement."""
import numpy as np

from .main import CombinedSegmenter
from .preprocessing import Preprocessor
from .ransac import EdgeMap, Ellipse, RansacSegmenter


class AOTracker:
    def __init__(self, detector=None, max_side=480, band=(0.9, 1.1),
                 min_support=0.5, redetect_every=0, seed=0):
        self.detector = detector or CombinedSegmenter(seed=seed)
        self.pre = Preprocessor(max_side=max_side)
        self.ransac = RansacSegmenter(iters=120, seed=seed)    # fewer iterations: seed is good
        self.band, self.min_support, self.redetect_every = band, min_support, redetect_every
        self.ellipse, self.n = None, 0                          # ellipse at working resolution

    def update(self, frame):
        """Returns (mask uint8 0/255 at frame size, ellipse in frame pixels or None)."""
        data = self.pre(frame)
        due = self.redetect_every and self.n % self.redetect_every == 0
        if self.ellipse is None or due:
            self._detect(data)
        else:
            ell = self.ransac._refine_band(data, self.ellipse, self.band, self.ransac_rng())
            if EdgeMap(data).support(ell) >= self.min_support:
                self.ellipse = ell                              # tracked
            else:
                self._detect(data)                              # lost it: full search
        self.n += 1
        return self._outputs(frame, data)

    def _detect(self, data):
        self.detector.segment(data)
        self.ellipse = self.detector.last_ellipse

    def ransac_rng(self):
        return np.random.default_rng(self.n)

    def _outputs(self, frame, data):
        H, W = frame.shape[:2]
        if self.ellipse is None:
            return np.zeros((H, W), np.uint8), None
        ell = Ellipse.scale(self.ellipse, 1 / data.scale)       # back to frame pixels
        return Ellipse.fill(ell, (H, W)).astype(np.uint8) * 255, ell