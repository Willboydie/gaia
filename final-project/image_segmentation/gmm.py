from itertools import combinations

import cv2
import numpy as np
from sklearn.mixture import GaussianMixture


class GMMSegmenter:
    """Unsupervised colour segmentation: cluster this image's colours with a GMM,
    pick the clusters that form the most AO-like region, threshold their probability."""

    def __init__(self, K=6, t=0.5, smooth=0.01, max_merge=2, max_pixels=5000,
                 l_weight=0.3, seed=42):
        self.K, self.t, self.smooth = K, t, smooth
        self.max_merge, self.max_pixels, self.l_weight, self.seed = max_merge, max_pixels, l_weight, seed

    # ------------------------------------------------------------ public
    def segment(self, data) -> np.ndarray:
        """data: PreprocessData -> uint8 mask (0/255) at preprocessing resolution."""
        p, ao_blob = self.probability(data)
        if ao_blob is None:
            return np.zeros(data.L.shape, np.uint8)
        n, labels = cv2.connectedComponents((p > self.t).astype(np.uint8))
        if n <= 1:
            return np.zeros(data.L.shape, np.uint8)
        overlap = np.bincount(labels.ravel(), weights=ao_blob.ravel())[1:]
        return self._fill(labels == 1 + overlap.argmax()) * 255

    def probability(self, data):
        """P(AO | colour) map (HxW float32) and the chosen AO region (bool or None)."""
        shape, valid = data.L.shape, data.valid
        X = np.stack([self.l_weight * data.L.astype(np.float64), data.a, data.b],
                     axis=-1).reshape(-1, 3)

        # 1. cluster this image's colours
        rng = np.random.default_rng(self.seed)
        Xv = X[valid.ravel()]
        gmm = GaussianMixture(self.K, covariance_type="full", init_params="k-means++",
                              n_init=3, reg_covar=1e-6, random_state=self.seed)
        gmm.fit(Xv[rng.choice(len(Xv), min(self.max_pixels, len(Xv)), replace=False)])
        R = gmm.predict_proba(X).reshape(*shape, self.K) * valid[..., None]

        # 2. which clusters (1..max_merge of them) form the most AO-like region?
        best, ao, ao_blob = -1.0, None, None
        for size in range(1, self.max_merge + 1):
            for S in combinations(range(self.K), size):
                for blob in self._blobs(R[..., list(S)].sum(-1) > 0.5):
                    s = self._ao_score(blob, valid)
                    if s > best:
                        best, ao, ao_blob = s, list(S), blob
        if ao is None:
            return np.zeros(shape, np.float32), None

        # 3. their total membership = AO probability, smoothed
        p = R[..., ao].sum(-1).astype(np.float32)
        if self.smooth:
            p = cv2.GaussianBlur(p, (0, 0), self.smooth * max(shape))
        return p * valid, ao_blob

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _fill(blob) -> np.ndarray:
        """Fill holes in a binary region -> uint8 0/1."""
        out = blob.astype(np.uint8)
        cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, 1, -1)
        return out

    @classmethod
    def _blobs(cls, m, min_frac=0.005, max_n=5):
        """Sizeable connected regions of m, largest first, holes filled."""
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        out = []
        for i in 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:max_n]:
            if stats[i, cv2.CC_STAT_AREA] < min_frac * m.size:
                break
            out.append(cls._fill(labels == i) > 0)
        return out

    @staticmethod
    def _ao_score(blob, valid) -> float:
        """Roundness x (not touching the frame/padding). 0 if implausibly large."""
        if blob.mean() > 0.6:
            return 0.0
        cnts, _ = cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        if len(c) < 5:
            return 0.0
        ell = np.zeros(blob.shape, np.uint8)
        cv2.ellipse(ell, cv2.fitEllipse(c), 1, -1)
        roundness = (blob & (ell > 0)).sum() / max((blob | (ell > 0)).sum(), 1)
        edge = ~cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        pts = c[:, 0, :]
        return roundness * (1 - edge[pts[:, 1], pts[:, 0]].mean())