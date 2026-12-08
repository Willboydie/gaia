"""Colour: hand-made Earth prior, colour clusters and scores (ColourCues), and
Gaussian mixture models (GMMSegmenter: unsupervised; AdaptiveGMM: per-image,
learned from an ellipse)."""
import warnings
from contextlib import contextmanager
from itertools import combinations

import cv2
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

from .parallel import parallel
from .ransac import Ellipse
from .preprocessing import PreprocessData


@contextmanager
def _quiet():
    """The GMMs deliberately stop early (max_iter) for speed and the fit is already
    good enough, so hide sklearn's "did not converge" warning around GMM fits."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        yield


class ColourCues:
    """
    Encapsulated methods for understanding colour
    """

    def __init__(self,

                 # ocean handcrafted features
                 blue_h=(90, 130),
                 sat_min=60,
                 val_min=40,

                 # cloud handcrafted features
                 white_s_max=50,
                 white_v_min=140,
                 cloud_sigma=0.03,
                 cloud_min_blue=0.15,

                 # k-means params
                 n_clusters=6,
                 l_weight=0.5,
                 cluster_step=3,
                 cluster_attempts=2,

                 t=0.5,
                 seed=0):
        """
        blue_h: Custom-defined blue range (min, max) for the blue of the globe
        sat_min: minimum pixel saturation
        val_min: minimum pixel lightness value
        cloud_sigma: Size of the region used to look for blue around a cloud
        cloud_min_blue: fraction of the region that mustt be blue for a white pixel to count as cloud

        n_clusters: k_means n_clusters
        l_weight: k_means how much lightness counts
        cluster_step: the downsampling stride for the k-means algorithm
        cluster_attempts: number of times to run k-means

        t: threshold for standalone baseline
        seed: seed for the rng
        """
        self.blue_h = blue_h
        self.sat_min = sat_min
        self.val_min = val_min
        self.white_s_max = white_s_max
        self.white_v_min = white_v_min
        self.cloud_sigma = cloud_sigma
        self.cloud_min_blue = cloud_min_blue
        self.n_clusters = n_clusters
        self.l_weight = l_weight
        self.seed = seed
        self.cluster_step = cluster_step
        self.cluster_attempts = cluster_attempts
        self.t = t

    def segment(self, data) -> np.ndarray:
        """Colour-only baseline: blue + cloud pixels -> cleaned largest blob."""
        return self.from_probability(self.probability(data), self.t)

    def probability(self, data) -> np.ndarray:
        """P(AO) from the hand-made prior: blue pixels + clouds next to blue."""
        return self.cloud(data, self.blue(data))

    def from_probability(self, p, t) -> np.ndarray:
        """Threshold at t, clean, keep the largest blob (filled)."""
        m = self._clean((p > t).astype(np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        if n <= 1:
            return np.zeros(p.shape, np.uint8)
        blob = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
        cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(blob, cnts, -1, 1, -1)
        return blob * 255

    def blue(self, data:PreprocessData) -> np.ndarray:
        """Returns whether a pixel lies within the hand-craft blue range"""
        # split into hsv channels
        h, s, v = cv2.split(cv2.cvtColor(data.img_wb, cv2.COLOR_BGR2HSV))

        # rename for clarity
        blue_min = self.blue_h[0]
        blue_max = self.blue_h[1]

        # find pixels that fit criteria
        blue_mask = ((h >= blue_min) & 
             (h <= blue_max) & 
             (s >= self.sat_min) & 
             (v >= self.val_min))

        # combine with the padding mask
        combined_mask = (blue_mask & data.valid).astype(np.float32)
        return combined_mask

    def cloud(self, data, blue) -> np.ndarray:
        """
        Blue + bright unsaturated pixels with blue nearby (clouds sit in ocean which is distinct from white from skylights etc.)
        """
        # split into hsv channels
        _, s, v = cv2.split(cv2.cvtColor(data.img_wb, cv2.COLOR_BGR2HSV))

        # apply criteria
        white = ((s < self.white_s_max) &
                 (v > self.white_v_min))
        density = cv2.GaussianBlur(blue, (0, 0), self.cloud_sigma * min(blue.shape))
        return (((blue > 0.5) | (white & (density > self.cloud_min_blue))) & data.valid).astype(np.float32)

    def clusters(self, data) -> list:
        """
        k-means colour clusters (no assumption about the AO's colour)
        """
        F = np.stack([self.l_weight * data.L.astype(np.float32), data.a, data.b], -1)
        st = self.cluster_step
        X = F[::st, ::st][data.valid[::st, ::st]].astype(np.float32)
        k = self.n_clusters
        if len(X) < k * 10:
            return []
        cv2.setRNGSeed(self.seed)
        _, _, centres = cv2.kmeans(X, k, None,
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5),
                                   self.cluster_attempts, cv2.KMEANS_PP_CENTERS)
        lab = ((F.reshape(-1, 1, 3) - centres[None]) ** 2).sum(-1).argmin(1).reshape(data.L.shape)
        return [((lab == c) & data.valid).astype(np.float32) for c in range(k)]

    @staticmethod
    def contrast(prob, data, ell) -> float:
        """Mean prob inside (0.9x) minus in a ring (1.1-1.3x) around the ellipse."""
        inside = Ellipse.fill(ell, prob.shape, 0.9) & data.valid
        ring = Ellipse.ring(ell, prob.shape, 1.1, 1.3) & data.valid
        if not inside.any():
            return 0.0
        return float(prob[inside].mean() - (prob[ring].mean() if ring.any() else 0.0))

    @staticmethod
    def distinctness(data, ell, bins=(4, 8, 8)) -> float:
        """Bhattacharyya distance in [0,1] between Lab colour histograms inside
        and around the ellipse (1 = completely different colours)."""
        if not hasattr(data, "_q"):                           # cache the quantised image
            lab = cv2.cvtColor(data.img_wb, cv2.COLOR_BGR2LAB).astype(np.int32)
            data._q = ((lab[..., 0] * bins[0] // 256) * bins[1]
                       + lab[..., 1] * bins[1] // 256) * bins[2] + lab[..., 2] * bins[2] // 256
        shape, n = data.L.shape, int(np.prod(bins))
        inside = Ellipse.fill(ell, shape, 0.9) & data.valid
        ring = Ellipse.ring(ell, shape, 1.1, 1.3) & data.valid
        if inside.sum() < 20 or ring.sum() < 20:
            return 0.0
        h1 = np.bincount(data._q[inside], minlength=n).astype(np.float64)
        h2 = np.bincount(data._q[ring], minlength=n).astype(np.float64)
        bc = np.sqrt(h1 / h1.sum() * h2 / h2.sum()).sum()
        return float(np.sqrt(max(0.0, 1.0 - bc)))

    # ------------------------------------------------------------ candidates
    def candidates(self, prob, data, ransac, rng, min_r=0.05, thresh=0.5) -> list:
        """Ellipses from the 2 largest blobs of a probability map:
        (a) RANSAC through the VISIBLE part of the outline (handles cut-off AOs),
        (b) hull ellipse + enclosing circle if the blob is fully in view."""
        H, W = prob.shape
        m = self._clean((prob > thresh).astype(np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        out = []
        for i in 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:2]:
            if stats[i, cv2.CC_STAT_AREA] < (min_r * min(H, W)) ** 2:
                continue
            cnts, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
            c = max(cnts, key=cv2.contourArea)[:, 0, :]
            vis = c[data.interior[c[:, 1], c[:, 0]]].astype(np.float32)
            e = ransac.fit(vis, (H, W), rng, tol=0.02, iters=150)
            if e is not None:
                out.append(e)
            if len(vis) > 0.9 * len(c):
                hull = cv2.convexHull(c)
                if len(hull) >= 5:
                    out.append(cv2.fitEllipse(hull))
                (x, y), r = cv2.minEnclosingCircle(c)
                out.append(Ellipse.from_circle(x, y, r))
        return out

    @staticmethod
    def _clean(m):
        """Remove specks, close small gaps."""
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        k = max(3, int(0.04 * min(m.shape)) | 1)
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def features(data, l_weight: float) -> np.ndarray:
    """Per-pixel colour vectors (w*L, a, b) -> (H*W, 3)."""
    return np.stack([l_weight * data.L.astype(np.float64), data.a, data.b], -1).reshape(-1, 3)


def _sample(X, n, rng):
    return X[rng.choice(len(X), min(n, len(X)), replace=False)]


class GMMSegmenter:
    def __init__(self, K=6, t=0.5, smooth=0.01, max_merge=2, max_pixels=5000,
                 l_weight=0.3, seed=42):
        self.K, self.t, self.smooth = K, t, smooth
        self.max_merge, self.max_pixels, self.l_weight, self.seed = max_merge, max_pixels, l_weight, seed

    def segment(self, data) -> np.ndarray:
        """uint8 mask (0/255) at working resolution. t = ROC parameter."""
        return self.from_probability(*self.probability(data), self.t)

    def from_probability(self, p, ao_blob, t) -> np.ndarray:
        """Threshold P(AO) at t; keep the component overlapping the chosen AO region."""
        if ao_blob is None:
            return np.zeros(p.shape, np.uint8)
        n, labels = cv2.connectedComponents((p > t).astype(np.uint8))
        if n <= 1:
            return np.zeros(p.shape, np.uint8)
        overlap = np.bincount(labels.ravel(), weights=ao_blob.ravel())[1:]
        return self._fill(labels == 1 + overlap.argmax()) * 255

    def probability(self, data):
        """P(AO | colour) map and the chosen AO region (or None)."""
        shape, valid = data.L.shape, data.valid
        X = features(data, self.l_weight)
        rng = np.random.default_rng(self.seed)
        gmm = GaussianMixture(self.K, covariance_type="full", init_params="k-means++",
                              n_init=3, reg_covar=1e-6, random_state=self.seed)
        with _quiet():
            gmm.fit(_sample(X[valid.ravel()], self.max_pixels, rng))
        R = gmm.predict_proba(X).reshape(*shape, self.K) * valid[..., None]
        best, ao, ao_blob = -1.0, None, None
        for size in range(1, self.max_merge + 1):
            for S in combinations(range(self.K), size):
                for blob in self._blobs(R[..., list(S)].sum(-1) > 0.5):
                    s = self._ao_score(blob, valid)
                    if s > best:
                        best, ao, ao_blob = s, list(S), blob
        if ao is None:
            return np.zeros(shape, np.float32), None
        p = R[..., ao].sum(-1).astype(np.float32)
        if self.smooth:
            p = cv2.GaussianBlur(p, (0, 0), self.smooth * max(shape))
        return p * valid, ao_blob

    @staticmethod
    def _fill(blob):
        out = blob.astype(np.uint8)
        cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, 1, -1)
        return out

    @classmethod
    def _blobs(cls, m, min_frac=0.005, max_n=5):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        out = []
        for i in 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:max_n]:
            if stats[i, cv2.CC_STAT_AREA] < min_frac * m.size:
                break
            out.append(cls._fill(labels == i) > 0)
        return out

    @staticmethod
    def _ao_score(blob, valid):
        """Roundness (IoU with fitted ellipse) x not touching frame / padding."""
        if blob.mean() > 0.6:
            return 0.0
        cnts, _ = cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        if len(c) < 5:
            return 0.0
        ell = Ellipse.fill(cv2.fitEllipse(c), blob.shape)
        roundness = Ellipse.iou(blob, ell)
        edge = ~cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        pts = c[:, 0, :]
        return roundness * (1 - edge[pts[:, 1], pts[:, 0]].mean())


class AdaptiveGMM:
    """Learn THIS image's AO / background colours from a first estimate."""

    def __init__(self, k_fg=4, k_bg=6, fg_scale=0.85, bg_scale=1.15, max_pixels=3000,
                 l_weight=0.5, reg=4.0, stride=2, max_iter=10, t=0.5, seed=0):
        """stride: probability is evaluated on every stride-th pixel, then upsampled.
        max_iter: EM iterations per GMM fit.
        t: threshold on the learned P(AO) map when turning it into colour blobs
           (candidates) - the same role as the standalone GMM's threshold."""
        self.stride, self.max_iter, self.t = stride, max_iter, t
        self.k_fg, self.k_bg, self.fg_scale, self.bg_scale = k_fg, k_bg, fg_scale, bg_scale
        self.max_pixels, self.l_weight, self.reg, self.seed = max_pixels, l_weight, reg, seed

    def probability(self, data, ell, rng=None, threaded: bool = False):
        """P(AO | colour) per pixel (HxW float32), or None if too few pixels.
        AO colours from inside fg_scale x ell, background from outside bg_scale x ell.
        threaded: fit the two GMMs in parallel."""
        rng = rng if rng is not None else np.random.default_rng(self.seed)
        shape, valid = data.L.shape, data.valid
        fg = Ellipse.fill(ell, shape, self.fg_scale) & valid
        bg = ~Ellipse.fill(ell, shape, self.bg_scale) & valid
        if fg.sum() < 50 or bg.sum() < 50:
            return None
        X = features(data, self.l_weight)
        X_fg = _sample(X[fg.ravel()], self.max_pixels, rng)
        X_bg = _sample(X[bg.ravel()], self.max_pixels, rng)
        with _quiet():                  # warning filters are process-wide: covers the threads too
            g_fg, g_bg = parallel([lambda: self._gmm(self.k_fg).fit(X_fg),
                                   lambda: self._gmm(self.k_bg).fit(X_bg)], threaded)
        # score every `stride`-th pixel, then upsample (colour varies smoothly; much faster)
        st = self.stride
        Xs = X.reshape(*shape, 3)[::st, ::st].reshape(-1, 3)
        llr = np.clip(g_fg.score_samples(Xs) - g_bg.score_samples(Xs), -30, 30)
        p = (1 / (1 + np.exp(-llr))).reshape(shape[0] // st + (shape[0] % st > 0), -1).astype(np.float32)
        if st > 1:
            p = cv2.resize(p, shape[::-1], interpolation=cv2.INTER_LINEAR)
        return p * valid

    def segment(self, data, ell, t=0.5) -> np.ndarray:
        """Standalone given an initial ellipse: threshold the probability."""
        p = self.probability(data, ell)
        return np.zeros(data.L.shape, np.uint8) if p is None else ((p > t) * 255).astype(np.uint8)

    def _gmm(self, k):
        return GaussianMixture(k, covariance_type="full", init_params="k-means++",
                               max_iter=self.max_iter, reg_covar=self.reg, random_state=self.seed)