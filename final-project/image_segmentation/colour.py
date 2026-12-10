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
    """
    The GMMs deliberately stop early (max_iter) for speed and the fit is already good enough,
    so hide sklearn's "did not converge" warning around GMM fits
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        yield


# colour cues ==============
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
        Args:
            blue_h: custom-defined hue range (min, max) for the blue of the globe
            sat_min: minimum pixel saturation
            val_min: minimum pixel lightness value

            white_s_max: maximum saturation for a pixel to count as white
            white_v_min: minimum lightness for a pixel to count as white
            cloud_sigma: size of the region used to look for blue around a cloud
            cloud_min_blue: fraction of the region that must be blue for a white pixel to count as cloud

            n_clusters: k-means number of clusters
            l_weight: k-means how much lightness counts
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
        """
        Colour-only baseline: blue + cloud pixels -> cleaned largest blob
        """
        return self.from_probability(self.probability(data), self.t)

    def probability(self, data) -> np.ndarray:
        """
        P(AO) from the hand-made prior: blue pixels + clouds next to blue
        """
        return self.cloud(data, self.blue(data))

    def from_probability(self, p, t) -> np.ndarray:
        """
        Threshold at t, clean, and keep the largest blob (filled)
        """
        # threshold and clean
        mask = self._clean((p > t).astype(np.uint8))

        # fail safely if there are no blobs
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n_labels <= 1: return np.zeros(p.shape, np.uint8)

        # keep the largest blob (label 0 is the background, so skip it)
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        blob = (labels == largest_label).astype(np.uint8)

        # fill any holes in the blob
        contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(blob, contours, -1, 1, -1)
        return blob * 255

    def blue(self, data:PreprocessData) -> np.ndarray:
        """
        Returns whether a pixel lies within the hand-crafted blue range
        """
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
        Blue + bright unsaturated pixels with blue nearby (clouds sit in ocean, which is distinct from white from skylights etc.)
        """
        # split into hsv channels
        _, s, v = cv2.split(cv2.cvtColor(data.img_wb, cv2.COLOR_BGR2HSV))

        # find white pixels
        white = ((s < self.white_s_max) &
                 (v > self.white_v_min))

        # how much blue is nearby each pixel
        blur_sigma = self.cloud_sigma * min(blue.shape)
        blue_density = cv2.GaussianBlur(blue, (0, 0), blur_sigma)

        # blue pixels, plus white pixels surrounded by enough blue
        is_blue = blue > 0.5
        is_cloud = white & (blue_density > self.cloud_min_blue)
        return ((is_blue | is_cloud) & data.valid).astype(np.float32)

    def clusters(self, data) -> list:
        """
        k-means colour clusters (no assumption about the AO's colour)
        """
        # per-pixel colour features (weighted lightness, a, b)
        features_map = np.stack([self.l_weight * data.L.astype(np.float32), data.a, data.b], -1)

        # sample every cluster_step-th valid pixel (much faster, and the clusters barely change)
        step = self.cluster_step
        samples = features_map[::step, ::step][data.valid[::step, ::step]].astype(np.float32)

        # fail safely if there are too few pixels to cluster
        k = self.n_clusters
        if len(samples) < k * 10: return []

        # run k-means
        cv2.setRNGSeed(self.seed)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
        _, _, centres = cv2.kmeans(samples, k, None, criteria,
                                   self.cluster_attempts, cv2.KMEANS_PP_CENTERS)

        # assign every pixel (not just the samples) to its nearest centre
        squared_distances = ((features_map.reshape(-1, 1, 3) - centres[None]) ** 2).sum(-1)
        cluster_map = squared_distances.argmin(1).reshape(data.L.shape)

        # one evidence map per cluster
        return [((cluster_map == c) & data.valid).astype(np.float32) for c in range(k)]

    @staticmethod
    def contrast(prob, data, ell) -> float:
        """
        Mean prob inside (0.9x) the ellipse minus the mean in a ring (1.1-1.3x) around it
        """
        inside = Ellipse.fill(ell, prob.shape, 0.9) & data.valid
        ring = Ellipse.ring(ell, prob.shape, 1.1, 1.3) & data.valid

        # fail safely if the ellipse is entirely off the image
        if not inside.any(): return 0.0

        # if the ring lies off the image, treat the surroundings as 0
        mean_ring = prob[ring].mean() if ring.any() else 0.0
        return float(prob[inside].mean() - mean_ring)

    @staticmethod
    def distinctness(data, ell, bins=(4, 8, 8)) -> float:
        """
        Hellinger distance in [0, 1] between Lab colour histograms inside and around the ellipse (1 = completely different colours)
        Args:
            bins: histogram bins for (L, a, b)
        """
        # cache the quantised image (one colour-bin index per pixel) on the data
        if not hasattr(data, "_q"):
            lab = cv2.cvtColor(data.img_wb, cv2.COLOR_BGR2LAB).astype(np.int32)
            l_bin = lab[..., 0] * bins[0] // 256
            a_bin = lab[..., 1] * bins[1] // 256
            b_bin = lab[..., 2] * bins[2] // 256
            data._q = (l_bin * bins[1] + a_bin) * bins[2] + b_bin

        # regions inside and around the ellipse
        shape = data.L.shape
        n_bins = int(np.prod(bins))
        inside = Ellipse.fill(ell, shape, 0.9) & data.valid
        ring = Ellipse.ring(ell, shape, 1.1, 1.3) & data.valid

        # too few pixels for a meaningful histogram
        if inside.sum() < 20 or ring.sum() < 20: return 0.0

        # count how many pixels fall in each colour bin, inside vs in the ring
        hist_inside = np.bincount(data._q[inside], minlength=n_bins).astype(np.float64)
        hist_ring = np.bincount(data._q[ring], minlength=n_bins).astype(np.float64)

        # bhattacharyya coefficient of the normalised histograms (1 = identical, 0 = no overlap)
        overlap = np.sqrt(hist_inside / hist_inside.sum() * hist_ring / hist_ring.sum()).sum()

        # turn the overlap into a hellinger distance (0 = same, 1 = completely different)
        return float(np.sqrt(max(0.0, 1.0 - overlap)))

    def candidates(self, prob, data, ransac, rng, min_r=0.05, thresh=0.5) -> list:
        """
        Ellipses from the 2 largest blobs of a probability map:
            (a) RANSAC through the VISIBLE part of the outline (handles cut-off AOs)
            (b) hull ellipse + enclosing circle if the blob is fully in view
        Args:
            min_r: blobs smaller than a circle of min_r x the image's short side are ignored
            thresh: threshold on prob for a pixel to count as part of a blob
        """
        image_height, image_width = prob.shape

        # threshold and clean the probability map, then split it into blobs
        mask = self._clean((prob > thresh).astype(np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)

        # the 2 largest blobs (label 0 is the background, so skip it)
        largest_labels = 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:2]

        ellipses = []
        for label in largest_labels:
            # skip blobs that are too small to be the AO
            if stats[label, cv2.CC_STAT_AREA] < (min_r * min(image_height, image_width)) ** 2: continue

            # the blob's outline
            contours, _ = cv2.findContours((labels == label).astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_NONE)
            outline = max(contours, key=cv2.contourArea)[:, 0, :]

            # (a) RANSAC through the part of the outline away from the frame edge / padding
            visible = outline[data.interior[outline[:, 1], outline[:, 0]]].astype(np.float32)
            ellipse = ransac.fit(visible, (image_height, image_width), rng, tol=0.02, iters=150)
            if ellipse is not None: ellipses.append(ellipse)

            # (b) if (almost) all of the blob is in view, also fit its hull and enclosing circle
            if len(visible) > 0.9 * len(outline):
                hull = cv2.convexHull(outline)
                if len(hull) >= 5: ellipses.append(cv2.fitEllipse(hull))     # fitEllipse needs 5+ points
                (x, y), radius = cv2.minEnclosingCircle(outline)
                ellipses.append(Ellipse.from_circle(x, y, radius))
        return ellipses

    @staticmethod
    def _clean(mask):
        """
        Remove specks and close small gaps
        """
        # remove specks
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        # close gaps up to ~4% of the image's short side (kernel size forced odd, at least 3)
        kernel_size = max(3, int(0.04 * min(mask.shape)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


# gmm helpers ==============
def features(data, l_weight: float) -> np.ndarray:
    """
    Per-pixel colour vectors (w*L, a, b) -> (H*W, 3)
    """
    return np.stack([l_weight * data.L.astype(np.float64), data.a, data.b], -1).reshape(-1, 3)


def _sample(X, n, rng):
    """
    Up to n random rows of X, without replacement
    """
    return X[rng.choice(len(X), min(n, len(X)), replace=False)]


# unsupervised gmm ==============
class GMMSegmenter:
    """
    Standalone colour segmenter: clusters the whole image's colours with a GMM, then picks the
    combination of clusters that forms the roundest blob not touching the frame edge
    """

    def __init__(self,
                 K=6,
                 t=0.5,
                 smooth=0.01,
                 max_merge=2,
                 max_pixels=5000,
                 l_weight=0.3,
                 seed=42):
        """
        Args:
            K: number of GMM components
            t: threshold on P(AO) (ROC parameter)
            smooth: blur on the P(AO) map, as a fraction of the image's long side (0 = none)
            max_merge: the AO may be made of up to this many components (e.g. ocean + land)
            max_pixels: number of pixels sampled to fit the GMM
            l_weight: how much lightness counts
            seed: seed for the rngs
        """
        self.K = K
        self.t = t
        self.smooth = smooth
        self.max_merge = max_merge
        self.max_pixels = max_pixels
        self.l_weight = l_weight
        self.seed = seed

    def segment(self, data) -> np.ndarray:
        """
        uint8 mask (0/255) at working resolution. t = ROC parameter
        """
        return self.from_probability(*self.probability(data), self.t)

    def from_probability(self, p, ao_blob, t) -> np.ndarray:
        """
        Threshold P(AO) at t and keep the component overlapping the chosen AO region
        """
        # fail safely if no AO region was chosen
        if ao_blob is None: return np.zeros(p.shape, np.uint8)

        # fail safely if nothing passes the threshold
        n_labels, labels = cv2.connectedComponents((p > t).astype(np.uint8))
        if n_labels <= 1: return np.zeros(p.shape, np.uint8)

        # keep the component that overlaps the AO region most (label 0 is the background, so skip it)
        overlap = np.bincount(labels.ravel(), weights=ao_blob.ravel())[1:]
        best_label = 1 + overlap.argmax()
        return self._fill(labels == best_label) * 255

    def probability(self, data):
        """
        P(AO | colour) map and the chosen AO region (or None)
        """
        # rename for clarity
        shape = data.L.shape
        valid = data.valid

        # fit a GMM to a sample of the valid pixels' colours
        X = features(data, self.l_weight)
        rng = np.random.default_rng(self.seed)
        gmm = GaussianMixture(self.K, covariance_type="full", init_params="k-means++",
                              n_init=3, reg_covar=1e-6, random_state=self.seed)
        with _quiet():
            gmm.fit(_sample(X[valid.ravel()], self.max_pixels, rng))

        # probability of each pixel belonging to each component (HxWxK)
        responsibilities = gmm.predict_proba(X).reshape(*shape, self.K) * valid[..., None]

        # try every single component and every combination up to max_merge, keeping the most AO-like blob
        best_score = -1.0
        best_components = None
        best_blob = None
        for size in range(1, self.max_merge + 1):
            for components in combinations(range(self.K), size):
                combined = responsibilities[..., list(components)].sum(-1)
                for blob in self._blobs(combined > 0.5):
                    score = self._ao_score(blob, valid)
                    if score > best_score:
                        best_score = score
                        best_components = list(components)
                        best_blob = blob

        # fail safely if no blob was found
        if best_components is None: return np.zeros(shape, np.float32), None

        # P(AO) = total probability of the chosen components, optionally smoothed
        p = responsibilities[..., best_components].sum(-1).astype(np.float32)
        if self.smooth: p = cv2.GaussianBlur(p, (0, 0), self.smooth * max(shape))
        return p * valid, best_blob

    @staticmethod
    def _fill(blob):
        """
        Fill the holes in a blob (returns a uint8 0/1 mask)
        """
        filled = blob.astype(np.uint8)
        contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(filled, contours, -1, 1, -1)
        return filled

    @classmethod
    def _blobs(cls, mask, min_frac=0.005, max_n=5):
        """
        The max_n largest blobs of a mask (holes filled), ignoring any smaller than min_frac of the image
        """
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))

        # largest first (label 0 is the background, so skip it)
        largest_labels = 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:max_n]

        blobs = []
        for label in largest_labels:
            # every remaining blob is smaller still, so stop
            if stats[label, cv2.CC_STAT_AREA] < min_frac * mask.size: break
            blobs.append(cls._fill(labels == label) > 0)
        return blobs

    @staticmethod
    def _ao_score(blob, valid):
        """
        Roundness (IoU with fitted ellipse) x fraction of the outline not touching the frame / padding
        """
        # a blob covering most of the image is the background
        if blob.mean() > 0.6: return 0.0

        # fail safely if the outline is too short to fit an ellipse (needs 5+ points)
        contours, _ = cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        outline = max(contours, key=cv2.contourArea)
        if len(outline) < 5: return 0.0

        # how well the blob matches its own fitted ellipse
        fitted = Ellipse.fill(cv2.fitEllipse(outline), blob.shape)
        roundness = Ellipse.iou(blob, fitted)

        # fraction of the outline lying on the frame edge / padding
        near_edge = ~cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        points = outline[:, 0, :]
        frac_on_edge = near_edge[points[:, 1], points[:, 0]].mean()
        return roundness * (1 - frac_on_edge)


# adaptive gmm ==============
class AdaptiveGMM:
    """
    Learn THIS image's AO / background colours from a first estimate
    """

    def __init__(self,
                 k_fg=4,
                 k_bg=6,
                 fg_scale=0.85,
                 bg_scale=1.15,
                 max_pixels=3000,
                 l_weight=0.5,
                 reg=4.0,
                 stride=2,
                 max_iter=10,
                 t=0.5,
                 seed=0):
        """
        Args:
            k_fg: number of GMM components for the AO's colours
            k_bg: number of GMM components for the background's colours
            fg_scale: AO colours are learned from inside fg_scale x the ellipse
            bg_scale: background colours are learned from outside bg_scale x the ellipse
            max_pixels: number of pixels sampled to fit each GMM
            l_weight: how much lightness counts
            reg: covariance regularisation added to each GMM component
            stride: probability is evaluated on every stride-th pixel, then upsampled
            max_iter: EM iterations per GMM fit
            t: threshold on the learned P(AO) map when turning it into colour blobs (candidates),
               the same role as the standalone GMM's threshold
            seed: seed for the rngs
        """
        self.k_fg = k_fg
        self.k_bg = k_bg
        self.fg_scale = fg_scale
        self.bg_scale = bg_scale
        self.max_pixels = max_pixels
        self.l_weight = l_weight
        self.reg = reg
        self.stride = stride
        self.max_iter = max_iter
        self.t = t
        self.seed = seed

    def probability(self, data, ell, rng=None, threaded: bool = False):
        """
        P(AO | colour) per pixel (HxW float32), or None if too few pixels
        AO colours come from inside fg_scale x ell, background from outside bg_scale x ell
        Args:
            threaded: fit the two GMMs in parallel
        """
        # setup
        if rng is None: rng = np.random.default_rng(self.seed)
        shape = data.L.shape
        valid = data.valid

        # training regions: well inside the ellipse is AO, well outside is background
        # (the ring in between is skipped, as a slightly-wrong ellipse would mislabel it)
        foreground = Ellipse.fill(ell, shape, self.fg_scale) & valid
        background = ~Ellipse.fill(ell, shape, self.bg_scale) & valid

        # fail safely if either region is too small to learn from
        if foreground.sum() < 50 or background.sum() < 50: return None

        # sample the colours of each region
        X = features(data, self.l_weight)
        X_fg = _sample(X[foreground.ravel()], self.max_pixels, rng)
        X_bg = _sample(X[background.ravel()], self.max_pixels, rng)

        # fit one GMM per region
        with _quiet():                  # warning filters are process-wide: covers the threads too
            gmm_fg, gmm_bg = parallel([lambda: self._gmm(self.k_fg).fit(X_fg),
                                       lambda: self._gmm(self.k_bg).fit(X_bg)], threaded)

        # score every stride-th pixel, then upsample (colour varies smoothly; much faster)
        stride = self.stride
        X_strided = X.reshape(*shape, 3)[::stride, ::stride].reshape(-1, 3)

        # log-likelihood ratio -> sigmoid gives P(AO | colour)
        log_ratio = np.clip(gmm_fg.score_samples(X_strided) - gmm_bg.score_samples(X_strided), -30, 30)
        strided_rows = shape[0] // stride + (shape[0] % stride > 0)
        p = (1 / (1 + np.exp(-log_ratio))).reshape(strided_rows, -1).astype(np.float32)

        # back to full resolution
        if stride > 1: p = cv2.resize(p, shape[::-1], interpolation=cv2.INTER_LINEAR)
        return p * valid

    def segment(self, data, ell, t=0.5) -> np.ndarray:
        """
        Standalone given an initial ellipse: threshold the probability
        """
        p = self.probability(data, ell)

        # fail safely if no model was fitted
        if p is None: return np.zeros(data.L.shape, np.uint8)
        return ((p > t) * 255).astype(np.uint8)

    def _gmm(self, k):
        """
        An unfitted GMM with k components and this model's settings
        """
        return GaussianMixture(k, covariance_type="full", init_params="k-means++",
                               max_iter=self.max_iter, reg_covar=self.reg, random_state=self.seed)