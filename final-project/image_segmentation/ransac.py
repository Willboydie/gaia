from enum import Enum, auto

import cv2
import numpy as np


# enums ==============
class CandidateSource(Enum):
    COMBINED = auto()   # Hough circles + RANSAC ellipses on edge chains
    HOUGH = auto()      # Hough circles only
    RANSAC = auto()     # RANSAC ellipses on edge chains only


# ellipse helpers ==============
class Ellipse:
    """
    Helper class for ellipse geometry logic
    """
    @staticmethod
    def fill(ell, shape, scale: float = 1.0) -> np.ndarray:
        """
        Boolean HxW mask of the ellipse (optionally scaled about its centre)
        """
        (cx, cy), (w, h), angle = ell
        mask = np.zeros(shape, np.uint8)
        cv2.ellipse(mask, ((float(cx), float(cy)), (float(w * scale), float(h * scale)),
                           float(angle)), 1, -1)
        return mask.astype(bool)

    @staticmethod
    def ring(ell, shape, inner: float, outer: float) -> np.ndarray:
        """
        Boolean HxW mask of the band between inner x and outer x the ellipse
        """
        return Ellipse.fill(ell, shape, outer) & ~Ellipse.fill(ell, shape, inner)

    @staticmethod
    def from_circle(x, y, r):
        """
        Circle (centre x, y, radius r) as an ellipse
        """
        return ((float(x), float(y)), (2.0 * r, 2.0 * r), 0.0)

    @staticmethod
    def radius(ell) -> float:
        """
        Mean semi-axis
        """
        return (ell[1][0] + ell[1][1]) / 4.0

    @staticmethod
    def scale(ell, s: float):
        """
        Scale the whole ellipse (centre and axes) by s, e.g. to change resolution
        """
        (cx, cy), (w, h), angle = ell
        return ((cx * s, cy * s), (w * s, h * s), angle)

    @staticmethod
    def plausible(ell, shape, min_r=0.05, max_aspect=1.7, max_axis=3.0) -> bool:
        """
        Sane size, aspect ratio and position for an AO
        """
        (cx, cy), (w, h), _ = ell
        H, W = shape

        # reject broken ellipses (nan / inf / zero-size)
        if not np.all(np.isfinite([cx, cy, w, h])) or min(w, h) <= 0: return False

        # short and long semi-axes
        short_axis, long_axis = sorted((w / 2, h / 2))

        return (short_axis >= min_r * min(H, W)                # not too small
                and long_axis <= max_axis * max(H, W)          # not absurdly big
                and long_axis / short_axis <= max_aspect       # not too stretched
                and -W <= cx <= 2 * W                          # centre at most one image-width off-screen
                and -H <= cy <= 2 * H)                         # centre at most one image-height off-screen

    @staticmethod
    def dist(pts: np.ndarray, ell) -> np.ndarray:
        """
        Approximate distance (px) from points (N, 2: x, y) to the outline
        """
        (cx, cy), (w, h), angle = ell
        a = w / 2.0
        b = h / 2.0
        t = np.deg2rad(angle)

        # move the points into the ellipse's own frame (centred, unrotated)
        dx = pts[:, 0] - cx
        dy = pts[:, 1] - cy
        x = dx * np.cos(t) + dy * np.sin(t)
        y = -dx * np.sin(t) + dy * np.cos(t)

        # normalised radius is 1 on the outline; scale the error back to pixels
        return np.abs(np.sqrt((x / a) ** 2 + (y / b) ** 2) - 1.0) * min(a, b)

    @staticmethod
    def coverage(pts: np.ndarray, ell, bins: int = 180) -> int:
        """
        Number of angular bins (around the centre) containing a point
        """
        if len(pts) == 0: return 0
        (cx, cy), _, _ = ell

        # angle of each point around the centre -> which of the bins it falls in
        angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
        bin_hit = np.zeros(bins, bool)
        bin_hit[((angles + np.pi) / (2 * np.pi) * bins).astype(int) % bins] = True
        return int(bin_hit.sum())

    @staticmethod
    def outline(ell, n: int = 180):
        """
        n points on the outline + their parameter t
        """
        (cx, cy), (w, h), angle = ell
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        a = w / 2
        b = h / 2
        r = np.deg2rad(angle)

        # point on an axis-aligned ellipse, rotated by the angle and moved to the centre
        x = cx + a * np.cos(t) * np.cos(r) - b * np.sin(t) * np.sin(r)
        y = cy + a * np.cos(t) * np.sin(r) + b * np.sin(t) * np.cos(r)
        return x, y, t

    @staticmethod
    def iou(a: np.ndarray, b: np.ndarray) -> float:
        """
        Intersection over union of two boolean masks
        """
        union = (a | b).sum()
        return float((a & b).sum() / union) if union else 0.0

    @staticmethod
    def of_mask(mask: np.ndarray):
        """
        Ellipse fitted to a mask's largest region, or None
        """
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        if not contours: return None
        largest = max(contours, key=cv2.contourArea)
        return cv2.fitEllipse(largest) if len(largest) >= 5 else None


# edge support ==============
class EdgeMap:
    """
    Tolerant, orientation-aware edge support for an ellipse: how much of
    its VISIBLE outline has a nearby edge running along it
    """

    def __init__(self, data, tol=0.04, cos_min=0.85, min_visible=0.25):
        """
        Args:
            data: the preprocessing data
            tol: an edge counts if it is within tol x the radius of the outline (at least 1.5 px)
            cos_min: the edge's gradient must be within ~30 degrees of the outline's normal
            min_visible: below this fraction of the outline visible, support is 0
        """
        self.tol = tol
        self.cos_min = cos_min
        self.min_visible = min_visible
        self.interior = data.interior
        self.gx = data.gx
        self.gy = data.gy

        # distance from every pixel to its nearest edge pixel, and which edge pixel that is
        not_edge = (data.edges == 0).astype(np.uint8)
        self.dist, self.lab = cv2.distanceTransformWithLabels(
            not_edge, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        self.yx = np.argwhere(not_edge == 0)          # label k -> nearest edge pixel yx[k-1]

    def support(self, ell) -> float:
        """
        Fraction of the visible outline with an edge within tol * radius whose gradient
        is ~normal to the outline. Outline off-image / on padding is neither support nor penalty
        """
        # fail safely if there are no edges at all
        if len(self.yx) == 0: return 0.0

        # points around the outline, keeping only those on the image's usable interior
        x, y, t = Ellipse.outline(ell)
        H, W = self.interior.shape
        visible = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        visible[visible] = self.interior[y[visible].astype(int), x[visible].astype(int)]

        # too little of the outline is visible to judge it
        if visible.mean() < self.min_visible: return 0.0

        # outward normal of the outline at each visible point
        (_, _), (w, h), angle = ell
        a = w / 2
        b = h / 2
        r = np.deg2rad(angle)
        xi = x[visible].astype(int)
        yi = y[visible].astype(int)
        normal_x_unrot = np.cos(t[visible]) / a
        normal_y_unrot = np.sin(t[visible]) / b
        normal_x = normal_x_unrot * np.cos(r) - normal_y_unrot * np.sin(r)
        normal_y = normal_x_unrot * np.sin(r) + normal_y_unrot * np.cos(r)

        # gradient at the nearest edge pixel to each outline point
        nearest_edge = self.yx[self.lab[yi, xi] - 1]
        gx = self.gx[nearest_edge[:, 0], nearest_edge[:, 1]]
        gy = self.gy[nearest_edge[:, 0], nearest_edge[:, 1]]

        # |cos| of the angle between that gradient and the outline's normal
        cos = np.abs(gx * normal_x + gy * normal_y) / (np.hypot(gx, gy) * np.hypot(normal_x, normal_y) + 1e-9)

        # supported = an edge is close enough AND runs along the outline
        tol = max(1.5, self.tol * Ellipse.radius(ell))
        return float(((self.dist[yi, xi] <= tol) & (cos >= self.cos_min)).mean())


# RANSAC segmenter ==============
class RansacSegmenter:
    """
    Edges -> candidate ellipses (Hough + edge chains) -> best by edge support
    -> RANSAC refinement around it.

    Building blocks (usable on their own or in series):
      fit(pts, ...)          robust ellipse through points (RANSAC + coverage)
      refine(data, ell)      re-fit ell to outline-like edges in a band around it
      candidates(data)       Hough circles + edge-chain ellipses
      segment(data)          standalone: all of the above -> filled ellipse mask
    """

    def __init__(self,
                 # RANSAC fitting
                 iters=300,
                 tol=0.01,
                 keep=0.95,
                 max_score_pts=800,

                 # refinement
                 band=(0.85, 1.2),
                 polish_band=(0.95, 1.05),
                 radial_cos=0.8,

                 # candidate generation
                 hough_param2=0.5,
                 n_hough=8,
                 n_chains=15,
                 chain_min=0.3,

                 # plausible ellipses
                 min_r=0.05,
                 max_r=0.6,
                 max_aspect=1.7,

                 scale=1.0,
                 seed=0):
        """
        Args:
            iters: number of RANSAC hypotheses per fit
            tol: a point is an inlier if it is within tol x the radius of the outline
            keep: of the hypotheses scoring >= keep x the best coverage, the largest wins
            max_score_pts: hypotheses are scored on a random subset of at most this many points (speed)

            band: (min, max) first refinement pass: edges within this range x the ellipse
            polish_band: (min, max) second, tighter refinement pass
            radial_cos: an edge point is only used if its gradient points ~radially (|cos| >= this)

            hough_param2: Hough circle "perfectness" threshold (higher = fewer, rounder circles)
            n_hough: maximum number of Hough circles kept
            n_chains: number of longest edge chains fitted
            chain_min: a chain must be at least chain_min x the image's short side long

            min_r: smallest semi-axis, as a fraction of the image's short side
            max_r: largest Hough radius, as a fraction of the image's short side
            max_aspect: maximum long / short axis ratio

            scale: output mask = the found ellipse grown/shrunk by this (ROC knob)
            seed: seed for the rng
        """
        self.iters = iters
        self.tol = tol
        self.keep = keep
        self.max_score_pts = max_score_pts
        self.band = band
        self.polish_band = polish_band
        self.radial_cos = radial_cos
        self.hough_param2 = hough_param2
        self.n_hough = n_hough
        self.n_chains = n_chains
        self.chain_min = chain_min
        self.min_r = min_r
        self.max_r = max_r
        self.max_aspect = max_aspect
        self.scale = scale
        self.seed = seed
        self.last_ellipse = None

    # ------------------------------------------------------------ standalone
    def segment(self, data) -> np.ndarray:
        """
        uint8 mask (0/255) at working resolution; ellipse in self.last_ellipse
        """
        rng = np.random.default_rng(self.seed)

        # find candidate AOs
        cands = self.candidates(data, rng)
        self.last_ellipse = None

        # fallback for if no candidates were found
        if not cands: return np.zeros(data.L.shape, np.uint8)

        # find the best candidate (most of its outline on edges) and refine it
        emap = EdgeMap(data)
        best_ellipse = max(cands, key=emap.support)
        self.last_ellipse = self.refine(data, best_ellipse, rng)

        # return the ellipse as a mask
        mask = Ellipse.fill(self.last_ellipse, data.L.shape, self.scale) & data.valid
        return mask.astype(np.uint8) * 255

    # ------------------------------------------------------------ candidates
    def candidates(self, data, rng=None, criteria: CandidateSource = CandidateSource.COMBINED) -> list:
        """
        Candidate ellipses from the chosen source(s), plausible ones only
        """
        rng = rng if rng is not None else np.random.default_rng(self.seed)

        # data validation
        if not isinstance(criteria, CandidateSource):
            raise ValueError(f"criteria must be a CandidateSource, got {criteria!r}")

        # find candidates based on criteria methods
        if criteria == CandidateSource.COMBINED:
            methods = [
                self.hough, # useful for finding partially occluded AOs
                self.chains # allows elipses to be found too
                ]
        elif criteria == CandidateSource.HOUGH:
            methods = [self.hough]
        elif criteria == CandidateSource.RANSAC:
            methods = [self.chains]
        else:
            raise ValueError(f"unhandled candidate source: {criteria!r}")

        # run each method and keep only plausible ellipses
        cands = [cand for method in methods for cand in method(data, rng)]
        return [e for e in cands if self.plausible(e, data.L.shape)]

    def hough(self, data, rng=None) -> list:
        """
        Circles from Hough (gradient-direction voting) -> ellipses (cached per image)
        """
        # prevent hough from running multiple times on the same image by caching the data
        if getattr(data, "_hough", None) is not None: return list(data._hough)

        # run the hough circle transform
        H, W = data.contrast.shape
        circles = cv2.HoughCircles(
            cv2.GaussianBlur(data.contrast, (0, 0), 2),
            cv2.HOUGH_GRADIENT_ALT,
            1.5,                                        # accumulator resolution
            0.1 * min(H, W),                            # minimum distance between circle centres
            param1=150,                                 # Canny upper threshold
            param2=self.hough_param2,                   # circle "perfectness" threshold
            minRadius=int(self.min_r * min(H, W)),
            maxRadius=int(self.max_r * min(H, W))
            )

        # save the data (at most n_hough circles, as ellipses)
        if circles is None:
            data._hough = []
        else:
            data._hough = [Ellipse.from_circle(*xyr) for xyr in circles[0][:self.n_hough]]
        return list(data._hough)

    def chains(self, data, rng) -> list:
        """
        The AO outline is usually one of the longest smooth curves: robust
        ellipse fits to the longest connected edge chains
        """
        H, W = data.edges.shape

        # fill gaps in the edge detection (as canny edge detection can leave 1-pixel gaps)
        closed_edges = cv2.morphologyEx(data.edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

        # group edge pixels into chains (including pixels touching at a corner)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(closed_edges, connectivity=8)

        out = []

        # take the n_chains longest chains
        longest = 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:self.n_chains]
        for i in longest:
            # skip chains which are too short or too flat for an elipse to fit inside
            box_w = stats[i, cv2.CC_STAT_WIDTH]
            box_h = stats[i, cv2.CC_STAT_HEIGHT]
            too_short = stats[i, cv2.CC_STAT_AREA] < self.chain_min * min(H, W)
            too_flat = min(box_w, box_h) < self.min_r * min(H, W)
            if too_short or too_flat: continue

            # get the points in the chain
            ys, xs = np.nonzero(labels == i)
            pts = np.column_stack([xs, ys]).astype(np.float32)

            # subsample 1500 points for efficiency
            if len(pts) > 1500:
                pts = pts[rng.choice(len(pts), 1500, replace=False)]

            # apply RANSAC to find the correct elipse
            ell = self.fit(pts, (H, W), rng, tol=0.02, iters=80)
            if ell is not None:
                out.append(ell)
        return out

    # ------------------------------------------------------------ fitting
    def fit(self, pts, shape, rng, tol=None, iters=None, ref=None, band=None):
        """
        RANSAC ellipse through pts (N, 2). Hypotheses are scored by angular coverage of
        their inliers (one continuous outline beats scattered clutter); of near-best ones
        (>= keep * best) the LARGEST wins (outer silhouette beats inner shading rings).
        Then refit on inliers.

        All hypotheses are generated and scored at once (vectorised): each is
        the conic through 5 random points (non-ellipses are discarded).

        Args:
            pts: the data to fit to
            shape: (H, W) of the working image
            rng: random number generator
            tol: a point agrees with an ellipse if it is within tol x the radius
            iters: number of RANSAC iterations
            ref: if given, only accept sizes within band x size(ref)
            band: (min, max) size range relative to ref
        """
        # set default values
        tol = self.tol if tol is None else tol
        iters = self.iters if iters is None else iters

        # a fit is meaningless below around 20 points
        if len(pts) < 20: return None

        # enforce correct datatype
        pts = np.asarray(pts, np.float64)

        # random subset for scoring guesses (smaller for efficiency)
        if len(pts) <= self.max_score_pts:
            scoring_pts = pts
        else:
            scoring_pts = pts[rng.choice(len(pts), self.max_score_pts, replace=False)]

        # generate guesses
        hypotheses = self._hypotheses(scoring_pts, iters, rng)
        if len(hypotheses) == 0: return None
        centre_x, centre_y, semi_a, semi_b, theta = hypotheses.T

        # throw out implausible guesses
        H, W = shape
        short_axis = np.minimum(semi_a, semi_b)
        long_axis = np.maximum(semi_a, semi_b)
        is_plausible = (
            (short_axis >= self.min_r * min(H, W)) &    # short semi-axis at least 5% of the short side of the image
            (long_axis <= 3.0 * max(H, W)) &            # long semi-axis at most 3x the long side of the image
            (long_axis / short_axis <= self.max_aspect) &   # at most 1.7x longer than wide
            (centre_x >= -W) &                          # centre no further left than one image-width off-screen
            (centre_x <= 2 * W) &                       # centre no further right than one image-width off-screen
            (centre_y >= -H) &                          # centre no more than one image-height above the screen
            (centre_y <= 2 * H)                         # centre no more than one image-height below screen
            )

        # throw out guesses whose size is too far from the reference (if one is provided)
        if ref is not None:
            size_ratio = (semi_a + semi_b) / 2 / Ellipse.radius(ref)
            is_plausible &= (size_ratio >= band[0]) & (size_ratio <= band[1])

        # throw out guesses, and fail if no more guesses remain
        centre_x = centre_x[is_plausible]
        centre_y = centre_y[is_plausible]
        semi_a = semi_a[is_plausible]
        semi_b = semi_b[is_plausible]
        theta = theta[is_plausible]
        if len(centre_x) == 0: return None

        # score guesses: one row per hypothesis, one column per scoring point
        # 1. move every point into each hypothesis' own frame (centred, unrotated)
        dx = scoring_pts[None, :, 0] - centre_x[:, None]
        dy = scoring_pts[None, :, 1] - centre_y[:, None]
        cos_t = np.cos(theta)[:, None]
        sin_t = np.sin(theta)[:, None]
        x_rot = dx * cos_t + dy * sin_t
        y_rot = -dx * sin_t + dy * cos_t

        # 2. distance of each point from each outline -> inliers
        normalised_radius = np.sqrt((x_rot / semi_a[:, None]) ** 2 + (y_rot / semi_b[:, None]) ** 2)
        distance = np.abs(normalised_radius - 1.0) * np.minimum(semi_a, semi_b)[:, None]
        is_inlier = distance < np.maximum(1.5, tol * (semi_a + semi_b) / 2)[:, None]
        n_inliers = is_inlier.sum(1)

        # 3. coverage: how many of 180 angular bins around the centre contain an inlier
        angle_bin = ((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * 180).astype(np.int64) % 180
        bin_hit = np.zeros((len(centre_x), 180), bool)
        row_index = np.broadcast_to(np.arange(len(centre_x))[:, None], angle_bin.shape)
        bin_hit[row_index[is_inlier], angle_bin[is_inlier]] = True
        coverage = np.where(n_inliers >= 5, bin_hit.sum(1), -1)     # fewer than 5 inliers: invalid

        # fail if there are no valid guesses
        if coverage.max() < 0: return None

        # choose the winner: the largest of the near-best (outer silhouette beats inner rings)
        near_best = np.nonzero(coverage >= self.keep * coverage.max())[0]
        winner = near_best[np.argmax((semi_a * semi_b)[near_best])]
        ellipse = ((float(centre_x[winner]), float(centre_y[winner])),
                   (float(2 * semi_a[winner]), float(2 * semi_b[winner])),
                   float(np.degrees(theta[winner])))

        # polish the results with least-squares
        pts32 = pts.astype(np.float32)
        for _ in range(2):
            # least-squares ellipse through every inlier (more accurate than through just 5 points)
            all_inliers = pts32[Ellipse.dist(pts32, ellipse) < max(1.5, tol * Ellipse.radius(ellipse))]
            if len(all_inliers) < 5: break
            refit = cv2.fitEllipse(all_inliers)

            # if the refit has become implausible, keep the original one
            if not self.plausible(refit, shape): break
            ellipse = refit
        return ellipse

    @staticmethod
    def _hypotheses(pts, n, rng):
        """
        n random 5-point conics, kept if they are real ellipses.
        Returns (M, 5) array: cx, cy, semi-axis a, semi-axis b, angle (rad)
        """
        # normalise the points (centred, unit spread) for numerical stability
        mean = pts.mean(0)
        spread = np.sqrt(((pts - mean) ** 2).sum(1).mean()) + 1e-9
        q = (pts - mean) / spread

        # pick 5 random points per hypothesis (without repeats when there are few points)
        if len(q) < 64:
            idx = np.argsort(rng.random((n, len(q))), axis=1)[:, :5]
        else:
            idx = rng.integers(0, len(q), (n, 5))
        samples = q[idx]                                        # (n, 5, 2)
        x = samples[..., 0]
        y = samples[..., 1]

        # each row: the conic a x^2 + b xy + c y^2 + d x + e y + f = 0 through the 5 points
        D = np.stack([x * x, x * y, y * y, x, y, np.ones_like(x)], -1)   # (n, 5, 6)

        # null vector of each 5x6 system (the conic a b c d e f) via signed 5x5 minors
        # (Cramer / cross-product rule): ~3x faster than a batched SVD
        minors = np.stack([np.delete(D, i, axis=2) for i in range(6)], 1)   # (n, 6, 5, 5)
        conic = np.linalg.det(minors) * np.array([1, -1, 1, -1, 1, -1.0])
        conic /= np.linalg.norm(conic, axis=1, keepdims=True) + 1e-300
        a, b, c, d, e, f = conic.T

        # keep only real ellipses (b^2 - 4ac < 0)
        disc = b * b - 4 * a * c
        is_ellipse = disc < -1e-12
        a, b, c, d, e, f = (v[is_ellipse] for v in (a, b, c, d, e, f))

        # centre of each conic
        den = 4 * a * c - b * b
        x0 = (b * e - 2 * c * d) / den
        y0 = (b * d - 2 * a * e) / den
        f0 = a * x0 * x0 + b * x0 * y0 + c * y0 * y0 + d * x0 + e * y0 + f

        # semi-axes and direction from the eigen-decomposition of the quadratic part
        Mq = np.stack([np.stack([a, b / 2], -1), np.stack([b / 2, c], -1)], -2)
        lam, vec = np.linalg.eigh(Mq)
        with np.errstate(invalid="ignore", divide="ignore"):
            axes = np.sqrt(-f0[:, None] / lam)                  # (M, 2) semi-axes

        # drop degenerate conics (imaginary or zero axes)
        good = np.all(np.isfinite(axes), 1) & np.all(axes > 0, 1)
        axes = axes[good]
        vec = vec[good]
        x0 = x0[good]
        y0 = y0[good]
        theta = np.arctan2(vec[:, 1, 0], vec[:, 0, 0])          # direction of the first axis

        # undo the normalisation
        return np.column_stack([x0 * spread + mean[0], y0 * spread + mean[1],
                                axes[:, 0] * spread, axes[:, 1] * spread, theta])

    # ------------------------------------------------------------ refinement
    def refine(self, data, ell, rng=None):
        """
        Two passes: a wide band, then a tight one around the first result
        """
        rng = rng if rng is not None else np.random.default_rng(self.seed)
        ell = self._refine_band(data, ell, self.band, rng)
        return self._refine_band(data, ell, self.polish_band, rng)

    def _refine_band(self, data, ell, band, rng):
        """
        Re-fit to edge points in band x ell whose gradient is ~radial
        """
        shape = data.edges.shape

        # every edge pixel as (x, y)
        pts = np.column_stack(np.nonzero(data.edges)[::-1]).astype(np.float32)

        # keep only edge pixels inside the band around the ellipse
        band_mask = Ellipse.ring(ell, shape, band[0], band[1])
        pts = pts[band_mask[pts[:, 1].astype(int), pts[:, 0].astype(int)]]

        # too few points to refit: keep the current ellipse
        if len(pts) < 20: return ell

        # direction from the centre to each point, and the image gradient there
        xi = pts[:, 0].astype(int)
        yi = pts[:, 1].astype(int)
        (cx, cy), _, _ = ell
        radial_x = pts[:, 0] - cx
        radial_y = pts[:, 1] - cy
        gx = data.gx[yi, xi]
        gy = data.gy[yi, xi]

        # keep points whose gradient points ~radially (edges along the outline, not across it)
        cos = np.abs(gx * radial_x + gy * radial_y) / (np.hypot(gx, gy) * np.hypot(radial_x, radial_y) + 1e-6)
        refit = self.fit(pts[cos >= self.radial_cos], shape, rng, ref=ell, band=band)

        # keep the current ellipse if the refit failed
        return ell if refit is None else refit

    def plausible(self, ell, shape) -> bool:
        """
        Ellipse.plausible with this segmenter's size and aspect limits
        """
        return Ellipse.plausible(ell, shape, self.min_r, self.max_aspect)