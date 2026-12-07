"""Geometry: ellipse helpers, edge support, and RANSAC ellipse fitting.

Ellipses use OpenCV's format ((cx, cy), (w, h), angle_deg), w and h = FULL axis lengths.
"""
import cv2
import numpy as np

class Ellipse:
    """
    Helper class for ellipse geometry logic
    """
    @staticmethod
    def fill(ell, shape, scale: float = 1.0) -> np.ndarray:
        """Boolean HxW mask of the ellipse (optionally scaled about its centre)."""
        (cx, cy), (w, h), ang = ell
        m = np.zeros(shape, np.uint8)
        cv2.ellipse(m, ((float(cx), float(cy)), (float(w * scale), float(h * scale)),
                        float(ang)), 1, -1)
        return m.astype(bool)

    @staticmethod
    def ring(ell, shape, inner: float, outer: float) -> np.ndarray:
        return Ellipse.fill(ell, shape, outer) & ~Ellipse.fill(ell, shape, inner)

    @staticmethod
    def from_circle(x, y, r):
        return ((float(x), float(y)), (2.0 * r, 2.0 * r), 0.0)

    @staticmethod
    def radius(ell) -> float:
        """Mean semi-axis."""
        return (ell[1][0] + ell[1][1]) / 4.0

    @staticmethod
    def scale(ell, s: float):
        (cx, cy), (w, h), a = ell
        return ((cx * s, cy * s), (w * s, h * s), a)

    @staticmethod
    def plausible(ell, shape, min_r=0.05, max_aspect=1.7, max_axis=3.0) -> bool:
        """Sane size, aspect ratio and position for an AO."""
        (cx, cy), (w, h), _ = ell
        H, W = shape
        if not np.all(np.isfinite([cx, cy, w, h])) or min(w, h) <= 0:
            return False
        a, b = sorted((w / 2, h / 2))
        return (a >= min_r * min(H, W) and b <= max_axis * max(H, W)
                and b / a <= max_aspect and -W <= cx <= 2 * W and -H <= cy <= 2 * H)

    @staticmethod
    def dist(pts: np.ndarray, ell) -> np.ndarray:
        """Approximate distance (px) from points (N, 2: x, y) to the outline."""
        (cx, cy), (w, h), ang = ell
        a, b, t = w / 2.0, h / 2.0, np.deg2rad(ang)
        dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
        x, y = dx * np.cos(t) + dy * np.sin(t), -dx * np.sin(t) + dy * np.cos(t)
        return np.abs(np.sqrt((x / a) ** 2 + (y / b) ** 2) - 1.0) * min(a, b)

    @staticmethod
    def coverage(pts: np.ndarray, ell, bins: int = 180) -> int:
        """Number of angular bins (around the centre) containing a point."""
        if len(pts) == 0:
            return 0
        (cx, cy), _, _ = ell
        ang = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
        hit = np.zeros(bins, bool)
        hit[((ang + np.pi) / (2 * np.pi) * bins).astype(int) % bins] = True
        return int(hit.sum())

    @staticmethod
    def outline(ell, n: int = 180):
        """n points on the outline + their parameter t."""
        (cx, cy), (w, h), ang = ell
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        a, b, r = w / 2, h / 2, np.deg2rad(ang)
        x = cx + a * np.cos(t) * np.cos(r) - b * np.sin(t) * np.sin(r)
        y = cy + a * np.cos(t) * np.sin(r) + b * np.sin(t) * np.cos(r)
        return x, y, t

    @staticmethod
    def iou(a: np.ndarray, b: np.ndarray) -> float:
        u = (a | b).sum()
        return float((a & b).sum() / u) if u else 0.0

    @staticmethod
    def of_mask(mask: np.ndarray):
        """Ellipse fitted to a mask's largest region, or None."""
        cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        return cv2.fitEllipse(c) if len(c) >= 5 else None


class EdgeMap:
    """Tolerant, orientation-aware edge support for an ellipse: how much of
    its VISIBLE outline has a nearby edge running along it."""

    def __init__(self, data, tol=0.04, cos_min=0.85, min_visible=0.25):
        self.tol, self.cos_min, self.min_visible = tol, cos_min, min_visible
        self.interior = data.interior
        self.gx, self.gy = data.gx, data.gy
        src = (data.edges == 0).astype(np.uint8)
        self.dist, self.lab = cv2.distanceTransformWithLabels(
            src, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        self.yx = np.argwhere(src == 0)          # label k -> nearest edge pixel yx[k-1]

    def support(self, ell) -> float:
        """Fraction of the visible outline with an edge within tol * radius
        whose gradient is ~normal to the outline. Outline off-image / on
        padding is neither support nor penalty."""
        if len(self.yx) == 0:
            return 0.0
        x, y, t = Ellipse.outline(ell)
        H, W = self.interior.shape
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        ok[ok] = self.interior[y[ok].astype(int), x[ok].astype(int)]
        if ok.mean() < self.min_visible:
            return 0.0
        (_, _), (w, h), ang = ell
        a, b, r = w / 2, h / 2, np.deg2rad(ang)
        xi, yi = x[ok].astype(int), y[ok].astype(int)
        nx_, ny_ = np.cos(t[ok]) / a, np.sin(t[ok]) / b                    # outline normal
        nx, ny = nx_ * np.cos(r) - ny_ * np.sin(r), nx_ * np.sin(r) + ny_ * np.cos(r)
        e = self.yx[self.lab[yi, xi] - 1]
        gx, gy = self.gx[e[:, 0], e[:, 1]], self.gy[e[:, 0], e[:, 1]]
        cos = np.abs(gx * nx + gy * ny) / (np.hypot(gx, gy) * np.hypot(nx, ny) + 1e-9)
        tol = max(1.5, self.tol * Ellipse.radius(ell))
        return float(((self.dist[yi, xi] <= tol) & (cos >= self.cos_min)).mean())


class RansacSegmenter:
    """Edges -> candidate ellipses (Hough + edge chains) -> best by edge support
    -> RANSAC refinement around it.

    Building blocks (usable on their own or in series):
      fit(pts, ...)          robust ellipse through points (RANSAC + coverage)
      refine(data, ell)      re-fit ell to outline-like edges in a band around it
      candidates(data)       Hough circles + edge-chain ellipses
      segment(data)          standalone: all of the above -> filled ellipse mask
    """

    def __init__(self, iters=300, tol=0.01, keep=0.95, band=(0.85, 1.2),
                 polish_band=(0.95, 1.05), radial_cos=0.8, hough_param2=0.5,
                 n_hough=8, n_chains=15, chain_min=0.3, min_r=0.05, max_r=0.6,
                 max_aspect=1.7, max_score_pts=800, scale=1.0, seed=0):
        """scale: output mask = the found ellipse grown/shrunk by this (ROC knob)."""
        self.iters, self.tol, self.keep = iters, tol, keep
        self.band, self.polish_band, self.radial_cos = band, polish_band, radial_cos
        self.hough_param2, self.n_hough = hough_param2, n_hough
        self.n_chains, self.chain_min = n_chains, chain_min
        self.min_r, self.max_r, self.max_aspect, self.seed = min_r, max_r, max_aspect, seed
        self.max_score_pts = max_score_pts   # hypotheses are scored on a random subset (speed)
        self.scale = scale
        self.last_ellipse = None

    # ------------------------------------------------------------ standalone
    def segment(self, data) -> np.ndarray:
        """uint8 mask (0/255) at working resolution; ellipse in self.last_ellipse."""
        rng = np.random.default_rng(self.seed)

        # find candidate AOs
        cands = self.candidates(data, rng)
        self.last_ellipse = None

        # fallback for if no candidates were found
        if not cands: return np.zeros(data.L.shape, np.uint8)

        # find the best candidate
        emap = EdgeMap(data)
        best = max(cands, key=emap.support)
        self.last_ellipse = self.refine(data, best, rng)

        # return the ellipse
        return (Ellipse.fill(self.last_ellipse, data.L.shape, self.scale)
                & data.valid).astype(np.uint8) * 255

    # ------------------------------------------------------------ candidates
    def candidates(self, data, rng=None, criteria="combined") -> list:
        rng = rng if rng is not None else np.random.default_rng(self.seed)

        # find candidates based on criteria methods
        if criteria == "combined":
            criteria = [
                self.hough, # useful for finding partially occluded AOs
                self.chains # allows elipses to be found too
                ]
        elif criteria == "hough":
            criteria = [self.hough]
        elif criteria == "RANSAC":
            criteria = [self.chains]

        cands = [cand for criterion in criteria for cand in criterion(data, rng)]
        return [e for e in cands if self.plausible(e, data.L.shape)]

    def hough(self, data, rng=None) -> list:
        """Circles from Hough (gradient-direction voting) -> ellipses (cached per image)."""
        # prevent hough from running multiple times on the same image by caching the data
        if getattr(data, "_hough", None) is not None:
            return list(data._hough)

        # run the hough circle transform
        H, W = data.contrast.shape
        c = cv2.HoughCircles(cv2.GaussianBlur(
            data.contrast,
            (0, 0), 2),
            cv2.HOUGH_GRADIENT_ALT,
            1.5, 0.1 * min(H, W),
            param1=150,
            param2=self.hough_param2,
            minRadius=int(self.min_r * min(H, W)),
            maxRadius=int(self.max_r * min(H, W))
            )

        # save the data
        data._hough = [] if c is None else [Ellipse.from_circle(*xyr) for xyr in c[0][:self.n_hough]]
        return list(data._hough)

    def chains(self, data, rng) -> list:
        """The AO outline is usually one of the longest smooth curves: robust
        ellipse fits to the longest connected edge chains."""
        H, W = data.edges.shape

        # fill gaps in the edge detection (as canny edge detection can leave 1-pixel gaps)
        e = cv2.morphologyEx(data.edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

        # group edge pixels into chains (including pixels touching at a corner)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(e, connectivity=8)

        out = []

        # take the 15 longest chains
        for i in 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:self.n_chains]:
            # skip chains which are too short or too flat for an elipse to fit inside
            bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            if (stats[i, cv2.CC_STAT_AREA] < self.chain_min * min(H, W)
                    or min(bw, bh) < self.min_r * min(H, W)):
                continue # skip too short or near-straight

            # get the points in the chain
            ys, xs = np.nonzero(lab == i)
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
        """RANSAC ellipse through pts (N, 2). Hypotheses are scored by angular
        coverage of their inliers (one continuous outline beats scattered
        clutter); of near-best ones (>= keep * best) the LARGEST wins (outer
        silhouette beats inner shading rings). Then refit on inliers.
        ref + band: only accept sizes within band x size(ref).

        All hypotheses are generated and scored at once (vectorised): each is
        the conic through 5 random points (non-ellipses are discarded).

        pts: the data to fit to
        shape: (H, W) of the working image
        iters: number of RANSAC iterations
        tol: a point agrees with an ellipse if it is within 2% of the radius
        """
        # set default values
        tol = self.tol if tol is None else tol
        iters = self.iters if iters is None else iters

        # a fit is meaningless below around 20 points
        if len(pts) < 20:
            return None

        # enforce correct datatype
        pts = np.asarray(pts, np.float64)

        # random subset for making guesses (smaller for efficiency)
        sub = (pts if len(pts) <= self.max_score_pts                                # safety catch for if pts is too small
               else pts[rng.choice(len(pts), self.max_score_pts, replace=False)])   # otherwisem randomly subsample

        # generate guesses
        hyp = self._hypotheses(sub, iters, rng)
        if len(hyp) == 0:
            return None
        cx, cy, A, B, T = hyp.T

        # throw out implausible guesses
        H, W = shape
        lo, hi = np.minimum(A, B), np.maximum(A, B)
        ok = (
            (lo >= self.min_r * min(H, W))& # short semi-axis at least of 5% of the short side of the image
            (hi <= 3.0 * max(H, W))&        # long semi-axis at most 3x the long side of the image
            (hi / lo <= self.max_aspect)&   # at most 1.7x longer than wide
            (cx >= -W) &                    # centre no further left than one image-width off-screen
            (cx <= 2 * W) &                 # centre no further right than one image-width off-screen
            (cy >= -H) &                    # centre no more than one image-height above the screen
            (cy <= 2 * H)                   # centre no more than one image-height below screen
            )

        # throw out guesses that are too far from a previous guess (if one is provided)
        if ref is not None:
            ratio = (A + B) / 2 / Ellipse.radius(ref)
            ok &= (ratio >= band[0]) & (ratio <= band[1])

        # throw out guesses, and fail if no more guesses remain
        cx, cy, A, B, T = cx[ok], cy[ok], A[ok], B[ok], T[ok]
        if len(cx) == 0:
            return None
        
        # score guesses
        dx, dy = sub[None, :, 0] - cx[:, None], sub[None, :, 1] - cy[:, None]
        c, s_ = np.cos(T)[:, None], np.sin(T)[:, None]
        x, y = dx * c + dy * s_, -dx * s_ + dy * c
        rr = np.sqrt((x / A[:, None]) ** 2 + (y / B[:, None]) ** 2)
        dist = np.abs(rr - 1.0) * np.minimum(A, B)[:, None]
        inl = dist < np.maximum(1.5, tol * (A + B) / 2)[:, None]
        n_inl = inl.sum(1)
        bins = ((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * 180).astype(np.int64) % 180
        hit = np.zeros((len(cx), 180), bool)
        rows = np.broadcast_to(np.arange(len(cx))[:, None], bins.shape)
        hit[rows[inl], bins[inl]] = True
        cov = np.where(n_inl >= 5, hit.sum(1), -1)

        # fail if there are no valid guesses
        if cov.max() < 0:
            return None

        # choose the winner
        near = np.nonzero(cov >= self.keep * cov.max())[0]
        i = near[np.argmax((A * B)[near])]                     # largest of the near-best
        e = ((float(cx[i]), float(cy[i])), (float(2 * A[i]), float(2 * B[i])), float(np.degrees(T[i])))
        
        # polish the results with least-squares
        pts32 = pts.astype(np.float32)
        for _ in range(2):
            # least-squares ellipse through every inlier (more accurate than through just 5 points)
            inl_all = pts32[Ellipse.dist(pts32, e) < max(1.5, tol * Ellipse.radius(e))]
            if len(inl_all) < 5:
                break
            new = cv2.fitEllipse(inl_all)

            # if the refit has become implausible, keep the original one
            if not self.plausible(new, shape):
                break
            e = new
        return e

    @staticmethod
    def _hypotheses(pts, n, rng):
        """n random 5-point conics, kept if they are real ellipses.
        Returns (M, 5) array: cx, cy, semi-axis a, semi-axis b, angle (rad)."""
        m = pts.mean(0)
        sc = np.sqrt(((pts - m) ** 2).sum(1).mean()) + 1e-9    # normalise for stability
        q = (pts - m) / sc
        idx = np.argsort(rng.random((n, len(q))), axis=1)[:, :5] if len(q) < 64 else \
            rng.integers(0, len(q), (n, 5))
        S = q[idx]                                             # (n, 5, 2)
        x, y = S[..., 0], S[..., 1]
        D = np.stack([x * x, x * y, y * y, x, y, np.ones_like(x)], -1)   # (n, 5, 6)
        # null vector of each 5x6 system (the conic a b c d e f) via signed 5x5 minors
        # (Cramer / cross-product rule): ~3x faster than a batched SVD
        minors = np.stack([np.delete(D, i, axis=2) for i in range(6)], 1)   # (n, 6, 5, 5)
        conic = np.linalg.det(minors) * np.array([1, -1, 1, -1, 1, -1.0])
        conic /= np.linalg.norm(conic, axis=1, keepdims=True) + 1e-300
        a, b, c, d, e, f = conic.T
        disc = b * b - 4 * a * c
        ell = disc < -1e-12                                    # ellipse condition
        a, b, c, d, e, f = (v[ell] for v in (a, b, c, d, e, f))
        den = 4 * a * c - b * b
        x0 = (b * e - 2 * c * d) / den                         # centre
        y0 = (b * d - 2 * a * e) / den
        f0 = a * x0 * x0 + b * x0 * y0 + c * y0 * y0 + d * x0 + e * y0 + f
        Mq = np.stack([np.stack([a, b / 2], -1), np.stack([b / 2, c], -1)], -2)
        lam, vec = np.linalg.eigh(Mq)                          # axes from the quadratic form
        with np.errstate(invalid="ignore", divide="ignore"):
            ax = np.sqrt(-f0[:, None] / lam)                   # (M, 2) semi-axes
        good = np.all(np.isfinite(ax), 1) & np.all(ax > 0, 1)
        ax, vec, x0, y0 = ax[good], vec[good], x0[good], y0[good]
        theta = np.arctan2(vec[:, 1, 0], vec[:, 0, 0])         # direction of the first axis
        return np.column_stack([x0 * sc + m[0], y0 * sc + m[1], ax[:, 0] * sc, ax[:, 1] * sc, theta])

    def refine(self, data, ell, rng=None):
        """Two passes: a wide band, then a tight one around the first result."""
        rng = rng if rng is not None else np.random.default_rng(self.seed)
        ell = self._refine_band(data, ell, self.band, rng)
        return self._refine_band(data, ell, self.polish_band, rng)

    def _refine_band(self, data, ell, band, rng):
        """Re-fit to edge points in band x ell whose gradient is ~radial."""
        shape = data.edges.shape
        pts = np.column_stack(np.nonzero(data.edges)[::-1]).astype(np.float32)
        m = Ellipse.ring(ell, shape, band[0], band[1])
        pts = pts[m[pts[:, 1].astype(int), pts[:, 0].astype(int)]]
        if len(pts) < 20:
            return ell
        xi, yi = pts[:, 0].astype(int), pts[:, 1].astype(int)
        (cx, cy), _, _ = ell
        rx, ry = pts[:, 0] - cx, pts[:, 1] - cy
        gx, gy = data.gx[yi, xi], data.gy[yi, xi]
        cos = np.abs(gx * rx + gy * ry) / (np.hypot(gx, gy) * np.hypot(rx, ry) + 1e-6)
        e = self.fit(pts[cos >= self.radial_cos], shape, rng, ref=ell, band=band)
        return ell if e is None else e

    def plausible(self, ell, shape) -> bool:
        return Ellipse.plausible(ell, shape, self.min_r, self.max_aspect)