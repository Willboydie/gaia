"""
Appearance-agnostic colour modelling for AO segmentation.

  GMM               small numpy Gaussian mixture (EM, full covariance)
  lab_features      per-pixel features (L down-weighted vs a, b)
  adaptive_prob     per-image AO probability: fit a foreground GMM inside a
                    first estimate of the AO and a background GMM outside it,
                    return the posterior P(AO | colour) for every pixel
  cluster_maps      k-means colour clusters -> binary maps (region candidates
                    that assume nothing about the AO's colour)
  quantise /        colour histograms and the Bhattacharyya distance between
  distinctness      inside and around a candidate ("does it look different
                    from its surroundings?")
"""
import cv2
import numpy as np

L_WEIGHT = 0.5      # down-weight lightness: shading varies more than chroma


def lab_features(img_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= L_WEIGHT
    return lab


def _logsumexp(a, axis=1):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


class GMM:
    """Gaussian mixture model fitted with EM (full covariances)."""

    def __init__(self, k: int = 4, iters: int = 30, reg: float = 4.0, seed: int = 0):
        self.k, self.iters, self.reg = k, iters, reg
        self.rng = np.random.default_rng(seed)

    def _init_means(self, X, k):  # k-means++ seeding
        mu = [X[self.rng.integers(len(X))]]
        for _ in range(k - 1):
            d2 = np.min(((X[:, None, :] - np.array(mu)[None]) ** 2).sum(-1), axis=1)
            if d2.sum() == 0:
                break
            mu.append(X[self.rng.choice(len(X), p=d2 / d2.sum())])
        return np.array(mu)

    def fit(self, X: np.ndarray) -> "GMM":
        X = np.asarray(X, np.float64)
        n, d = X.shape
        self.mu = self._init_means(X, min(self.k, n))
        k = len(self.mu)
        self.cov = np.repeat(np.cov(X.T)[None] + self.reg * np.eye(d), k, axis=0)
        self.pi = np.full(k, 1.0 / k)
        prev = -np.inf
        for _ in range(self.iters):
            ll = self._log_comp(X)
            lse = _logsumexp(ll)
            R = np.exp(ll - lse[:, None])
            Nk = R.sum(0) + 1e-9
            self.pi = Nk / n
            self.mu = (R.T @ X) / Nk[:, None]
            for j in range(k):
                D = X - self.mu[j]
                self.cov[j] = (R[:, j, None] * D).T @ D / Nk[j] + self.reg * np.eye(d)
            cur = lse.mean()
            if abs(cur - prev) < 1e-4:
                break
            prev = cur
        return self

    def _log_comp(self, X):
        d = X.shape[1]
        out = np.empty((len(X), len(self.mu)))
        for j in range(len(self.mu)):
            Lc = np.linalg.cholesky(self.cov[j])
            z = np.linalg.solve(Lc, (X - self.mu[j]).T)
            out[:, j] = (np.log(self.pi[j] + 1e-12) - 0.5 * (z * z).sum(0)
                         - np.log(np.diag(Lc)).sum() - 0.5 * d * np.log(2 * np.pi))
        return out

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Log-likelihood of each sample."""
        return _logsumexp(self._log_comp(np.asarray(X, np.float64)))


def adaptive_prob(feat: np.ndarray, fg: np.ndarray, bg: np.ndarray,
                  valid: np.ndarray, rng, n: int = 3000,
                  k_fg: int = 4, k_bg: int = 6) -> np.ndarray | None:
    """P(AO | colour) per pixel, from GMMs fitted to THIS image.

    feat: HxWx3 features; fg / bg: boolean masks of pixels believed to be
    AO / background (e.g. well inside / well outside a first ellipse)."""
    fg, bg = fg & valid, bg & valid
    if fg.sum() < 50 or bg.sum() < 50:
        return None
    Xf, Xb = feat[fg], feat[bg]
    Xf = Xf[rng.choice(len(Xf), min(n, len(Xf)), replace=False)]
    Xb = Xb[rng.choice(len(Xb), min(n, len(Xb)), replace=False)]
    gf = GMM(k_fg, seed=int(rng.integers(1 << 31))).fit(Xf)
    gb = GMM(k_bg, seed=int(rng.integers(1 << 31))).fit(Xb)
    X = feat.reshape(-1, 3)
    d = gf.score_samples(X) - gb.score_samples(X)
    p = 1.0 / (1.0 + np.exp(-np.clip(d, -30, 30)))
    return (p.reshape(feat.shape[:2]) * valid).astype(np.float32)


def cluster_maps(feat: np.ndarray, valid: np.ndarray, k: int = 6,
                 step: int = 3, seed: int = 0) -> list:
    """k-means colour clusters of the image -> list of binary float maps."""
    X = feat[::step, ::step][valid[::step, ::step]].astype(np.float32)
    if len(X) < k * 10:
        return []
    cv2.setRNGSeed(seed)
    _, _, centres = cv2.kmeans(X, k, None,
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5),
                               2, cv2.KMEANS_PP_CENTERS)
    F = feat.reshape(-1, 3)
    d = ((F[:, None, :] - centres[None]) ** 2).sum(-1)
    lab = d.argmin(1).reshape(feat.shape[:2])
    return [((lab == c) & valid).astype(np.float32) for c in range(k)]


def quantise(img_bgr: np.ndarray, bins=(4, 8, 8)) -> np.ndarray:
    """Lab colour -> histogram bin index per pixel."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.int32)
    qL = lab[..., 0] * bins[0] // 256
    qa = lab[..., 1] * bins[1] // 256
    qb = lab[..., 2] * bins[2] // 256
    return (qL * bins[1] + qa) * bins[2] + qb


def distinctness(q: np.ndarray, inside: np.ndarray, ring: np.ndarray,
                 nbins: int = 256) -> float:
    """Bhattacharyya distance in [0,1] between colour histograms inside a
    region and in a ring around it (1 = completely different colours)."""
    if inside.sum() < 20 or ring.sum() < 20:
        return 0.0
    h1 = np.bincount(q[inside], minlength=nbins).astype(np.float64)
    h2 = np.bincount(q[ring], minlength=nbins).astype(np.float64)
    bc = np.sqrt(h1 / h1.sum() * h2 / h2.sum()).sum()
    return float(np.sqrt(max(0.0, 1.0 - bc)))


class ColourPrior:
    """Learned colour model of a SPECIFIC AO: P(AO | colour) from a
    foreground GMM and a background GMM trained on labelled images.

    Earth: train on the dataset. New AO: label ~5-10 images
    (tools/label_masks.py) and retrain - no code changes needed."""

    def __init__(self, fg: GMM, bg: GMM, log_prior_ratio: float = 0.0):
        self.fg, self.bg, self.lpr = fg, bg, log_prior_ratio

    @staticmethod
    def train(samples, k_fg: int = 5, k_bg: int = 8, n: int = 20000,
              seed: int = 0) -> "ColourPrior":
        """samples: iterable of (feat HxWx3, fg bool HxW, bg bool HxW)."""
        rng = np.random.default_rng(seed)
        F, B = [], []
        for feat, fg, bg in samples:
            F.append(feat[fg]); B.append(feat[bg])
        F, B = np.concatenate(F), np.concatenate(B)
        F = F[rng.choice(len(F), min(n, len(F)), replace=False)]
        B = B[rng.choice(len(B), min(n, len(B)), replace=False)]
        return ColourPrior(GMM(k_fg, seed=seed).fit(F), GMM(k_bg, seed=seed + 1).fit(B))

    def prob(self, feat: np.ndarray) -> np.ndarray:
        X = feat.reshape(-1, 3)
        d = self.fg.score_samples(X) - self.bg.score_samples(X) + self.lpr
        return (1 / (1 + np.exp(-np.clip(d, -30, 30)))).reshape(feat.shape[:2]).astype(np.float32)

    def save(self, path: str) -> None:
        np.savez(path, **{f"{n}_{a}": getattr(g, a) for n, g in (("fg", self.fg), ("bg", self.bg))
                          for a in ("mu", "cov", "pi")}, lpr=self.lpr)

    @staticmethod
    def load(path: str) -> "ColourPrior":
        d = np.load(path)
        gs = []
        for n in ("fg", "bg"):
            g = GMM(len(d[f"{n}_pi"]))
            g.mu, g.cov, g.pi = d[f"{n}_mu"], d[f"{n}_cov"], d[f"{n}_pi"]
            gs.append(g)
        return ColourPrior(*gs, float(d["lpr"]))
