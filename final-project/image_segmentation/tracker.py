"""Real-time AO tracking: full detection once, then cheap per-frame refinement.

    tracker = AOTracker()
    mask, ell = tracker.update(frame)      # every frame; tracker.mode says what it did
"""
from types import SimpleNamespace

import cv2
import numpy as np

from .main import make_segmenter
from .preprocessing import Preprocessor
from .ransac import EdgeMap, Ellipse, RansacSegmenter


class AOTracker:
    def __init__(self,
                 detector=None,
                 max_side=480,
                 method="profile",
                 model="similarity",
                 n_rays=120,
                 band=(0.9, 1.1),
                 iters=60,
                 roi_margin=1.3,
                 min_support=0.5,
                 alpha=0.8,           # each frame, the centre moves only this fraction of the way towards the latest fit
                 shape_alpha=0.01,  # same as alpha but for the size and shape (while it is steady)
                 shape_tol=0.02,    # a sustained size change above this fraction per frame is followed quickly
                 max_jump=0.15,     # a fit whose centre is more than this x radius from the prediction -> re-detect
                 search=1.0,        # look for fast motion up to this x radius away (0 = off)
                 min_shift=0.05,    # only use the motion prediction if it moved more than this x radius
                 min_match=0.5,     # template-match score below this = AO lost -> re-detect
                 redetect_every=0,  # how often to do a full retrack (0 = only when frame is lost)
                 retry_every=15,    # how many frames to wait before a full retrack once the frame is lost
                 seed=0
                 ):
        """
        detector        full segmenter used to (re)acquire the AO
        max_side        working resolution for tracking (px)
        method          "profile": sub-pixel edge search along the outline's normals +
                        robust least squares (steady, deterministic) | "ransac": the old refit
        model           profile: what may change per frame: "shift" (centre only),
                        "similarity" (centre + size) or "ellipse" (all 5 parameters)
        n_rays          profile: number of normals searched around the outline
        band            refit to edges within band x previous ellipse
        iters           RANSAC iterations per tracked frame (the previous ellipse is a good start)
        roi_margin      tracking only processes a window of roi_margin x the ellipse around it
        min_support     edge support below this = lost -> full re-detection
        alpha           position smoothing (0..1]: each frame the centre moves this fraction of
                        the way to the new fit. Lower = steadier, higher = more responsive
                        (1 = no smoothing). Lag is roughly 1/alpha frames.
        shape_alpha     size / shape / angle smoothing: the AO barely changes shape, so
                        keep this much lower than alpha (0 = freeze the first shape).
                        Used while the size is steady; see shape_tol
        shape_tol       adaptive shape smoothing: the size residual (fit vs current,
                        relative) is itself averaged over a few frames; one-frame noise
                        averages out, a real resize does not. Shape smoothing then
                        ramps from shape_alpha (residual ~0) to 1 (residual >= shape_tol)
        max_jump        a fit whose centre is > max_jump x radius from the predicted
                        position is not trusted -> full re-detection on that frame
        search          fast-motion prediction: the AO's own appearance (grey patch of its
                        centre) is template-matched up to search x radius away, and the
                        edge fit starts from there. 0 = off
        min_shift       ignore predicted moves smaller than this x radius (the edge fit
                        handles those itself; avoids adding template-matching jitter)
        min_match       best template-match score (normalised correlation, -1..1) below this
                        means the AO left the search window -> full re-detection
        redetect_every  also re-detect every N frames (0 = only when lost)
        retry_every     when nothing is found, retry detection every N frames
        """
        self.detector = detector or make_segmenter(seed)   # tuned params if params.json exists
        self.pre = Preprocessor(max_side=max_side)
        self.max_side, self.roi_margin = max_side, roi_margin
        if method not in ("profile", "ransac") or model not in ("shift", "similarity", "ellipse"):
            raise ValueError("method: profile | ransac; model: shift | similarity | ellipse")
        self.method, self.model, self.n_rays = method, model, n_rays
        self.clahe = cv2.createCLAHE(self.pre.clip, (self.pre.tiles, self.pre.tiles))
        self.ransac = RansacSegmenter(iters=iters, seed=seed)
        self.band, self.min_support = band, min_support
        self.alpha, self.shape_alpha, self.max_jump = alpha, shape_alpha, max_jump
        self.shape_tol = shape_tol
        self._resize = 0.0           # running average of the relative size residual
        self.search, self.min_shift, self.min_match = search, min_shift, min_match
        self._tmpl = None            # (coarse grey patch of the AO's centre, coarse factor)
        self.redetect_every, self.retry_every, self.seed = redetect_every, retry_every, seed
        self.ellipse = None          # current ellipse, at working resolution
        self.n = 0                   # frames seen
        self.mode = ""               # what the last update did

    # ------------------------------------------------------------ public
    def update(self, frame):
        """Returns (mask uint8 0/255 at frame size, ellipse in frame pixels or None)."""
        scale = min(1.0, self.max_side / max(frame.shape[:2]))
        if self.ellipse is None and self.n % self.retry_every != 0:
            self.mode = "waiting"                           # nothing found: don't retry every frame
        elif self.ellipse is None or (self.redetect_every and self.n % self.redetect_every == 0):
            self._detect(self.pre(frame))
            self.mode = "detect" if self.ellipse is not None else "detect (not found)"
        else:
            pred = self._predict(frame, scale)              # catch fast motion first
            if pred is None:                                # AO not found near its last position
                self._detect(self.pre(frame))
                self.mode = "detect (lost)"
            else:
                self.ellipse = pred
                roi, (ox, oy) = self._prep_roi(frame, scale)    # only a window around the AO
                local = self._shift(self.ellipse, -ox, -oy)
                if self.method == "profile":
                    fit, s = self._profile_fit(roi, local)
                else:
                    fit = self.ransac._refine_band(roi, local, self.band,
                                                   np.random.default_rng(self.seed))   # fixed seed
                    s = EdgeMap(roi).support(fit)
                new = self._smooth(self.ellipse, self._shift(fit, ox, oy)) if s >= self.min_support else None
                if new is not None:
                    self.ellipse = new
                    self.mode = f"track ({s:.2f})"
                else:                                           # weak edges or implausible jump
                    self._detect(self.pre(frame))
                    self.mode = f"detect (support {s:.2f})" if s < self.min_support else "detect (jump)"
        self.n += 1
        self._store_template(frame, scale)
        return self._outputs(frame, scale)

    def reset(self):
        self.ellipse, self.n, self.mode, self._tmpl, self._resize = None, 0, "", None, 0.0

    # ------------------------------------------------------------ internals
    def _detect(self, data):
        self.detector.segment(data)
        self.ellipse = self.detector.last_ellipse
        self._resize = 0.0

    @staticmethod
    def _canon(ell):
        """Same ellipse, written with w <= h and angle in [0, 180)."""
        (cx, cy), (w, h), a = ell
        if w > h:
            w, h, a = h, w, a + 90
        return cx, cy, w, h, a % 180

    def _smooth(self, prev, new):
        """Exponential moving average: centre with alpha; shape with an adaptive
        rate: shape_alpha while the size is steady (kills jitter), rising to 1 when
        the fits keep saying the AO is a different size (follows real resizes).
        Returns None if the fit jumped implausibly far (caller re-detects)."""
        px, py, pw, ph, pa = self._canon(prev)
        nx, ny, nw, nh, na = self._canon(new)
        if np.hypot(nx - px, ny - py) > self.max_jump * (pw + ph) / 4:
            return None
        da = (na - pa + 90) % 180 - 90                      # shortest angle difference
        rel = (nw + nh) / max(pw + ph, 1e-6) - 1           # relative size residual
        self._resize = 0.5 * self._resize + 0.5 * rel       # noise averages out, a resize doesn't
        ramp = min(1.0, abs(self._resize) / self.shape_tol) if self.shape_tol > 0 else 0.0
        k = self.alpha
        ks = self.shape_alpha + (1 - self.shape_alpha) * ramp
        return ((px + k * (nx - px), py + k * (ny - py)),
                (pw + ks * (nw - pw), ph + ks * (nh - ph)),
                (pa + ks * da) % 180)

    def _profile_fit(self, roi, ell):
        """Edge-profile tracking. Search along normals of `ell` for the strongest
        brightness change (sub-pixel), then robustly fit the model to those points.
        Returns (fitted ellipse, support = fraction of normals with a good edge)."""
        (cx, cy), (w, h), ang = ell
        a, b, th = w / 2, h / 2, np.deg2rad(ang)
        r = (a + b) / 2
        t = np.linspace(0, 2 * np.pi, self.n_rays, endpoint=False)
        c, s_ = np.cos(th), np.sin(th)
        px = cx + a * np.cos(t) * c - b * np.sin(t) * s_               # outline points
        py = cy + a * np.cos(t) * s_ + b * np.sin(t) * c
        nx_, ny_ = np.cos(t) / a, np.sin(t) / b                        # outward normals
        nx, ny = nx_ * c - ny_ * s_, nx_ * s_ + ny_ * c
        nn = np.hypot(nx, ny)
        nx, ny = nx / nn, ny / nn

        # sample each normal over +-band of the radius, 0.5 px steps
        reach = max(3.0, (self.band[1] - 1) * r)
        sv = np.arange(-reach, reach + 0.25, 0.5)
        X = (px[:, None] + sv[None] * nx[:, None]).astype(np.float32)
        Y = (py[:, None] + sv[None] * ny[:, None]).astype(np.float32)
        prof = cv2.remap(roi.smooth, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inside = cv2.remap(roi.interior.astype(np.uint8), X, Y, cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        d = np.abs(np.gradient(prof, axis=1)) * (inside > 0)          # edge strength along normal
        k = d.argmax(1)
        peak = d[np.arange(len(k)), k]
        # parabolic sub-pixel refinement of the peak
        km, kp = np.clip(k - 1, 0, d.shape[1] - 1), np.clip(k + 1, 0, d.shape[1] - 1)
        dm, dp = d[np.arange(len(k)), km], d[np.arange(len(k)), kp]
        den = dm - 2 * peak + dp
        safe = np.where(np.abs(den) > 1e-6, den, 1.0)
        frac = np.where(np.abs(den) > 1e-6, 0.5 * (dm - dp) / safe, 0.0)
        off = sv[k] + np.clip(frac, -1, 1) * 0.5                        # signed offset (px)

        good = (peak > max(2.0, 0.3 * np.median(peak[peak > 0]) if (peak > 0).any() else 2.0)) \
            & (np.abs(off) < reach - 0.5) & (inside[np.arange(len(k)), k] > 0)
        support = good.mean()
        if good.sum() < 10:
            return ell, support

        # robust least squares (IRLS, Huber) for the motion model
        # offset_i ~ n_i . (dx, dy) + ds * (radial distance along n_i)
        rad = (px - cx) * nx + (py - cy) * ny                          # how scale moves point i
        A = {"shift": np.column_stack([nx, ny]),
             "similarity": np.column_stack([nx, ny, rad])}.get(self.model)
        if A is None:                                                   # "ellipse": all 5 params
            pts = np.column_stack([px + off * nx, py + off * ny])[good].astype(np.float32)
            return cv2.fitEllipse(pts), support
        A, y = A[good], off[good]
        wts = np.ones(len(y))
        for _ in range(4):
            sol, *_ = np.linalg.lstsq(A * wts[:, None], y * wts, rcond=None)
            res = np.abs(y - A @ sol)
            tau = 1.5 * max(np.median(res), 0.3)
            wts = np.where(res <= tau, 1.0, tau / res)                 # Huber weights
        dx, dy = sol[0], sol[1]
        ds = sol[2] if len(sol) > 2 else 0.0
        return ((cx + dx, cy + dy), (w * (1 + ds), h * (1 + ds)), ang), support

    def _prep_roi(self, frame, scale):
        """Tracking-only preprocessing of a window around the current ellipse:
        grey -> CLAHE -> blur -> Canny + Sobel (no white balance / colour).
        Returns (data-like object in window coords, window offset at working scale)."""
        Hf, Wf = frame.shape[:2]
        (cx, cy), (w, h), _ = self.ellipse                  # working-scale coords
        r = self.roi_margin * max(w, h) / 2 / scale         # half window, frame px
        x0, x1 = int(max(0, cx / scale - r)), int(min(Wf, cx / scale + r))
        y0, y1 = int(max(0, cy / scale - r)), int(min(Hf, cy / scale + r))
        crop = frame[y0:y1, x0:x1]
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        if scale < 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        grey = self.clahe.apply(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
        blurred = cv2.GaussianBlur(grey, (5, 5), 1.5)
        edges = cv2.Canny(blurred, *self.pre.canny)
        # ignore edges at black padding and at the real frame border
        b = self.pre.border
        valid = (crop.max(axis=2) > self.pre.pad_thresh).astype(np.uint8)
        interior = cv2.erode(valid, np.ones((2 * b + 1, 2 * b + 1), np.uint8))
        hb, wb = interior.shape
        if y0 == 0:
            interior[:b] = 0
        if y1 == Hf:
            interior[hb - b:] = 0
        if x0 == 0:
            interior[:, :b] = 0
        if x1 == Wf:
            interior[:, wb - b:] = 0
        interior = interior.astype(bool)
        edges[~interior] = 0
        g = blurred.astype(np.float32)
        roi = SimpleNamespace(edges=edges, interior=interior, L=grey, smooth=g,
                              gx=cv2.Sobel(g, cv2.CV_32F, 1, 0), gy=cv2.Sobel(g, cv2.CV_32F, 0, 1))
        return roi, (x0 * scale, y0 * scale)

    # ------------------------------------------------------------ fast-motion prediction
    def _patch_geometry(self, scale):
        """Template half-size (frame px) and coarse factor for the current ellipse."""
        (_, _), (w, h), _ = self.ellipse
        r = min(w, h) / 2 / scale                           # smaller radius, frame px
        half = 0.6 * r                                      # square well inside the AO
        return half, r, min(1.0, 24.0 / max(half, 1.0))     # template ~48 px wide

    @staticmethod
    def _grey(frame, x0, y0, x1, y1, f):
        k = max(1, int(0.5 / f))                            # cheap pre-subsample, then area-average
        crop = frame[y0:y1:k, x0:x1:k]
        crop = cv2.resize(crop, (max(1, round((x1 - x0) * f)), max(1, round((y1 - y0) * f))),
                          interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop

    def _store_template(self, frame, scale):
        """Remember the grey centre patch of the AO for next frame's prediction."""
        self._tmpl = None
        if self.ellipse is None or not self.search:
            return
        Hf, Wf = frame.shape[:2]
        (cx, cy), _, _ = self.ellipse
        half, _, f = self._patch_geometry(scale)
        x0, y0 = int(round(cx / scale - half)), int(round(cy / scale - half))
        x1, y1 = int(round(cx / scale + half)), int(round(cy / scale + half))
        if x0 < 0 or y0 < 0 or x1 > Wf or y1 > Hf or x1 - x0 < 8:
            return                                          # AO centre near the edge: skip
        self._tmpl = (self._grey(frame, x0, y0, x1, y1, f), f)

    def _predict(self, frame, scale):
        """Where did the AO move? Template-match last frame's centre patch in a
        window search x radius around it. Returns the (possibly) shifted ellipse."""
        if self._tmpl is None:
            return self.ellipse
        tmpl, f = self._tmpl
        Hf, Wf = frame.shape[:2]
        (cx, cy), _, _ = self.ellipse
        half, r, _ = self._patch_geometry(scale)
        reach = half + self.search * r
        x0, y0 = int(max(0, cx / scale - reach)), int(max(0, cy / scale - reach))
        x1, y1 = int(min(Wf, cx / scale + reach)), int(min(Hf, cy / scale + reach))
        win = self._grey(frame, x0, y0, x1, y1, f)
        if win.shape[0] <= tmpl.shape[0] or win.shape[1] <= tmpl.shape[1]:
            return self.ellipse
        res = cv2.matchTemplate(win, tmpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, (bx, by) = cv2.minMaxLoc(res)
        if score < self.min_match:
            return None                                     # AO not found -> re-detect
        # sub-pixel peak (parabola), then template centre -> frame px -> working px
        def sub(v_m, v_0, v_p):
            d = v_m - 2 * v_0 + v_p
            return 0.5 * (v_m - v_p) / d if abs(d) > 1e-6 else 0.0
        if 0 < bx < res.shape[1] - 1:
            bx += sub(res[by, bx - 1], res[by, bx], res[by, bx + 1])
        if 0 < by < res.shape[0] - 1:
            by += sub(res[by - 1, int(bx)], res[by, int(bx)], res[by + 1, int(bx)])
        nx = x0 + (bx + tmpl.shape[1] / 2) / f
        ny = y0 + (by + tmpl.shape[0] / 2) / f
        dx, dy = (nx - cx / scale) * scale, (ny - cy / scale) * scale
        if np.hypot(dx, dy) < self.min_shift * r * scale:
            return self.ellipse                             # small move: edge fit handles it
        return self._shift(self.ellipse, dx, dy)

    @staticmethod
    def _shift(ell, dx, dy):
        (cx, cy), wh, a = ell
        return ((cx + dx, cy + dy), wh, a)

    def _outputs(self, frame, scale):
        H, W = frame.shape[:2]
        if self.ellipse is None:
            return np.zeros((H, W), np.uint8), None
        ell = Ellipse.scale(self.ellipse, 1 / scale)        # back to frame pixels
        return Ellipse.fill(ell, (H, W)).astype(np.uint8) * 255, ell