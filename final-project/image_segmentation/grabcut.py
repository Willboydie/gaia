"""GrabCut boundary refinement, restricted to a thin ring around an ellipse."""
import cv2
import numpy as np

from .ransac import Ellipse


class GrabCutRefiner:
    """refine(data, ell)  follow the true outline near ell (pale rims, warping)
                          without leaking; falls back to the ellipse if it drifts.
       segment(data)      standalone: GrabCut from a central rectangle (baseline)."""

    def __init__(self, band=(0.92, 1.08), iters=1, min_iou=0.85, hull=True, window=1.4,
                 max_side=0, seed=0):
        """window: GrabCut runs on a square of window x the ellipse size around it.
        max_side: if > 0, that window is downscaled to at most this many px (speed)."""
        self.band, self.iters, self.min_iou, self.hull, self.seed = band, iters, min_iou, hull, seed
        self.window, self.max_side = window, max_side

    def refine(self, data, ell) -> np.ndarray:
        """Boolean HxW mask. Only pixels in band x ell may change label."""
        shape, valid = data.L.shape, data.valid
        ell_mask = Ellipse.fill(ell, shape) & valid
        # work in a window around the ellipse: only the thin ring can change, and the
        # background colour model only needs the AO's surroundings (much faster)
        H, W = shape
        (cx, cy), (w, h), _ = ell
        half = self.window * max(w, h) / 2
        x0, x1 = int(max(0, cx - half)), int(min(W, cx + half))
        y0, y1 = int(max(0, cy - half)), int(min(H, cy + half))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return ell_mask
        k = min(1.0, self.max_side / max(x1 - x0, y1 - y0)) if self.max_side else 1.0
        local = (((cx - x0) * k, (cy - y0) * k), (w * k, h * k), ell[2])
        sub = (y1 - y0, x1 - x0)
        sub_k = (max(1, round(sub[0] * k)), max(1, round(sub[1] * k)))
        lo, hi = self.band
        img = np.ascontiguousarray(data.small[y0:y1, x0:x1])
        vsub = valid[y0:y1, x0:x1]
        if k < 1:
            img = cv2.resize(img, sub_k[::-1], interpolation=cv2.INTER_AREA)
            vsub = cv2.resize(vsub.astype(np.uint8), sub_k[::-1], interpolation=cv2.INTER_NEAREST) > 0
        gc = np.full(sub_k, cv2.GC_BGD, np.uint8)
        gc[Ellipse.fill(local, sub_k, hi)] = cv2.GC_PR_BGD
        gc[Ellipse.fill(local, sub_k, 1.0)] = cv2.GC_PR_FGD
        gc[Ellipse.fill(local, sub_k, lo)] = cv2.GC_FGD
        gc[~vsub] = cv2.GC_BGD
        m = self._run(img, gc)
        if m is None:
            return ell_mask
        if k < 1:
            m = cv2.resize(m.astype(np.uint8), sub[::-1], interpolation=cv2.INTER_LINEAR) > 0
        out = np.zeros(shape, bool)
        out[y0:y1, x0:x1] = m
        out &= valid
        return out if Ellipse.iou(out, ell_mask) >= self.min_iou else ell_mask

    def segment(self, data, margin=0.15) -> np.ndarray:
        """Standalone baseline: GrabCut initialised with a central rectangle."""
        H, W = data.L.shape
        gc = np.full((H, W), cv2.GC_BGD, np.uint8)
        gc[int(margin * H):int((1 - margin) * H), int(margin * W):int((1 - margin) * W)] = cv2.GC_PR_FGD
        gc[~data.valid] = cv2.GC_BGD
        m = self._run(data.small, gc)
        return np.zeros((H, W), np.uint8) if m is None else m.astype(np.uint8) * 255

    def _run(self, img, gc):
        """GrabCut -> largest region -> (convex hull) -> bool mask, or None."""
        try:
            cv2.setRNGSeed(self.seed)
            bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
            cv2.grabCut(img, gc, None, bgd, fgd, self.iters, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return None
        m = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        out = np.zeros_like(m)
        cv2.drawContours(out, [cv2.convexHull(c) if self.hull else c], -1, 1, -1)
        return out.astype(bool)