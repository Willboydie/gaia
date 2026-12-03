"""GrabCut boundary refinement, restricted to a thin ring around an ellipse."""
import cv2
import numpy as np

from .ransac import Ellipse


class GrabCutRefiner:
    """refine(data, ell)  follow the true outline near ell (pale rims, warping)
                          without leaking; falls back to the ellipse if it drifts.
       segment(data)      standalone: GrabCut from a central rectangle (baseline)."""

    def __init__(self, band=(0.92, 1.08), iters=3, min_iou=0.85, hull=True, seed=0):
        self.band, self.iters, self.min_iou, self.hull, self.seed = band, iters, min_iou, hull, seed

    def refine(self, data, ell) -> np.ndarray:
        """Boolean HxW mask. Only pixels in band x ell may change label."""
        shape, valid = data.L.shape, data.valid
        ell_mask = Ellipse.fill(ell, shape) & valid
        lo, hi = self.band
        gc = np.full(shape, cv2.GC_BGD, np.uint8)
        gc[Ellipse.fill(ell, shape, hi)] = cv2.GC_PR_BGD
        gc[Ellipse.fill(ell, shape, 1.0)] = cv2.GC_PR_FGD
        gc[Ellipse.fill(ell, shape, lo)] = cv2.GC_FGD
        gc[~valid] = cv2.GC_BGD
        m = self._run(data.small, gc)
        return m if m is not None and Ellipse.iou(m, ell_mask) >= self.min_iou else ell_mask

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
