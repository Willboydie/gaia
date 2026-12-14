import cv2
import numpy as np
from .ransac import Ellipse

class GrabCutRefiner:
    """
    Encapsulated methods for refining the AO's boundary with GrabCut
        - refine(data, ell): follows the true outline near ell (pale rims, warping) without leaking, falling back to the ellipse if it drifts
        - segment(data): standalone baseline, GrabCut started from a central rectangle
    """

    def __init__(self,
                 band=(0.92, 1.08),
                 iters=1,
                 min_iou=0.85,
                 hull=True,
                 window=1.4,
                 max_side=0,
                 seed=0):
        """
        Args:
            band: (inner, outer) only pixels between inner x ell and outer x ell may change label
            iters: number of GrabCut iterations
            min_iou: the GrabCut result is only kept if its IoU with the ellipse is at least this (otherwise it has drifted)
            hull: replace the result with its convex hull
            window: GrabCut runs on a square of window x the ellipse size around it
            max_side: if > 0, that window is downscaled to at most this many px (speed)
            seed: seed for OpenCV's rng
        """
        self.band = band
        self.iters = iters
        self.min_iou = min_iou
        self.hull = hull
        self.window = window
        self.max_side = max_side
        self.seed = seed

    def refine(self, data, ell) -> np.ndarray:
        """
        Returns a boolean HxW mask. Only pixels in band x ell may change label
        """
        # rename for clarity
        shape = data.L.shape
        valid = data.valid
        image_height, image_width = shape
        (centre_x, centre_y), (axis_w, axis_h), angle = ell

        # the ellipse itself, used as the fallback result
        ellipse_mask = Ellipse.fill(ell, shape) & valid

        # work in a window around the ellipse: only the thin ring can change, and the
        # background colour model only needs the AO's surroundings (much faster)
        half_width = self.window * max(axis_w, axis_h) / 2
        x0 = int(max(0, centre_x - half_width))
        x1 = int(min(image_width, centre_x + half_width))
        y0 = int(max(0, centre_y - half_width))
        y1 = int(min(image_height, centre_y + half_width))

        # fail safely if the window is too small to segment
        if x1 - x0 < 8 or y1 - y0 < 8: return ellipse_mask

        # downscale factor for the window (1 = full resolution)
        if self.max_side: downscale = min(1.0, self.max_side / max(x1 - x0, y1 - y0))
        else: downscale = 1.0

        # express the ellipse relative to the (possibly downscaled) window
        local_ellipse = (((centre_x - x0) * downscale, (centre_y - y0) * downscale),
                         (axis_w * downscale, axis_h * downscale),
                         angle)
        window_shape = (y1 - y0, x1 - x0)
        small_shape = (max(1, round(window_shape[0] * downscale)),
                       max(1, round(window_shape[1] * downscale)))

        # crop the image and padding mask to the window
        window_img = np.ascontiguousarray(data.small[y0:y1, x0:x1])
        window_valid = valid[y0:y1, x0:x1]
        if downscale < 1:
            window_img = cv2.resize(window_img, small_shape[::-1], interpolation=cv2.INTER_AREA)
            window_valid = cv2.resize(window_valid.astype(np.uint8), small_shape[::-1],
                                      interpolation=cv2.INTER_NEAREST) > 0

        # label the window: sure background outside the band, sure AO inside it,
        # and "probably" either side of the ellipse within the band
        inner, outer = self.band
        labels = np.full(small_shape, cv2.GC_BGD, np.uint8)
        labels[Ellipse.fill(local_ellipse, small_shape, outer)] = cv2.GC_PR_BGD
        labels[Ellipse.fill(local_ellipse, small_shape, 1.0)] = cv2.GC_PR_FGD
        labels[Ellipse.fill(local_ellipse, small_shape, inner)] = cv2.GC_FGD
        labels[~window_valid] = cv2.GC_BGD     # padding is always background

        # run grabcut, falling back to the ellipse if it fails
        window_mask = self._run(window_img, labels)
        if window_mask is None: return ellipse_mask

        # back to full window resolution
        if downscale < 1:
            window_mask = cv2.resize(window_mask.astype(np.uint8), window_shape[::-1],
                                     interpolation=cv2.INTER_LINEAR) > 0

        # paste the window back into a full-size mask
        refined_mask = np.zeros(shape, bool)
        refined_mask[y0:y1, x0:x1] = window_mask
        refined_mask &= valid

        # keep the result only if it hasn't drifted too far from the ellipse
        if Ellipse.iou(refined_mask, ellipse_mask) >= self.min_iou: return refined_mask
        return ellipse_mask

    def segment(self, data, margin=0.15) -> np.ndarray:
        """
        Standalone baseline: GrabCut initialised with a central rectangle
        Args:
            margin: fraction of the image on each side left as sure background
        """
        image_height, image_width = data.L.shape

        # everything is background except a central rectangle, which is probably the AO
        labels = np.full((image_height, image_width), cv2.GC_BGD, np.uint8)
        labels[int(margin * image_height):int((1 - margin) * image_height),
               int(margin * image_width):int((1 - margin) * image_width)] = cv2.GC_PR_FGD
        labels[~data.valid] = cv2.GC_BGD

        # run grabcut, returning an empty mask if it fails
        mask = self._run(data.small, labels)
        if mask is None: return np.zeros((image_height, image_width), np.uint8)
        return mask.astype(np.uint8) * 255

    def _run(self, img, labels):
        """
        GrabCut -> largest region -> (convex hull) -> bool mask, or None if it fails
        Args:
            img: the BGR image (or window) to segment
            labels: initial GrabCut labels (cv2.GC_*), updated in place
        """
        # run grabcut (fails on degenerate inputs, e.g. no background pixels)
        try:
            cv2.setRNGSeed(self.seed)
            bgd_model = np.zeros((1, 65))
            fgd_model = np.zeros((1, 65))
            cv2.grabCut(img, labels, None, bgd_model, fgd_model, self.iters, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return None

        # keep sure and probable foreground, then remove specks
        mask = ((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        # fail if nothing is left
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours: return None

        # keep only the largest region (or its convex hull), filled
        largest = max(contours, key=cv2.contourArea)
        out = np.zeros_like(mask)
        cv2.drawContours(out, [cv2.convexHull(largest) if self.hull else largest], -1, 1, -1)
        return out.astype(bool)