"""Preprocessing shared by every segmentation method."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PreprocessData:
    """Everything the methods need, at working resolution (<= max_side px)."""
    small: np.ndarray               # HxWx3 BGR, downscaled input
    scale: float                    # working size = original size * scale
    valid: np.ndarray               # HxW bool: not black rotation padding
    interior: np.ndarray            # HxW bool: valid and away from padding / frame edge
    img_wb: np.ndarray              # HxWx3 BGR, white-balanced (shades of grey)
    L: np.ndarray                   # HxW uint8, raw lightness            -> colour methods
    contrast: np.ndarray            # HxW uint8, CLAHE lightness          -> edge methods
    a: np.ndarray                   # HxW int16, green(-) / red(+), 0 = neutral
    b: np.ndarray                   # HxW int16, blue(-) / yellow(+), 0 = neutral
    saturation: np.ndarray          # HxW float, chroma sqrt(a^2 + b^2)
    edges: np.ndarray               # HxW uint8, Canny edges (0 outside interior)
    gx: np.ndarray                  # HxW float32, horizontal gradient of blurred contrast
    gy: np.ndarray                  # HxW float32, vertical gradient
    prior: np.ndarray | None = None # optional HxW [0,1] AO-location prior (e.g. motion)


class Preprocessor:
    def __init__(self, max_side=480, p=6, clip=2.0, tiles=8, canny=(50, 150),
                 pad_thresh=4, border=4):
        self.max_side, self.p, self.clip, self.tiles = max_side, p, clip, tiles
        self.canny, self.pad_thresh, self.border = canny, pad_thresh, border

    def __call__(self, img: np.ndarray, prior: np.ndarray | None = None) -> PreprocessData:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        scale = min(1.0, self.max_side / max(img.shape[:2]))
        small = (cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                 if scale < 1 else img)

        valid, interior = self.valid_region(small)
        img_wb = self.shades_of_gray(small, valid)
        lab = cv2.cvtColor(img_wb, cv2.COLOR_BGR2LAB)
        L = lab[..., 0]
        contrast = self.clahe(L)
        a = lab[..., 1].astype(np.int16) - 128
        b = lab[..., 2].astype(np.int16) - 128

        blurred = cv2.GaussianBlur(contrast, (5, 5), 1.5)
        edges = cv2.Canny(blurred, *self.canny)
        edges[~interior] = 0
        g = blurred.astype(np.float32)
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)

        if prior is not None:
            prior = cv2.resize(prior.astype(np.float32), L.shape[::-1]) * valid
        return PreprocessData(small, scale, valid, interior, img_wb, L, contrast, a, b,
                              np.hypot(a, b), edges, gx, gy, prior)

    # ------------------------------------------------------------ steps
    def shades_of_gray(self, img: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """Colour constancy: Minkowski p-mean illuminant estimate, von Kries correction."""
        px = img.astype(np.float64)
        px = px[mask > 0] if mask is not None else px.reshape(-1, 3)
        illuminant = np.mean((px / 255) ** self.p, axis=0) ** (1 / self.p) * 255
        gain = illuminant.mean() / np.maximum(illuminant, 1e-6)
        return np.clip(img.astype(np.float64) * gain, 0, 255).astype(np.uint8)

    def clahe(self, L: np.ndarray) -> np.ndarray:
        """Local contrast enhancement of the lightness channel only."""
        return cv2.createCLAHE(self.clip, (self.tiles, self.tiles)).apply(L)

    def valid_region(self, img: np.ndarray):
        """valid: not black padding (dark areas INSIDE the scene stay valid).
        interior: valid and >= border px from padding and the frame edge."""
        valid = (img.max(axis=2) > self.pad_thresh).astype(np.uint8)
        valid = cv2.morphologyEx(valid, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(valid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(valid, cnts, -1, 1, -1)          # fill holes (occluders etc.)
        b = self.border
        inner = valid.copy()
        inner[:b, :] = inner[-b:, :] = inner[:, :b] = inner[:, -b:] = 0
        inner = cv2.erode(inner, np.ones((2 * b + 1, 2 * b + 1), np.uint8))
        return valid.astype(bool), inner.astype(bool)


_DEFAULT = Preprocessor()


def preprocess(img: np.ndarray, prior: np.ndarray | None = None) -> PreprocessData:
    """Preprocess with default settings."""
    return _DEFAULT(img, prior)
