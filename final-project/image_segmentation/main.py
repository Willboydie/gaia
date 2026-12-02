import numpy as np
import cv2

from .preprocessing import preprocess

def segment_color(img:np.ndarray, b_max) -> np.ndarray:
    data = preprocess(img)
    m = ((b < b_max))
    ...

def segment(
        img: np.ndarray,
        seed: int = 0,
        return_ellipse: bool = False,
        prior: np.ndarray | None = None,
        colour_prior=None
        ):
    """img: HxWx3 BGR uint8 (or HxW grey).
    Returns HxW uint8 mask (255 = AO, 0 = background), same size as img.
    If return_ellipse: returns (mask, ellipse) where ellipse is
    ((cx, cy), (w, h), angle) in img pixels, or None if not found.
    prior / colour_prior: accept and ignore if unused."""
    data = preprocess(img)

def set_colour_prior(p) -> None:   # stub: other tools call it behind optional flags
    pass