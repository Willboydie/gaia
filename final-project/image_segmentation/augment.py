"""
Recolouring augmentations: simulate a NEW AO (different appearance) from
images of the current one, by changing only the pixels inside its mask.

Used to test whether segmentation generalises beyond the blue globe.
All functions: (img BGR uint8, mask HxW bool/uint8) -> new BGR uint8 image.
"""
import cv2
import numpy as np


def _m(mask):
    return mask > 0


def hue_shift(img, mask, degrees: float = 180):
    """Rotate hue inside the AO (blue ocean -> orange at 180 deg)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0].astype(np.int32)
    h[_m(mask)] = (h[_m(mask)] + int(round(degrees / 2))) % 180  # OpenCV H in [0,180)
    hsv[..., 0] = h.astype(np.uint8)
    out = img.copy()  # HSV round trip rounds: only copy back the AO's pixels
    out[_m(mask)] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[_m(mask)]
    return out


def sun(img, mask, texture: float = 0.35):
    """Sun-like AO: luminance mapped to a dark-red -> orange -> yellow ramp,
    with texture contrast reduced to `texture` (0 = flat, 1 = original)."""
    m = _m(mask)
    L = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    mean = L[m].mean() if m.any() else 0.5
    L = np.clip(mean + texture * (L - mean), 0, 1)
    ramp = np.array([[30, 20, 150], [20, 120, 240], [90, 225, 255]], np.float32)  # BGR
    t = L * 2
    lo = np.clip(np.floor(t), 0, 1).astype(int)
    f = (t - lo)[..., None]
    col = ramp[lo] * (1 - f) + ramp[lo + 1] * f
    out = img.copy()
    out[m] = np.clip(col[m], 0, 255).astype(np.uint8)
    return out


def greyscale(img, mask):
    """Colourless AO (e.g. a white/grey moon): desaturate inside the mask."""
    g = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    out = img.copy()
    out[_m(mask)] = g[_m(mask)]
    return out


def low_texture(img, mask, ksize: int = 31):
    """Nearly featureless AO: heavy blur inside the mask (edge kept sharp)."""
    k = ksize | 1
    b = cv2.GaussianBlur(img, (k, k), 0)
    out = img.copy()
    out[_m(mask)] = b[_m(mask)]
    return out


def red_planet(img, mask):
    """Mars-like: rusty hues, keeps the original texture."""
    m = _m(mask)
    L = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None] / 255
    col = np.array([40, 70, 170], np.float32) * (0.5 + 0.7 * L)
    out = img.copy()
    out[m] = np.clip(col[m], 0, 255).astype(np.uint8)
    return out


VARIANTS = {
    "original": lambda img, mask: img.copy(),
    "hue_180": hue_shift,
    "sun": sun,
    "red_planet": red_planet,
    "greyscale": greyscale,
    "low_texture": low_texture,
}
