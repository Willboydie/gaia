import numpy as np
import cv2

def _minkowski_mean(img:np.ndarray, p:float=6, mask:np.ndarray = None):
    px = img.astype(np.float64) # enforce datatype
    if mask is not None:
        px = px[mask > 0]       # apply mask (to efficiently only calculate the necessary pixels)
    px = px.reshape(-1,3)       # reshape to a 1D array of pixel channels (N, 3)
    px /= 255                   # normalise
    p_mean = np.mean(px ** p, axis=0) ** (1 / p)    # apply minowski p-mean equation
    p_mean *= 255               # undo the normalisation
    return p_mean

def _correction(img:np.ndarray, p_mean:np.ndarray) -> np.ndarray:
    gain = np.mean(p_mean) / np.maximum(p_mean, 1e-6)
    balanced = img.astype(np.float64) * gain
    clipped = np.clip(balanced, 0, 255).astype(np.uint8)    # assume that whited or blacked-out pixels contain no information
    return clipped

def shades_of_gray(img:np.ndarray, mask:np.ndarray=None) -> np.ndarray:
    p_mean = _minkowski_mean(img, mask=mask)
    corrected_img = _correction(img, p_mean)
    return corrected_img

def clahe(img_l:np.ndarray, clip:float=2.0, tiles:int=8) -> np.ndarray:
    """
    img_l: the lightness channel from a LA*B* image
    """
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))
    return clahe.apply(img_l)

def preprocess(img:np.ndarray) -> np.ndarray:
    # convert to colour if BW
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # apply white-balance
    valid_pixels = img.max(axis=2) > 4              # exclude rotational padding
    img_wb = shades_of_gray(img, mask=valid_pixels) # apply white-balance

    # convert to LA*B*
    lab = cv2.cvtColor(img_wb, cv2.COLOR_BGR2LAB)
    l = lab[:, :, 0]                            # clahe should not affect colours, so only use the lightness of LA*B*
    a = lab[:, :, 1]
    b = lab[:, :, 2]

    # apply clahe to only the lightness channel
    img_contrast = clahe(l)

    # calculate saturation from the lab values
    sat = np.hypot(a, b)

    return img_contrast, sat