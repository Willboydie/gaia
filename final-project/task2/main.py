import cv2
import numpy as np

def moments_centroid(mask: np.ndarray) -> tuple[float, float]:
    """
    Return the foreground centroid as (x, y) pixel coordinates using moments method
    """

    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")
    
    moments = cv2.moments(mask, binaryImage=True)
    if moments["m00"] == 0:
        raise ValueError("mask has no foreground")

    x = moments["m10"] / moments["m00"]
    y = moments["m01"] / moments["m00"]
    
    return x,y


def fit_ellipse(mask: np.ndarray) -> tuple[tuple[float, float], tuple[float, float], float]:

    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")
    
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("mask has no foreground")
    
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        raise ValueError("mask contour must have at least 5 points")
    
    return cv2.fitEllipse(contour)
