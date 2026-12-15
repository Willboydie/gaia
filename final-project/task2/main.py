from pathlib import Path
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


def rectify_stereo_pair(
    left_image: np.ndarray,
    right_image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    
    """Rectify a stereo pair of images"""

    camera_matrix_left = np.array([
        [543.25929842, 0.0, 335.88958778],
        [0.0, 544.52871332, 235.22355898],
        [0.0, 0.0, 1.0],
    ])
    distortion_left = np.array([0.02863599, -0.04025886, 0.00029009, 0.001505, 0.0])
    camera_matrix_right = np.array([
        [529.5689719, 0.0, 378.87953885],
        [0.0, 530.11494434, 228.94430362],
        [0.0, 0.0, 1.0],
    ])
    distortion_right = np.array([0.01343499, -0.03646539, 0.00174531, 0.00294715, 0.0])
    rotation = np.array([
        [0.999519309, -0.000343247054, -0.0310005283],
        [0.000241803441, 0.999994605, -0.00327600849],
        [0.0310014856, 0.00326693771, 0.999513999],
    ])
    translation_mm = np.array([[-1143.23797379], [-7.37332447], [-66.57025742]])

    image_size = (left_image.shape[1], left_image.shape[0])
    rotation_left, rotation_right, projection_left, projection_right, _, _, _ = (
        cv2.stereoRectify(
            camera_matrix_left,
            distortion_left,
            camera_matrix_right,
            distortion_right,
            image_size,
            rotation,
            translation_mm,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0,
        )
    )
    map_left = cv2.initUndistortRectifyMap(
        camera_matrix_left, distortion_left, rotation_left, projection_left,
        image_size, cv2.CV_32FC1,
    )
    map_right = cv2.initUndistortRectifyMap(
        camera_matrix_right, distortion_right, rotation_right, projection_right,
        image_size, cv2.CV_32FC1,
    )
    rectified_left = cv2.remap(left_image, *map_left, cv2.INTER_LINEAR)
    rectified_right = cv2.remap(right_image, *map_right, cv2.INTER_LINEAR)
    focal_length_px = float(projection_left[0, 0])
    baseline_m = float(-projection_right[0, 3] / projection_right[0, 0] / 1000)

    return rectified_left, rectified_right, focal_length_px, baseline_m


def get_depth(
    left_image: np.ndarray,
    right_image: np.ndarray,
    focal_length_px: float,
    baseline_m: float,
) -> dict[str, tuple[float, float] | float]:
    """Estimate depth to centroid from a rectified stereo pair."""

    from image_segmentation.tracker import AOTracker

    left_mask, _ = AOTracker().update(left_image)
    right_mask, _ = AOTracker().update(right_image)
    left_centroid = moments_centroid(left_mask)
    right_centroid = moments_centroid(right_mask)
    disparity_px = left_centroid[0] - right_centroid[0]
    depth_m = focal_length_px * baseline_m / disparity_px

    return {
        "left_centroid_px": left_centroid,
        "right_centroid_px": right_centroid,
        "disparity_px": disparity_px,
        "depth_m": depth_m,
    }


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


def centroid_trajectory(video_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the position of the centroid of the AO for each frame of a video."""
    from image_segmentation.tracker import AOTracker

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise OSError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    times, centroids = [], []
    try:
        tracker = AOTracker()
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            mask, _ = tracker.update(frame)
            centroids.append(moments_centroid(mask) if mask.any() else (np.nan, np.nan))
            times.append(len(times) / fps)
    finally:
        cap.release()

    return np.asarray(times), np.asarray(centroids).reshape(-1, 2)


def dominant_frequency(signal: np.ndarray, fps: float) -> float:
    """Estimate the dominant frequency with a Hann-windowed FFT."""
    n = len(signal)
    frequencies = np.fft.rfftfreq(8 * n, 1 / fps)
    power = np.abs(np.fft.rfft(signal * np.hanning(n), 8 * n)) ** 2
    usable = frequencies >= 1.5 * fps / n
    return float(frequencies[usable][np.argmax(power[usable])])


def tradjectory_stats(
    trajectory: tuple[np.ndarray, np.ndarray],
    start_time: float,
    end_time: float,
) -> dict[str, float | None]:
    """Return x/y amplitude (px) and frequency (Hz) within an inclusive time range."""
    times, centroids = trajectory
    in_range = (times >= start_time) & (times <= end_time)
    selected_times, selected = times[in_range], centroids[in_range]
    if len(selected_times) < 16:
        raise ValueError("at least 16 frames are required in the selected time range")

    fps = 1 / np.median(np.diff(selected_times))
    stats: dict[str, float | None] = {}
    for axis, name in enumerate(("x", "y")):
        values = selected[:, axis]
        valid = np.isfinite(values)
        if valid.sum() < 2:
            raise ValueError(f"not enough detected {name} positions in the selected time range")
        values = np.interp(selected_times, selected_times[valid], values[valid])
        stats[f"{name}_amplitude_px"] = float(np.ptp(values) / 2)
        centered = values - values.mean()
        stats[f"{name}_frequency_hz"] = dominant_frequency(centered, fps) if np.ptp(centered) > 0 else None
    return stats
