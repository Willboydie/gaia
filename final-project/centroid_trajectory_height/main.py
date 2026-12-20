from pathlib import Path
import cv2
import numpy as np


def moments_centroid(mask: np.ndarray) -> tuple[float, float]:
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")
    m = cv2.moments(mask, binaryImage=True)
    if not m["m00"]:
        raise ValueError("mask has no foreground")
    return m["m10"] / m["m00"], m["m01"] / m["m00"]


def get_depth(
    left_image: np.ndarray,
    right_image: np.ndarray,
    focal_length_px: float,
    baseline_m: float,
) -> dict[str, tuple[float, float] | float]:
    """Estimate depth to centroid from a rectified stereo pair."""

    from image_segmentation.tracker import AOTracker

    left_centroid, right_centroid = (
        moments_centroid(AOTracker().update(image)[0])
        for image in (left_image, right_image)
    )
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