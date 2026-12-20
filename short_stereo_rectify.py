import cv2
import numpy as np


def short_stereo_rectify(
    left_image: np.ndarray,
    right_image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Rectify a stereo image pair using the short-stereo calibration."""
    if left_image.shape[:2] != right_image.shape[:2]:
        raise ValueError("left and right images must have the same dimensions")

    camera_matrix_left = np.array([
        [538.22396147, 0.0, 345.19995245],
        [0.0, 539.82243722, 217.95946646],
        [0.0, 0.0, 1.0],
    ])
    distortion_left = np.array(
        [0.0174905, -0.00823154, -0.01021746, 0.0057336, 0.0]
    )
    camera_matrix_right = np.array([
        [535.3904427, 0.0, 372.18345402],
        [0.0, 535.58591115, 219.52886391],
        [0.0, 0.0, 1.0],
    ])
    distortion_right = np.array(
        [0.02134947, -0.06160026, -0.0014568, 0.00509663, 0.0]
    )
    rotation = np.array([
        [9.99997998e-01, 2.00033261e-03, -5.57242056e-05],
        [-2.00110148e-03, 9.99681061e-01, -2.51748217e-02],
        [5.34841637e-06, 2.51748828e-02, 9.99683062e-01],
    ])
    translation_mm = np.array(
        [-159.69627695, -0.37015091, -4.97883464]
    ).reshape(3, 1)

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
    return rectified_left, rectified_right
