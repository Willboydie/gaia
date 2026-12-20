#!/usr/bin/env python3
"""Undistort monocular camera photos using the OV9782 calibration."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PHOTOS_DIR = Path(__file__).resolve().parent / "photos"
CALIBRATION_SIZE = (1280, 800)
CAMERA_MATRIX = np.array(
    [
        [860.24204948, 0.0, 649.70897864],
        [0.0, 864.39098935, 373.21204997],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
DISTORTION_COEFFICIENTS = np.array(
    [0.00074497, -0.02889172, -0.00352931, -0.00094564, -0.00350027],
    dtype=np.float64,
)
PHOTO_SIZE = (640, 480)
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def rectify_image(image_path: Path) -> Path:
    """Undistort one calibrated camera photo and save it as ``[name]_rect``."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise OSError(f"Could not read image: {image_path}")

    image_size = (image.shape[1], image.shape[0])
    if image_size == CALIBRATION_SIZE:
        camera_matrix = CAMERA_MATRIX
    elif image_size == PHOTO_SIZE:
        scale = PHOTO_SIZE[1] / CALIBRATION_SIZE[1]
        crop_x = (CALIBRATION_SIZE[0] * scale - PHOTO_SIZE[0]) / 2
        pixel_transform = np.array(
            [[scale, 0.0, -crop_x], [0.0, scale, 0.0], [0.0, 0.0, 1.0]]
        )
        camera_matrix = pixel_transform @ CAMERA_MATRIX
    else:
        raise ValueError(
            f"Unsupported image size {image_size} for {image_path}; expected "
            f"{CALIBRATION_SIZE} or {PHOTO_SIZE}"
        )

    rectified = cv2.undistort(
        image,
        camera_matrix,
        DISTORTION_COEFFICIENTS,
        None,
        camera_matrix,
    )
    output_path = image_path.with_name(
        f"{image_path.stem}_rect{image_path.suffix}"
    )
    if not cv2.imwrite(str(output_path), rectified):
        raise OSError(f"Could not save rectified image: {output_path}")
    return output_path


def main() -> int:
    images = sorted(
        path
        for path in PHOTOS_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
        and not path.stem.endswith("_rect")
    )
    if not images:
        raise FileNotFoundError(f"No source images found in {PHOTOS_DIR}")

    for image_path in images:
        output_path = rectify_image(image_path)
        print(f"Saved {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
