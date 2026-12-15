import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from task2.main import get_depth, rectify_stereo_pair


def main():
    parser = argparse.ArgumentParser(description="Estimate sphere depth from stereo photos.")
    photos = Path(__file__).resolve().parents[2] / "photos"
    parser.add_argument("--left", type=Path, default=photos / "left1.jpg")
    parser.add_argument("--right", type=Path, default=photos / "right1.jpg")
    args = parser.parse_args()

    left = cv2.imread(str(args.left))
    right = cv2.imread(str(args.right))
    if left is None or right is None:
        raise FileNotFoundError(f"Could not read stereo photos: {args.left}, {args.right}")

    left, right, focal_length_px, baseline_m = rectify_stereo_pair(left, right)
    result = get_depth(left, right, focal_length_px, baseline_m)
    print(f"Rectified focal length: {focal_length_px:.2f} px")
    print(f"Stereo baseline:        {baseline_m:.3f} m")
    print(f"Left centroid:  {result['left_centroid_px']} px")
    print(f"Right centroid: {result['right_centroid_px']} px")
    print(f"Disparity:      {result['disparity_px']:.2f} px")
    print(f"Depth:          {result['depth_m']:.3f} m")

    for image, key in ((left, "left_centroid_px"), (right, "right_centroid_px")):
        centre = tuple(round(value) for value in result[key])
        cv2.drawMarker(image, centre, (0, 0, 255), cv2.MARKER_CROSS, 24, 2)

    cv2.imshow("Left (red = sphere centroid)", left)
    cv2.imshow("Right (red = sphere centroid)", right)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
