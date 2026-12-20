import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from centroid_trajectory_height.main import fit_ellipse, moments_centroid


def compare_runtimes():
    dataset_root = Path(__file__).resolve().parents[1] / "dataset" / "Dataset_25"
    datasets = {
        "Easy": [0, 2, 4, 6, 14, 23, 35, 37, 41, 48],
        "Medium": [0, 7, 11, 15, 20, 24, 31, 61, 67, 103],
        "Hard": [154, 152, 150, 145, 136, 132, 131, 122, 120, 118],
    }
    methods = (("Moments", moments_centroid), ("Ellipse", fit_ellipse))
    repeats = 50

    for difficulty, indices in datasets.items():
        masks = []
        for index in indices:
            path = dataset_root / difficulty / "masks" / f"{index:06d}.png"
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(path)
            masks.append(mask)

        timings = {}
        for name, method in methods:
            method(masks[0])
            start = time.perf_counter()
            for _ in range(repeats):
                for mask in masks:
                    method(mask)
            timings[name] = (time.perf_counter() - start) * 1000 / (repeats * len(masks))

        print(f"{difficulty}: moments {timings['Moments']:.3f} ms/mask, "
              f"ellipse {timings['Ellipse']:.3f} ms/mask")


if __name__ == "__main__":
    compare_runtimes()
