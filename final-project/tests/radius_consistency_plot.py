"""Generate radius consistency plots from one or more images."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from image_segmentation.tracker import AOTracker  # noqa: E402
from diameter.main import measure_radius_consistency  # noqa: E402


def _radius_figure(stats: dict) -> np.ndarray:
    canvas = np.full((700, 700, 3), 255, dtype=np.uint8)
    radii = stats["radii_px"]
    mean_radius = stats["mean_radius_px"]
    relative_std = 100 * stats["std_radius_px"] / mean_radius
    exaggeration = 10.0
    displayed_mean = 205.0
    displayed_radii = displayed_mean + (radii - mean_radius) * exaggeration

    centre = (350, 320)
    cv2.circle(canvas, centre, round(displayed_mean), (150, 150, 150), 1, cv2.LINE_AA)
    outline = []
    for index, radius in enumerate(displayed_radii):
        angle = 2 * np.pi * index / len(displayed_radii)
        endpoint = (
            round(centre[0] + radius * np.cos(angle)),
            round(centre[1] + radius * np.sin(angle)),
        )
        outline.append(endpoint)
        if index % 5 == 0:
            colour = (55, 150, 55) if radii[index] >= mean_radius else (40, 80, 220)
            cv2.line(canvas, centre, endpoint, colour, 2, cv2.LINE_AA)
    cv2.polylines(canvas, [np.asarray(outline, dtype=np.int32)], True,
                  (190, 100, 35), 2, cv2.LINE_AA)
    cv2.circle(canvas, centre, 5, (20, 20, 20), -1, cv2.LINE_AA)

    details = (
        f"Mean: {mean_radius:.0f} px",
        f"Range: {stats['radius_min_px']:.0f}-{stats['radius_max_px']:.0f} px",
        f"Relative standard deviation: {relative_std:.2f}%",
    )
    for line, text in enumerate(details):
        cv2.putText(canvas, text, (45, 565 + line * 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (35, 35, 35), 3, cv2.LINE_AA)
    return canvas


def _side_by_side_figure(image: np.ndarray, mask: np.ndarray, stats: dict) -> np.ndarray:
    panel_size = 700
    overlay = image.copy()
    foreground = mask > 0
    background = ~foreground
    overlay[background] = (
        0.6 * image[background] + 0.4 * np.array((0, 255, 0))
    ).astype(np.uint8)
    panels = (overlay, _radius_figure(stats))
    figure = np.full((panel_size, panel_size * 2, 3), 255, dtype=np.uint8)
    for index, panel in enumerate(panels):
        height, width = panel.shape[:2]
        scale = min(640 / width, 560 / height)
        size = (round(width * scale), round(height * scale))
        resized = cv2.resize(panel, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        x, y = index * panel_size + (panel_size - size[0]) // 2, (panel_size - size[1]) // 2
        figure[y:y + size[1], x:x + size[0]] = resized
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate radius consistency plots for one or more images."
    )
    parser.add_argument(
        "images",
        nargs="+",
        type=Path,
        metavar="IMAGE",
        help="image path(s) to segment and analyse",
    )
    image_paths = parser.parse_args().images

    output_dir = PROJECT_ROOT / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        mask, _ = AOTracker().update(image)
        stats = measure_radius_consistency(mask)
        output_path = output_dir / f"{image_path.stem}_consistency.png"
        if not cv2.imwrite(str(output_path), _side_by_side_figure(image, mask, stats)):
            raise OSError(f"Could not save figure: {output_path}")
        print(
            f"{image_path.name}: mean {stats['mean_radius_px']:.2f}px, "
            f"range {stats['radius_min_px']:.2f}-{stats['radius_max_px']:.2f}px, "
            f"relative SD {100 * stats['std_radius_px'] / stats['mean_radius_px']:.2f}% "
            f"-> {output_path}"
        )


if __name__ == "__main__":
    main()
