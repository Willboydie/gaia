"""
Creates the two reduced image sets for each of your own datasets:

    example/<subject>/images-half         – first half of the photos (in name order)
    example/<subject>/images-downsampled  – every other photo (1st, 3rd, 5th, ...)

The full set in example/<subject>/images is never changed. Existing reduced
folders are deleted and rebuilt, so this is safe to run again.

Usage:
    python make_subsets.py                 # Slide and Tubs
    python make_subsets.py Tubs            # just one subject
"""

import shutil
import sys
from pathlib import Path


DATASET_ROOT = Path("example")
DEFAULT_SUBJECTS = ["Slide", "Tubs"]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def copy_images(image_names, source_folder, target_folder):
    """
    Copies the named images into a fresh folder.

    Args:
        image_names: file names to copy
        source_folder: folder containing the full image set
        target_folder: folder to (re)create
    """
    if target_folder.exists():
        shutil.rmtree(target_folder)
    target_folder.mkdir(parents=True)
    for image_name in image_names:
        shutil.copy2(source_folder / image_name, target_folder / image_name)


def main():
    subjects = sys.argv[1:] or DEFAULT_SUBJECTS

    for subject in subjects:
        # Find the full image set, sorted by name (the capture script names them in order)
        full_folder = DATASET_ROOT / subject / "images"
        if not full_folder.is_dir():
            print(f"Skipping {subject}: {full_folder} not found")
            continue
        image_names = sorted(
            path.name for path in full_folder.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
        )

        # First half of the sequence (one side of the arc)
        first_half = image_names[: len(image_names) // 2]
        copy_images(first_half, full_folder, DATASET_ROOT / subject / "images-half")

        # Every other image (the whole arc, with bigger gaps)
        every_other = image_names[::2]
        copy_images(every_other, full_folder, DATASET_ROOT / subject / "images-downsampled")

        print(f"{subject}: {len(image_names)} images -> "
              f"images-half {len(first_half)}, images-downsampled {len(every_other)}")


if __name__ == "__main__":
    main()
