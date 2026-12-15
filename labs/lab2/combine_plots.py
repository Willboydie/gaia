"""
Combines every image in each subfolder of plots/ into a single grid image.

For each folder plots/<name>/, all .png/.jpg/.jpeg images are trimmed of their
white borders and tiled at full resolution into plots/<name>_combined.png.
Images are pasted directly (no matplotlib re-rendering), so nothing gets
shrunk or blurred.

Usage:
    python combine_plots.py                     # 2 per row
    python combine_plots.py --columns 1         # stacked vertically (best for a report page)
    python combine_plots.py --labels            # add the file name above each panel
"""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
OUTPUT_SUFFIX = "_combined.png"

WHITE_THRESHOLD = 245     # pixels brighter than this count as background when trimming
TRIM_MARGIN = 10          # px of white kept around each trimmed image
GAP = 30                  # px between panels
LABEL_FONT_SIZE = 36
TITLE_FONT_SIZE = 56


def find_images(folder):
    """
    Returns the image files in a folder, sorted by name.

    Args:
        folder: folder to search (not recursive)
    """
    return sorted(
        path for path in folder.iterdir()
        if path.suffix.lower() in IMAGE_EXTENSIONS and not path.name.endswith(OUTPUT_SUFFIX)
    )


def trim_white_border(image):
    """
    Crops away the white margin around a figure.

    Args:
        image: PIL image (RGB)

    Returns:
        cropped PIL image
    """
    # Find every pixel that isn't near-white
    pixels = np.asarray(image.convert("L"))
    content_rows = np.where((pixels < WHITE_THRESHOLD).any(axis=1))[0]
    content_columns = np.where((pixels < WHITE_THRESHOLD).any(axis=0))[0]
    if len(content_rows) == 0:
        return image

    # Crop to the content plus a small margin
    top = max(content_rows[0] - TRIM_MARGIN, 0)
    bottom = min(content_rows[-1] + TRIM_MARGIN + 1, image.height)
    left = max(content_columns[0] - TRIM_MARGIN, 0)
    right = min(content_columns[-1] + TRIM_MARGIN + 1, image.width)
    return image.crop((left, top, right, bottom))


def load_font(font_size):
    """
    Loads a scalable font, falling back to Pillow's default.

    Args:
        font_size: font size in pixels
    """
    for font_name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(font_name, font_size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:
        return ImageFont.load_default()


def combine_folder(folder, output_path, num_columns, add_labels):
    """
    Tiles all images in a folder into one full-resolution grid image.

    Args:
        folder: folder containing the images to combine
        output_path: where to save the combined image
        num_columns: number of panels per row
        add_labels: whether to write each file name above its panel
    """
    image_paths = find_images(folder)
    if not image_paths:
        print(f"Skipping {folder}: no images")
        return

    # Load and trim every image
    images = [trim_white_border(Image.open(path).convert("RGB")) for path in image_paths]

    # Scale every panel to the same width so the grid lines up
    panel_width = max(image.width for image in images)
    images = [
        image.resize((panel_width, round(image.height * panel_width / image.width)), Image.LANCZOS)
        if image.width != panel_width else image
        for image in images
    ]

    label_font = load_font(LABEL_FONT_SIZE)
    title_font = load_font(TITLE_FONT_SIZE)
    label_height = LABEL_FONT_SIZE + 15 if add_labels else 0
    title_height = TITLE_FONT_SIZE + 40

    # Work out each row's height from its tallest panel
    num_columns = min(num_columns, len(images))
    num_rows = math.ceil(len(images) / num_columns)
    row_heights = [
        max(image.height for image in images[row_index * num_columns:(row_index + 1) * num_columns])
        + label_height
        for row_index in range(num_rows)
    ]

    # Create the white canvas
    canvas_width = num_columns * panel_width + (num_columns + 1) * GAP
    canvas_height = title_height + sum(row_heights) + (num_rows + 1) * GAP
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)

    # Figure title (the folder name), centred
    title_width = draw.textlength(folder.name, font=title_font)
    draw.text(((canvas_width - title_width) / 2, 20), folder.name, fill="black", font=title_font)

    # Paste each panel into its grid cell
    y_offset = title_height + GAP
    for row_index in range(num_rows):
        for column_index in range(num_columns):
            image_index = row_index * num_columns + column_index
            if image_index >= len(images):
                break
            x_offset = GAP + column_index * (panel_width + GAP)
            if add_labels:
                draw.text((x_offset, y_offset), image_paths[image_index].stem, fill="black", font=label_font)
            canvas.paste(images[image_index], (x_offset, y_offset + label_height))
        y_offset += row_heights[row_index] + GAP

    canvas.save(output_path)
    print(f"Saved {output_path} ({len(images)} images, {canvas_width}x{canvas_height} px)")


def main():
    # Parse command-line options
    parser = argparse.ArgumentParser(description="Combine plots in each subfolder into one image")
    parser.add_argument("--root", type=Path, default=Path("plots"))
    parser.add_argument("--columns", type=int, default=2, help="panels per row")
    parser.add_argument("--labels", action="store_true", help="write the file name above each panel")
    args = parser.parse_args()

    if not args.root.is_dir():
        raise FileNotFoundError(f"{args.root} not found")

    # Combine each subfolder into plots/<subfolder>_combined.png
    subfolders = sorted(path for path in args.root.iterdir() if path.is_dir())
    if not subfolders:
        print(f"No subfolders found in {args.root}")
    for subfolder in subfolders:
        combine_folder(subfolder, args.root / f"{subfolder.name}{OUTPUT_SUFFIX}", args.columns, args.labels)


if __name__ == "__main__":
    main()