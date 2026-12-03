"""
Dataset helpers. Supports the course layout

    dataset/Dataset_25/{Easy,Medium,Hard}/{images,masks}/<name>.png

(any depth: an image in a folder called 'images' is paired with the file of
the same stem in the sibling 'masks' folder), and the mirrored layout
    <images_root>/<rel path>  <->  <masks_root>/<rel path>
"""
from pathlib import Path

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MASK_DIRS = {"masks", "mask", "gt", "labels", "ground_truth"}
MASK_SUFFIXES = ("", "_mask", "_gt", "-mask")


def _is_mask_path(p: Path) -> bool:
    return any(part.lower() in MASK_DIRS for part in p.parts[:-1])


def list_images(root) -> list:
    """Image files under root (or [root] if a file), skipping mask folders."""
    root = Path(root)
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*")
                  if p.suffix.lower() in EXTS and not _is_mask_path(p.relative_to(root)))


def _sibling_mask(img: Path):
    if img.parent.name.lower() not in {"images", "image", "imgs", "img"}:
        return None
    for d in MASK_DIRS:
        md = img.parent.parent / d
        if md.is_dir():
            for suf in MASK_SUFFIXES:
                for ext in EXTS:
                    m = md / f"{img.stem}{suf}{ext}"
                    if m.exists():
                        return m
    return None


def group_of(img: Path, root) -> str:
    """e.g. 'Easy' for dataset/Dataset_25/Easy/images/000016.png."""
    rel = Path(img).relative_to(root) if Path(root).is_dir() else Path(img.name)
    parts = [p for p in rel.parts[:-1] if p.lower() not in {"images", "image", "imgs", "img"}]
    return parts[-1] if parts else "."


def find_pairs(images, masks=None) -> list:
    """[(image_path, mask_path)] - sibling 'masks' folders, or a mirrored
    masks root if `masks` is given."""
    root = Path(images)
    imgs = list_images(root)
    if masks:
        mroot = Path(masks)
        by_rel = {p.relative_to(mroot).with_suffix(""): p
                  for p in mroot.rglob("*") if p.suffix.lower() in EXTS}
        out = []
        for p in imgs:
            k = p.relative_to(root).with_suffix("") if root.is_dir() else Path(p.stem)
            if k in by_rel:
                out.append((p, by_rel[k]))
        return out
    return [(p, m) for p in imgs if (m := _sibling_mask(p)) is not None]
