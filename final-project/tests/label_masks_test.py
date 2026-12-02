"""Headless tests for the labelling tool's mask-editing logic.

    python -m pytest tests/label_masks_test.py -v
(The interactive window itself: python tools/label_masks.py --images ... --masks ...)
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root
sys.path.insert(0, str(Path(__file__).resolve().parent))      # tests/
from segmentation_test import iou, make_globe  # noqa: E402
from tools.label_masks import fit_ellipse, refine_with_strokes  # noqa: E402


def _strokes(shape, lines):
    m = np.zeros(shape, np.uint8)
    for p, q in lines:
        cv2.line(m, p, q, 255, 9)
    return m


def test_strokes_fix_misplaced_mask():
    img, gt = make_globe()
    bad = np.zeros_like(gt)
    cv2.circle(bad, (560, 380), 150, 255, -1)  # shifted and too small
    fg = _strokes(gt.shape, [((380, 380), (420, 380)), ((500, 220), (500, 250))])
    bg = _strokes(gt.shape, [((740, 380), (760, 380))])
    assert iou(bad, gt) < 0.6
    assert iou(refine_with_strokes(img, bad, fg, bg), gt) > 0.95


def test_correct_mask_is_stable():
    img, gt = make_globe()
    z = np.zeros_like(gt)
    assert iou(refine_with_strokes(img, gt, z, z), gt) > 0.98


def test_bg_stroke_removes_leak():
    img, gt = make_globe()
    leak = gt.copy()
    cv2.rectangle(leak, (680, 300), (850, 460), 255, -1)  # blob stuck to the AO
    bg = _strokes(gt.shape, [((780, 330), (780, 430))])
    fixed = refine_with_strokes(img, leak, np.zeros_like(gt), bg)
    assert iou(fixed, gt) > iou(leak, gt) and iou(fixed, gt) > 0.95


def test_fit_ellipse():
    m = np.zeros((400, 600), np.uint8)
    cv2.ellipse(m, ((300, 200), (300, 220), 20), 255, -1)
    jag = m.copy()
    jag[190:210, 140:170] = 0  # notch
    assert iou(fit_ellipse(jag), m) > 0.97
